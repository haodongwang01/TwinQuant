#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>

#include "integer_outputs.h"
#include "measured_compact_stage512_dispatch.h"
#include "measured_stage256_int4_dispatch.h"
#include "aligned_staging_policy.h"
#include "integer_common.cuh"
#include "integer_m8_stage.cuh"
#include "hidden_split.cuh"
#include "sibling_split.cuh"
#include "output_split.cuh"
#include "tiny_decode.cuh"
#include "cooperative_direct.cuh"
#include "tiny_dispatch.cuh"
#include "adaptive_prefill.cuh"
#include "measured_hidden_dispatch.cuh"

// Dispatch only float32, float16, and bfloat16 (never unreachable float64).
#define TWINQUANT_DISPATCH_F32_F16_BF16(SCALAR_TYPE, NAME, ...)                 \
  [&] {                                                                         \
    const auto _st = (SCALAR_TYPE);                                             \
    switch (_st) {                                                              \
      case at::ScalarType::Float: {                                             \
        using scalar_t = float;                                                 \
        return (__VA_ARGS__)();                                                 \
      }                                                                         \
      case at::ScalarType::Half: {                                              \
        using scalar_t = at::Half;                                              \
        return (__VA_ARGS__)();                                                 \
      }                                                                         \
      case at::ScalarType::BFloat16: {                                          \
        using scalar_t = at::BFloat16;                                          \
        return (__VA_ARGS__)();                                                 \
      }                                                                         \
      default:                                                                  \
        TORCH_CHECK(false, NAME, " expected float32, float16, or bfloat16");    \
    }                                                                           \
  }()

namespace twinquant_integer_engine {

template<int GroupSize, typename T, int Bits, int TM, bool Fused, bool Aligned = false>
__device__ __forceinline__ void gemm_body(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    const unsigned char* h, const half* hs, const unsigned char* a, const half* as,
    const float* bias, T* output, int m, int n, int groups, int rank_groups, bool native) {
  constexpr int WarpsM = TM / 16, WarpsN = 4 / WarpsM, NI = 8 / WarpsN;
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int row = blockIdx.y * TM + (warp / WarpsN) * 16;
  int col = blockIdx.x * 64 + (warp % WarpsN) * NI * 8;
  float acc[NI][4] = {};
  __shared__ twinquant_integer_core::Staging<GroupSize, Bits, TM> tile;
  twinquant_integer_core::staged_dots<GroupSize, Bits, TM, NI, false, 64, Aligned>(
      acc, tile, x, xs, w, ws, blockIdx.y * TM, blockIdx.x * 64, m, n, groups);
  float low[NI][4] = {};
  if constexpr (Fused)
    twinquant_integer_core::dots<GroupSize, Bits, NI>(low, h, hs, a, as, row, col, m, n, rank_groups);
  #pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int r = row + (lane >> 2) + (i / 2) * 8;
      int c = col + ni * 8 + (lane & 3) * 2 + i % 2;
      if (r >= m || c >= n) continue;
      float value = acc[ni][i];
      if constexpr (Fused) {
        if (native) {
          float l = float(T(__half2float(__float2half_rn(low[ni][i]))));
          value = __fadd_rn(float(T(value)), l);
          value = float(T(value));
        } else {
          value = __fadd_rn(low[ni][i], value);
        }
        if (bias) value = __fadd_rn(value, native ? float(T(bias[c])) : bias[c]);
      }
      output[size_t(r) * n + c] = T(value);
    }
  }
}

template<int GroupSize, typename T, int Bits, int TM, bool Fused, bool Aligned = false>
__global__ void gemm(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    const unsigned char* h, const half* hs, const unsigned char* a, const half* as,
    const float* bias, T* output, int m, int n, int groups, int rank_groups, bool native) {
  gemm_body<GroupSize, T, Bits, TM, Fused, Aligned>(
      x, xs, w, ws, h, hs, a, as, bias, output, m, n, groups, rank_groups, native);
}

template<int GroupSize, typename T, bool Aligned = false>
__global__ __maxnreg__(128) void capped_gemm(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    const unsigned char* h, const half* hs, const unsigned char* a, const half* as,
    const float* bias, T* output, int m, int n, int groups, int rank_groups, bool native) {
  gemm_body<GroupSize, T, 4, 64, true, Aligned>(
      x, xs, w, ws, h, hs, a, as, bias, output, m, n, groups, rank_groups, native);
}

template<int GroupSize, int Bits> __global__ void hidden(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    unsigned char* output, half* scales, int m, int rank, int groups, bool bfloat) {
  constexpr int WarpsN = 64 / GroupSize;
  constexpr int NI = GroupSize / 8;
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int row = blockIdx.y * GroupSize + (warp / WarpsN) * 16;
  int col = blockIdx.x * 64 + (warp % WarpsN) * GroupSize;
  float acc[NI][4] = {};
  __shared__ twinquant_integer_core::Staging<GroupSize, Bits, GroupSize> tile;
  twinquant_integer_core::staged_dots<GroupSize, Bits, GroupSize, NI>(
      acc, tile, x, xs, w, ws, blockIdx.y * GroupSize, blockIdx.x * 64, m, rank, groups);
  #pragma unroll
  for (int halfrow = 0; halfrow < 2; ++halfrow) {
    float amax = 0.f;
    #pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        float value = acc[ni][halfrow * 2 + i];
        if (bfloat) value = __bfloat162float(__float2bfloat16_rn(value));
        value = __half2float(__float2half_rn(value));
        acc[ni][halfrow * 2 + i] = value;
        amax = fmaxf(amax, fabsf(value));
      }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    half scale = __float2half_rn(fmaxf(__fdiv_rn(amax, float((1 << (Bits - 1)) - 1)), 1.e-5f));
    int r = row + (lane >> 2) + halfrow * 8;
    int rg = (rank + GroupSize - 1) / GroupSize;
    if (r < m && col < rank) {
      if ((lane & 3) == 0) scales[size_t(r) * rg + col / GroupSize] = scale;
      #pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        int c = col + ni * 8 + (lane & 3) * 2;
        int q0 = twinquant_integer_core::code(acc[ni][halfrow * 2], __half2float(scale), Bits);
        int q1 = twinquant_integer_core::code(acc[ni][halfrow * 2 + 1], __half2float(scale), Bits);
        if constexpr (Bits == 4) {
          output[size_t(r) * rg * (GroupSize / 2) + c / 2] = (q0 & 15) | ((q1 & 15) << 4);
        } else {
          auto* ptr = reinterpret_cast<signed char*>(output);
          ptr[size_t(r) * rg * GroupSize + c] = q0;
          ptr[size_t(r) * rg * GroupSize + c + 1] = q1;
        }
      }
    }
  }
}

template<int GroupSize> struct Engine {
  static_assert(GroupSize == 32 || GroupSize == 64, "Unsupported GroupSize");
  using HiddenOps = twinquant_integer_core::Ops<GroupSize>;
  static constexpr int GroupBytesFactor = GroupSize / 8;
  static constexpr int64_t HiddenWorkspaceLimit = 32LL * 1024 * 1024;

  static const unsigned char* bytes(const at::Tensor& t) {
    return static_cast<const unsigned char*>(t.const_data_ptr());
  }
  static unsigned char* bytes(at::Tensor& t) {
    return static_cast<unsigned char*>(t.mutable_data_ptr());
  }
  static const half* halves(const at::Tensor& t) {
    return reinterpret_cast<const half*>(t.const_data_ptr<at::Half>());
  }
  static half* halves(at::Tensor& t) {
    return reinterpret_cast<half*>(t.mutable_data_ptr<at::Half>());
  }

  static void check(const at::Tensor& t, const at::Tensor& base) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device() == base.device(),
                "Expected contiguous tensors on one CUDA device");
  }

  static void validate(const at::Tensor& x, const at::Tensor& xs,
                       const at::Tensor& w, const at::Tensor& ws,
                       int bits, int n, int k) {
    TORCH_CHECK(bits == 4 || bits == 8, "Only INT4 and INT8 are supported");
    TORCH_CHECK(k > 0 && n > 0, "Matrix dimensions must be positive");
    for (const auto& t : {x, xs, w, ws}) check(t, x);
    int g = (k + GroupSize - 1) / GroupSize;
    auto type = bits == 4 ? at::kByte : at::kChar;
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.scalar_type() == type && w.scalar_type() == type,
                "Invalid signed code storage");
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.const_data_ptr()) |
                  reinterpret_cast<uintptr_t>(w.const_data_ptr())) & 3) == 0,
                "Packed code storage requires four-byte alignment");
    TORCH_CHECK(x.size(1) == g * GroupBytesFactor * bits && w.size(0) == n && w.size(1) == x.size(1),
                "Invalid packed matrix shape");
    TORCH_CHECK(xs.scalar_type() == at::kHalf && ws.scalar_type() == at::kHalf &&
                xs.sizes() == at::IntArrayRef({x.size(0), g}) &&
                ws.sizes() == at::IntArrayRef({n, g}),
                GroupSize == 32 ? "Invalid GS32 FP16 scales" : "Invalid GS64 FP16 scales");
  }

  static at::ScalarType dtype(int value) {
    TORCH_CHECK(value >= 0 && value <= 2, "Unsupported output dtype");
    return value == 0 ? at::kFloat : value == 1 ? at::kHalf : at::kBFloat16;
  }

  static at::Tensor hidden_partials(const at::Tensor& x, const at::Tensor& w,
                                    int bits, int groups, cudaStream_t stream) {
    const int64_t rows = x.size(0), rank = w.size(0);
    TORCH_CHECK(rank == 64 || rank == 128 || rank == 192, "Unsupported hidden rank tile count");
    TORCH_CHECK(groups > 0 && rows <= HiddenWorkspaceLimit / (int64_t(groups) * rank * sizeof(int)),
                "Hidden partial workspace exceeds 32 MiB");
    auto partial = twinquant_integer_host::empty_output(
        {rows, groups, rank}, x.options().dtype(at::kInt));
    if (rows) {
      const dim3 grid(groups, (rows + 15) / 16, rank / 64);
      if (bits == 4)
        twinquant_hidden_split::partial_dots<4, GroupSize, HiddenOps><<<grid, 128, 0, stream>>>(
            bytes(x), bytes(w), partial.mutable_data_ptr<int>(), int(rows), groups, int(rank));
      else
        twinquant_hidden_split::partial_dots<8, GroupSize, HiddenOps><<<grid, 128, 0, stream>>>(
            bytes(x), bytes(w), partial.mutable_data_ptr<int>(), int(rows), groups, int(rank));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return partial;
  }

  template<int Chunk>
  static at::Tensor hidden_dp4a_partials(const at::Tensor& x, const at::Tensor& w,
                                         int bits, int groups, cudaStream_t stream) {
    const int rows = x.size(0);
    TORCH_CHECK(rows >= 1 && rows <= 2 && groups > 0 &&
                int64_t(rows) * groups * 64 * sizeof(int) <= HiddenWorkspaceLimit,
                "Unsupported hidden DP4A workspace");
    auto partial = twinquant_integer_host::empty_output({rows, groups, 64}, x.options().dtype(at::kInt));
    constexpr int Cols = 128 / (GroupSize / 8);
    #define TQ_HIDDEN_DP(B, R) \
      twinquant_output_split::partial_dp4a<B, GroupSize, false, HiddenOps, R, Chunk><<<dim3((64 + Cols - 1) / Cols, (groups + Chunk - 1) / Chunk), 128, 0, stream>>>( \
              bytes(x), bytes(w), nullptr, nullptr, partial.mutable_data_ptr<int>(), 64, groups, 0)
    if (rows == 1) { if (bits == 4) { TQ_HIDDEN_DP(4, 1); } else { TQ_HIDDEN_DP(8, 1); } }
    else { if (bits == 4) { TQ_HIDDEN_DP(4, 2); } else { TQ_HIDDEN_DP(8, 2); } }
    #undef TQ_HIDDEN_DP
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return partial;
  }

  static std::tuple<at::Tensor, at::Tensor> quantize_pack(
      const at::Tensor& input, const std::optional<at::Tensor>& smooth, int64_t bits) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() >= 1 && input.numel() > 0,
                "Expected nonempty contiguous CUDA input");
    TORCH_CHECK(bits == 4 || bits == 8, "Only INT4/INT8 quantization is supported");
    TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kHalf ||
                input.scalar_type() == at::kBFloat16, "Unsupported input dtype");
    c10::cuda::CUDAGuard guard(input.device());
    int k = input.size(-1), m = input.numel() / k, g = (k + GroupSize - 1) / GroupSize;
    const float* sp = nullptr;
    if (smooth.has_value()) {
      check(*smooth, input);
      TORCH_CHECK(smooth->scalar_type() == at::kFloat && smooth->numel() == k,
                  "Smoothing must be a FP32 input-channel vector");
      sp = smooth->const_data_ptr<float>();
    }
    auto q = twinquant_integer_host::empty_output(
        {m, g * GroupBytesFactor * bits}, input.options().dtype(bits == 4 ? at::kByte : at::kChar));
    auto s = twinquant_integer_host::empty_output({m, g}, input.options().dtype(at::kHalf));
    auto stream = at::cuda::getCurrentCUDAStream();
    TWINQUANT_DISPATCH_F32_F16_BF16(input.scalar_type(), "quantize_pack", [&] {
      if (bits == 4)
        twinquant_integer_core::quantize<GroupSize, scalar_t, 4><<<(size_t(m) * g + 7) / 8, 256, 0, stream>>>(
            input.const_data_ptr<scalar_t>(), sp, bytes(q), halves(s), m, k, g);
      else
        twinquant_integer_core::quantize<GroupSize, scalar_t, 8><<<(size_t(m) * g + 7) / 8, 256, 0, stream>>>(
            input.const_data_ptr<scalar_t>(), sp, bytes(q), halves(s), m, k, g);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, s};
  }

  template<typename T, int B, int M_TILE, bool Fused>
  static void launch_orig_gemm(
      bool aligned, cudaStream_t stream,
      const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
      const unsigned char* hp, const half* hsp, const unsigned char* ap, const half* asp,
      const float* bp, T* out_ptr, int m, int n, int g, int rg, bool native) {
    const dim3 grid((n + 63) / 64, (m + M_TILE - 1) / M_TILE);
    if (aligned) {
      if constexpr (GroupSize == 32 && Fused && B == 4 && M_TILE == 64) {
        capped_gemm<GroupSize, T, true><<<grid, 128, 0, stream>>>(
            x, xs, w, ws, hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
      } else {
        gemm<GroupSize, T, B, M_TILE, Fused, true><<<grid, 128, 0, stream>>>(
            x, xs, w, ws, hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
      }
    } else {
      if constexpr (GroupSize == 32 && Fused && B == 4 && M_TILE == 64) {
        capped_gemm<GroupSize, T, false><<<grid, 128, 0, stream>>>(
            x, xs, w, ws, hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
      } else {
        gemm<GroupSize, T, B, M_TILE, Fused, false><<<grid, 128, 0, stream>>>(
            x, xs, w, ws, hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
      }
    }
  }

  template<typename T, bool Fused>
  static void launch(
      const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& ws,
      const at::Tensor& h, const at::Tensor& hs, const at::Tensor& a, const at::Tensor& as,
      const std::optional<at::Tensor>& bias, at::Tensor& output, int bits, int n, int k,
      int rank, bool native, int tm) {
    int m = x.size(0), g = (k + GroupSize - 1) / GroupSize;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto hp = Fused ? bytes(h) : nullptr;
    auto hsp = Fused ? halves(hs) : nullptr;
    auto ap = Fused ? bytes(a) : nullptr;
    auto asp = Fused ? halves(as) : nullptr;
    auto bp = bias.has_value() ? bias->const_data_ptr<float>() : nullptr;
    const int rg = (rank + GroupSize - 1) / GroupSize;

    if constexpr (Fused) {
      constexpr int output_type =
          std::is_same_v<T, at::Half> ? 1 : std::is_same_v<T, at::BFloat16> ? 2 : 0;
      if (twinquant_measured_compact_stage512::choose(
              GroupSize, bits, m, n, k, rank, true, tm, output_type, native)) {
        twinquant_m8_stage::gemm_m8_staged<GroupSize, T, 8, 32, true><<<dim3((n + 31) / 32, 1), 128, 0, stream>>>(
            bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp,
            output.mutable_data_ptr<T>(), m, n, g, rg, native);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
      }
      if (twinquant_measured_stage256_int4::choose(
              GroupSize, bits, m, n, k, rank, true, tm, output_type, native)) {
        twinquant_m8_stage::gemm_m8_staged<GroupSize, T, 4, 16, false><<<dim3((n + 31) / 32, 1), 128, 0, stream>>>(
            bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp,
            output.mutable_data_ptr<T>(), m, n, g, rg, native);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
      }
    }

    const int total = g + (Fused ? rg : 0);
    const int64_t workspace_bytes = int64_t(m) * n * total * sizeof(int);
    const auto choice = twinquant_tiny_policy::choose(
        GroupSize, bits, m, n, k, rank, Fused, tm,
        GroupSize == 32 && std::is_same_v<T, at::Half> && !native);
    if (choice.path == 4) {
      #define TQ_COOPERATIVE(B, L, C) \
        twinquant_cooperative_direct::gemv<T, B, GroupSize, Fused, HiddenOps, L, C><<<dim3((n + (64 / L) - 1) / (64 / L), m), 64, 0, stream>>>( \
                bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, \
                output.mutable_data_ptr<T>(), m, n, g, rg, native)
      #define TQ_COOP_CHUNKS(B, L) \
        if (choice.prefetch == 2) { TQ_COOPERATIVE(B, L, 2); } \
        else if (choice.prefetch == 4) { TQ_COOPERATIVE(B, L, 4); } \
        else { TQ_COOPERATIVE(B, L, 8); }
      #define TQ_COOP_LANES(B) \
        if (choice.lanes == 4) { TQ_COOP_CHUNKS(B, 4); } \
        else if (choice.lanes == 8) { TQ_COOP_CHUNKS(B, 8); } \
        else { TQ_COOP_CHUNKS(B, 16); }
      if (bits == 4) { TQ_COOP_LANES(4); } else { TQ_COOP_LANES(8); }
      #undef TQ_COOP_LANES
      #undef TQ_COOP_CHUNKS
      #undef TQ_COOPERATIVE
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (choice.path == 1) {
      const int Cols = 64 / (GroupSize / choice.elements);
      #define TQ_DIRECT(B, P, E) \
        twinquant_tiny_decode::gemv<T, B, GroupSize, Fused, HiddenOps, 64, P, E><<<dim3((n + Cols - 1) / Cols, m), 64, 0, stream>>>( \
                bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, \
                output.mutable_data_ptr<T>(), m, n, g, rg, native)
      #define TQ_DIRECT_VEC(B, P, E) \
        twinquant_tiny_decode::gemv<T, B, GroupSize, Fused, HiddenOps, 64, P, E, true><<<dim3((n + Cols - 1) / Cols, m), 64, 0, stream>>>( \
                bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, \
                output.mutable_data_ptr<T>(), m, n, g, rg, native)
      if (choice.vector_scales) {
        if (choice.elements == 4) {
          if (bits == 4) { if (choice.prefetch == 8) { TQ_DIRECT_VEC(4, 8, 4); } else { TQ_DIRECT_VEC(4, 16, 4); } }
          else { if (choice.prefetch == 8) { TQ_DIRECT_VEC(8, 8, 4); } else { TQ_DIRECT_VEC(8, 16, 4); } }
        } else {
          if (bits == 4) { if (choice.prefetch == 8) { TQ_DIRECT_VEC(4, 8, 8); } else { TQ_DIRECT_VEC(4, 16, 8); } }
          else { if (choice.prefetch == 8) { TQ_DIRECT_VEC(8, 8, 8); } else { TQ_DIRECT_VEC(8, 16, 8); } }
        }
      } else if (choice.elements == 4) {
        if (bits == 4) { if (choice.prefetch == 8) { TQ_DIRECT(4, 8, 4); } else { TQ_DIRECT(4, 16, 4); } }
        else { if (choice.prefetch == 8) { TQ_DIRECT(8, 8, 4); } else { TQ_DIRECT(8, 16, 4); } }
      } else if (bits == 4) {
        if (choice.prefetch == 4) { TQ_DIRECT(4, 4, 8); }
        else if (choice.prefetch == 8) { TQ_DIRECT(4, 8, 8); }
        else if (choice.prefetch == 16) { TQ_DIRECT(4, 16, 8); }
        else if (choice.prefetch == 32) { TQ_DIRECT(4, 32, 8); }
        else { TQ_DIRECT(4, 1, 8); }
      } else {
        if (choice.prefetch == 4) { TQ_DIRECT(8, 4, 8); }
        else if (choice.prefetch == 8) { TQ_DIRECT(8, 8, 8); }
        else if (choice.prefetch == 16) { TQ_DIRECT(8, 16, 8); }
        else if (choice.prefetch == 32) { TQ_DIRECT(8, 32, 8); }
        else { TQ_DIRECT(8, 1, 8); }
      }
      #undef TQ_DIRECT_VEC
      #undef TQ_DIRECT
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (choice.path >= 2 && workspace_bytes <= 128LL * 1024 * 1024) {
      auto partial = twinquant_integer_host::empty_output({m, total, n}, x.options().dtype(at::kInt));
      #define TQ_PART(B) \
        twinquant_output_split::partial_dots<B, GroupSize, Fused, HiddenOps><<<dim3((n + 63) / 64, (total + 3) / 4, (m + 15) / 16), 128, 0, stream>>>( \
                bytes(x), bytes(w), hp, ap, partial.mutable_data_ptr<int>(), m, n, g, rg)
      if (choice.path == 3) {
        constexpr int Cols = 128 / (GroupSize / 8);
        #define TQ_DP(B, R) \
          twinquant_output_split::partial_dp4a<B, GroupSize, Fused, HiddenOps, R><<<dim3((n + Cols - 1) / Cols, (total + 15) / 16), 128, 0, stream>>>( \
                  bytes(x), bytes(w), hp, ap, partial.mutable_data_ptr<int>(), n, g, rg)
        if (m == 1) { if (bits == 4) { TQ_DP(4, 1); } else { TQ_DP(8, 1); } }
        else { if (bits == 4) { TQ_DP(4, 2); } else { TQ_DP(8, 2); } }
        #undef TQ_DP
      } else {
        if (bits == 4) { TQ_PART(4); } else { TQ_PART(8); }
      }
      #undef TQ_PART
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      #define TQ_OUT(L) \
        twinquant_output_split::output<T, Fused, 128, L><<<dim3((n + (128 / L) - 1) / (128 / L), m), 128, 0, stream>>>( \
                partial.const_data_ptr<int>(), halves(xs), halves(ws), hsp, asp, bp, \
                output.mutable_data_ptr<T>(), n, g, rg, native)
      if (choice.lanes == 4) { TQ_OUT(4); } else if (choice.lanes == 16) { TQ_OUT(16); } else { TQ_OUT(8); }
      #undef TQ_OUT
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }

    const bool force_original = (tm < 0);
    if constexpr (GroupSize == 32) {
      tm = twinquant_measured_hidden::output_tile(
          32, bits, m, n, k, rank, Fused, tm, native, std::is_same_v<T, at::BFloat16>);
    }
    if (tm < 0) tm = -tm;

    constexpr int MinGroups = GroupSize == 32 ? 4 : 2;
    if (!force_original && g >= MinGroups && (!Fused || rg >= 1) && n >= 64) {
      const auto* props = at::cuda::getCurrentDeviceProperties();
      const int sms = props->multiProcessorCount;
      const size_t smem_per_sm = props->sharedMemPerMultiprocessor;
      const size_t optin_smem = props->sharedMemPerBlockOptin;
      const int ctas_64x128 = ((n + 127) / 128) * ((m + 63) / 64);
      const int ctas_128x128 = ((n + 127) / 128) * ((m + 127) / 128);
      auto* out_ptr = output.mutable_data_ptr<T>();
      const uintptr_t x_addr = reinterpret_cast<uintptr_t>(bytes(x));
      const uintptr_t xs_addr = reinterpret_cast<uintptr_t>(halves(xs));
      const uintptr_t w_addr = reinterpret_cast<uintptr_t>(bytes(w));
      const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(halves(ws));
      const bool vec16 = ((x_addr | w_addr) & uintptr_t(15)) == 0;
      const uintptr_t scale_mask = xs_addr | ws_addr;
      const bool aligned8 = vec16 && (g >= 8) && (g % 8 == 0) && ((scale_mask & 15) == 0);
      const bool aligned4 = vec16 && (g >= 4) && (g % 4 == 0) && ((scale_mask & 7) == 0);
      const bool aligned2 = vec16 && (g >= 2) && (g % 2 == 0) && ((scale_mask & 3) == 0);

      #define TQ_ADAPTIVE_LAUNCH(B, TM_V, TN_V, KG_V, WM_V, WN_V, MB_V, AL_COND) do { \
        const dim3 agrid((n + (TN_V) - 1) / (TN_V), (m + (TM_V) - 1) / (TM_V)); \
        if (AL_COND) { \
          twinquant_adaptive_prefill::launch_adaptive_gemm<T, B, TM_V, TN_V, KG_V, WM_V, WN_V, MB_V, Fused, true, GroupSize>( \
              agrid, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native); \
        } else { \
          twinquant_adaptive_prefill::launch_adaptive_gemm<T, B, TM_V, TN_V, KG_V, WM_V, WN_V, MB_V, Fused, false, GroupSize>( \
              agrid, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native); \
        } \
      } while (false)

      if constexpr (GroupSize == 32) {
        const int sg_orig = 32 / bits;
        const bool aligned_orig = vec16 && (g % sg_orig == 0) && ((scale_mask & (sg_orig * 2 - 1)) == 0);
        if (bits == 4) {
          if (m <= 16) {
            launch_orig_gemm<T, 4, 16, Fused>(aligned_orig, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
          } else if (m <= 64) {
            launch_orig_gemm<T, 4, 32, Fused>(aligned_orig, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
          } else if (ctas_128x128 >= sms * 4 && smem_per_sm >= 72 * 1024) {
            TQ_ADAPTIVE_LAUNCH(4, 128, 128, 4, 4, 4, 1, aligned4);
          } else if (ctas_64x128 < sms * 2 || smem_per_sm < 84 * 1024) {
            if (((n + 63) / 64) * ((m + 63) / 64) < sms * 2) {
              TQ_ADAPTIVE_LAUNCH(4, 32, 64, 4, 2, 2, 3, aligned4);
            } else {
              TQ_ADAPTIVE_LAUNCH(4, 64, 64, 4, 2, 2, 2, aligned4);
            }
          } else {
            TQ_ADAPTIVE_LAUNCH(4, 64, 128, 4, 2, 4, 2, aligned4);
          }
        } else {
          constexpr size_t smem_8_64x128 = sizeof(twinquant_adaptive_prefill::PrefillStorage<8, 64, 128, 4, 32>);
          constexpr size_t smem_8_128x128 = sizeof(twinquant_adaptive_prefill::PrefillStorage<8, 128, 128, 4, 32>);
          if (m <= 4) {
            TQ_ADAPTIVE_LAUNCH(8, 16, 64, 4, 1, 4, 3, aligned4);
          } else if (m <= 32) {
            TQ_ADAPTIVE_LAUNCH(8, 16, 32, 8, 1, 2, 3, aligned8);
          } else if (m <= 256) {
            TQ_ADAPTIVE_LAUNCH(8, 32, 64, 4, 2, 2, 2, aligned4);
          } else if (ctas_128x128 >= sms * 4 && optin_smem >= smem_8_128x128) {
            TQ_ADAPTIVE_LAUNCH(8, 128, 128, 4, 4, 4, 1, aligned4);
          } else if (ctas_64x128 >= sms * 2 && optin_smem >= smem_8_64x128) {
            TQ_ADAPTIVE_LAUNCH(8, 64, 128, 4, 2, 4, 1, aligned4);
          } else {
            launch_orig_gemm<T, 8, 64, Fused>(aligned_orig, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
          }
        }
      } else {
        if (bits == 4) {
          if (m <= 16) {
            const bool al = twinquant_aligned_staging::eligible(64, 4, m, g, 16, x_addr, xs_addr, w_addr, ws_addr);
            launch_orig_gemm<T, 4, 16, Fused>(al, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
          } else if (m <= 64) {
            const bool al = twinquant_aligned_staging::eligible(64, 4, m, g, 32, x_addr, xs_addr, w_addr, ws_addr);
            launch_orig_gemm<T, 4, 32, Fused>(al, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
          } else if (ctas_128x128 >= sms * 4 && smem_per_sm >= 70 * 1024) {
            TQ_ADAPTIVE_LAUNCH(4, 128, 128, 2, 4, 4, 1, aligned2);
          } else if (ctas_64x128 < sms * 2 || smem_per_sm < 80 * 1024) {
            if (((n + 63) / 64) * ((m + 63) / 64) < sms * 2) {
              TQ_ADAPTIVE_LAUNCH(4, 32, 64, 2, 2, 2, 3, aligned2);
            } else {
              TQ_ADAPTIVE_LAUNCH(4, 64, 64, 2, 2, 2, 2, aligned2);
            }
          } else {
            TQ_ADAPTIVE_LAUNCH(4, 64, 128, 2, 2, 4, 2, aligned2);
          }
        } else {
          if (m <= 32) {
            TQ_ADAPTIVE_LAUNCH(8, 16, 32, 4, 1, 2, 2, aligned4);
          } else if (m <= 256) {
            TQ_ADAPTIVE_LAUNCH(8, 32, 64, 2, 2, 2, 2, aligned2);
          } else if (ctas_64x128 >= sms * 2 && smem_per_sm >= 54 * 1024) {
            TQ_ADAPTIVE_LAUNCH(8, 64, 128, 1, 2, 4, 1, vec16);
          } else {
            const bool al = twinquant_aligned_staging::eligible(64, 8, m, g, 64, x_addr, xs_addr, w_addr, ws_addr);
            launch_orig_gemm<T, 8, 64, Fused>(al, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
          }
        }
      }
      #undef TQ_ADAPTIVE_LAUNCH
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }

    auto* out_ptr = output.mutable_data_ptr<T>();
    if (bits == 4) {
      if (tm == 16) launch_orig_gemm<T, 4, 16, Fused>(false, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
      else if (tm == 64) launch_orig_gemm<T, 4, 64, Fused>(false, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
      else launch_orig_gemm<T, 4, 32, Fused>(false, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
    } else {
      if (tm == 16) launch_orig_gemm<T, 8, 16, Fused>(false, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
      else if (tm == 64) launch_orig_gemm<T, 8, 64, Fused>(false, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
      else launch_orig_gemm<T, 8, 32, Fused>(false, stream, bytes(x), halves(xs), bytes(w), halves(ws), hp, hsp, ap, asp, bp, out_ptr, m, n, g, rg, native);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  static at::Tensor grouped_gemm(
      const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& ws,
      int64_t bits, int64_t n, int64_t k, int64_t type, int64_t tm) {
    validate(x, xs, w, ws, bits, n, k);
    c10::cuda::CUDAGuard guard(x.device());
    auto result = twinquant_integer_host::empty_output({x.size(0), n}, x.options().dtype(dtype(type)));
    if (x.size(0) == 0) return result;
    TWINQUANT_DISPATCH_F32_F16_BF16(result.scalar_type(), "grouped_gemm", [&] {
      launch<scalar_t, false>(x, xs, w, ws, {}, {}, {}, {}, std::nullopt, result, bits, n, k, 0, false, tm);
    });
    return result;
  }

  template<int Chunk = 0>
  static std::tuple<at::Tensor, at::Tensor> lowrank_hidden_impl(
      const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& ws,
      int64_t bits, int64_t rank, int64_t k, bool bfloat) {
    validate(x, xs, w, ws, bits, rank, k);
    TORCH_CHECK(rank % GroupSize == 0,
                GroupSize == 32 ? "Fused hidden quantization requires rank divisible by 32"
                                : "Fused hidden quantization requires rank divisible by 64");
    c10::cuda::CUDAGuard guard(x.device());
    int m = x.size(0), g = (k + GroupSize - 1) / GroupSize;
    auto q = twinquant_integer_host::empty_output({m, rank * bits / 8}, x.options());
    auto s = twinquant_integer_host::empty_output({m, rank / GroupSize}, xs.options());
    if (m) {
      auto stream = at::cuda::getCurrentCUDAStream();
      if ((rank == 64 || (m <= 8 && (rank == 128 || rank == 192))) &&
          m > 0 && m <= 128 && g >= 32 &&
          int64_t(m) * g * rank * sizeof(int) <= HiddenWorkspaceLimit) {
        at::Tensor partial;
        if constexpr (Chunk > 0) {
          partial = (rank == 64 && m <= 2) ? hidden_dp4a_partials<Chunk>(x, w, bits, g, stream)
                                           : hidden_partials(x, w, bits, g, stream);
        } else {
          partial = hidden_partials(x, w, bits, g, stream);
        }
        if (m <= 8 || rank == 64) {
          if (g % 32 == 0) {
            #define TQ_COOP_COMPLETE(B) \
              twinquant_hidden_split::cooperative_hidden<B, GroupSize, HiddenOps, 4, 8, false, true><<<dim3(m, rank / GroupSize), GroupSize * 4, 0, stream>>>( \
                      partial.const_data_ptr<int>(), halves(xs), halves(ws), bytes(q), halves(s), g, bfloat, int(rank))
            if (bits == 4) { TQ_COOP_COMPLETE(4); } else { TQ_COOP_COMPLETE(8); }
            #undef TQ_COOP_COMPLETE
          } else {
            #define TQ_COOP(B) \
              twinquant_hidden_split::cooperative_hidden<B, GroupSize, HiddenOps><<<dim3(m, rank / GroupSize), GroupSize * 4, 0, stream>>>( \
                      partial.const_data_ptr<int>(), halves(xs), halves(ws), bytes(q), halves(s), g, bfloat, int(rank))
            if (bits == 4) { TQ_COOP(4); } else { TQ_COOP(8); }
            #undef TQ_COOP
          }
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          return {q, s};
        }
        if (bits == 4)
          twinquant_hidden_split::ordered_hidden<4, GroupSize, HiddenOps><<<m, 32, 0, stream>>>(
              partial.const_data_ptr<int>(), halves(xs), halves(ws), bytes(q), halves(s), g, bfloat);
        else
          twinquant_hidden_split::ordered_hidden<8, GroupSize, HiddenOps><<<m, 32, 0, stream>>>(
              partial.const_data_ptr<int>(), halves(xs), halves(ws), bytes(q), halves(s), g, bfloat);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {q, s};
      }
      if (rank == 64 && m > 128 && g >= 32) {
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        if ((m + GroupSize - 1) / GroupSize < sms * 2) {
          const int max_chunk = int(HiddenWorkspaceLimit / (int64_t(g) * rank * sizeof(int))) / 16 * 16;
          if (max_chunk >= 16) {
            const int alloc_rows = std::min(m, max_chunk);
            auto partial = twinquant_integer_host::empty_output(
                {alloc_rows, g, rank}, x.options().dtype(at::kInt));
            constexpr int ScaleGroupsPer64 = 64 / GroupSize;
            for (int start = 0; start < m; start += max_chunk) {
              const int slice = std::min(m - start, max_chunk);
              const dim3 pgrid(g, (slice + 15) / 16, 1);
              const unsigned char* xp = bytes(x) + size_t(start) * g * (GroupBytesFactor * bits);
              const half* xsp = halves(xs) + size_t(start) * g;
              unsigned char* qp = bytes(q) + size_t(start) * (64 * bits / 8);
              half* sp = halves(s) + size_t(start) * ScaleGroupsPer64;
              if (bits == 4) {
                twinquant_hidden_split::partial_dots<4, GroupSize, HiddenOps><<<pgrid, 128, 0, stream>>>(
                    xp, bytes(w), partial.mutable_data_ptr<int>(), slice, g, 64);
                twinquant_hidden_split::cooperative_hidden<4, GroupSize, HiddenOps><<<dim3(slice, ScaleGroupsPer64), GroupSize * 4, 0, stream>>>(
                    partial.const_data_ptr<int>(), xsp, halves(ws), qp, sp, g, bfloat, 64);
              } else {
                twinquant_hidden_split::partial_dots<8, GroupSize, HiddenOps><<<pgrid, 128, 0, stream>>>(
                    xp, bytes(w), partial.mutable_data_ptr<int>(), slice, g, 64);
                twinquant_hidden_split::cooperative_hidden<8, GroupSize, HiddenOps><<<dim3(slice, ScaleGroupsPer64), GroupSize * 4, 0, stream>>>(
                    partial.const_data_ptr<int>(), xsp, halves(ws), qp, sp, g, bfloat, 64);
              }
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return {q, s};
          }
        }
      }
      if (bits == 4)
        hidden<GroupSize, 4><<<dim3((rank + 63) / 64, (m + GroupSize - 1) / GroupSize), 128, 0, stream>>>(
            bytes(x), halves(xs), bytes(w), halves(ws), bytes(q), halves(s), m, rank, g, bfloat);
      else
        hidden<GroupSize, 8><<<dim3((rank + 63) / 64, (m + GroupSize - 1) / GroupSize), 128, 0, stream>>>(
            bytes(x), halves(xs), bytes(w), halves(ws), bytes(q), halves(s), m, rank, g, bfloat);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, s};
  }

  static std::tuple<at::Tensor, at::Tensor> lowrank_hidden_complete_groups(
      const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& ws,
      int64_t bits, int64_t rank, int64_t k, bool bfloat, int64_t dp_chunk, bool branch_major) {
    TORCH_CHECK(x.dim() == 2 && x.size(0) <= 8 && k > 0 && k <= std::numeric_limits<int>::max() - GroupSize &&
                (bits == 4 || bits == 8) && (rank == 64 || rank == 128 || rank == 192),
                "Unsupported complete-group hidden dimensions");
    validate(x, xs, w, ws, bits, rank, k);
    const int m = x.size(0), groups = (k + GroupSize - 1) / GroupSize;
    TORCH_CHECK(groups >= 32 && groups % 32 == 0, "Complete-group hidden requires groups divisible by32");
    TORCH_CHECK(dp_chunk == 0 || ((dp_chunk == 1 || dp_chunk == 2) && rank == 64 && m <= 2),
                "DP4A producer requires rank64,M<=2 and chunk1/2");
    TORCH_CHECK(!branch_major || rank == 128 || rank == 192, "Branch-major hidden requires two/three siblings");
    TORCH_CHECK(int64_t(m) * groups * rank * sizeof(int) <= HiddenWorkspaceLimit,
                "Hidden reduction workspace exceeds limit");
    c10::cuda::CUDAGuard guard(x.device());
    auto q = branch_major ? twinquant_integer_host::empty_output({rank / 64, m, 64 * bits / 8}, x.options())
                          : twinquant_integer_host::empty_output({m, rank * bits / 8}, x.options());
    auto scales = branch_major ? twinquant_integer_host::empty_output({rank / 64, m, 64 / GroupSize}, xs.options())
                               : twinquant_integer_host::empty_output({m, rank / GroupSize}, xs.options());
    if (m) {
      auto stream = at::cuda::getCurrentCUDAStream();
      at::Tensor partial = dp_chunk == 1 ? hidden_dp4a_partials<1>(x, w, bits, groups, stream)
                   : dp_chunk == 2 ? hidden_dp4a_partials<2>(x, w, bits, groups, stream)
                                   : hidden_partials(x, w, bits, groups, stream);
      #define TQ_COMPLETE_HIDDEN(B, R) \
        twinquant_hidden_split::cooperative_hidden<B, GroupSize, HiddenOps, 4, 8, R, true><<<dim3(m, rank / GroupSize), GroupSize * 4, 0, stream>>>( \
                partial.const_data_ptr<int>(), halves(xs), halves(ws), bytes(q), halves(scales), groups, bfloat, int(rank))
      if (branch_major) { if (bits == 4) { TQ_COMPLETE_HIDDEN(4, true); } else { TQ_COMPLETE_HIDDEN(8, true); } }
      else { if (bits == 4) { TQ_COMPLETE_HIDDEN(4, false); } else { TQ_COMPLETE_HIDDEN(8, false); } }
      #undef TQ_COMPLETE_HIDDEN
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, scales};
  }

  static std::tuple<at::Tensor, at::Tensor> lowrank_hidden(
      const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& ws,
      int64_t bits, int64_t rank, int64_t k, bool bfloat) {
    if (x.dim() == 2) {
      const auto choice = twinquant_measured_hidden::choose(GroupSize, bits, x.size(0), k, rank, bfloat, false);
      if (choice.complete)
        return lowrank_hidden_complete_groups(x, xs, w, ws, bits, rank, k, bfloat, choice.dp_chunk, false);
    }
    const int64_t rows = x.size(0);
    if (rank == 64 && bits == 4 && k >= 4096 && k <= 6144 && rows == 1)
      return lowrank_hidden_impl<2>(x, xs, w, ws, bits, rank, k, bfloat);
    if (rank == 64 && k >= 4096 && (rows == 1 || rows == 2))
      return lowrank_hidden_impl<1>(x, xs, w, ws, bits, rank, k, bfloat);
    return lowrank_hidden_impl<0>(x, xs, w, ws, bits, rank, k, bfloat);
  }

  static std::tuple<at::Tensor, at::Tensor> lowrank_hidden_siblings(
      const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& ws,
      int64_t bits, int64_t siblings, int64_t k, bool bfloat) {
    if (x.dim() == 2 && (siblings == 2 || siblings == 3)) {
      const auto choice = twinquant_measured_hidden::choose(GroupSize, bits, x.size(0), k, siblings * 64, bfloat, true);
      if (choice.complete)
        return lowrank_hidden_complete_groups(x, xs, w, ws, bits, siblings * 64, k, bfloat, choice.dp_chunk, true);
    }
    TORCH_CHECK((siblings == 2 || siblings == 3) && k > 0 && k <= std::numeric_limits<int>::max() - GroupSize,
                "Unsupported sibling hidden dimensions");
    const int rank = int(siblings) * 64;
    validate(x, xs, w, ws, bits, rank, k);
    const int m = x.size(0), g = (k + GroupSize - 1) / GroupSize;
    TORCH_CHECK(m <= 8 && g >= 32, "Sibling hidden output is only a tiny-M decode specialization");
    c10::cuda::CUDAGuard guard(x.device());
    auto q = twinquant_integer_host::empty_output({siblings, m, 64 * bits / 8}, x.options());
    auto scales = twinquant_integer_host::empty_output({siblings, m, 64 / GroupSize}, xs.options());
    if (m) {
      auto stream = at::cuda::getCurrentCUDAStream();
      at::Tensor partial = hidden_partials(x, w, bits, g, stream);
      #define TQ_SIBLING(B) \
        twinquant_hidden_split::cooperative_hidden<B, GroupSize, HiddenOps, 4, 8, true><<<dim3(m, rank / GroupSize), GroupSize * 4, 0, stream>>>( \
                partial.const_data_ptr<int>(), halves(xs), halves(ws), bytes(q), halves(scales), g, bfloat, rank)
      if (bits == 4) { TQ_SIBLING(4); } else { TQ_SIBLING(8); }
      #undef TQ_SIBLING
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, scales};
  }

  static at::Tensor fused_output(
      const at::Tensor& x, const at::Tensor& xs, const at::Tensor& h, const at::Tensor& hs,
      const at::Tensor& e, const at::Tensor& es, const at::Tensor& a, const at::Tensor& as,
      const std::optional<at::Tensor>& bias, int64_t bits, int64_t n, int64_t k,
      int64_t rank, int64_t type, bool native, int64_t tm) {
    validate(x, xs, e, es, bits, n, k);
    validate(h, hs, a, as, bits, n, rank);
    check(h, x);
    TORCH_CHECK(h.size(0) == x.size(0), "Hidden row count mismatch");
    if (bias.has_value()) {
      check(*bias, x);
      TORCH_CHECK(bias->scalar_type() == at::kFloat && bias->numel() == n,
                  "Bias must be FP32 with N elements");
    }
    c10::cuda::CUDAGuard guard(x.device());
    auto result = twinquant_integer_host::empty_output({x.size(0), n}, x.options().dtype(dtype(type)));
    if (x.size(0) == 0) return result;
    TWINQUANT_DISPATCH_F32_F16_BF16(result.scalar_type(), "fused_output", [&] {
      launch<scalar_t, true>(x, xs, e, es, h, hs, a, as, bias, result, bits, n, k, rank, native, tm);
    });
    return result;
  }

  using BufferedResult = std::tuple<std::vector<at::Tensor>, std::vector<at::Tensor>>;

  static BufferedResult quantize_pack_buffered(
      const at::Tensor& x, const std::optional<at::Tensor>& smooth, int64_t bits,
      std::vector<at::Tensor> buffers, bool prepare) {
    c10::cuda::CUDAGuard guard(x.device());
    twinquant_integer_host::OutputBuffers scope(
        std::move(buffers), prepare, {x, smooth.value_or(at::Tensor())});
    auto [q, s] = quantize_pack(x, smooth, bits);
    return {{q, s}, scope.finish()};
  }

  static BufferedResult lowrank_hidden_buffered(
      const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& ws,
      int64_t bits, int64_t rank, int64_t k, bool bfloat,
      std::vector<at::Tensor> buffers, bool prepare) {
    c10::cuda::CUDAGuard guard(x.device());
    twinquant_integer_host::OutputBuffers scope(std::move(buffers), prepare, {x, xs, w, ws});
    auto [q, s] = lowrank_hidden(x, xs, w, ws, bits, rank, k, bfloat);
    return {{q, s}, scope.finish()};
  }

  static BufferedResult fused_output_buffered(
      const at::Tensor& x, const at::Tensor& xs, const at::Tensor& h, const at::Tensor& hs,
      const at::Tensor& e, const at::Tensor& es, const at::Tensor& a, const at::Tensor& as,
      const std::optional<at::Tensor>& bias, int64_t bits, int64_t n, int64_t k, int64_t rank,
      int64_t type, bool native, int64_t tm, std::vector<at::Tensor> buffers, bool prepare) {
    c10::cuda::CUDAGuard guard(x.device());
    twinquant_integer_host::OutputBuffers scope(
        std::move(buffers), prepare, {x, xs, h, hs, e, es, a, as, bias.value_or(at::Tensor())});
    auto value = fused_output(x, xs, h, hs, e, es, a, as, bias, bits, n, k, rank, type, native, tm);
    return {{value}, scope.finish()};
  }
};

} // namespace twinquant_integer_engine

#define TWINQUANT_REGISTER_INTEGER_LIBRARY(LIB_NAME, GROUP_SIZE)                                                                                                                               \
  TORCH_LIBRARY(LIB_NAME, m) {                                                                                                                                                                 \
    m.def("quantize_pack(Tensor input, Tensor? smoothing, int bits) -> (Tensor, Tensor)");                                                                                                     \
    m.def("quantize_pack_buffered(Tensor input, Tensor? smoothing, int bits, Tensor(a!)[] buffers, bool prepare) -> (Tensor(a)[], Tensor(a)[])");                                              \
    m.def("grouped_gemm(Tensor x, Tensor xs, Tensor w, Tensor ws, int bits, int n, int k, int dtype, int tile_m) -> Tensor");                                                                  \
    m.def("lowrank_hidden(Tensor x, Tensor xs, Tensor w, Tensor ws, int bits, int rank, int k, bool bfloat) -> (Tensor, Tensor)");                                                             \
    m.def("lowrank_hidden_buffered(Tensor x, Tensor xs, Tensor w, Tensor ws, int bits, int rank, int k, bool bfloat, Tensor(a!)[] buffers, bool prepare) -> (Tensor(a)[], Tensor(a)[])");      \
    m.def("lowrank_hidden_siblings(Tensor x, Tensor xs, Tensor w, Tensor ws, int bits, int siblings, int k, bool bfloat) -> (Tensor, Tensor)");                                                \
    m.def("split_hidden(Tensor packed, Tensor scales, int siblings, int bits) -> Tensor[]");                                                                                                   \
    m.def("fused_output(Tensor x, Tensor xs, Tensor h, Tensor hs, Tensor e, Tensor es, Tensor a, Tensor a_scales, Tensor? bias, int bits, int n, int k, int rank, int dtype, bool native, int tile_m) -> Tensor"); \
    m.def("fused_output_buffered(Tensor x, Tensor xs, Tensor h, Tensor hs, Tensor e, Tensor es, Tensor a, Tensor a_scales, Tensor? bias, int bits, int n, int k, int rank, int dtype, bool native, int tile_m, Tensor(b!)[] buffers, bool prepare) -> (Tensor(b)[], Tensor(b)[])"); \
  }                                                                                                                                                                                            \
  TORCH_LIBRARY_IMPL(LIB_NAME, CUDA, m) {                                                                                                                                                      \
    using Impl = twinquant_integer_engine::Engine<GROUP_SIZE>;                                                                                                                                 \
    m.impl("quantize_pack", Impl::quantize_pack);                                                                                                                                              \
    m.impl("quantize_pack_buffered", Impl::quantize_pack_buffered);                                                                                                                            \
    m.impl("grouped_gemm", Impl::grouped_gemm);                                                                                                                                                \
    m.impl("lowrank_hidden", Impl::lowrank_hidden);                                                                                                                                            \
    m.impl("lowrank_hidden_buffered", Impl::lowrank_hidden_buffered);                                                                                                                          \
    m.impl("lowrank_hidden_siblings", Impl::lowrank_hidden_siblings);                                                                                                                          \
    m.impl("split_hidden", twinquant_sibling_split::split<GROUP_SIZE>);                                                                                                                        \
    m.impl("fused_output", Impl::fused_output);                                                                                                                                                \
    m.impl("fused_output_buffered", Impl::fused_output_buffered);                                                                                                                              \
  }
