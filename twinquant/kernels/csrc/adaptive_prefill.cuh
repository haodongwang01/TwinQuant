#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <type_traits>
#include "integer_common.cuh"

namespace twinquant_adaptive_prefill {

struct EmptySmem { unsigned char unused; };

using twinquant_integer::copy_async;
using twinquant_integer::mma;
using twinquant_integer::signed_bytes;

__device__ __forceinline__ void ldmatrix_x4(unsigned (&dst)[4], const void* smem_ptr) {
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
               : "r"(addr));
}

template<int Bits, int TM, int TN, int KGroups, int GroupSize = 32> struct alignas(16) PrefillStorage {
  static_assert(GroupSize == 32 || GroupSize == 64, "Unsupported GroupSize");
  static constexpr int Subgroups = GroupSize / 32;
  static constexpr int VecsPerGroup = Subgroups * (Bits / 4);
  static constexpr int VecsPerRow = KGroups * VecsPerGroup;
  static constexpr int ScaleStride = (KGroups % 2 == 0) ? KGroups : (KGroups + 1);
  unsigned codes[2][TM + TN][VecsPerRow * 4];
  half scales[2][TM + TN][ScaleStride];
};

template<int Bits, int TM, int TN, int KGroups, int Threads, bool Aligned, int GroupSize = 32>
__device__ __forceinline__ void stage_async(
    PrefillStorage<Bits, TM, TN, KGroups, GroupSize>& tile, int buffer, int first,
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    int row, int col, int m, int n, int groups) {
  constexpr int Subgroups = GroupSize / 32;
  constexpr int VecsPerGroup = Subgroups * (Bits / 4);
  constexpr int VecsPerRow = KGroups * VecsPerGroup;
  constexpr int VecMask = VecsPerRow - 1;
  static_assert((VecsPerRow & VecMask) == 0, "VecsPerRow must be power of two");
  constexpr int TotalVecs = (TM + TN) * VecsPerRow;
  constexpr int RowGroupBytes = (GroupSize / 8) * Bits;

  #pragma unroll
  for (int idx = threadIdx.x; idx < TotalVecs; idx += Threads) {
    int r = idx / VecsPerRow;
    int v = idx % VecsPerRow;
    int global_row = r < TM ? row + r : col + r - TM;
    int bound = r < TM ? m : n;
    int kg = v / VecsPerGroup;
    bool valid = Aligned ? (global_row < bound) : (global_row < bound && first + kg < groups);
    const unsigned char* src = r < TM ? x : w;
    if (valid) {
      src += size_t(global_row) * groups * RowGroupBytes + first * RowGroupBytes + v * 16;
    }
    unsigned* dst = &tile.codes[buffer][r][(v ^ (r & VecMask)) * 4];
    if constexpr (Aligned) {
      copy_async<16>(dst, src, valid);
    } else {
      if (!valid || (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        copy_async<16>(dst, src, valid);
      } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) copy_async<4>(dst + p, src + 4 * p, true);
      }
    }
  }

  constexpr int ScaleBytes = KGroups * int(sizeof(half));
  if constexpr (Aligned && ScaleBytes >= 4) {
    #pragma unroll
    for (int r = threadIdx.x; r < TM + TN; r += Threads) {
      int global_row = r < TM ? row + r : col + r - TM;
      int bound = r < TM ? m : n;
      bool valid = global_row < bound;
      const half* src = r < TM ? xs : ws;
      if (valid) src += size_t(global_row) * groups + first;
      if constexpr (ScaleBytes == 8) {
        copy_async<8>(&tile.scales[buffer][r][0], src, valid);
      } else if constexpr (ScaleBytes == 4) {
        copy_async<4>(&tile.scales[buffer][r][0], src, valid);
      } else if constexpr (ScaleBytes == 16) {
        copy_async<16>(&tile.scales[buffer][r][0], src, valid);
      }
    }
  } else {
    #pragma unroll
    for (int idx = threadIdx.x; idx < (TM + TN) * KGroups; idx += Threads) {
      int r = idx / KGroups;
      int g = idx % KGroups;
      int global_row = r < TM ? row + r : col + r - TM;
      int bound = r < TM ? m : n;
      bool valid = global_row < bound && first + g < groups;
      const half* src = r < TM ? xs : ws;
      tile.scales[buffer][r][g] = valid ? src[size_t(global_row) * groups + first + g] : __float2half(0.f);
    }
  }
  asm volatile("cp.async.commit_group;");
}

template<int Bits, int TM, int TN, int KGroups, int WarpsM, int WarpsN, int WM, int WN, bool Aligned, int GroupSize = 32, int MinBlocks = 1>
__device__ __forceinline__ void compute_buffered(
    float (&acc)[WM][WN][4], const PrefillStorage<Bits, TM, TN, KGroups, GroupSize>& tile,
    int buffer, int first, int groups) {
  constexpr int Subgroups = GroupSize / 32;
  constexpr int VecsPerRow = KGroups * Subgroups * (Bits / 4);
  constexpr int VecMask = VecsPerRow - 1;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const int warp_m = warp / WarpsN;
  const int warp_n = warp % WarpsN;
  const int base_row = warp_m * (WM * 16);
  const int base_col = TM + warp_n * (WN * 8);

  constexpr int UnrollK = (GroupSize == 64 && WarpsM * WarpsN * MinBlocks >= 16)
                              ? 1
                              : ((WarpsM * WarpsN >= 16) ? 2 : KGroups);
  #pragma unroll UnrollK
  for (int kg = 0; kg < KGroups; ++kg) {
    if constexpr (!Aligned) {
      if (first + kg >= groups) break;
    }
    int sum_tile[WM][WN][4] = {};
    #pragma unroll
    for (int sub = 0; sub < Subgroups; ++sub) {
      unsigned a_frag[WM][4];
      unsigned b_frag[WN][2];

      if constexpr (Bits == 8) {
        const int row_in_tile = lane & 15;
        const int col_pair_row = (lane >> 4) * 8 + (lane & 7);
        const int half_k = (lane >> 3) & 1;
        const int vec_base = (kg * Subgroups + sub) * 2;
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
          int ra = base_row + mi * 16 + row_in_tile;
          int va = (vec_base + (lane >> 4)) ^ (ra & VecMask);
          ldmatrix_x4(a_frag[mi], &tile.codes[buffer][ra][va * 4]);
        }
        #pragma unroll
        for (int np = 0; np < WN / 2; ++np) {
          unsigned b4[4];
          int rb = base_col + np * 16 + col_pair_row;
          int vb = (vec_base + half_k) ^ (rb & VecMask);
          ldmatrix_x4(b4, &tile.codes[buffer][rb][vb * 4]);
          b_frag[np * 2][0] = b4[0];
          b_frag[np * 2][1] = b4[1];
          b_frag[np * 2 + 1][0] = b4[2];
          b_frag[np * 2 + 1][1] = b4[3];
        }
      } else {
        const int g = lane >> 2;
        const int t = lane & 3;
        const int part = t >> 1;
        const int odd = t & 1;
        const int vec_idx = kg * Subgroups + sub;
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
          int r0 = base_row + mi * 16 + g;
          int r1 = r0 + 8;
          int v0 = vec_idx ^ (r0 & VecMask);
          int v1 = vec_idx ^ (r1 & VecMask);
          unsigned p0 = tile.codes[buffer][r0][v0 * 4 + part];
          unsigned p1 = tile.codes[buffer][r1][v1 * 4 + part];
          unsigned p2 = tile.codes[buffer][r0][v0 * 4 + part + 2];
          unsigned p3 = tile.codes[buffer][r1][v1 * 4 + part + 2];
          a_frag[mi][0] = signed_bytes(p0, odd);
          a_frag[mi][1] = signed_bytes(p1, odd);
          a_frag[mi][2] = signed_bytes(p2, odd);
          a_frag[mi][3] = signed_bytes(p3, odd);
        }
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
          int rb = base_col + ni * 8 + g;
          int vb = vec_idx ^ (rb & VecMask);
          unsigned q0 = tile.codes[buffer][rb][vb * 4 + part];
          unsigned q1 = tile.codes[buffer][rb][vb * 4 + part + 2];
          b_frag[ni][0] = signed_bytes(q0, odd);
          b_frag[ni][1] = signed_bytes(q1, odd);
        }
      }

      #pragma unroll
      for (int mi = 0; mi < WM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
          int d[4];
          mma<8>(d, a_frag[mi], b_frag[ni]);
          sum_tile[mi][ni][0] += d[0];
          sum_tile[mi][ni][1] += d[1];
          sum_tile[mi][ni][2] += d[2];
          sum_tile[mi][ni][3] += d[3];
        }
      }
    }

    float w_col[WN][2];
    #pragma unroll
    for (int ni = 0; ni < WN; ++ni) {
      int c0 = base_col + ni * 8 + (lane & 3) * 2;
      w_col[ni][0] = __half2float(tile.scales[buffer][c0][kg]);
      w_col[ni][1] = __half2float(tile.scales[buffer][c0 + 1][kg]);
    }

    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
      int r0 = base_row + mi * 16 + (lane >> 2);
      float s0 = __half2float(tile.scales[buffer][r0][kg]);
      float s1 = __half2float(tile.scales[buffer][r0 + 8][kg]);
      #pragma unroll
      for (int ni = 0; ni < WN; ++ni) {
        acc[mi][ni][0] = __fmaf_rn(float(sum_tile[mi][ni][0]), __fmul_rn(s0, w_col[ni][0]), acc[mi][ni][0]);
        acc[mi][ni][1] = __fmaf_rn(float(sum_tile[mi][ni][1]), __fmul_rn(s0, w_col[ni][1]), acc[mi][ni][1]);
        acc[mi][ni][2] = __fmaf_rn(float(sum_tile[mi][ni][2]), __fmul_rn(s1, w_col[ni][0]), acc[mi][ni][2]);
        acc[mi][ni][3] = __fmaf_rn(float(sum_tile[mi][ni][3]), __fmul_rn(s1, w_col[ni][1]), acc[mi][ni][3]);
      }
    }
  }
}

template<typename T, int Bits, int TM, int TN, int KGroups, int WarpsM, int WarpsN, int MinBlocks, bool Fused, bool Aligned, int GroupSize = 32>
__global__ void __launch_bounds__(WarpsM * WarpsN * 32, MinBlocks) adaptive_gemm(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    const unsigned char* h, const half* hs, const unsigned char* a, const half* as,
    const float* bias, T* output, int m, int n, int groups, int rank_groups, bool native) {
  constexpr int Threads = WarpsM * WarpsN * 32;
  constexpr int WM = (TM / WarpsM) / 16;
  constexpr int WN = (TN / WarpsN) / 8;
  static_assert(WM >= 1 && (WN % 2 == 0) && WN >= 2, "Warp tile must be multiple of 16x16");
  const int block_row = blockIdx.y * TM;
  const int block_col = blockIdx.x * TN;

  using StorageT = PrefillStorage<Bits, TM, TN, KGroups, GroupSize>;
  constexpr size_t SmemBytes = sizeof(StorageT);
  extern __shared__ __align__(16) unsigned char dyn_smem[];
  using StaticTileT = std::conditional_t<(SmemBytes <= 48 * 1024), StorageT, EmptySmem>;
  __shared__ StaticTileT static_tile;
  auto& tile = *reinterpret_cast<StorageT*>(
      (SmemBytes <= 48 * 1024) ? static_cast<void*>(&static_tile) : static_cast<void*>(dyn_smem));
  float acc[WM][WN][4] = {};

  stage_async<Bits, TM, TN, KGroups, Threads, Aligned, GroupSize>(
      tile, 0, 0, x, xs, w, ws, block_row, block_col, m, n, groups);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();
  for (int first = 0, buffer = 0; first < groups; first += KGroups, buffer ^= 1) {
    if (first + KGroups < groups) {
      stage_async<Bits, TM, TN, KGroups, Threads, Aligned, GroupSize>(
          tile, buffer ^ 1, first + KGroups, x, xs, w, ws, block_row, block_col, m, n, groups);
    }
    compute_buffered<Bits, TM, TN, KGroups, WarpsM, WarpsN, WM, WN, Aligned, GroupSize, MinBlocks>(
        acc, tile, buffer, first, groups);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
  }

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const int base_row = block_row + (warp / WarpsN) * (WM * 16);
  const int base_col = block_col + (warp % WarpsN) * (WN * 8);

  #pragma unroll
  for (int mi = 0; mi < WM; ++mi) {
    float low_row[WN][4] = {};
    if constexpr (Fused) {
      twinquant_integer_core::dots<GroupSize, Bits, WN>(
          low_row, h, hs, a, as, base_row + mi * 16, base_col, m, n, rank_groups);
    }
    #pragma unroll
    for (int ni = 0; ni < WN; ++ni) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        int r = base_row + mi * 16 + (lane >> 2) + (i / 2) * 8;
        int c = base_col + ni * 8 + (lane & 3) * 2 + (i & 1);
        if (r >= m || c >= n) continue;
        float value = acc[mi][ni][i];
        if constexpr (Fused) {
          if (native) {
            float l = float(T(__half2float(__float2half_rn(low_row[ni][i]))));
            value = __fadd_rn(float(T(value)), l);
            value = float(T(value));
          } else {
            value = __fadd_rn(low_row[ni][i], value);
          }
          if (bias) value = __fadd_rn(value, native ? float(T(bias[c])) : bias[c]);
        }
        output[size_t(r) * n + c] = T(value);
      }
    }
  }
}

template<typename T, int Bits, int TM, int TN, int KGroups, int WarpsM, int WarpsN, int MinBlocks, bool Fused, bool Aligned, int GroupSize = 32>
inline void launch_adaptive_gemm(
    dim3 grid, cudaStream_t stream,
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    const unsigned char* h, const half* hs, const unsigned char* a, const half* as,
    const float* bias, T* output, int m, int n, int groups, int rank_groups, bool native) {
  constexpr size_t SmemBytes = sizeof(PrefillStorage<Bits, TM, TN, KGroups, GroupSize>);
  constexpr size_t DynSmem = (SmemBytes > 48 * 1024) ? SmemBytes : 0;
  auto kernel = adaptive_gemm<T, Bits, TM, TN, KGroups, WarpsM, WarpsN, MinBlocks, Fused, Aligned, GroupSize>;
  if constexpr (DynSmem > 0) {
    static unsigned configured_devs = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    unsigned bit = 1u << (dev & 31);
    if ((configured_devs & bit) == 0) {
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(DynSmem));
      configured_devs |= bit;
    }
  }
  kernel<<<grid, WarpsM * WarpsN * 32, DynSmem, stream>>>(
      x, xs, w, ws, h, hs, a, as, bias, output, m, n, groups, rank_groups, native);
}

} // namespace twinquant_adaptive_prefill
