#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include "integer_common.cuh"

namespace {
using namespace twinquant_integer;

// Descriptors reference the existing per-expert deployment tensors. No weight
// concatenation, floating reconstruction, or persistent dense cache is needed.
enum Field { E, ES, B, BS, A, AS, Bias, Fields };
template<typename T> __device__ const T* pointer(const int64_t* d, int field) {
  return reinterpret_cast<const T*>(d[field]);
}

__global__ void count_routes(const int64_t* ids, int* counts, int assignments, int experts) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < assignments && ids[i] >= 0 && ids[i] < experts) atomicAdd(counts + ids[i], 1);
}

__global__ void schedule_routes(const int* counts, int* offsets, int* schedule, int experts) {
  __shared__ int prefix[256];
  int i = threadIdx.x;
  prefix[i] = i < experts ? (counts[i] + 31) / 32 : 0;
  __syncthreads();
  for (int step = 1; step < 256; step *= 2) {
    int previous = i >= step ? prefix[i - step] : 0;
    __syncthreads();
    prefix[i] += previous;
    __syncthreads();
  }
  if (i < experts) {
    int start = i ? prefix[i - 1] : 0;
    offsets[i] = start * 32;
    for (int tile = start; tile < prefix[i]; ++tile) schedule[tile] = i;
  }
}

__global__ void assign_routes(const int64_t* ids, const int* offsets, int* cursors,
                             int* inverse, int* order, int tokens, int topk, int experts) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= tokens) return;
  for (int slot = 0; slot < topk; ++slot) {
    int index = t * topk + slot, e = ids[index];
    inverse[index] = e >= 0 && e < experts ? offsets[e] + atomicAdd(cursors + e, 1) : -1;
    int position = 0;
    for (int other = 0; other < topk; ++other)
      position += ids[t * topk + other] < e || (ids[t * topk + other] == e && other < slot);
    order[t * topk + position] = slot;
  }
}

__global__ void scatter_input(const unsigned* x, const half* xs, unsigned* y, half* ys,
                              const int* inverse, int assignments, int topk, int groups) {
  size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  // Four packed words and one scale per signed INT4 group.
  if (index >= size_t(assignments) * groups * 4) return;
  int assignment = index / (groups * 4), column = index % (groups * 4);
  int row = inverse[assignment];
  if (row < 0) return;
  int token = assignment / topk;
  y[size_t(row) * groups * 4 + column] = x[size_t(token) * groups * 4 + column];
  if (column < groups) ys[size_t(row) * groups + column] = xs[size_t(token) * groups + column];
}

template<int Bits> __global__ void grouped_hidden(
    const unsigned char* x, const half* xs, const int64_t* descriptors,
    const int* counts, const int* offsets, const int* schedule,
    unsigned char* output, half* scales, int capacity, int rank, int groups,
    int projection, bool bfloat) {
  int expert = schedule[blockIdx.y];
  if (expert < 0) return;
  const int64_t* d = descriptors + (expert * 3 + projection + blockIdx.z) * Fields;
  int base = offsets[expert], m = counts[expert], start = blockIdx.y * 32 - base;
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int row = start + (warp / 2) * 16;
  int col = blockIdx.x * 64 + (warp % 2) * 32;
  x += size_t(base) * groups * 4 * Bits;
  xs += size_t(base) * groups;
  output += (size_t(blockIdx.z) * capacity + base) * rank * Bits / 8;
  scales += (size_t(blockIdx.z) * capacity + base) * (rank / 32);
  float acc[4][4] = {};
  __shared__ Staging<Bits, 32> tile;
  staged_dots<Bits, 32, 4>(acc, tile, x, xs, pointer<unsigned char>(d, B),
                          pointer<half>(d, BS), start, blockIdx.x * 64, m, rank, groups);
  #pragma unroll
  for (int halfrow = 0; halfrow < 2; ++halfrow) {
    float amax = 0.f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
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
    if (r < m && col < rank) {
      if ((lane & 3) == 0) scales[size_t(r) * (rank / 32) + col / 32] = scale;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c = col + ni * 8 + (lane & 3) * 2;
        int q0 = code(acc[ni][halfrow * 2], __half2float(scale), Bits);
        int q1 = code(acc[ni][halfrow * 2 + 1], __half2float(scale), Bits);
        if constexpr (Bits == 4) output[size_t(r) * rank / 2 + c / 2] = (q0 & 15) | ((q1 & 15) << 4);
        else {
          auto ptr = reinterpret_cast<signed char*>(output);
          ptr[size_t(r) * rank + c] = q0;
          ptr[size_t(r) * rank + c + 1] = q1;
        }
      }
    }
  }
}

template<typename T, int Bits> __global__ void grouped_output(
    const unsigned char* x, const half* xs, const unsigned char* h, const half* hs,
    const int64_t* descriptors, const int* counts, const int* offsets, const int* schedule,
    T* output, int capacity, int n, int groups, int rank, int projection, bool native) {
  int expert = schedule[blockIdx.y];
  if (expert < 0) return;
  const int64_t* d = descriptors + (expert * 3 + projection + blockIdx.z) * Fields;
  int base = offsets[expert], m = counts[expert], start = blockIdx.y * 32 - base;
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int row = start + (warp / 2) * 16;
  int col = blockIdx.x * 64 + (warp % 2) * 32;
  x += size_t(base) * groups * 4 * Bits;
  xs += size_t(base) * groups;
  h += (size_t(blockIdx.z) * capacity + base) * rank * Bits / 8;
  hs += (size_t(blockIdx.z) * capacity + base) * (rank / 32);
  output += (size_t(blockIdx.z) * capacity + base) * n;
  float acc[4][4] = {}, low[4][4] = {};
  __shared__ Staging<Bits, 32> tile;
  staged_dots<Bits, 32, 4>(acc, tile, x, xs, pointer<unsigned char>(d, E),
                          pointer<half>(d, ES), start, blockIdx.x * 64, m, n, groups);
  dots<Bits, 4>(low, h, hs, pointer<unsigned char>(d, A), pointer<half>(d, AS),
                row, col, m, n, rank / 32);
  const float* bias = pointer<float>(d, Bias);
  #pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int r = row + (lane >> 2) + (i / 2) * 8;
      int c = col + ni * 8 + (lane & 3) * 2 + i % 2;
      if (r >= m || c >= n) continue;
      float value = acc[ni][i];
      if (native) {
        float l = float(T(__half2float(__float2half_rn(low[ni][i]))));
        value = float(T(__fadd_rn(float(T(value)), l)));
      } else value = __fadd_rn(low[ni][i], value);
      if (bias) value = __fadd_rn(value, native ? float(T(bias[c])) : bias[c]);
      output[size_t(r) * n + c] = T(value);
    }
  }
}

template<typename T> __global__ void gather_output(
    const T* routed, const T* weights, const int* inverse, const int* order,
    T* output, int tokens, int hidden, int topk) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(tokens) * hidden) return;
  int token = i / hidden, column = i % hidden;
  T total = T(0.f);
  // The reference accumulates experts in ascending ID order, rounding each
  // weighted value and addition to the activation dtype. Never use atomics.
  for (int k = 0; k < topk; ++k) {
    int assignment = token * topk + order[token * topk + k];
    int row = inverse[assignment];
    if (row < 0) continue;
    T value = T(__fmul_rn(float(routed[size_t(row) * hidden + column]), float(weights[assignment])));
    total = T(__fadd_rn(float(total), float(value)));
  }
  output[i] = total;
}

template<typename T, int DownBits> __global__ void fused_gate_up(
    const unsigned char* x, const half* xs, const unsigned char* h, const half* hs,
    const int64_t* descriptors, const int* counts, const int* offsets, const int* schedule,
    unsigned char* output, half* scales, int capacity, int intermediate, int groups, int rank, bool native) {
  int expert = schedule[blockIdx.y];
  if (expert < 0) return;
  int base = offsets[expert], m = counts[expert], start = blockIdx.y * 32 - base;
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int row = start + (warp / 2) * 16, col = blockIdx.x * 64 + (warp % 2) * 32;
  x += size_t(base) * groups * 16;
  xs += size_t(base) * groups;
  output += size_t(base) * intermediate * DownBits / 8;
  scales += size_t(base) * (intermediate / 32);
  float values[2][4][4];
  __shared__ Staging<4, 32> tile;
  #pragma unroll
  for (int projection = 0; projection < 2; ++projection) {
    const int64_t* d = descriptors + (expert * 3 + projection) * Fields;
    float acc[4][4] = {}, low[4][4] = {};
    staged_dots<4, 32, 4>(acc, tile, x, xs, pointer<unsigned char>(d, E), pointer<half>(d, ES),
                           start, blockIdx.x * 64, m, intermediate, groups);
    dots<4, 4>(low, h + (size_t(projection) * capacity + base) * rank / 2,
                hs + (size_t(projection) * capacity + base) * (rank / 32),
                pointer<unsigned char>(d, A), pointer<half>(d, AS), row, col, m, intermediate, rank / 32);
    const float* bias = pointer<float>(d, Bias);
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        int c = col + ni * 8 + (lane & 3) * 2 + i % 2;
        float value = acc[ni][i];
        if (native) {
          float l = float(T(__half2float(__float2half_rn(low[ni][i]))));
          value = float(T(__fadd_rn(float(T(value)), l)));
        } else value = __fadd_rn(low[ni][i], value);
        if (bias && c < intermediate) value = __fadd_rn(value, native ? float(T(bias[c])) : bias[c]);
        values[projection][ni][i] = float(T(value));
      }
    }
  }
  #pragma unroll
  for (int halfrow = 0; halfrow < 2; ++halfrow) {
    float amax = 0.f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        int j = halfrow * 2 + i;
        float gate = values[0][ni][j];
        float silu = float(T(__fdiv_rn(gate, __fadd_rn(1.f, expf(-gate)))));
        float value = float(T(__fmul_rn(silu, values[1][ni][j])));
        values[0][ni][j] = value;
        amax = fmaxf(amax, fabsf(value));
      }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    half scale = __float2half_rn(fmaxf(__fdiv_rn(amax, float((1 << (DownBits - 1)) - 1)), 1.e-5f));
    int r = row + (lane >> 2) + halfrow * 8;
    if (r < m && col < intermediate) {
      if ((lane & 3) == 0) scales[size_t(r) * (intermediate / 32) + col / 32] = scale;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c = col + ni * 8 + (lane & 3) * 2;
        int q0 = code(values[0][ni][halfrow * 2], __half2float(scale), DownBits);
        int q1 = code(values[0][ni][halfrow * 2 + 1], __half2float(scale), DownBits);
        if constexpr (DownBits == 4) output[size_t(r) * intermediate / 2 + c / 2] = (q0 & 15) | ((q1 & 15) << 4);
        else {
          auto ptr = reinterpret_cast<signed char*>(output);
          ptr[size_t(r) * intermediate + c] = q0;
          ptr[size_t(r) * intermediate + c + 1] = q1;
        }
      }
    }
  }
}

template<typename T> T* ptr(at::Tensor& x) { return reinterpret_cast<T*>(x.mutable_data_ptr()); }
template<typename T> const T* ptr(const at::Tensor& x) { return reinterpret_cast<const T*>(x.const_data_ptr()); }

template<int Bits> std::tuple<at::Tensor, at::Tensor> hidden_stage(
    const at::Tensor& x, const at::Tensor& xs, const at::Tensor& descriptors,
    const at::Tensor& counts, const at::Tensor& offsets, const at::Tensor& schedule,
    int rank, int projection, int projections, bool bfloat) {
  int capacity = x.size(0), groups = xs.size(1);
  auto h = at::empty({projections, capacity, rank * Bits / 8}, x.options().dtype(Bits == 4 ? at::kByte : at::kChar));
  auto hs = at::empty({projections, capacity, rank / 32}, xs.options());
  grouped_hidden<Bits><<<dim3((rank + 63) / 64, capacity / 32, projections), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      ptr<unsigned char>(x), ptr<half>(xs), ptr<int64_t>(descriptors), ptr<int>(counts), ptr<int>(offsets),
      ptr<int>(schedule), ptr<unsigned char>(h), ptr<half>(hs), capacity, rank, groups, projection, bfloat);
  return {h, hs};
}

template<typename T, int Bits> at::Tensor output_stage(
    const at::Tensor& x, const at::Tensor& xs, const at::Tensor& h, const at::Tensor& hs,
    const at::Tensor& descriptors, const at::Tensor& counts, const at::Tensor& offsets,
    const at::Tensor& schedule, int n, int rank, int projection, int projections, bool native,
    const at::TensorOptions& options) {
  int capacity = x.size(0), groups = xs.size(1);
  // Padding is initialized because the elementwise activation and quantizer
  // also visit padded rows. Integer GEMMs only consume valid expert rows.
  auto result = at::zeros({projections, capacity, n}, options);
  grouped_output<T, Bits><<<dim3((n + 63) / 64, capacity / 32, projections), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      ptr<unsigned char>(x), ptr<half>(xs), ptr<unsigned char>(h), ptr<half>(hs), ptr<int64_t>(descriptors),
      ptr<int>(counts), ptr<int>(offsets), ptr<int>(schedule), ptr<T>(result), capacity, n, groups, rank, projection, native);
  return result;
}

template<typename T, int Bits> at::Tensor down_stage(
    const at::Tensor& activation, const at::Tensor& descriptors, const at::Tensor& counts,
    const at::Tensor& offsets, const at::Tensor& schedule, int hidden, int rank, bool native) {
  int capacity = activation.size(0), intermediate = activation.size(1);
  auto q = at::empty({capacity, intermediate * Bits / 8}, activation.options().dtype(Bits == 4 ? at::kByte : at::kChar));
  auto s = at::empty({capacity, intermediate / 32}, activation.options().dtype(at::kHalf));
  twinquant_integer_core::quantize<32, T, Bits><<<(size_t(capacity) * (intermediate / 32) + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      ptr<T>(activation), nullptr, ptr<unsigned char>(q), ptr<half>(s), capacity, intermediate, intermediate / 32);
  auto [h, hs] = hidden_stage<Bits>(q, s, descriptors, counts, offsets, schedule, rank, 2, 1,
                                    native && activation.scalar_type() == at::kBFloat16);
  return output_stage<T, Bits>(q, s, h, hs, descriptors, counts, offsets, schedule, hidden, rank, 2, 1, native, activation.options());
}

template<typename T, int Bits> at::Tensor fused_stage(
    const at::Tensor& x, const at::Tensor& xs, const at::Tensor& h, const at::Tensor& hs,
    const at::Tensor& descriptors, const at::Tensor& counts, const at::Tensor& offsets,
    const at::Tensor& schedule, int hidden, int intermediate, int rank, bool native, const at::TensorOptions& options) {
  int capacity = x.size(0);
  auto q = at::empty({capacity, intermediate * Bits / 8}, x.options().dtype(Bits == 4 ? at::kByte : at::kChar));
  auto s = at::empty({capacity, intermediate / 32}, xs.options());
  fused_gate_up<T, Bits><<<dim3((intermediate + 63) / 64, capacity / 32), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      ptr<unsigned char>(x), ptr<half>(xs), ptr<unsigned char>(h), ptr<half>(hs), ptr<int64_t>(descriptors),
      ptr<int>(counts), ptr<int>(offsets), ptr<int>(schedule), ptr<unsigned char>(q), ptr<half>(s), capacity, intermediate, hidden / 32, rank, native);
  auto [dh, dhs] = hidden_stage<Bits>(q, s, descriptors, counts, offsets, schedule, rank, 2, 1, native && options.dtype() == at::kBFloat16);
  return output_stage<T, Bits>(q, s, dh, dhs, descriptors, counts, offsets, schedule, hidden, rank, 2, 1, native, options);
}

at::Tensor experts_forward(const at::Tensor& x, const at::Tensor& xs, const at::Tensor& ids,
    const at::Tensor& weights, const at::Tensor& descriptors, int64_t hidden, int64_t intermediate,
    int64_t rank, int64_t down_bits, bool native, bool fused) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kByte, "Expected packed INT4 token rows");
  for (const auto& t : {x, xs, ids, weights, descriptors})
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device() == x.device(), "Expected contiguous tensors on one device");
  TORCH_CHECK(hidden > 0 && intermediate > 0 && rank > 0 && hidden % 32 == 0 && intermediate % 32 == 0 && rank % 32 == 0,
              "Grouped MoE widths must be positive multiples of 32");
  TORCH_CHECK(down_bits == 4 || down_bits == 8, "Down projection must use INT4 or INT8");
  TORCH_CHECK(descriptors.dim() == 3 && descriptors.size(1) == 3 && descriptors.size(2) == Fields &&
              descriptors.scalar_type() == at::kLong && descriptors.size(0) > 0 && descriptors.size(0) <= 256, "Invalid expert descriptors");
  TORCH_CHECK(ids.dim() == 2 && ids.scalar_type() == at::kLong && ids.size(0) == x.size(0) && ids.size(1) > 0 &&
              ids.size(1) <= descriptors.size(0), "Invalid routing shape");
  TORCH_CHECK(weights.sizes() == ids.sizes() && (weights.scalar_type() == at::kHalf || weights.scalar_type() == at::kBFloat16), "Invalid routing weights");
  TORCH_CHECK(x.size(1) == hidden / 2 && xs.scalar_type() == at::kHalf && xs.sizes() == at::IntArrayRef({x.size(0), hidden / 32}), "Invalid input scales");
  c10::cuda::CUDAGuard guard(x.device());
  int tokens = x.size(0), topk = ids.size(1), experts = descriptors.size(0), groups = hidden / 32;
  TORCH_CHECK(tokens > 0 && tokens <= 8192, "Use bounded chunks of at most 8192 tokens");
  int assignments = tokens * topk, capacity = ((assignments + experts * 31 + 31) / 32) * 32;
  auto integer = x.options().dtype(at::kInt);
  auto counts = at::zeros({experts}, integer), cursors = at::zeros_like(counts);
  auto offsets = at::empty_like(counts), schedule = at::full({capacity / 32}, -1, integer);
  auto inverse = at::empty({assignments}, integer), order = at::empty_like(inverse);
  auto routed = at::empty({capacity, hidden / 2}, x.options());
  auto scales = at::empty({capacity, groups}, xs.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  count_routes<<<(assignments + 255) / 256, 256, 0, stream>>>(ptr<int64_t>(ids), ptr<int>(counts), assignments, experts);
  schedule_routes<<<1, 256, 0, stream>>>(ptr<int>(counts), ptr<int>(offsets), ptr<int>(schedule), experts);
  assign_routes<<<(tokens + 255) / 256, 256, 0, stream>>>(ptr<int64_t>(ids), ptr<int>(offsets), ptr<int>(cursors), ptr<int>(inverse), ptr<int>(order), tokens, topk, experts);
  scatter_input<<<(size_t(assignments) * groups * 4 + 255) / 256, 256, 0, stream>>>(ptr<unsigned>(x), ptr<half>(xs), ptr<unsigned>(routed), ptr<half>(scales), ptr<int>(inverse), assignments, topk, groups);
  auto hidden_pair = hidden_stage<4>(routed, scales, descriptors, counts, offsets, schedule, rank, 0, 2, native && weights.scalar_type() == at::kBFloat16);
  auto h = std::get<0>(hidden_pair), hs = std::get<1>(hidden_pair);
  at::Tensor result = at::empty({tokens, hidden}, weights.options());
  AT_DISPATCH_REDUCED_FLOATING_TYPES(weights.scalar_type(), "moe_experts", [&] {
    at::Tensor down;
    if (fused) {
      down = down_bits == 4
          ? fused_stage<scalar_t, 4>(routed, scales, h, hs, descriptors, counts, offsets, schedule, hidden, intermediate, rank, native, weights.options())
          : fused_stage<scalar_t, 8>(routed, scales, h, hs, descriptors, counts, offsets, schedule, hidden, intermediate, rank, native, weights.options());
    } else {
      auto gu = output_stage<scalar_t, 4>(routed, scales, h, hs, descriptors, counts, offsets, schedule, intermediate, rank, 0, 2, native, weights.options());
      auto activation = at::silu(gu.select(0, 0)) * gu.select(0, 1);
      down = down_bits == 4
          ? down_stage<scalar_t, 4>(activation, descriptors, counts, offsets, schedule, hidden, rank, native)
          : down_stage<scalar_t, 8>(activation, descriptors, counts, offsets, schedule, hidden, rank, native);
    }
    gather_output<scalar_t><<<(size_t(tokens) * hidden + 255) / 256, 256, 0, stream>>>(ptr<scalar_t>(down), ptr<scalar_t>(weights), ptr<int>(inverse), ptr<int>(order), ptr<scalar_t>(result), tokens, hidden, topk);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}
// Compact grouped training rows use the same GS32 integer partial sums as the
// deployment kernel. Only the routing schedule is padded to 32-row tiles.
template<typename T, int Bits> __global__ void training_linear(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    const int* ends, const int* padded, const int* schedule, T* output, int n, int groups) {
  int expert = schedule[blockIdx.y];
  if (expert < 0) return;
  int base = expert ? ends[expert - 1] : 0;
  int m = ends[expert] - base, start = blockIdx.y * 32 - padded[expert];
  x += size_t(base) * groups * 4 * Bits;
  xs += size_t(base) * groups;
  w += size_t(expert) * n * groups * 4 * Bits;
  ws += size_t(expert) * n * groups;
  output += size_t(base) * n;
  float acc[4][4] = {};
  __shared__ Staging<Bits, 32> tile;
  staged_dots<Bits, 32, 4>(acc, tile, x, xs, w, ws, start, blockIdx.x * 64, m, n, groups);
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int row = start + (warp / 2) * 16, col = blockIdx.x * 64 + (warp % 2) * 32;
  #pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int r = row + (lane >> 2) + (i / 2) * 8;
      int c = col + ni * 8 + (lane & 3) * 2 + i % 2;
      if (r < m && c < n) output[size_t(r) * n + c] = T(acc[ni][i]);
    }
  }
}

at::Tensor training_forward(const at::Tensor& x, const at::Tensor& xs,
    const at::Tensor& w, const at::Tensor& ws, const at::Tensor& ends,
    int64_t bits, at::ScalarType output_dtype) {
  TORCH_CHECK(bits == 4 || bits == 8, "Expected INT4 or INT8");
  for (const auto& t : {x, xs, w, ws, ends})
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device() == x.device(), "Expected contiguous CUDA operands");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 3 && xs.dim() == 2 && ws.dim() == 3,
              "Expected compact rows and stacked expert weights");
  TORCH_CHECK(ends.dim() == 1 && ends.scalar_type() == at::kInt && ends.numel() == w.size(0)
              && ends.numel() > 0 && ends.numel() <= 256, "Invalid expert offsets");
  TORCH_CHECK(x.scalar_type() == (bits == 4 ? at::kByte : at::kChar) && w.scalar_type() == x.scalar_type()
              && xs.scalar_type() == at::kHalf && ws.scalar_type() == at::kHalf, "Invalid quantized dtypes");
  int m = x.size(0), n = w.size(1), groups = xs.size(1), experts = ends.numel();
  TORCH_CHECK(groups > 0 && n > 0 && n % 32 == 0 && x.size(1) == groups * 4 * bits && w.size(2) == x.size(1)
              && xs.size(0) == m && ws.size(0) == experts && ws.size(1) == n && ws.size(2) == groups,
              "Grouped training operands must have matching GS32 shapes");
  TORCH_CHECK(output_dtype == at::kFloat || output_dtype == at::kHalf || output_dtype == at::kBFloat16,
              "Expected FP32, FP16 or BF16 output");
  c10::cuda::CUDAGuard guard(x.device());
  auto output = at::empty({m, n}, x.options().dtype(output_dtype));
  if (!m) return output;
  auto starts = at::cat({at::zeros({1}, ends.options()), ends.slice(0, 0, experts - 1)});
  auto counts = ends - starts, padded = at::empty_like(ends);
  int capacity = (m + 31) / 32 + experts;
  auto schedule = at::full({capacity}, -1, ends.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  schedule_routes<<<1, 256, 0, stream>>>(ptr<int>(counts), ptr<int>(padded), ptr<int>(schedule), experts);
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, output_dtype, "moe_training_linear", [&] {
    if (bits == 4)
      training_linear<scalar_t, 4><<<dim3((n + 63) / 64, capacity), 128, 0, stream>>>(
          ptr<unsigned char>(x), ptr<half>(xs), ptr<unsigned char>(w), ptr<half>(ws),
          ptr<int>(ends), ptr<int>(padded), ptr<int>(schedule), ptr<scalar_t>(output), n, groups);
    else
      training_linear<scalar_t, 8><<<dim3((n + 63) / 64, capacity), 128, 0, stream>>>(
          ptr<unsigned char>(x), ptr<half>(xs), ptr<unsigned char>(w), ptr<half>(ws),
          ptr<int>(ends), ptr<int>(padded), ptr<int>(schedule), ptr<scalar_t>(output), n, groups);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
} // namespace

TORCH_LIBRARY(twinquant_moe, m) {
  m.def("experts(Tensor x, Tensor xs, Tensor ids, Tensor weights, Tensor descriptors, int hidden, int intermediate, int rank, int down_bits, bool native, bool fused) -> Tensor");
  m.def("training_linear(Tensor x, Tensor xs, Tensor w, Tensor ws, Tensor ends, int bits, ScalarType output_dtype) -> Tensor");
}
TORCH_LIBRARY_IMPL(twinquant_moe, CUDA, m) {
  m.impl("experts", experts_forward);
  m.impl("training_linear", training_forward);
}
