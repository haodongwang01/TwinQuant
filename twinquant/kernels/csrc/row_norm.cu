#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cmath>
#include <limits>
#include <cuda_fp16.h>
#include "integer_outputs.h"

namespace {
// Each row has exactly one warp and four ordered FP32 accumulators, independent
// of batch geometry. Cast before the saved low-precision weight multiply.
template<typename T> __global__ void row_norm_kernel(const T* x,const T* w,T* y,
                                                     int64_t rows,int width,float eps) {
  const int lane=threadIdx.x%32;
  const int64_t row=int64_t(blockIdx.x)*8+threadIdx.x/32;
  if(row>=rows)return;
  float accum[4]={0.f,0.f,0.f,0.f};
  for(int vector=lane;vector<(width+3)/4;vector+=32) {
    #pragma unroll
    for(int j=0;j<4;++j) {
      int col=4*vector+j;
      if(col<width) {float value=float(x[row*width+col]);accum[j]=__fadd_rn(accum[j],__fmul_rn(value,value));}
    }
  }
  float sum=accum[0];
  #pragma unroll
  for(int j=1;j<4;++j)sum=__fadd_rn(sum,accum[j]);
  #pragma unroll
  for(int offset=16;offset;offset/=2)sum=__fadd_rn(sum,__shfl_down_sync(0xffffffff,sum,offset));
  float inverse=0.f;
  if(lane==0)inverse=rsqrtf(__fadd_rn(__fmul_rn(sum,1.f/width),eps));
  inverse=__shfl_sync(0xffffffff,inverse,0);
  for(int col=lane;col<width;col+=32) {
    T normalized=T(__fmul_rn(float(x[row*width+col]),inverse));
    y[row*width+col]=T(__fmul_rn(float(normalized),float(w[col])));
  }
}

at::Tensor forward(const at::Tensor& x,const at::Tensor& w,double eps) {
  TORCH_CHECK(x.is_cuda()&&w.device()==x.device()&&x.is_contiguous()&&w.is_contiguous(),"Expected contiguous CUDA norm inputs");
  TORCH_CHECK((x.scalar_type()==at::kHalf||x.scalar_type()==at::kBFloat16)&&w.scalar_type()==x.scalar_type(),"Expected matching FP16/BF16");
  TORCH_CHECK(x.dim()>=1&&x.numel()>0&&w.dim()==1&&w.numel()==x.size(-1),"Invalid norm shape");
  TORCH_CHECK(x.size(-1)<=65536&&std::isfinite(eps)&&eps>0,"Invalid norm width/epsilon");
  TORCH_CHECK(!x.requires_grad()&&!w.requires_grad()&&!x.is_neg()&&!w.is_neg(),"Frozen ordinary norm inputs required");
  c10::cuda::CUDAGuard guard(x.device());
  auto y=twinquant_integer_host::empty_output(x.sizes(),x.options());
  const int width=x.size(-1);const int64_t rows=x.numel()/width;
  auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
  if(x.scalar_type()==at::kHalf)row_norm_kernel<at::Half><<<(rows+7)/8,256,0,stream>>>(x.const_data_ptr<at::Half>(),w.const_data_ptr<at::Half>(),y.mutable_data_ptr<at::Half>(),rows,width,float(eps));
  else row_norm_kernel<at::BFloat16><<<(rows+7)/8,256,0,stream>>>(x.const_data_ptr<at::BFloat16>(),w.const_data_ptr<at::BFloat16>(),y.mutable_data_ptr<at::BFloat16>(),rows,width,float(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();return y;
}

template<typename T> __global__ void qk_norm_rope_kernel(
    const T* q, const T* k, const T* qw, const T* kw, const T* cos_ptr, const T* sin_ptr,
    T* q_out, T* k_out, int64_t rows, int heads, int kv_heads, int head_dim, float eps) {
  __shared__ T smem[8][256];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const int total_heads = heads + kv_heads;
  const int64_t idx = int64_t(blockIdx.x) * 8 + warp;
  if (idx >= rows * total_heads) return;
  const int64_t row = idx / total_heads;
  const int h = int(idx % total_heads);
  const bool is_q = h < heads;
  const T* src = is_q ? (q + (row * heads + h) * head_dim)
                      : (k + (row * kv_heads + (h - heads)) * head_dim);
  T* dst = is_q ? (q_out + (row * heads + h) * head_dim)
                : (k_out + (row * kv_heads + (h - heads)) * head_dim);
  const T* w = is_q ? qw : kw;

  float accum[4] = {0.f, 0.f, 0.f, 0.f};
  for (int vector = lane; vector < (head_dim + 3) / 4; vector += 32) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int col = 4 * vector + j;
      if (col < head_dim) {
        float val = float(src[col]);
        accum[j] = __fadd_rn(accum[j], __fmul_rn(val, val));
      }
    }
  }
  float sum = accum[0];
  #pragma unroll
  for (int j = 1; j < 4; ++j) sum = __fadd_rn(sum, accum[j]);
  #pragma unroll
  for (int offset = 16; offset; offset /= 2)
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
  float inverse = 0.f;
  if (lane == 0) inverse = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / head_dim), eps));
  inverse = __shfl_sync(0xffffffff, inverse, 0);

  for (int col = lane; col < head_dim; col += 32) {
    T normalized = T(__fmul_rn(float(src[col]), inverse));
    smem[warp][col] = T(__fmul_rn(float(normalized), float(w[col])));
  }
  __syncwarp();

  const int half_dim = head_dim / 2;
  const T* cos_row = cos_ptr + row * head_dim;
  const T* sin_row = sin_ptr + row * head_dim;
  for (int col = lane; col < head_dim; col += 32) {
    T val = smem[warp][col];
    float rot = (col < half_dim) ? -float(smem[warp][col + half_dim])
                                 : float(smem[warp][col - half_dim]);
    T term1 = T(__fmul_rn(float(val), float(cos_row[col])));
    T term2 = T(__fmul_rn(rot, float(sin_row[col])));
    dst[col] = T(__fadd_rn(float(term1), float(term2)));
  }
}

std::tuple<at::Tensor, at::Tensor> qk_norm_rope(
    const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& qw, const at::Tensor& kw,
    const at::Tensor& cos_t, const at::Tensor& sin_t,
    int64_t heads, int64_t kv_heads, int64_t head_dim, double eps) {
  TORCH_CHECK(q.is_cuda() && k.device() == q.device() && qw.device() == q.device()
              && kw.device() == q.device() && cos_t.device() == q.device() && sin_t.device() == q.device(),
              "All qk_norm_rope tensors must be on the same CUDA device");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && qw.is_contiguous() && kw.is_contiguous()
              && cos_t.is_contiguous() && sin_t.is_contiguous(),
              "Contiguous qk_norm_rope inputs required");
  TORCH_CHECK((q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16)
              && k.scalar_type() == q.scalar_type() && qw.scalar_type() == q.scalar_type()
              && kw.scalar_type() == q.scalar_type() && cos_t.scalar_type() == q.scalar_type()
              && sin_t.scalar_type() == q.scalar_type(),
              "Matching FP16/BF16 dtypes required");
  TORCH_CHECK(head_dim > 0 && head_dim <= 256 && (head_dim % 2 == 0)
              && qw.numel() == head_dim && kw.numel() == head_dim,
              "Invalid head_dim for qk_norm_rope");
  const int64_t rows = q.size(0);
  TORCH_CHECK(q.numel() == rows * heads * head_dim && k.numel() == rows * kv_heads * head_dim
              && cos_t.numel() == rows * head_dim && sin_t.numel() == rows * head_dim,
              "Mismatched Q/K/RoPE dimensions");
  c10::cuda::CUDAGuard guard(q.device());
  auto q_out = twinquant_integer_host::empty_output({rows, heads, head_dim}, q.options());
  auto k_out = twinquant_integer_host::empty_output({rows, kv_heads, head_dim}, k.options());
  if (rows > 0) {
    auto stream = at::cuda::getCurrentCUDAStream(q.get_device());
    const int64_t blocks = (rows * (heads + kv_heads) + 7) / 8;
    if (q.scalar_type() == at::kHalf) {
      qk_norm_rope_kernel<at::Half><<<blocks, 256, 0, stream>>>(
          q.const_data_ptr<at::Half>(), k.const_data_ptr<at::Half>(),
          qw.const_data_ptr<at::Half>(), kw.const_data_ptr<at::Half>(),
          cos_t.const_data_ptr<at::Half>(), sin_t.const_data_ptr<at::Half>(),
          q_out.mutable_data_ptr<at::Half>(), k_out.mutable_data_ptr<at::Half>(),
          rows, int(heads), int(kv_heads), int(head_dim), float(eps));
    } else {
      qk_norm_rope_kernel<at::BFloat16><<<blocks, 256, 0, stream>>>(
          q.const_data_ptr<at::BFloat16>(), k.const_data_ptr<at::BFloat16>(),
          qw.const_data_ptr<at::BFloat16>(), kw.const_data_ptr<at::BFloat16>(),
          cos_t.const_data_ptr<at::BFloat16>(), sin_t.const_data_ptr<at::BFloat16>(),
          q_out.mutable_data_ptr<at::BFloat16>(), k_out.mutable_data_ptr<at::BFloat16>(),
          rows, int(heads), int(kv_heads), int(head_dim), float(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {q_out, k_out};
}

std::tuple<std::vector<at::Tensor>, std::vector<at::Tensor>> forward_buffered(
    const at::Tensor& x, const at::Tensor& w, double eps,
    std::vector<at::Tensor> buffers, bool prepare) {
  c10::cuda::CUDAGuard guard(x.device());
  twinquant_integer_host::OutputBuffers scope(std::move(buffers), prepare, {x, w});
  auto out = forward(x, w, eps);
  return {{out}, scope.finish()};
}

std::tuple<std::vector<at::Tensor>, std::vector<at::Tensor>> qk_norm_rope_buffered(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& qw, const at::Tensor& kw,
    const at::Tensor& cos_t, const at::Tensor& sin_t, int64_t heads, int64_t kv_heads,
    int64_t head_dim, double eps, std::vector<at::Tensor> buffers, bool prepare) {
  c10::cuda::CUDAGuard guard(q.device());
  twinquant_integer_host::OutputBuffers scope(
      std::move(buffers), prepare, {q, k, qw, kw, cos_t, sin_t});
  auto [qo, ko] = qk_norm_rope(q, k, qw, kw, cos_t, sin_t, heads, kv_heads, head_dim, eps);
  return {{qo, ko}, scope.finish()};
}

__device__ __forceinline__ int norm_quant_code(float value, float scale, int bits) {
  int q = __float2int_rn(__fdiv_rn(value, scale));
  int limit = 1 << (bits - 1);
  return max(-limit, min(limit - 1, q));
}

template<typename T, int Bits, int GS> __global__ void __launch_bounds__(512, 2) rms_norm_quantize_kernel(
    const T* __restrict__ x, const T* __restrict__ w, const float* __restrict__ smooth,
    unsigned char* __restrict__ output, half* __restrict__ scales,
    int64_t rows, int width, int groups, float eps) {
  constexpr int Subgroups = GS / 32;
  __shared__ T s_x[8192];
  __shared__ float s_inv;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t row = blockIdx.x;
  if (row >= rows) return;

  const T* row_x = x + row * width;
  if (width <= 8192) {
    for (int col = tid; col < width; col += 512) {
      s_x[col] = row_x[col];
    }
    __syncthreads();
  }
  const T* src_x = (width <= 8192) ? s_x : row_x;

  if (warp == 0) {
    float accum[4] = {0.f, 0.f, 0.f, 0.f};
    for (int vector = lane; vector < (width + 3) / 4; vector += 32) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        int col = 4 * vector + j;
        if (col < width) {
          float value = float(src_x[col]);
          accum[j] = __fadd_rn(accum[j], __fmul_rn(value, value));
        }
      }
    }
    float sum = accum[0];
    #pragma unroll
    for (int j = 1; j < 4; ++j) sum = __fadd_rn(sum, accum[j]);
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
      sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    if (lane == 0) s_inv = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / width), eps));
  }
  __syncthreads();
  const float inverse = s_inv;

  for (int g = warp; g < groups; g += 16) {
    float v[Subgroups];
    float a = 0.f;
    #pragma unroll
    for (int sub = 0; sub < Subgroups; ++sub) {
      int col = g * GS + sub * 32 + lane;
      float val = 0.f;
      if (col < width) {
        T normalized = T(__fmul_rn(float(src_x[col]), inverse));
        T y_val = T(__fmul_rn(float(normalized), float(w[col])));
        val = float(y_val);
        if (smooth) val = float(T(__fdiv_rn(val, smooth[col])));
      }
      v[sub] = val;
      if constexpr (Subgroups == 1) {
        a = fabsf(val);
      } else {
        a = fmaxf(a, fabsf(val));
      }
    }
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
      a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, offset));
    half hs = __float2half_rn(fmaxf(__fdiv_rn(a, float((1 << (Bits - 1)) - 1)), 1.e-5f));
    size_t index = size_t(row) * groups + g;
    if (lane == 0) scales[index] = hs;
    #pragma unroll
    for (int sub = 0; sub < Subgroups; ++sub) {
      int q = norm_quant_code(v[sub], __half2float(hs), Bits);
      if constexpr (Bits == 4) {
        int next = __shfl_down_sync(0xffffffff, q, 1);
        unsigned byte_val = (q & 15) | ((next & 15) << 4);
        unsigned b1 = __shfl_down_sync(0xffffffff, byte_val, 2);
        unsigned b2 = __shfl_down_sync(0xffffffff, byte_val, 4);
        unsigned b3 = __shfl_down_sync(0xffffffff, byte_val, 6);
        if ((lane & 7) == 0) {
          unsigned word_val = (byte_val & 0xffu) | ((b1 & 0xffu) << 8)
                              | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
          reinterpret_cast<unsigned*>(output)[index * (4 * Subgroups) + sub * 4 + (lane >> 3)] = word_val;
        }
      } else {
        unsigned u0 = static_cast<unsigned>(q) & 0xffu;
        unsigned u1 = __shfl_down_sync(0xffffffff, u0, 1);
        unsigned u2 = __shfl_down_sync(0xffffffff, u0, 2);
        unsigned u3 = __shfl_down_sync(0xffffffff, u0, 3);
        if ((lane & 3) == 0) {
          unsigned word_val = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
          reinterpret_cast<unsigned*>(output)[index * (8 * Subgroups) + sub * 8 + (lane >> 2)] = word_val;
        }
      }
    }
  }
}

std::tuple<at::Tensor, at::Tensor> rms_norm_quantize(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& smooth,
    double eps, int64_t bits, int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && w.device() == x.device() && x.is_contiguous() && w.is_contiguous(),
              "Expected contiguous CUDA norm inputs");
  TORCH_CHECK((x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16)
              && w.scalar_type() == x.scalar_type(),
              "Expected matching FP16/BF16");
  TORCH_CHECK((bits == 4 || bits == 8) && (group_size == 32 || group_size == 64),
              "rms_norm_quantize supports GS32/GS64 INT4/INT8");
  TORCH_CHECK(x.dim() >= 1 && x.numel() > 0 && w.dim() == 1 && w.numel() == x.size(-1),
              "Invalid norm shape");
  TORCH_CHECK(x.size(-1) <= 65536 && std::isfinite(eps) && eps > 0, "Invalid norm width/epsilon");
  const int width = x.size(-1);
  const int64_t rows = x.numel() / width;
  const int gs = int(group_size);
  const int groups = (width + gs - 1) / gs;
  const float* sp = nullptr;
  if (smooth.has_value()) {
    TORCH_CHECK(smooth->device() == x.device() && smooth->is_contiguous()
                && smooth->scalar_type() == at::kFloat && smooth->numel() == width,
                "Invalid smoothing vector");
    sp = smooth->const_data_ptr<float>();
  }
  c10::cuda::CUDAGuard guard(x.device());
  auto q = twinquant_integer_host::empty_output(
      {rows, groups * (gs / 8) * bits}, x.options().dtype(bits == 4 ? at::kByte : at::kChar));
  auto s = twinquant_integer_host::empty_output({rows, groups}, x.options().dtype(at::kHalf));
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  auto* qp = static_cast<unsigned char*>(q.mutable_data_ptr());
  auto* sc = reinterpret_cast<half*>(s.mutable_data_ptr<at::Half>());
  TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "Row count exceeds CUDA grid limit");
  #define LAUNCH_RNQ(SCALAR_T, B, G) \
    rms_norm_quantize_kernel<SCALAR_T, B, G><<<int(rows), 512, 0, stream>>>( \
        x.const_data_ptr<SCALAR_T>(), w.const_data_ptr<SCALAR_T>(), sp, qp, sc, rows, width, groups, float(eps))
  if (x.scalar_type() == at::kHalf) {
    if (gs == 32) {
      if (bits == 4) { LAUNCH_RNQ(at::Half, 4, 32); } else { LAUNCH_RNQ(at::Half, 8, 32); }
    } else {
      if (bits == 4) { LAUNCH_RNQ(at::Half, 4, 64); } else { LAUNCH_RNQ(at::Half, 8, 64); }
    }
  } else {
    if (gs == 32) {
      if (bits == 4) { LAUNCH_RNQ(at::BFloat16, 4, 32); } else { LAUNCH_RNQ(at::BFloat16, 8, 32); }
    } else {
      if (bits == 4) { LAUNCH_RNQ(at::BFloat16, 4, 64); } else { LAUNCH_RNQ(at::BFloat16, 8, 64); }
    }
  }
  #undef LAUNCH_RNQ
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, s};
}

std::tuple<std::vector<at::Tensor>, std::vector<at::Tensor>> rms_norm_quantize_buffered(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& smooth,
    double eps, int64_t bits, int64_t group_size,
    std::vector<at::Tensor> buffers, bool prepare) {
  c10::cuda::CUDAGuard guard(x.device());
  twinquant_integer_host::OutputBuffers scope(
      std::move(buffers), prepare, {x, w, smooth.value_or(at::Tensor())});
  auto [q, s] = rms_norm_quantize(x, w, smooth, eps, bits, group_size);
  return {{q, s}, scope.finish()};
}

}
TORCH_LIBRARY(twinquant_row_norm,m){
  m.def("forward(Tensor x, Tensor weight, float epsilon) -> Tensor");
  m.def("forward_buffered(Tensor x, Tensor weight, float epsilon, Tensor(z!)[] buffers, bool prepare) -> (Tensor(z)[], Tensor(z)[])");
  m.def("qk_norm_rope(Tensor q, Tensor k, Tensor qw, Tensor kw, Tensor cos_t, Tensor sin_t, int heads, int kv_heads, int head_dim, float epsilon) -> (Tensor, Tensor)");
  m.def("qk_norm_rope_buffered(Tensor q, Tensor k, Tensor qw, Tensor kw, Tensor cos_t, Tensor sin_t, int heads, int kv_heads, int head_dim, float epsilon, Tensor(z!)[] buffers, bool prepare) -> (Tensor(z)[], Tensor(z)[])");
  m.def("rms_norm_quantize(Tensor x, Tensor weight, Tensor? smoothing, float epsilon, int bits, int group_size) -> (Tensor, Tensor)");
  m.def("rms_norm_quantize_buffered(Tensor x, Tensor weight, Tensor? smoothing, float epsilon, int bits, int group_size, Tensor(z!)[] buffers, bool prepare) -> (Tensor(z)[], Tensor(z)[])");
}
TORCH_LIBRARY_IMPL(twinquant_row_norm,CUDA,m){
  m.impl("forward",forward);
  m.impl("forward_buffered",forward_buffered);
  m.impl("qk_norm_rope",qk_norm_rope);
  m.impl("qk_norm_rope_buffered",qk_norm_rope_buffered);
  m.impl("rms_norm_quantize",rms_norm_quantize);
  m.impl("rms_norm_quantize_buffered",rms_norm_quantize_buffered);
}
