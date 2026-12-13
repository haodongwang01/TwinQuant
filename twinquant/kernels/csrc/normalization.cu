#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <algorithm>
#include <limits>
#include <type_traits>
#include "integer_outputs.h"

namespace {

constexpr int Threads = 256;
constexpr int Elements = 4;

template<typename T> __global__ void cast_square(
    const T* input, float* squared, int64_t count) {
  for (int64_t base = int64_t(blockIdx.x) * Threads * Elements;
       base < count; base += int64_t(gridDim.x) * Threads * Elements) {
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
      const int64_t index = base + threadIdx.x + i * Threads;
      if (index < count) {
        const float value = float(input[index]);
        squared[index] = __fmul_rn(value, value);
      }
    }
  }
}

template<typename T, int Width> __global__ void norm_epilogue(
    const T* input, const T* weight, const float* variance, T* output,
    int64_t count, int dynamic_width, float epsilon) {
  const int width = Width ? Width : dynamic_width;
  for (int64_t base = int64_t(blockIdx.x) * Threads * Elements;
       base < count; base += int64_t(gridDim.x) * Threads * Elements) {
    #pragma unroll
    for (int i = 0; i < Elements; ++i) {
      const int64_t index = base + threadIdx.x + i * Threads;
      if (index < count) {
        const int row = int(index) / width;
        const int column = int(index) - row * width;
        const float inverse = ::rsqrtf(__fadd_rn(variance[row], epsilon));
        // The eager norm casts before multiplying by its low-precision weight.
        const T normalized = T(__fmul_rn(float(input[index]), inverse));
        output[index] = T(__fmul_rn(float(weight[column]), float(normalized)));
      }
    }
  }
}


// Exact geometry for PyTorch 2.10.0 contiguous FP32 mean with vectorization4.
// The eligible shapes never split a row over block-Y or multiple CTAs.
template<typename T,int Width,int BlockX,int BlockY>
__global__ void decode_rms(const T* input,const T* weight,T* output,int rows,float epsilon) {
  const int x=threadIdx.x,y=threadIdx.y,row=blockIdx.x*BlockY+y;
  __shared__ float sums[BlockX*BlockY];
  float values[4]={0.f,0.f,0.f,0.f};
  if (row<rows) {
    for (int vector=x;vector<Width/4;vector+=BlockX) {
      #pragma unroll
      for (int j=0;j<4;++j) {
        const float v=float(input[size_t(row)*Width+vector*4+j]);
        values[j]=__fadd_rn(values[j],__fmul_rn(v,v));
      }
    }
  }
  float sum=values[0];
  #pragma unroll
  for (int j=1;j<4;++j) sum=__fadd_rn(sum,values[j]);
  const int address=y*BlockX+x;
  if constexpr (BlockX>32) {
    sums[address]=sum;
    #pragma unroll
    for (int offset=BlockX/2;offset>=32;offset/=2) {
      __syncthreads();
      if (x<offset) {
        sum=__fadd_rn(sum,sums[address+offset]);
        sums[address]=sum;
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int offset=16;offset;offset/=2)
    sum=__fadd_rn(sum,__shfl_down_sync(0xffffffff,sum,offset));
  if (x==0) {
    const float variance=__fmul_rn(sum,float(1.0/Width));
    sums[y*BlockX]=::rsqrtf(__fadd_rn(variance,epsilon));
  }
  __syncthreads();
  const float inverse=sums[y*BlockX];
  if (row<rows) {
    for (int col=x;col<Width;col+=BlockX) {
      const T normalized=T(__fmul_rn(float(input[size_t(row)*Width+col]),inverse));
      output[size_t(row)*Width+col]=T(__fmul_rn(float(weight[col]),float(normalized)));
    }
  }
}

template<typename T,int Width>
void launch_decode_rms(const at::Tensor& input,const at::Tensor& weight,at::Tensor& output,
                       double epsilon,cudaStream_t stream) {
  const int rows=input.numel()/Width;
  // set_block_dimension<float>: start X=32, maximize Y then X, total<=512.
  const int by=rows>=16 ? 16 : rows>=8 ? 8 : rows>=4 ? 4 : rows>=2 ? 2 : 1;
  #define NORM(Y) decode_rms<T,Width,(Width==128 ? 32 : 512/Y),(Width==128 ? Y : 1)><<<dim3((rows+(Width==128 ? Y : 1)-1)/(Width==128 ? Y : 1)),dim3((Width==128 ? 32 : 512/Y),(Width==128 ? Y : 1)),0,stream>>>(input.const_data_ptr<T>(),weight.const_data_ptr<T>(),output.mutable_data_ptr<T>(),rows,float(epsilon))
  if (by==16) { NORM(16); } else if (by==8) { NORM(8); }
  else if (by==4) { NORM(4); } else if (by==2) { NORM(2); } else { NORM(1); }
  #undef NORM
}

template<typename T> void launch(
    const at::Tensor& input, const at::Tensor& weight, at::Tensor& squared,
    at::Tensor& variance, at::Tensor& output, double epsilon, cudaStream_t stream) {
  const int64_t count = input.numel();
  const int blocks = int(std::min<int64_t>((count + Threads * Elements - 1) /
                                         (Threads * Elements), 65535));
  const int width = int(input.size(-1));
  cast_square<T><<<blocks, Threads, 0, stream>>>(
      input.const_data_ptr<T>(), squared.mutable_data_ptr<float>(), count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const int64_t dimension = -1;
  // Keep the installed PyTorch reduction and original dimensional geometry.
  at::mean_out(variance, squared, at::IntArrayRef(&dimension, 1), true, at::kFloat);
  auto epilogue = [&](auto selected_width) {
    norm_epilogue<T, decltype(selected_width)::value><<<blocks, Threads, 0, stream>>>(
        input.const_data_ptr<T>(), weight.const_data_ptr<T>(), variance.const_data_ptr<float>(),
        output.mutable_data_ptr<T>(), count, width, float(epsilon));
  };
  if (width == 128) epilogue(std::integral_constant<int, 128>{});
  else if (width == 4096) epilogue(std::integral_constant<int, 4096>{});
  else if (width == 5120) epilogue(std::integral_constant<int, 5120>{});
  else epilogue(std::integral_constant<int, 0>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<bool Decode> at::Tensor exact_rms_norm_impl(const at::Tensor& input, const at::Tensor& weight, double epsilon) {
  TORCH_CHECK(input.is_cuda() && weight.device() == input.device(),
              "RMSNorm expects tensors on one CUDA device");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
              !input.is_neg() && !weight.is_neg(), "RMSNorm expects ordinary contiguous storage");
  TORCH_CHECK(input.dim() >= 1 && input.numel() > 0 &&
              input.numel() <= std::numeric_limits<int>::max(), "Unsupported RMSNorm input size");
  TORCH_CHECK((input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16) &&
              weight.scalar_type() == input.scalar_type(), "RMSNorm expects matching FP16/BF16 types");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == input.size(-1),
              "RMSNorm weight must match the last input dimension");
  TORCH_CHECK(!input.requires_grad() && !weight.requires_grad(),
              "Native RMSNorm requires frozen tensors");
  c10::cuda::CUDAGuard guard(input.device());
  const int width=input.size(-1),rows=input.numel()/width;
  if (Decode && ((width==128 && rows<=512) || ((width==4096 || width==5120) && rows<=3))) {
    auto output=twinquant_integer_host::empty_output(input.sizes(),input.options());
    auto stream=at::cuda::getCurrentCUDAStream(input.get_device());
    #define SELECT(T) do { if (width==128) launch_decode_rms<T,128>(input,weight,output,epsilon,stream); else if (width==4096) launch_decode_rms<T,4096>(input,weight,output,epsilon,stream); else launch_decode_rms<T,5120>(input,weight,output,epsilon,stream); } while(false)
    if (input.scalar_type()==at::kHalf) { SELECT(at::Half); } else { SELECT(at::BFloat16); }
    #undef SELECT
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
  }
  auto squared = twinquant_integer_host::empty_output(input.sizes(), input.options().dtype(at::kFloat));
  auto reduced_shape = input.sizes().vec();
  reduced_shape.back() = 1;
  auto variance = twinquant_integer_host::empty_output(reduced_shape, input.options().dtype(at::kFloat));
  auto output = twinquant_integer_host::empty_output(input.sizes(), input.options());
  auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  if (input.scalar_type() == at::kHalf)
    launch<at::Half>(input, weight, squared, variance, output, epsilon, stream);
  else launch<at::BFloat16>(input, weight, squared, variance, output, epsilon, stream);
  return output;
}

at::Tensor exact_rms_norm(const at::Tensor& input,const at::Tensor& weight,double epsilon) {
  return exact_rms_norm_impl<true>(input,weight,epsilon);
}
at::Tensor exact_rms_norm_original(const at::Tensor& input,const at::Tensor& weight,double epsilon) {
  return exact_rms_norm_impl<false>(input,weight,epsilon);
}

} // namespace

TORCH_LIBRARY(twinquant_norm, m) {
  m.def("exact_rms_norm(Tensor input, Tensor weight, float epsilon) -> Tensor");
  m.def("exact_rms_norm_original(Tensor input, Tensor weight, float epsilon) -> Tensor");
}
TORCH_LIBRARY_IMPL(twinquant_norm, CUDA, m) {
  m.impl("exact_rms_norm", exact_rms_norm);
  m.impl("exact_rms_norm_original", exact_rms_norm_original);
}
