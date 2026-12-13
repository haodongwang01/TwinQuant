#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "integer_outputs.h"
#include <limits>

namespace {
// PyTorch v2.10 ActivationSiluKernel.cu uses opmath float, then casts to
// scalar_t. The independent multiply also rounds to scalar_t before smoothing.
template<typename T> __device__ __forceinline__ float product(T gate,T up) {
  const float x=float(gate);
  const float activated=float(T(x/(1.f+::exp(-x))));
  return float(T(__fmul_rn(activated,float(up))));
}
template<typename T> __global__ void values_kernel(const T* gate,const T* up,T* out,int64_t count) {
  int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<count)out[i]=T(product(gate[i],up[i]));
}
template<typename T,int Bits,int GS> __global__ void quantize_kernel(
    const T* gate,const T* up,const float* smooth,unsigned char* output,half* scales,int m,int k,int groups) {
  const int lane=threadIdx.x&31;
  size_t index=size_t(blockIdx.x)*(blockDim.x/32)+threadIdx.x/32;
  if(index>=size_t(m)*groups)return;
  const int row=index/groups,group=index%groups;
  float v[GS/32],amax=0.f;
  #pragma unroll
  for(int sub=0;sub<GS/32;++sub){
    const int col=group*GS+sub*32+lane;
    float value=col<k?product(gate[size_t(row)*k+col],up[size_t(row)*k+col]):0.f;
    if(smooth && col<k)value=float(T(__fdiv_rn(value,smooth[col])));
    v[sub]=value;amax=fmaxf(amax,fabsf(value));
  }
  for(int offset=16;offset;offset/=2)amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,offset));
  const half hs=__float2half_rn(fmaxf(__fdiv_rn(amax,float((1<<(Bits-1))-1)),1.e-5f));
  if(lane==0)scales[index]=hs;
  #pragma unroll
  for(int sub=0;sub<GS/32;++sub){
    int q=__float2int_rn(__fdiv_rn(v[sub],__half2float(hs)));const int limit=1<<(Bits-1);
    q=max(-limit,min(limit-1,q));
    if constexpr(Bits==4){
      int next=__shfl_down_sync(0xffffffff,q,1);
      if(!(lane&1))output[index*(GS/2)+sub*16+lane/2]=(q&15)|((next&15)<<4);
    }else reinterpret_cast<signed char*>(output)[index*GS+sub*32+lane]=q;
  }
}
void validate(const at::Tensor& gate,const at::Tensor& up){
  TORCH_CHECK(gate.is_cuda() && up.device()==gate.device(),"Expected tensors on one CUDA device");
  TORCH_CHECK(gate.is_contiguous() && up.is_contiguous() && gate.dim()>=1 && gate.numel()>0,"Expected nonempty contiguous inputs");
  TORCH_CHECK(gate.sizes()==up.sizes() && gate.scalar_type()==up.scalar_type(),"Gate/up shapes and dtypes must match");
  TORCH_CHECK(!gate.is_neg() && !up.is_neg() && !gate.is_conj() && !up.is_conj(),"Materialized input values required");
  TORCH_CHECK(gate.scalar_type()==at::kHalf || gate.scalar_type()==at::kBFloat16 || gate.scalar_type()==at::kFloat,"Unsupported activation dtype");
  TORCH_CHECK(gate.size(-1)<=std::numeric_limits<int>::max()-64 && gate.numel()/gate.size(-1)<=std::numeric_limits<int>::max(),"Activation dimensions too large");
}
at::Tensor values(const at::Tensor& gate,const at::Tensor& up){
  validate(gate,up);c10::cuda::CUDAGuard guard(gate.device());
  auto out=twinquant_integer_host::empty_output(gate.sizes(),gate.options());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,gate.scalar_type(),"silu_multiply_values",[&]{
    values_kernel<scalar_t><<<(gate.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(gate.const_data_ptr<scalar_t>(),up.const_data_ptr<scalar_t>(),out.mutable_data_ptr<scalar_t>(),gate.numel());
  });C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
std::tuple<at::Tensor,at::Tensor> quantize(const at::Tensor& gate,const at::Tensor& up,const std::optional<at::Tensor>& smooth,int64_t bits,int64_t gs){
  validate(gate,up);TORCH_CHECK((bits==4 || bits==8) && (gs==32 || gs==64),"Unsupported quantization contract");
  c10::cuda::CUDAGuard guard(gate.device());int k=gate.size(-1),m=gate.numel()/k,g=(k+gs-1)/gs;
  const float* sp=nullptr;
  if(smooth.has_value()){
    TORCH_CHECK(smooth->device()==gate.device() && smooth->scalar_type()==at::kFloat && smooth->is_contiguous() && smooth->dim()==1 && smooth->numel()==k && !smooth->is_neg(),"Invalid smoothing vector");sp=smooth->const_data_ptr<float>();
  }
  auto q=twinquant_integer_host::empty_output({m,g*gs*bits/8},gate.options().dtype(bits==4?at::kByte:at::kChar));
  auto s=twinquant_integer_host::empty_output({m,g},gate.options().dtype(at::kHalf));
  auto stream=at::cuda::getCurrentCUDAStream();
    #define LAUNCH(B,G) quantize_kernel<scalar_t,B,G><<<(size_t(m)*g+7)/8,256,0,stream>>>(gate.const_data_ptr<scalar_t>(),up.const_data_ptr<scalar_t>(),sp,static_cast<unsigned char*>(q.mutable_data_ptr()),reinterpret_cast<half*>(s.mutable_data_ptr<at::Half>()),m,k,g)
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,gate.scalar_type(),"silu_multiply_quantize",[&]{
    if(gs==32){if(bits==4){LAUNCH(4,32);}else{LAUNCH(8,32);}}
    else{if(bits==4){LAUNCH(4,64);}else{LAUNCH(8,64);}}
  });
  #undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();return {q,s};
}
std::tuple<std::vector<at::Tensor>,std::vector<at::Tensor>> values_buffered(
 const at::Tensor& gate,const at::Tensor& up,std::vector<at::Tensor> buffers,bool prepare) {
 c10::cuda::CUDAGuard guard(gate.device());
 twinquant_integer_host::OutputBuffers scope(std::move(buffers),prepare,{gate,up});
 auto output=values(gate,up);return {{output},scope.finish()};
}
std::tuple<std::vector<at::Tensor>,std::vector<at::Tensor>> quantize_buffered(
 const at::Tensor& gate,const at::Tensor& up,const std::optional<at::Tensor>& smooth,
 int64_t bits,int64_t gs,std::vector<at::Tensor> buffers,bool prepare) {
 c10::cuda::CUDAGuard guard(gate.device());
 twinquant_integer_host::OutputBuffers scope(
     std::move(buffers),prepare,{gate,up,smooth.value_or(at::Tensor())});
 auto [q,s]=quantize(gate,up,smooth,bits,gs);
 return {{q,s},scope.finish()};
}

}
TORCH_LIBRARY(twinquant_activation,m){
  m.def("silu_multiply_quantize(Tensor gate, Tensor up, Tensor? smoothing, int bits, int group_size) -> (Tensor, Tensor)");
  m.def("silu_multiply_quantize_buffered(Tensor gate, Tensor up, Tensor? smoothing, int bits, int group_size, Tensor(z!)[] buffers, bool prepare) -> (Tensor(z)[], Tensor(z)[])");
  m.def("silu_multiply_values(Tensor gate, Tensor up) -> Tensor");
  m.def("silu_multiply_values_buffered(Tensor gate, Tensor up, Tensor(z!)[] buffers, bool prepare) -> (Tensor(z)[], Tensor(z)[])");
}
TORCH_LIBRARY_IMPL(twinquant_activation,CUDA,m){
  m.impl("silu_multiply_values_buffered",&values_buffered);
  m.impl("silu_multiply_quantize_buffered",&quantize_buffered);
  m.impl("silu_multiply_quantize",&quantize);m.impl("silu_multiply_values",&values);
}
