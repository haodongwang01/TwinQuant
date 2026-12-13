#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <limits>
#include "integer_outputs.h"
#include "integer_common.cuh"
#include "tiny_decode.cuh"
#include "cooperative_direct.cuh"

namespace {
template<int GS> using Ops = twinquant_integer_core::Ops<GS>;

struct Branch {
  const unsigned char *h,*e,*a;
  const half *hs,*es,*as;
  const float* bias;
};

template<class T,int GS,bool Cooperative,int Lanes,int Chunks>
__device__ __forceinline__ T projection(const unsigned char* x,const half* xs,
    Branch branch,int row,int col,int m,int n,int groups,bool native) {
  constexpr int RankGroups=64/GS;
  float value,low;
  if constexpr (Cooperative) {
    value=twinquant_cooperative_direct::dots<4,GS,Ops<GS>,Lanes,Chunks>(
        x,xs,branch.e,branch.es,row,col,m,n,groups);
    low=twinquant_cooperative_direct::dots<4,GS,Ops<GS>,Lanes,1>(
        branch.h,branch.hs,branch.a,branch.as,row,col,m,n,RankGroups);
  } else {
    value=twinquant_tiny_decode::prefetched_dots<4,GS,Ops<GS>,16,8>(
        x,xs,branch.e,branch.es,row,col,m,n,groups);
    low=twinquant_tiny_decode::dots<4,GS,Ops<GS>>(
        branch.h,branch.hs,branch.a,branch.as,row,col,m,n,RankGroups);
  }
  // Both projection epilogues round independently, exactly as fused_output.
  if (threadIdx.x%Lanes || col>=n) return T(0.f);
  if (native) {
    const float l=float(T(__half2float(__float2half_rn(low))));
    value=__fadd_rn(float(T(value)),l);value=float(T(value));
  } else value=__fadd_rn(low,value);
  if (branch.bias)value=__fadd_rn(value,native ? float(T(branch.bias[col])):branch.bias[col]);
  return T(value);
}


struct Destination { Branch branch; void* output; int width; };
struct Descriptors { Destination values[3]; int block_start[4]; };

template<class T,int GS>
__global__ void joint_output(const unsigned char* x,const half* xs,
    Descriptors descriptors,int m,int groups,bool native) {
  constexpr int Lanes=GS/8,Columns=64/Lanes;
  int row=int(blockIdx.y),bx=int(blockIdx.x);
  if (m>1 && gridDim.y==unsigned(m)) {
    const int linear=int(blockIdx.x)+int(gridDim.x)*int(blockIdx.y);
    row=linear%m;
    bx=linear/m;
  }
  const int z=(bx>=descriptors.block_start[2]) ? 2 : ((bx>=descriptors.block_start[1]) ? 1 : 0);
  const int local_bx=bx-descriptors.block_start[z];
  const Destination item=descriptors.values[z];
  if(local_bx*Columns>=item.width)return;
  const int col=local_bx*Columns+threadIdx.x/Lanes;
  const T value=projection<T,GS,false,Lanes,16>(x,xs,item.branch,row,col,m,item.width,groups,native);
  if(threadIdx.x%Lanes==0 && col<item.width)
    static_cast<T*>(item.output)[size_t(row)*item.width+col]=value;
}
const unsigned char* bytes(const at::Tensor& x) {
  return static_cast<const unsigned char*>(x.const_data_ptr());
}
const half* halves(const at::Tensor& x) {
  return reinterpret_cast<const half*>(x.const_data_ptr<at::Half>());
}
void pair(const at::Tensor& q,const at::Tensor& s,const at::Tensor& base,int rows,int groups,int gs) {
  TORCH_CHECK(q.device()==base.device() && s.device()==base.device() && q.is_contiguous() && s.is_contiguous(),
      "QKV tensors must be contiguous on one CUDA device");
  TORCH_CHECK(!q.is_neg() && !q.is_conj() && !s.is_neg() && !s.is_conj(),"Materialized QKV tensors required");
  TORCH_CHECK(q.scalar_type()==at::kByte && q.sizes()==at::IntArrayRef({rows,groups*gs/2}),"Invalid QKV INT4 layout");
  TORCH_CHECK(s.scalar_type()==at::kHalf && s.sizes()==at::IntArrayRef({rows,groups}),"Invalid QKV FP16 scales");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q.const_data_ptr())&3)==0,"QKV codes require four-byte alignment");
}
const float* bias_pointer(const std::optional<at::Tensor>& value,const at::Tensor& base,int n) {
  if (!value.has_value())return nullptr;
  TORCH_CHECK(value->device()==base.device() && value->scalar_type()==at::kFloat && value->is_contiguous()
      && value->sizes()==at::IntArrayRef({n}) && !value->is_neg() && !value->is_conj(),"Invalid QKV bias");
  return value->const_data_ptr<float>();
}


template<class T,int GS,int Chunks=8>
__global__ void joint_output_coop(const unsigned char* x,const half* xs,
    Descriptors descriptors,int m,int groups,bool native) {
  constexpr int Lanes=8,Columns=64/Lanes;
  int row=int(blockIdx.y),bx=int(blockIdx.x);
  if (m>1 && gridDim.y==unsigned(m)) {
    const int linear=int(blockIdx.x)+int(gridDim.x)*int(blockIdx.y);
    row=linear%m;
    bx=linear/m;
  }
  const int z=(bx>=descriptors.block_start[2]) ? 2 : ((bx>=descriptors.block_start[1]) ? 1 : 0);
  const int local_bx=bx-descriptors.block_start[z];
  const Destination item=descriptors.values[z];
  if(local_bx*Columns>=item.width)return;
  const int col=local_bx*Columns+threadIdx.x/Lanes;
  const T value=projection<T,GS,true,Lanes,Chunks>(x,xs,item.branch,row,col,m,item.width,groups,native);
  if(threadIdx.x%Lanes==0 && col<item.width)
    static_cast<T*>(item.output)[size_t(row)*item.width+col]=value;
}

template<class T,int GS>
void launch_qkv(const at::Tensor& x,const at::Tensor& xs,Descriptors descriptors,
                int /*max_width*/,int groups,bool native) {
  if constexpr (GS==32) {
    if (x.size(0)<=4 && groups>=32) {
      constexpr int CoopCols=64/8;
      descriptors.block_start[0]=0;
      for(int i=0;i<3;++i)
        descriptors.block_start[i+1]=descriptors.block_start[i]+(descriptors.values[i].width+CoopCols-1)/CoopCols;
      if (x.size(0)<=2) {
        joint_output_coop<T,GS,8><<<dim3(descriptors.block_start[3],x.size(0),1),64,0,at::cuda::getCurrentCUDAStream()>>>(
            bytes(x),halves(xs),descriptors,x.size(0),groups,native);
      } else {
        joint_output_coop<T,GS,4><<<dim3(descriptors.block_start[3],x.size(0),1),64,0,at::cuda::getCurrentCUDAStream()>>>(
            bytes(x),halves(xs),descriptors,x.size(0),groups,native);
      }
      return;
    }
  } else if constexpr (GS==64) {
    if (x.size(0)<=4 && groups>=32) {
      constexpr int CoopCols=64/8;
      descriptors.block_start[0]=0;
      for(int i=0;i<3;++i)
        descriptors.block_start[i+1]=descriptors.block_start[i]+(descriptors.values[i].width+CoopCols-1)/CoopCols;
      if (x.size(0)<=2) {
        joint_output_coop<T,GS,4><<<dim3(descriptors.block_start[3],x.size(0),1),64,0,at::cuda::getCurrentCUDAStream()>>>(
            bytes(x),halves(xs),descriptors,x.size(0),groups,native);
      } else {
        joint_output_coop<T,GS,2><<<dim3(descriptors.block_start[3],x.size(0),1),64,0,at::cuda::getCurrentCUDAStream()>>>(
            bytes(x),halves(xs),descriptors,x.size(0),groups,native);
      }
      return;
    }
  }
  constexpr int Columns=64/(GS/8);
  descriptors.block_start[0]=0;
  for(int i=0;i<3;++i)
    descriptors.block_start[i+1]=descriptors.block_start[i]+(descriptors.values[i].width+Columns-1)/Columns;
  joint_output<T,GS><<<dim3(descriptors.block_start[3],x.size(0),1),64,0,at::cuda::getCurrentCUDAStream()>>>(
      bytes(x),halves(xs),descriptors,x.size(0),groups,native);
}

std::vector<at::Tensor> values(const at::Tensor& x,const at::Tensor& xs,
    const c10::List<at::Tensor>& operands,const c10::List<std::optional<at::Tensor>>& biases,
    int64_t k,int64_t gs,int64_t type,bool native) {
  TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.size(0)>=1 && x.size(0)<=32,"Joint QKV requires CUDA M1..32");
  TORCH_CHECK((gs==32 || gs==64) && (type==1 || type==2),"Invalid QKV group/dtype");
  TORCH_CHECK(k>0 && k<=std::numeric_limits<int>::max()-64,"Invalid QKV input width");
  TORCH_CHECK(operands.size()==18 && biases.size()==3,"Expected three original QKV branches");
  c10::cuda::CUDAGuard guard(x.device());
  const int m=x.size(0),groups=(k+gs-1)/gs,rank_groups=64/gs;
  pair(x,xs,x,m,groups,gs);
  Descriptors descriptors;std::vector<at::Tensor> outputs;int max_width=0;
  for(int i=0;i<3;++i) {
    const at::Tensor h=operands.get(i*6),hs=operands.get(i*6+1),e=operands.get(i*6+2),
      es=operands.get(i*6+3),a=operands.get(i*6+4),as=operands.get(i*6+5);
    TORCH_CHECK(e.dim()==2 && e.size(0)>0 && e.size(0)<=std::numeric_limits<int>::max()-64,"Invalid QKV branch width");
    const int n=e.size(0);max_width=std::max(n,max_width);
    pair(h,hs,x,m,rank_groups,gs);pair(e,es,x,n,groups,gs);pair(a,as,x,n,rank_groups,gs);
    outputs.push_back(twinquant_integer_host::empty_output({m,n},x.options().dtype(type==1?at::kHalf:at::kBFloat16)));
    descriptors.values[i]={{bytes(h),bytes(e),bytes(a),halves(hs),halves(es),halves(as),bias_pointer(biases.get(i),x,n)},
                           outputs.back().mutable_data_ptr(),n};
  }
  if(type==1) {
    if(gs==32)launch_qkv<at::Half,32>(x,xs,descriptors,max_width,groups,native);
    else launch_qkv<at::Half,64>(x,xs,descriptors,max_width,groups,native);
  } else {
    if(gs==32)launch_qkv<at::BFloat16,32>(x,xs,descriptors,max_width,groups,native);
    else launch_qkv<at::BFloat16,64>(x,xs,descriptors,max_width,groups,native);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();return outputs;
}
std::tuple<std::vector<at::Tensor>,std::vector<at::Tensor>> values_buffered(
 const at::Tensor& x,const at::Tensor& xs,const c10::List<at::Tensor>& operands,
 const c10::List<std::optional<at::Tensor>>& biases,int64_t k,int64_t gs,int64_t type,bool native,
 std::vector<at::Tensor> buffers,bool prepare) {
 c10::cuda::CUDAGuard guard(x.device());
 std::vector<at::Tensor> inputs={x,xs};
 for(const auto& value:operands)inputs.push_back(value);
 for(const auto& value:biases)inputs.push_back(std::optional<at::Tensor>(value).value_or(at::Tensor()));
 twinquant_integer_host::OutputBuffers scope(std::move(buffers),prepare,std::move(inputs));
 auto output=values(x,xs,operands,biases,k,gs,type,native);
 return {output,scope.finish()};
}

}
TORCH_LIBRARY(twinquant_qkv,m) {
  m.def("values(Tensor x, Tensor xs, Tensor[] operands, Tensor?[] biases, int k, int gs, int dtype, bool native) -> Tensor[]");
  m.def("values_buffered(Tensor x, Tensor xs, Tensor[] operands, Tensor?[] biases, int k, int gs, int dtype, bool native, Tensor(z!)[] buffers, bool prepare) -> (Tensor(z)[], Tensor(z)[])");
}
TORCH_LIBRARY_IMPL(twinquant_qkv,CUDA,m) {m.impl("values_buffered",&values_buffered);m.impl("values",&values);}
