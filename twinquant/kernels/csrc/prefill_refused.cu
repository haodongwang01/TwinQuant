// G98: unchanged logical S4 groups, transient physical S8 main operands.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include "integer_outputs.h"
#include "integer_common.cuh"
#include <cute/tensor.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <limits>
#include <cuda.h>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>

namespace twinquant_prefill_refused {
using namespace twinquant_integer;
constexpr int64_t WorkspaceLimit = 512ll * 1024 * 1024;

__global__ void expand_pair(const unsigned char* x, const unsigned char* w,
                           unsigned char* result, size_t nx, size_t nw) {
  // One input byte -> two signed bytes, preserving all 16 nibble codes.
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nx + nw) return;
  unsigned v = i < nx ? x[i] : w[i - nx];
  unsigned lo = (v & 7u) + (v & 8u) * 31u;
  unsigned hi = ((v >> 4) & 7u) + ((v >> 4) & 8u) * 31u;
  reinterpret_cast<unsigned short*>(result)[i] = lo | (hi << 8);
}

template<int TN> struct alignas(1024) WgmmaStorage {
  int8_t codes[2][(64+TN)*128];
  half scales[2][64+TN][4];
  uint64_t barrier[2];
};

template<int Bits,int TN> __device__ __forceinline__ void wstage(
    WgmmaStorage<TN>& storage,int buffer,int first,
    const unsigned char* x,const half* xs,const unsigned char* w,const half* ws,
    int row,int col,int m,int n,int groups) {
  using namespace cute;
  using LA=decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<int8_t>{},Shape<_64,_128>{}));
  using LB=decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<int8_t>{},Shape<Int<TN>,_128>{}));
  auto ta=make_tensor(make_smem_ptr(storage.codes[buffer]),LA{});
  auto tb=make_tensor(make_smem_ptr(storage.codes[buffer]+64*128),LB{});
  for(int index=threadIdx.x;index<(64+TN)*8;index+=128) {
    int r=index/8,v=index%8;int gr=r<64?row+r:col+r-64;
    bool valid=gr<(r<64?m:n) && first*32+v*16<groups*32;
    auto source=r<64?x:w;
    if(valid)source+=(size_t(gr)*groups*32+first*32+v*16)*Bits/8;
    auto dest=r<64?&ta(r,v*16):&tb(r-64,v*16);
    if constexpr(Bits==8) {
      if((reinterpret_cast<uintptr_t>(source)&15)==0) copy_async<16>(dest,source,valid);
      else {
        #pragma unroll
        for(int p=0;p<4;++p)copy_async<4>(dest+4*p,source+4*p,valid);
      }
    } else {
      uint4 expanded=make_uint4(0,0,0,0);
      if(valid) {
        unsigned a=reinterpret_cast<const unsigned*>(source)[0];
        unsigned b=reinterpret_cast<const unsigned*>(source)[1];
        expanded=make_uint4(signed_bytes(a,0),signed_bytes(a,1),signed_bytes(b,0),signed_bytes(b,1));
      }
      *reinterpret_cast<uint4*>(dest)=expanded;
    }
  }
  if(threadIdx.x<64+TN) {
    int r=threadIdx.x,gr=r<64?row+r:col+r-64;
    bool valid=gr<(r<64?m:n);auto source=r<64?xs:ws;
    if(groups%4==0 && ((reinterpret_cast<uintptr_t>(xs)|reinterpret_cast<uintptr_t>(ws))&7)==0) {
      if(valid)source+=size_t(gr)*groups+first;
      copy_async<8>(&storage.scales[buffer][r][0],source,valid);
    } else {
      #pragma unroll
      for(int g=0;g<4;++g)storage.scales[buffer][r][g]=valid && first+g<groups?source[size_t(gr)*groups+first+g]:__float2half(0.f);
    }
  }
  asm volatile("cp.async.commit_group;");
}

template<int Bits,int TN,typename Acc> __device__ __forceinline__ void wgmma_dots(
    Acc& acc,WgmmaStorage<TN>& storage,const unsigned char* x,const half* xs,
    const unsigned char* w,const half* ws,int row,int col,int m,int n,int groups) {
  using namespace cute;
  using LA=decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<int8_t>{},Shape<_64,_128>{}));
  using LB=decltype(tile_to_shape(GMMA::Layout_K_SW32_Atom<int8_t>{},Shape<Int<TN>,_128>{}));
  using Op=std::conditional_t<TN==32,SM90_64x32x32_S32S8S8_SS_TN,SM90_64x64x32_S32S8S8_SS_TN>;
  auto mma=make_tiled_mma(Op{});auto thread_mma=mma.get_slice(threadIdx.x);
  auto coords=thread_mma.partition_C(make_identity_tensor(Shape<_64,Int<TN>>{}));
  wstage<Bits,TN>(storage,0,0,x,xs,w,ws,row,col,m,n,groups);
  for(int first=0,buffer=0;first<groups;first+=4,buffer^=1) {
    bool more=first+4<groups;
    if(more)wstage<Bits,TN>(storage,buffer^1,first+4,x,xs,w,ws,row,col,m,n,groups);
    if(more){asm volatile("cp.async.wait_group 1;");}
    else {asm volatile("cp.async.wait_group 0;");}
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    auto sa=make_tensor(make_smem_ptr(storage.codes[buffer]),LA{});
    auto sb=make_tensor(make_smem_ptr(storage.codes[buffer]+64*128),LB{});
    auto fa=thread_mma.partition_fragment_A(sa);auto fb=thread_mma.partition_fragment_B(sb);
    #pragma unroll
    for(int k=0;k<4;k+=2) {
      auto d0=make_fragment_like<int32_t>(coords),d1=make_fragment_like<int32_t>(coords);
      clear(d0);clear(d1);
      warpgroup_fence_operand(d0);warpgroup_fence_operand(d1);warpgroup_arrive();
      gemm(mma,fa(_,_,k),fb(_,_,k),d0);
      gemm(mma,fa(_,_,k+1),fb(_,_,k+1),d1);
      warpgroup_commit_batch();warpgroup_wait<0>();
      warpgroup_fence_operand(d0);warpgroup_fence_operand(d1);
      #pragma unroll
      for(int i=0;i<size(acc);++i) {
        auto xy=coords(i);int r=get<0>(xy),c=64+get<1>(xy);
        if(first+k<groups)acc(i)=__fmaf_rn(float(d0(i)),__fmul_rn(__half2float(storage.scales[buffer][r][k]),__half2float(storage.scales[buffer][c][k])),acc(i));
        if(first+k+1<groups)acc(i)=__fmaf_rn(float(d1(i)),__fmul_rn(__half2float(storage.scales[buffer][r][k+1]),__half2float(storage.scales[buffer][c][k+1])),acc(i));
      }
    }
    __syncthreads();
  }
}


template<int TN> __device__ __forceinline__ void tstage(
    WgmmaStorage<TN>& storage,int buffer,int first,
    const CUtensorMap& x,const half* xs,const CUtensorMap& w,const half* ws,
    int row,int col,int m,int n,int groups) {
  using namespace cute;
  if(threadIdx.x==0) {
    set_barrier_transaction_bytes(storage.barrier[buffer],(64+TN)*128);
    constexpr auto hint=uint64_t(TMA::CacheHintSm90::EVICT_NORMAL);
    SM90_TMA_LOAD_2D::copy(&x,&storage.barrier[buffer],hint,storage.codes[buffer],first*32,row);
    SM90_TMA_LOAD_2D::copy(&w,&storage.barrier[buffer],hint,storage.codes[buffer]+64*128,first*32,col);
  }
  if(threadIdx.x<64+TN) {
    int r=threadIdx.x,gr=r<64?row+r:col+r-64;
    bool valid=gr<(r<64?m:n);auto source=r<64?xs:ws;
    if(groups%4==0 && ((reinterpret_cast<uintptr_t>(xs)|reinterpret_cast<uintptr_t>(ws))&7)==0) {
      if(valid)source+=size_t(gr)*groups+first;
      copy_async<8>(&storage.scales[buffer][r][0],source,valid);
    } else {
      #pragma unroll
      for(int g=0;g<4;++g)storage.scales[buffer][r][g]=valid && first+g<groups?source[size_t(gr)*groups+first+g]:__float2half(0.f);
    }
  }
  asm volatile("cp.async.commit_group;");
}


template<int K,int TN,typename Acc,typename Dot,typename Coord>
__device__ __forceinline__ void scale_group(Acc& acc,const Dot& dot,const Coord& coords,
    WgmmaStorage<TN>& storage,int buffer,int first,int groups) {
  using namespace cute;
  if(first+K<groups) {
    #pragma unroll
    for(int i=0;i<size(acc);++i) {
      auto xy=coords(i);int r=get<0>(xy),c=64+get<1>(xy);
      float factor=__fmul_rn(__half2float(storage.scales[buffer][r][K]),__half2float(storage.scales[buffer][c][K]));
      acc(i)=__fmaf_rn(float(dot(i)),factor,acc(i));
    }
  }
}

template<int TN,typename Acc> __device__ __forceinline__ void tma_dots(
    Acc& acc,WgmmaStorage<TN>& storage,const CUtensorMap& x,const half* xs,
    const CUtensorMap& w,const half* ws,int row,int col,int m,int n,int groups) {
  using namespace cute;
  using LA=decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<int8_t>{},Shape<_64,_128>{}));
  using LB=decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<int8_t>{},Shape<Int<TN>,_128>{}));
  using Op=std::conditional_t<TN==32,SM90_64x32x32_S32S8S8_SS_TN,SM90_64x64x32_S32S8S8_SS_TN>;
  auto mma=make_tiled_mma(Op{});auto thread_mma=mma.get_slice(threadIdx.x);
  auto coords=thread_mma.partition_C(make_identity_tensor(Shape<_64,Int<TN>>{}));
  tstage<TN>(storage,0,0,x,xs,w,ws,row,col,m,n,groups);
  for(int first=0,buffer=0;first<groups;first+=4,buffer^=1) {
    bool more=first+4<groups;
    if(more)tstage<TN>(storage,buffer^1,first+4,x,xs,w,ws,row,col,m,n,groups);
    if(more){asm volatile("cp.async.wait_group 1;");}
    else {asm volatile("cp.async.wait_group 0;");}
    wait_barrier(storage.barrier[buffer],(first/8)&1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    auto sa=make_tensor(make_smem_ptr(storage.codes[buffer]),LA{});
    auto sb=make_tensor(make_smem_ptr(storage.codes[buffer]+64*128),LB{});
    auto fa=thread_mma.partition_fragment_A(sa);auto fb=thread_mma.partition_fragment_B(sb);
    auto d0=make_fragment_like<int32_t>(coords),d1=make_fragment_like<int32_t>(coords);
    clear(d0);clear(d1);warpgroup_fence_operand(d0);warpgroup_fence_operand(d1);warpgroup_arrive();
    gemm(mma,fa(_,_,0),fb(_,_,0),d0);warpgroup_commit_batch();
    gemm(mma,fa(_,_,1),fb(_,_,1),d1);warpgroup_commit_batch();
    warpgroup_wait<1>();warpgroup_fence_operand(d0);
    scale_group<0,TN>(acc,d0,coords,storage,buffer,first,groups);
    clear(d0);warpgroup_fence_operand(d0);warpgroup_arrive();
    gemm(mma,fa(_,_,2),fb(_,_,2),d0);warpgroup_commit_batch();
    warpgroup_wait<1>();warpgroup_fence_operand(d1);
    scale_group<1,TN>(acc,d1,coords,storage,buffer,first,groups);
    clear(d1);warpgroup_fence_operand(d1);warpgroup_arrive();
    gemm(mma,fa(_,_,3),fb(_,_,3),d1);warpgroup_commit_batch();
    warpgroup_wait<1>();warpgroup_fence_operand(d0);
    scale_group<2,TN>(acc,d0,coords,storage,buffer,first,groups);
    warpgroup_wait<0>();warpgroup_fence_operand(d1);
    scale_group<3,TN>(acc,d1,coords,storage,buffer,first,groups);
    __syncthreads();
  }
}

template<typename T,int TM,int TN,int Stages,int Bits> __global__ void fallback_gemm(
    const unsigned char* x,const half* xs,const unsigned char* w,const half* ws,
    const unsigned char* h,const half* hs,const unsigned char* a,const half* as,
    const float* bias,T* output,int m,int n,int groups,int rank_groups,bool native) {
  using namespace cute;
  using Op=std::conditional_t<TN==32,SM90_64x32x32_S32S8S8_SS_TN,SM90_64x64x32_S32S8S8_SS_TN>;
  auto mma=make_tiled_mma(Op{});auto slice=mma.get_slice(threadIdx.x);
  auto coords=slice.partition_C(make_identity_tensor(Shape<_64,Int<TN>>{}));
  auto acc=make_fragment_like<float>(coords),low=make_fragment_like<float>(coords);clear(acc);clear(low);
  extern __shared__ __align__(1024) unsigned char shared_storage[];
  auto& storage=*reinterpret_cast<WgmmaStorage<TN>*>(shared_storage);
  int row=blockIdx.y*64,col=blockIdx.x*TN;
  wgmma_dots<8,TN>(acc,storage,x,xs,w,ws,row,col,m,n,groups);
  wgmma_dots<Bits,TN>(low,storage,h,hs,a,as,row,col,m,n,rank_groups);
  #pragma unroll
  for(int i=0;i<size(acc);++i) {
    auto xy=coords(i);int r=row+get<0>(xy),c=col+get<1>(xy);
    if(r<m && c<n) {
      float value=acc(i);
      if(native) {
        float l=float(T(__half2float(__float2half_rn(low(i)))));
        value=__fadd_rn(float(T(value)),l);value=float(T(value));
      } else value=__fadd_rn(low(i),value);
      if(bias)value=__fadd_rn(value,native?float(T(bias[c])):bias[c]);
      output[size_t(r)*n+c]=T(value);
    }
  }
}

template<typename T,int TM,int TN,int Stages,int Bits> __global__ void expanded_gemm(
    const unsigned char* x,const half* xs,const unsigned char* w,const half* ws,
    const unsigned char* h,const half* hs,const unsigned char* a,const half* as,
    const float* bias,T* output,int m,int n,int groups,int rank_groups,bool native,const __grid_constant__ CUtensorMap xmap,const __grid_constant__ CUtensorMap wmap) {
  using namespace cute;
  using Op=std::conditional_t<TN==32,SM90_64x32x32_S32S8S8_SS_TN,SM90_64x64x32_S32S8S8_SS_TN>;
  auto mma=make_tiled_mma(Op{});auto slice=mma.get_slice(threadIdx.x);
  auto coords=slice.partition_C(make_identity_tensor(Shape<_64,Int<TN>>{}));
  auto acc=make_fragment_like<float>(coords);clear(acc);
  extern __shared__ __align__(1024) unsigned char shared_storage[];
  auto& storage=*reinterpret_cast<WgmmaStorage<TN>*>(shared_storage);
  int row=blockIdx.y*64,col=blockIdx.x*TN;
  if(threadIdx.x==0) {
    initialize_barrier(storage.barrier[0]);initialize_barrier(storage.barrier[1]);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  tma_dots<TN>(acc,storage,xmap,xs,wmap,ws,row,col,m,n,groups);
  constexpr int NI=TN/8;
  float low[NI][4]={};
  twinquant_integer::dots<Bits,NI>(low,h,hs,a,as,row+(threadIdx.x/32)*16,col,m,n,rank_groups);
  #pragma unroll
  for(int i=0;i<size(acc);++i) {
    auto xy=coords(i);int r=row+get<0>(xy),c=col+get<1>(xy);
    if(r<m && c<n) {
      float value=acc(i);
      if(native) {
        float l=float(T(__half2float(__float2half_rn(low[i/4][i%4]))));
        value=__fadd_rn(float(T(value)),l);value=float(T(value));
      } else value=__fadd_rn(low[i/4][i%4],value);
      if(bias)value=__fadd_rn(value,native?float(T(bias[c])):bias[c]);
      output[size_t(r)*n+c]=T(value);
    }
  }
}

template<typename T,int TM,int TN,int Stages,int Bits> __global__ void main_gemm(
    const unsigned char* x,const half* xs,const unsigned char* w,const half* ws,
    const unsigned char* h,const half* hs,const unsigned char* a,const half* as,
    const float* bias,T* output,int m,int n,int groups,int rank_groups,bool native,const __grid_constant__ CUtensorMap xmap,const __grid_constant__ CUtensorMap wmap) {
  using namespace cute;
  using Op=std::conditional_t<TN==32,SM90_64x32x32_S32S8S8_SS_TN,SM90_64x64x32_S32S8S8_SS_TN>;
  auto mma=make_tiled_mma(Op{});auto slice=mma.get_slice(threadIdx.x);
  auto coords=slice.partition_C(make_identity_tensor(Shape<_64,Int<TN>>{}));
  auto acc=make_fragment_like<float>(coords);clear(acc);
  extern __shared__ __align__(1024) unsigned char shared_storage[];
  auto& storage=*reinterpret_cast<WgmmaStorage<TN>*>(shared_storage);
  int row=blockIdx.y*64,col=blockIdx.x*TN;
  if(threadIdx.x==0) {
    initialize_barrier(storage.barrier[0]);initialize_barrier(storage.barrier[1]);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  tma_dots<TN>(acc,storage,xmap,xs,wmap,ws,row,col,m,n,groups);
  #pragma unroll
  for(int i=0;i<size(acc);++i) {
    auto xy=coords(i);int r=row+get<0>(xy),c=col+get<1>(xy);
    if(r<m && c<n) {
      float value=acc(i);
      output[size_t(r)*n+c]=T(value);
    }
  }
}


template<typename T,int Bits> __global__ void add_lowrank(
    const unsigned char* h,const half* hs,const unsigned char* a,const half* as,
    const float* bias,T* output,int m,int n,int rank_groups) {
  constexpr int NI=4;
  int warp=threadIdx.x/32,lane=threadIdx.x&31;
  int row=blockIdx.y*32+(warp/2)*16,col=blockIdx.x*64+(warp%2)*32;
  float low[NI][4]={};
  dots<Bits,NI>(low,h,hs,a,as,row,col,m,n,rank_groups);
  #pragma unroll
  for(int ni=0;ni<NI;++ni) {
    #pragma unroll
    for(int i=0;i<4;++i) {
      int r=row+(lane>>2)+(i/2)*8,c=col+ni*8+(lane&3)*2+i%2;
      if(r<m && c<n) {
        auto index=size_t(r)*n+c;
        float l=float(T(__half2float(__float2half_rn(low[ni][i]))));
        float value=float(T(__fadd_rn(float(output[index]),l)));
        if(bias)value=__fadd_rn(value,float(T(bias[c])));
        output[index]=T(value);
      }
    }
  }
}

void check(const at::Tensor& t, const at::Tensor& x, at::ScalarType dtype) {
  TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous(),
              "Expected contiguous operands on the same CUDA device");
  TORCH_CHECK(t.scalar_type() == dtype && !t.is_neg() && !t.is_conj(),
              "Unexpected operand dtype or lazy value bit");
}
void matrix(const at::Tensor& t,const at::Tensor& x,at::ScalarType dtype,int64_t rows,int64_t cols) {
  check(t,x,dtype);
  if(dtype==at::kByte || dtype==at::kChar) TORCH_CHECK((reinterpret_cast<uintptr_t>(t.const_data_ptr())&3)==0,"Packed code storage requires four-byte alignment");
  TORCH_CHECK(t.dim()==2 && t.size(0)==rows && t.size(1)==cols,"Wrong matrix shape");
}
const unsigned char* bytes(const at::Tensor& x) { return reinterpret_cast<const unsigned char*>(x.const_data_ptr()); }
const half* halves(const at::Tensor& x) { return reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()); }

at::Tensor expand(const at::Tensor& x,const at::Tensor& w) {
  check(x,x,at::kByte);check(w,x,at::kByte);
  TORCH_CHECK(x.numel()+w.numel()<=WorkspaceLimit/2,"INT8 workspace exceeds 512 MiB");
  c10::cuda::CUDAGuard guard(x.device());
  auto out=twinquant_integer_host::empty_output({2*(x.numel()+w.numel())},x.options().dtype(at::kChar));
  if(out.numel()) expand_pair<<<(x.numel()+w.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
    bytes(x),bytes(w),reinterpret_cast<unsigned char*>(out.mutable_data_ptr<int8_t>()),x.numel(),w.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}


void encode(CUtensorMap* map,const unsigned char* address,int rows,int columns,int tile_rows) {
  cuuint64_t dims[2]={cuuint64_t(columns),cuuint64_t(rows)},strides[1]={cuuint64_t(columns)};
  cuuint32_t box[2]={128,cuuint32_t(tile_rows)},steps[2]={1,1};
  auto status=cuTensorMapEncodeTiled(map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<unsigned char*>(address),
      dims,strides,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  const char* error=nullptr;if(status!=CUDA_SUCCESS)cuGetErrorString(status,&error);
  TORCH_CHECK(status==CUDA_SUCCESS,"TMA descriptor encoding failed: ",error?error:"unknown");
}

template<typename T,int TM,int TN,int Stages,int Bits> void launch(const at::Tensor& scratch,const at::Tensor& x,
    const at::Tensor& xs,const at::Tensor& h,const at::Tensor& hs,const at::Tensor& e,
    const at::Tensor& es,const at::Tensor& a,const at::Tensor& as,
    const std::optional<at::Tensor>& bias,at::Tensor& out,int groups,int rank_groups,bool native) {
  auto p=Bits==4 ? bytes(scratch) : bytes(x);
  auto w=Bits==4 ? p+2*x.numel() : bytes(e);
  constexpr size_t shared_bytes=sizeof(WgmmaStorage<TN>);
  auto stream=at::cuda::getCurrentCUDAStream();auto grid=dim3((e.size(0)+TN-1)/TN,(x.size(0)+TM-1)/TM);
  #define ARGUMENTS p,halves(xs),w,halves(es),bytes(h),halves(hs),bytes(a),halves(as),bias.has_value()?bias->const_data_ptr<float>():nullptr,out.mutable_data_ptr<T>(),x.size(0),e.size(0),groups,rank_groups,native
  if((reinterpret_cast<uintptr_t>(p)|reinterpret_cast<uintptr_t>(w))&15) {
    fallback_gemm<T,TM,TN,Stages,Bits><<<grid,128,shared_bytes,stream>>>(ARGUMENTS);
  } else {
    alignas(64) CUtensorMap xmap{},wmap{};
    encode(&xmap,p,x.size(0),groups*32,64);encode(&wmap,w,e.size(0),groups*32,TN);
    expanded_gemm<T,TM,TN,Stages,Bits><<<grid,128,shared_bytes,stream>>>(ARGUMENTS,xmap,wmap);
  }
  #undef ARGUMENTS
}

at::Tensor fused_output(const at::Tensor& x,const at::Tensor& xs,const at::Tensor& h,const at::Tensor& hs,
    const at::Tensor& e,const at::Tensor& es,const at::Tensor& a,const at::Tensor& as,
    const std::optional<at::Tensor>& bias,int64_t n,int64_t k,int64_t rank,int64_t dtype,bool native,int64_t tm,int64_t tn,int64_t stages,int64_t bits) {
  TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.size(0)>0 && x.size(0)<=65535*32ll,"Invalid CUDA input rows");
  TORCH_CHECK(n>0 && n<=std::numeric_limits<int>::max()-63 && k>0 && k<=std::numeric_limits<int>::max()-31
      && rank>0 && rank<=std::numeric_limits<int>::max()-31,"Invalid dimensions");
  TORCH_CHECK(dtype>=0 && dtype<=2 && tm==64,"Unsupported output dtype or tile");
  TORCH_CHECK((tn==64 || (tn==32 && tm==64)) && stages==2 && (bits==4 || bits==8),"Unsupported geometry or logical bits");
  const auto* props=at::cuda::getDeviceProperties(x.get_device());
  TORCH_CHECK(props->major==9 && props->minor==0,"Expanded prefill requires SM90");
  int64_t m=x.size(0),groups=(k+31)/32,rg=(rank+31)/32;
  auto storage=bits==4 ? at::kByte : at::kChar;
  matrix(x,x,storage,m,groups*4*bits);matrix(e,x,storage,n,groups*4*bits);
  matrix(xs,x,at::kHalf,m,groups);matrix(es,x,at::kHalf,n,groups);
  matrix(h,x,storage,m,rg*4*bits);matrix(a,x,storage,n,rg*4*bits);
  matrix(hs,x,at::kHalf,m,rg);matrix(as,x,at::kHalf,n,rg);
  if(bias.has_value()){check(*bias,x,at::kFloat);TORCH_CHECK(bias->dim()==1 && bias->numel()==n,"Wrong bias shape");}
  c10::cuda::CUDAGuard guard(x.device());
  auto scratch=bits==4 ? expand(x,e) : at::Tensor();
  auto out=twinquant_integer_host::empty_output({m,n},x.options().dtype(dtype==0?at::kFloat:dtype==1?at::kHalf:at::kBFloat16));
  #define RUN(T,TM,TN,S,B) launch<T,TM,TN,S,B>(scratch,x,xs,h,hs,e,es,a,as,bias,out,groups,rg,native)
  #define GEOM(T,S,B) if(tn==32){RUN(T,64,32,S,B);}else{RUN(T,64,64,S,B);}
  #define STAGE(T,B) GEOM(T,2,B)
  #define TYPE(T) if(bits==4){STAGE(T,4);}else{STAGE(T,8);}
  if(dtype==0){TYPE(float);}else if(dtype==1){TYPE(at::Half);}else{TYPE(at::BFloat16);}
  #undef TYPE
  #undef STAGE
  #undef GEOM
  #undef RUN
  C10_CUDA_KERNEL_LAUNCH_CHECK();return out;
}
}
TORCH_LIBRARY(twinquant_prefill_refused,m) {
  m.def("expand(Tensor x, Tensor w) -> Tensor");
  m.def("fused_output(Tensor x, Tensor xs, Tensor h, Tensor hs, Tensor e, Tensor es, Tensor a, Tensor a_scales, Tensor? bias, int n, int k, int rank, int dtype, bool native, int tile_m, int tile_n, int stages, int bits) -> Tensor");
}
TORCH_LIBRARY_IMPL(twinquant_prefill_refused,CUDA,m) {
  m.impl("expand",twinquant_prefill_refused::expand);
  m.impl("fused_output",twinquant_prefill_refused::fused_output);
}
