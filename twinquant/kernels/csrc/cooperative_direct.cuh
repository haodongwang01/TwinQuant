#pragma once

namespace twinquant_cooperative_direct {

__device__ __forceinline__ uint4 load_vector(const unsigned char* source,bool valid) {
  uint4 value=make_uint4(0,0,0,0);
  if (valid) {
    if ((reinterpret_cast<uintptr_t>(source)&15)==0) {
      asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(value.x),"=r"(value.y),"=r"(value.z),"=r"(value.w):"l"(source));
    } else {
      const unsigned* words=reinterpret_cast<const unsigned*>(source);
      value=make_uint4(words[0],words[1],words[2],words[3]);
    }
  }
  return value;
}

// A lane computes a complete integer group. Adjacent lanes own adjacent groups
// of the same output, so packed vectors and FP16 scale reads are coalesced.
// Broadcast group results in the original increasing order; no FP32 reassociation.
template<int Bits,int GS,typename Ops,int Lanes,int Chunks>
__device__ __forceinline__ float dots(
    const unsigned char* x,const half* xs,const unsigned char* w,const half* ws,
    int row,int col,int m,int n,int groups) {
  constexpr int Bytes=GS*Bits/8,Vectors=Bytes/16;
  constexpr int StepChunks=(Chunks*Vectors>8) ? (8/Vectors) : Chunks;
  static_assert(StepChunks>=1,"Invalid cooperative chunk step");
  const int lane=threadIdx.x%Lanes;
  float value=0.f;
  for (int first=0;first<groups;first+=Lanes*StepChunks) {
    uint4 xv[StepChunks][Vectors],wv[StepChunks][Vectors];float factors[StepChunks];
    #pragma unroll
    for (int chunk=0;chunk<StepChunks;++chunk) {
      const int group=first+chunk*Lanes+lane;
      const bool xvalid=row<m && group<groups,wvalid=col<n && group<groups;
      #pragma unroll
      for (int vector=0;vector<Vectors;++vector) {
        const size_t xo=xvalid ? (size_t(row)*groups+group)*Bytes+vector*16 : 0;
        const size_t wo=wvalid ? (size_t(col)*groups+group)*Bytes+vector*16 : 0;
        xv[chunk][vector]=load_vector(x+xo,xvalid);wv[chunk][vector]=load_vector(w+wo,wvalid);
      }
      factors[chunk]=xvalid && wvalid ? __fmul_rn(__half2float(xs[size_t(row)*groups+group]),
                                               __half2float(ws[size_t(col)*groups+group])):0.f;
    }
    #pragma unroll
    for (int chunk=0;chunk<StepChunks;++chunk) {
      int dot=0;
      #pragma unroll
      for (int vector=0;vector<Vectors;++vector) {
        const uint4 xx=xv[chunk][vector],ww=wv[chunk][vector];
        unsigned a[4]={xx.x,xx.y,xx.z,xx.w},b[4]={ww.x,ww.y,ww.z,ww.w};
        #pragma unroll
        for (int word=0;word<4;++word) {
          if constexpr (Bits==4) {
            dot=__dp4a(int(Ops::signed_bytes(a[word],0)),int(Ops::signed_bytes(b[word],0)),dot);
            dot=__dp4a(int(Ops::signed_bytes(a[word],1)),int(Ops::signed_bytes(b[word],1)),dot);
          } else dot=__dp4a(int(a[word]),int(b[word]),dot);
        }
      }
      #pragma unroll
      for (int source=0;source<Lanes;++source) {
        if (first+chunk*Lanes+source<groups) {
          const int d=__shfl_sync(0xffffffff,dot,source,Lanes);
          const float scale=__shfl_sync(0xffffffff,factors[chunk],source,Lanes);
          value=__fmaf_rn(float(d),scale,value);
        }
      }
    }
  }
  return value;
}

template<typename T,int Bits,int GS,bool Fused,typename Ops,int Lanes,int Chunks,int Threads=64>
__global__ void gemv(
    const unsigned char* x,const half* xs,const unsigned char* w,const half* ws,
    const unsigned char* h,const half* hs,const unsigned char* a,const half* as,
    const float* bias,T* output,int m,int n,int groups,int rank_groups,bool native) {
  int row=int(blockIdx.y),col_block=int(blockIdx.x);
  if (m>1 && gridDim.y==unsigned(m)) {
    const int linear=int(blockIdx.x)+int(gridDim.x)*int(blockIdx.y);
    row=linear%m;
    col_block=linear/m;
  }
  const int col=col_block*(Threads/Lanes)+threadIdx.x/Lanes;
  float value=dots<Bits,GS,Ops,Lanes,Chunks>(x,xs,w,ws,row,col,m,n,groups);
  if constexpr (Fused) {
    float low=dots<Bits,GS,Ops,Lanes,1>(h,hs,a,as,row,col,m,n,rank_groups);
    if (native) {
      const float l=float(T(__half2float(__float2half_rn(low))));
      value=__fadd_rn(float(T(value)),l);value=float(T(value));
    } else value=__fadd_rn(low,value);
    if (bias && col<n)value=__fadd_rn(value,native ? float(T(bias[col])):bias[col]);
  }
  if (threadIdx.x%Lanes==0 && col<n)output[size_t(row)*n+col]=T(value);
}
} // namespace twinquant_cooperative_direct
