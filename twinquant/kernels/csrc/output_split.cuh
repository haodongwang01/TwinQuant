#pragma once

namespace twinquant_output_split {

// Parallelize only integer dots. Each CTA handles four consecutive groups,
// sixteen input rows and sixty-four output columns, without float reductions.
template<int Bits, int GS, bool Fused, typename Ops, int Chunk=4>
__global__ void partial_dots(
    const unsigned char* x, const unsigned char* w,
    const unsigned char* h, const unsigned char* a, int* partial,
    int m, int n, int groups, int rank_groups) {
  const int lane=threadIdx.x&31, warp=threadIdx.x/32;
  const int g=lane>>2, t=lane&3;
  const int row=blockIdx.z*16, column=blockIdx.x*64+warp*16;
  const int total=groups+(Fused ? rank_groups : 0);
  constexpr int Subgroups=GS/32;
  #pragma unroll
  for (int within=0;within<Chunk;++within) {
    const int absolute=blockIdx.y*Chunk+within;
    if (absolute>=total) break;
    const bool low=Fused && absolute>=groups;
    const int group=low ? absolute-groups : absolute;
    const int count=low ? rank_groups : groups;
    const auto* inputs=low ? h : x;
    const auto* weights=low ? a : w;
    unsigned af[Subgroups][4];
    #pragma unroll
    for (int sub=0;sub<Subgroups;++sub) {
      const int part=(Bits==4 ? t>>1 : t)+sub*Bits;
      af[sub][0]=Ops::template word<Bits>(inputs,row+g,group,part,m,count);
      af[sub][1]=Ops::template word<Bits>(inputs,row+g+8,group,part,m,count);
      af[sub][2]=Ops::template word<Bits>(inputs,row+g,group,part+Bits/2,m,count);
      af[sub][3]=Ops::template word<Bits>(inputs,row+g+8,group,part+Bits/2,m,count);
      if constexpr (Bits==4) {
        #pragma unroll
        for (int j=0;j<4;++j) af[sub][j]=Ops::signed_bytes(af[sub][j],t&1);
      }
    }
    #pragma unroll
    for (int ni=0;ni<2;++ni) {
      int sum[4]={};
      #pragma unroll
      for (int sub=0;sub<Subgroups;++sub) {
        const int part=(Bits==4 ? t>>1 : t)+sub*Bits;
        unsigned bf[2]={Ops::template word<Bits>(weights,column+ni*8+g,group,part,n,count),
                        Ops::template word<Bits>(weights,column+ni*8+g,group,part+Bits/2,n,count)};
        if constexpr (Bits==4) {
          bf[0]=Ops::signed_bytes(bf[0],t&1);bf[1]=Ops::signed_bytes(bf[1],t&1);
        }
        int dot[4];Ops::template mma<Bits>(dot,af[sub],bf);
        #pragma unroll
        for (int j=0;j<4;++j) sum[j]+=dot[j];
      }
      const int col=column+ni*8+2*t;
      #pragma unroll
      for (int j=0;j<4;++j) {
        const int r=row+g+(j/2)*8,c=col+j%2;
        if (r<m && c<n) partial[(size_t(r)*total+absolute)*n+c]=sum[j];
      }
    }
  }
}

// For one/two rows, packed DP4A avoids computing inactive MMA rows.
// Sixteen groups per CTA amortize scheduling; weight words are reused across
// the two rows. Floating scaling still happens only in the ordered kernel.
template<int Bits,int GS,bool Fused,typename Ops,int Rows,int Chunk=16>
__global__ void partial_dp4a(
    const unsigned char* x,const unsigned char* w,const unsigned char* h,
    const unsigned char* a,int* partial,int n,int groups,int rank_groups) {
  constexpr int Lanes=GS/8,Cols=128/Lanes;
  const int col=blockIdx.x*Cols+threadIdx.x/Lanes,lane=threadIdx.x%Lanes;
  const int total=groups+(Fused ? rank_groups : 0);
  #pragma unroll
  for (int within=0;within<Chunk;++within) {
    const int absolute=blockIdx.y*Chunk+within;
    if (absolute>=total) break;
    const bool low=Fused && absolute>=groups;
    const int group=low ? absolute-groups : absolute,count=low ? rank_groups : groups;
    const auto* inputs=low ? h : x;
    const auto* weights=low ? a : w;
    unsigned b0,b1;
    if constexpr (Bits==4) {
      const unsigned packed=Ops::template word<4>(weights,col,group,lane,n,count);
      b0=Ops::signed_bytes(packed,0);b1=Ops::signed_bytes(packed,1);
    } else {
      b0=Ops::template word<8>(weights,col,group,lane*2,n,count);
      b1=Ops::template word<8>(weights,col,group,lane*2+1,n,count);
    }
    #pragma unroll
    for (int row=0;row<Rows;++row) {
      unsigned a0,a1;
      if constexpr (Bits==4) {
        const unsigned packed=Ops::template word<4>(inputs,row,group,lane,Rows,count);
        a0=Ops::signed_bytes(packed,0);a1=Ops::signed_bytes(packed,1);
      } else {
        a0=Ops::template word<8>(inputs,row,group,lane*2,Rows,count);
        a1=Ops::template word<8>(inputs,row,group,lane*2+1,Rows,count);
      }
      int dot=__dp4a(int(a0),int(b0),0);
      dot=__dp4a(int(a1),int(b1),dot);
      #pragma unroll
      for (int offset=Lanes/2;offset;offset/=2)
        dot+=__shfl_down_sync(0xffffffff,dot,offset,Lanes);
      if (lane==0 && col<n) partial[(size_t(row)*total+absolute)*n+col]=dot;
    }
  }
}

// All lanes prefetch a different K group; every lane performs the same exact
// increasing-group FMA sequence. Only lane zero stores the final scalar.
// No floating reduction or reassociation is introduced.
template<int Lanes=8,int Chunks=4>
__device__ __forceinline__ float ordered(
    const int* partial,const half* xs,const half* ws,
    int row,int col,int n,int total,int offset,int groups) {
  const int lane=threadIdx.x%Lanes;
  float acc=0.f;
  for (int first=0;first<groups;first+=Lanes*Chunks) {
    int dots[Chunks];float scales[Chunks];
    #pragma unroll
    for (int chunk=0;chunk<Chunks;++chunk) {
      const int g=first+chunk*Lanes+lane;
      dots[chunk]=0;scales[chunk]=0.f;
      if (g<groups) {
        dots[chunk]=partial[(size_t(row)*total+offset+g)*n+col];
        scales[chunk]=__fmul_rn(__half2float(xs[size_t(row)*groups+g]),
                               __half2float(ws[size_t(col)*groups+g]));
      }
    }
    #pragma unroll
    for (int chunk=0;chunk<Chunks;++chunk) {
      #pragma unroll
      for (int i=0;i<Lanes;++i) {
        if (first+chunk*Lanes+i<groups) {
          const int dot=__shfl_sync(0xffffffff,dots[chunk],i,Lanes);
          const float scale=__shfl_sync(0xffffffff,scales[chunk],i,Lanes);
          acc=__fmaf_rn(float(dot),scale,acc);
        }
      }
    }
  }
  return acc;
}

template<typename T,bool Fused,int Threads=128,int Lanes=8>
__global__ void output(
    const int* partial,const half* xs,const half* ws,const half* hs,const half* as,
    const float* bias,T* result,int n,int groups,int rank_groups,bool native) {
  const int row=blockIdx.y,col=blockIdx.x*(Threads/Lanes)+threadIdx.x/Lanes;
  if (col>=n) return;
  const int total=groups+(Fused ? rank_groups : 0);
  float value=ordered<Lanes>(partial,xs,ws,row,col,n,total,0,groups);
  if constexpr (Fused) {
    float low=ordered<Lanes>(partial,hs,as,row,col,n,total,groups,rank_groups);
    if (native) {
      float l=float(T(__half2float(__float2half_rn(low))));
      value=__fadd_rn(float(T(value)),l);
      value=float(T(value));
    } else value=__fadd_rn(low,value);
    if (bias) value=__fadd_rn(value,native ? float(T(bias[col])) : bias[col]);
  }
  if (threadIdx.x%Lanes==0) result[size_t(row)*n+col]=T(value);
}

} // namespace twinquant_output_split
