#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace twinquant_hidden_split {

// One CTA owns one input group, sixteen rows and one tile of sixty-four rank columns.
// The policy reuses the validated family-specific packed-word and MMA helpers.
template<int Bits, int GroupSize, typename Ops> __global__ void partial_dots(
    const unsigned char* x, const unsigned char* w, int* partial,
    int rows, int groups, int rank) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int g = lane >> 2, t = lane & 3;
  const int row = blockIdx.y * 16;
  const int column = blockIdx.z * 64 + warp * 16;
  const int group = blockIdx.x;
  constexpr int Subgroups = GroupSize / 32;
  unsigned a[Subgroups][4];
  #pragma unroll
  for (int sub = 0; sub < Subgroups; ++sub) {
    const int part = (Bits == 4 ? t >> 1 : t) + sub * Bits;
    a[sub][0] = Ops::template word<Bits>(x, row + g, group, part, rows, groups);
    a[sub][1] = Ops::template word<Bits>(x, row + g + 8, group, part, rows, groups);
    a[sub][2] = Ops::template word<Bits>(x, row + g, group, part + Bits / 2, rows, groups);
    a[sub][3] = Ops::template word<Bits>(x, row + g + 8, group, part + Bits / 2, rows, groups);
    if constexpr (Bits == 4) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) a[sub][i] = Ops::signed_bytes(a[sub][i], t & 1);
    }
  }
  #pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    int sum[4] = {};
    #pragma unroll
    for (int sub = 0; sub < Subgroups; ++sub) {
      const int part = (Bits == 4 ? t >> 1 : t) + sub * Bits;
      unsigned b[2] = {
        Ops::template word<Bits>(w, column + ni * 8 + g, group, part, rank, groups),
        Ops::template word<Bits>(w, column + ni * 8 + g, group, part + Bits / 2, rank, groups)};
      if constexpr (Bits == 4) {
        b[0] = Ops::signed_bytes(b[0], t & 1);
        b[1] = Ops::signed_bytes(b[1], t & 1);
      }
      int dot[4];
      Ops::template mma<Bits>(dot, a[sub], b);
      #pragma unroll
      for (int i = 0; i < 4; ++i) sum[i] += dot[i];
    }
    const int col = column + ni * 8 + 2 * t;
    auto* output = reinterpret_cast<int2*>(partial);
    if (row + g < rows)
      output[(size_t(row + g) * groups + group) * (rank / 2) + col / 2] = make_int2(sum[0], sum[1]);
    if (row + g + 8 < rows)
      output[(size_t(row + g + 8) * groups + group) * (rank / 2) + col / 2] = make_int2(sum[2], sum[3]);
  }
}

// Integer partials may be parallel; floating group updates retain their exact
// original order. One warp owns one row, with two adjacent columns per lane.
template<int Bits, int GroupSize, typename Ops, int Prefetch = 32>
__global__ void ordered_hidden(
    const int* partial, const half* xs, const half* ws,
    unsigned char* output, half* scales, int groups, bool bfloat) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const int col = lane * 2;
  float acc0 = 0.f, acc1 = 0.f;
  for (int first = 0; first < groups; first += Prefetch) {
    int2 dots[Prefetch];
    float input_scale[Prefetch], weight0[Prefetch], weight1[Prefetch];
    #pragma unroll
    for (int i = 0; i < Prefetch; ++i) {
      const int group = first + i;
      if (group < groups) {
        dots[i] = reinterpret_cast<const int2*>(partial)[(size_t(row) * groups + group) * 32 + lane];
        input_scale[i] = __half2float(xs[size_t(row) * groups + group]);
        weight0[i] = __half2float(ws[size_t(col) * groups + group]);
        weight1[i] = __half2float(ws[size_t(col + 1) * groups + group]);
      }
    }
    #pragma unroll
    for (int i = 0; i < Prefetch; ++i) {
      if (first + i < groups) {
        acc0 = __fmaf_rn(float(dots[i].x), __fmul_rn(input_scale[i], weight0[i]), acc0);
        acc1 = __fmaf_rn(float(dots[i].y), __fmul_rn(input_scale[i], weight1[i]), acc1);
      }
    }
  }
  if (bfloat) {
    acc0 = __bfloat162float(__float2bfloat16_rn(acc0));
    acc1 = __bfloat162float(__float2bfloat16_rn(acc1));
  }
  acc0 = __half2float(__float2half_rn(acc0));
  acc1 = __half2float(__float2half_rn(acc1));
  float maximum = fmaxf(0.f, fmaxf(fabsf(acc0), fabsf(acc1)));
  #pragma unroll
  for (int offset = GroupSize / 4; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset, GroupSize / 2));
  const half scale = __float2half_rn(fmaxf(
      __fdiv_rn(maximum, float((1 << (Bits - 1)) - 1)), 1.e-5f));
  if (lane % (GroupSize / 2) == 0)
    scales[size_t(row) * (64 / GroupSize) + lane / (GroupSize / 2)] = scale;
  const int q0 = Ops::code(acc0, __half2float(scale), Bits);
  const int q1 = Ops::code(acc1, __half2float(scale), Bits);
  if constexpr (Bits == 4)
    output[size_t(row) * 32 + lane] = (q0 & 15) | ((q1 & 15) << 4);
  else
    reinterpret_cast<uchar2*>(output)[size_t(row) * 32 + lane] =
        make_uchar2(static_cast<unsigned char>(q0), static_cast<unsigned char>(q1));
}


// Tiny-M: lanes interleave K groups for coalesced integer partial reads,
// then replay exactly the original increasing-group FMA sequence per column.
template<int Bits,int GS,typename Ops,int Lanes=4,int Chunks=8,bool BranchMajor=false,bool CompleteGroups=false>
__global__ void cooperative_hidden(
    const int* partial,const half* xs,const half* ws,
    unsigned char* output,half* scales,int groups,bool bfloat,int rank) {
  // The private complete-group entry checks groups%32==0 before launching.
  // Existing callers retain the original guarded instruction path.
  static_assert(!CompleteGroups || (Lanes==4 && Chunks==8));
  constexpr int ColsPerWarp=32/Lanes;
  const int row=blockIdx.x,local=threadIdx.x&31;
  const int group_lane=local/ColsPerWarp,slot=local%ColsPerWarp;
  const int local_col=(threadIdx.x/32)*ColsPerWarp+slot;
  const int col=blockIdx.y*GS+local_col;
  __shared__ float values[GS];
  float acc=0.f;
  for (int first=0;first<groups;first+=Lanes*Chunks) {
    int dots[Chunks];float factors[Chunks];
    #pragma unroll
    for (int chunk=0;chunk<Chunks;++chunk) {
      const int g=first+chunk*Lanes+group_lane;
      dots[chunk]=0;factors[chunk]=0.f;
      if (CompleteGroups || g<groups) {
        dots[chunk]=partial[(size_t(row)*groups+g)*rank+col];
        factors[chunk]=__fmul_rn(__half2float(xs[size_t(row)*groups+g]),
                                __half2float(ws[size_t(col)*groups+g]));
      }
    }
    #pragma unroll
    for (int chunk=0;chunk<Chunks;++chunk) {
      #pragma unroll
      for (int j=0;j<Lanes;++j) {
        if (CompleteGroups || first+chunk*Lanes+j<groups) {
          const int dot=__shfl_sync(0xffffffff,dots[chunk],slot+j*ColsPerWarp);
          const float factor=__shfl_sync(0xffffffff,factors[chunk],slot+j*ColsPerWarp);
          acc=__fmaf_rn(float(dot),factor,acc);
        }
      }
    }
  }
  if (bfloat) acc=__bfloat162float(__float2bfloat16_rn(acc));
  acc=__half2float(__float2half_rn(acc));
  if (group_lane==0) values[local_col]=acc;
  __syncthreads();
  if (threadIdx.x<32) {
    const int lane=threadIdx.x;
    float a=0.f,b=0.f;
    if (lane<GS/2) { a=values[2*lane];b=values[2*lane+1]; }
    float maximum=fmaxf(0.f,fmaxf(fabsf(a),fabsf(b)));
    #pragma unroll
    for (int offset=16;offset;offset/=2)
      maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,offset));
    const half scale=__float2half_rn(fmaxf(
        __fdiv_rn(maximum,float((1<<(Bits-1))-1)),1.e-5f));
    const int branch=blockIdx.y/(64/GS),branch_group=blockIdx.y%(64/GS);
    const size_t scale_index=BranchMajor ? (size_t(branch)*gridDim.x+row)*(64/GS)+branch_group
                                       : size_t(row)*(rank/GS)+blockIdx.y;
    if (lane==0) scales[scale_index]=scale;
    if (lane<GS/2) {
      const int q0=Ops::code(a,__half2float(scale),Bits);
      const int q1=Ops::code(b,__half2float(scale),Bits);
      const size_t pair_index=BranchMajor ? (size_t(branch)*gridDim.x+row)*32+branch_group*(GS/2)+lane
                                          : size_t(row)*(rank/2)+blockIdx.y*(GS/2)+lane;
      if constexpr (Bits==4) output[pair_index]=(q0&15)|((q1&15)<<4);
      else reinterpret_cast<uchar2*>(output)[pair_index]=
          make_uchar2(static_cast<unsigned char>(q0),static_cast<unsigned char>(q1));
    }
  }
}

} // namespace twinquant_hidden_split
