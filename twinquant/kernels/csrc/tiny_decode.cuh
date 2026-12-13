#pragma once

// Tiny-M candidate: each lane subgroup computes one exact integer group dot.
// Floating group accumulation remains in increasing K order, as in the MMA path.
namespace twinquant_tiny_decode {

template<int Bits, int GS, typename Ops>
__device__ __forceinline__ float dots(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    int row, int col, int m, int n, int groups) {
  constexpr int Lanes = GS / 8;
  const int lane = threadIdx.x % Lanes;
  float value = 0.f;
  for (int group = 0; group < groups; ++group) {
    int dot = 0;
    if constexpr (Bits == 4) {
      unsigned a = Ops::template word<4>(x, row, group, lane, m, groups);
      unsigned b = Ops::template word<4>(w, col, group, lane, n, groups);
      dot = __dp4a(int(Ops::signed_bytes(a, 0)), int(Ops::signed_bytes(b, 0)), dot);
      dot = __dp4a(int(Ops::signed_bytes(a, 1)), int(Ops::signed_bytes(b, 1)), dot);
    } else {
      #pragma unroll
      for (int part = 0; part < 2; ++part) {
        unsigned a = Ops::template word<8>(x, row, group, lane*2+part, m, groups);
        unsigned b = Ops::template word<8>(w, col, group, lane*2+part, n, groups);
        dot = __dp4a(int(a), int(b), dot);
      }
    }
    #pragma unroll
    for (int offset = Lanes/2; offset; offset /= 2)
      dot += __shfl_down_sync(0xffffffff, dot, offset, Lanes);
    if (lane == 0 && col < n) {
      float scale = __fmul_rn(__half2float(xs[size_t(row)*groups+group]),
                              __half2float(ws[size_t(col)*groups+group]));
      value = __fmaf_rn(float(dot), scale, value);
    }
  }
  return value;
}

// Prefetch packed words/scales without changing integer or FP32 reduction order.
template<int Bits, int GS, typename Ops, int Prefetch, int Elements=8, bool VectorScales=false>
__device__ __forceinline__ float prefetched_dots(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    int row, int col, int m, int n, int groups) {
  constexpr int Lanes = GS / Elements;
  const int lane = threadIdx.x % Lanes;
  float value = 0.f;
  for (int base = 0; base < groups; base += Prefetch) {
    unsigned ax[Prefetch], bw[Prefetch], ax_hi[Prefetch], bw_hi[Prefetch];
    float scales[Prefetch];
    #pragma unroll
    for (int i = 0; i < Prefetch; ++i) {
      int group = base + i;
      if constexpr (Bits == 4) {
        ax[i] = group < groups ? Ops::template word<4>(x, row, group, lane/(8/Elements), m, groups) : 0;
        bw[i] = group < groups ? Ops::template word<4>(w, col, group, lane/(8/Elements), n, groups) : 0;
      } else {
        ax[i] = group < groups ? Ops::template word<8>(x, row, group, lane*(Elements/4), m, groups) : 0;
        bw[i] = group < groups ? Ops::template word<8>(w, col, group, lane*(Elements/4), n, groups) : 0;
        if constexpr (Elements == 8) {
          ax_hi[i] = group < groups ? Ops::template word<8>(x, row, group, lane*2+1, m, groups) : 0;
          bw_hi[i] = group < groups ? Ops::template word<8>(w, col, group, lane*2+1, n, groups) : 0;
        }
      }
      if constexpr (!VectorScales)
        scales[i] = lane == 0 && col < n && group < groups
            ? __fmul_rn(__half2float(xs[size_t(row)*groups+group]),
                        __half2float(ws[size_t(col)*groups+group])) : 0.f;
    }
    // Scale rows can be contiguous but start at an offset storage address.
    // Check actual addresses as well as complete chunks before using 128-bit LDG.
    const half* sx = xs + size_t(row)*groups + base;
    const half* sw = ws + size_t(col < n ? col : 0)*groups + base;
    if constexpr (VectorScales && Prefetch >= 8) {
      if (lane == 0 && col < n && base + Prefetch <= groups &&
          ((reinterpret_cast<uintptr_t>(sx) | reinterpret_cast<uintptr_t>(sw)) & 15) == 0) {
        #pragma unroll
        for (int chunk = 0; chunk < Prefetch; chunk += 8) {
          uint4 xv, wv;
          asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
              : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(sx+chunk));
          asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
              : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(sw+chunk));
          unsigned xx[4] = {xv.x,xv.y,xv.z,xv.w};
          unsigned ww[4] = {wv.x,wv.y,wv.z,wv.w};
          #pragma unroll
          for (int pair = 0; pair < 4; ++pair) {
            scales[chunk+pair*2] = __fmul_rn(__half2float(__ushort_as_half(xx[pair] & 65535)),
                                            __half2float(__ushort_as_half(ww[pair] & 65535)));
            scales[chunk+pair*2+1] = __fmul_rn(__half2float(__ushort_as_half(xx[pair] >> 16)),
                                              __half2float(__ushort_as_half(ww[pair] >> 16)));
          }
        }
      } else {
        #pragma unroll
        for (int i = 0; i < Prefetch; ++i)
          scales[i] = lane == 0 && col < n && base+i < groups
              ? __fmul_rn(__half2float(sx[i]), __half2float(sw[i])) : 0.f;
      }
    }
    #pragma unroll
    for (int i = 0; i < Prefetch; ++i) {
      int dot;
      if constexpr (Bits == 4) {
        constexpr int Both = Elements == 8;
        int half = Both ? 0 : lane & 1;
        dot = __dp4a(int(Ops::signed_bytes(ax[i], half)), int(Ops::signed_bytes(bw[i], half)), 0);
        if constexpr (Both)
          dot = __dp4a(int(Ops::signed_bytes(ax[i], 1)), int(Ops::signed_bytes(bw[i], 1)), dot);
      } else {
        dot = __dp4a(int(ax[i]), int(bw[i]), 0);
        if constexpr (Elements == 8) dot = __dp4a(int(ax_hi[i]), int(bw_hi[i]), dot);
      }
      #pragma unroll
      for (int offset = Lanes/2; offset; offset /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, offset, Lanes);
      if (lane == 0 && col < n && base+i < groups)
        value = __fmaf_rn(float(dot), scales[i], value);
    }
  }
  return value;
}

template<typename T, int Bits, int GS, bool Fused, typename Ops, int Threads=64, int Prefetch=1, int Elements=8, bool VectorScales=false>
__global__ void gemv(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    const unsigned char* h, const half* hs, const unsigned char* a, const half* as,
    const float* bias, T* output, int m, int n, int groups, int rank_groups, bool native) {
  constexpr int Lanes = GS/Elements;
  int row = blockIdx.y;
  int col = blockIdx.x*(Threads/Lanes) + threadIdx.x/Lanes;
  float value;
  if constexpr (Prefetch > 1 || Elements == 4)
    value = prefetched_dots<Bits, GS, Ops, Prefetch, Elements, VectorScales>(x, xs, w, ws, row, col, m, n, groups);
  else value = dots<Bits, GS, Ops>(x, xs, w, ws, row, col, m, n, groups);
  float low = 0.f;
  if constexpr (Fused) {
    if constexpr (Elements == 4)
      low = prefetched_dots<Bits, GS, Ops, 1, Elements>(h, hs, a, as, row, col, m, n, rank_groups);
    else low = dots<Bits, GS, Ops>(h, hs, a, as, row, col, m, n, rank_groups);
  }
  if (threadIdx.x % Lanes == 0 && col < n) {
    if constexpr (Fused) {
      if (native) {
        float l = float(T(__half2float(__float2half_rn(low))));
        value = __fadd_rn(float(T(value)), l);
        value = float(T(value));
      } else value = __fadd_rn(low, value);
      if (bias) value = __fadd_rn(value, native ? float(T(bias[col])) : bias[col]);
    }
    output[size_t(row)*n+col] = T(value);
  }
}

} // namespace twinquant_tiny_decode
