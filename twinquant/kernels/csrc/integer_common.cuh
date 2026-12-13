#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace twinquant_integer_core {

// SM90 lowers the PTX K=32 S4 instruction to a costly out-of-line helper.
// Expand packed nibbles explicitly and use one native K=32 S8 instruction.
__device__ __forceinline__ unsigned signed_bytes(unsigned packed, int odd) {
  unsigned bytes = __byte_perm(packed, packed >> 4, odd ? 0x7362 : 0x5140);
  return (bytes & 0x07070707u) + (bytes & 0x08080808u) * 31u;
}

// Exact IEEE-754 int32->float32 for |x| <= 2^22 - 1 (all k=32 s8/s4 MMA dots).
__device__ __forceinline__ float fast_i2f_exact(int x) {
  unsigned u;
  asm("add.u32 %0, %1, 0x4b400000;" : "=r"(u) : "r"(static_cast<unsigned>(x)));
  return __fsub_rn(__uint_as_float(u), 12582912.0f);
}

template<int Bits> __device__ __forceinline__ void mma(
    int (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                 "r"(b[0]), "r"(b[1]), "r"(0), "r"(0), "r"(0), "r"(0));
}

template<int Bytes> __device__ __forceinline__ void copy_async(
    void* dst, const void* src, bool valid) {
  unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;"
               :: "r"(shared), "l"(src), "n"(Bytes), "r"(valid ? Bytes : 0));
}

__device__ __forceinline__ int code(float value, float scale, int bits) {
  int q = __float2int_rn(__fdiv_rn(value, scale));
  int limit = 1 << (bits - 1);
  return max(-limit, min(limit - 1, q));
}

template<int GroupSize, int Bits> __device__ __forceinline__ unsigned word(
    const unsigned char* q, int row, int group, int part, int rows, int groups) {
  static_assert(GroupSize == 32 || GroupSize == 64, "Unsupported GroupSize");
  if (row >= rows) return 0;
  constexpr int Words = (GroupSize / 32) * Bits;
  return reinterpret_cast<const unsigned*>(q)[(size_t(row) * groups + group) * Words + part];
}

template<int GroupSize> struct Ops {
  template<int Bits> static __device__ __forceinline__ unsigned word(
      const unsigned char* value, int row, int group, int part, int rows, int groups) {
    return twinquant_integer_core::word<GroupSize, Bits>(value, row, group, part, rows, groups);
  }
  static __device__ __forceinline__ unsigned signed_bytes(unsigned value, int odd) {
    return twinquant_integer_core::signed_bytes(value, odd);
  }
  template<int Bits> static __device__ __forceinline__ void mma(
      int (&dot)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    twinquant_integer_core::mma<Bits>(dot, a, b);
  }
  static __device__ __forceinline__ int code(float value, float scale, int bits) {
    return twinquant_integer_core::code(value, scale, bits);
  }
};

template<int GroupSize, int Bits, int NI, bool LiveM8 = false>
__device__ __forceinline__ void dots(
    float (&acc)[NI][4], const unsigned char* x, const half* xs,
    const unsigned char* w, const half* ws, int row, int col,
    int m, int n, int groups) {
  static_assert(GroupSize == 32 || GroupSize == 64, "Unsupported GroupSize");
  constexpr int Subs = GroupSize / 32;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  for (int k = 0; k < groups; ++k) {
    unsigned a[Subs][4];
    #pragma unroll
    for (int sub = 0; sub < Subs; ++sub) {
      int part = (Bits == 4 ? t >> 1 : t) + sub * Bits;
      a[sub][0] = word<GroupSize, Bits>(x, row + g, k, part, m, groups);
      a[sub][1] = LiveM8 ? 0u : word<GroupSize, Bits>(x, row + g + 8, k, part, m, groups);
      a[sub][2] = word<GroupSize, Bits>(x, row + g, k, part + Bits / 2, m, groups);
      a[sub][3] = LiveM8 ? 0u : word<GroupSize, Bits>(x, row + g + 8, k, part + Bits / 2, m, groups);
      if constexpr (Bits == 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[sub][j] = signed_bytes(a[sub][j], t & 1);
      }
    }
    float s0 = row + g < m ? __half2float(xs[size_t(row + g) * groups + k]) : 0.f;
    float s1 = LiveM8 ? 0.f : row + g + 8 < m ? __half2float(xs[size_t(row + g + 8) * groups + k]) : 0.f;
    #pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      int sum[4] = {};
      #pragma unroll
      for (int sub = 0; sub < Subs; ++sub) {
        int part = (Bits == 4 ? t >> 1 : t) + sub * Bits;
        unsigned b[2] = {word<GroupSize, Bits>(w, col + ni * 8 + g, k, part, n, groups),
                         word<GroupSize, Bits>(w, col + ni * 8 + g, k, part + Bits / 2, n, groups)};
        if constexpr (Bits == 4) {
          b[0] = signed_bytes(b[0], t & 1);
          b[1] = signed_bytes(b[1], t & 1);
        }
        int d[4];
        mma<Bits>(d, a[sub], b);
        if constexpr (Subs == 1) {
          sum[0] = d[0]; sum[1] = d[1];
          if constexpr (!LiveM8) { sum[2] = d[2]; sum[3] = d[3]; }
        } else {
          #pragma unroll
          for (int j = 0; j < (LiveM8 ? 2 : 4); ++j) sum[j] += d[j];
        }
      }
      int c = col + ni * 8 + t * 2;
      float w0 = c < n ? __half2float(ws[size_t(c) * groups + k]) : 0.f;
      float w1 = c + 1 < n ? __half2float(ws[size_t(c + 1) * groups + k]) : 0.f;
      acc[ni][0] = __fmaf_rn(float(sum[0]), __fmul_rn(s0, w0), acc[ni][0]);
      acc[ni][1] = __fmaf_rn(float(sum[1]), __fmul_rn(s0, w1), acc[ni][1]);
      if constexpr (!LiveM8) {
        acc[ni][2] = __fmaf_rn(float(sum[2]), __fmul_rn(s1, w0), acc[ni][2]);
        acc[ni][3] = __fmaf_rn(float(sum[3]), __fmul_rn(s1, w1), acc[ni][3]);
      }
    }
  }
}

template<int GroupSize, int Bits, int TM, int TN = 64> struct alignas(16) Staging {
  static_assert(GroupSize == 32 || GroupSize == 64, "Unsupported GroupSize");
  static constexpr int Groups = (GroupSize == 32 ? 32 : 16) / Bits;
  unsigned codes[2][TM + TN][32];
  half scales[2][TM + TN][Groups];
};

template<int GroupSize, int Bits, int TM, int TN, bool Aligned = false>
__device__ __forceinline__ void stage(
    Staging<GroupSize, Bits, TM, TN>& tile, int buffer, int first,
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    int row, int col, int m, int n, int groups) {
  constexpr int SG = Staging<GroupSize, Bits, TM, TN>::Groups;
  constexpr int GroupBytes = (GroupSize / 8) * Bits;
  for (int index = threadIdx.x; index < (TM + TN) * 8; index += 128) {
    int r = index / 8, v = index % 8;
    int global_row = r < TM ? row + r : col + r - TM;
    int offset = first * GroupBytes + v * 16;
    bool valid = global_row < (r < TM ? m : n) && offset < groups * GroupBytes;
    const unsigned char* source = r < TM ? x : w;
    if (valid) source += size_t(global_row) * groups * GroupBytes + offset;
    unsigned* target = &tile.codes[buffer][r][(v ^ (r & 7)) * 4];
    if (Aligned || (reinterpret_cast<uintptr_t>(source) & 15) == 0) copy_async<16>(target, source, valid);
    else {
      #pragma unroll
      for (int part = 0; part < 4; ++part) copy_async<4>(target + part, source + 4 * part, valid);
    }
  }
  if (Aligned || (groups % SG == 0 &&
      ((reinterpret_cast<uintptr_t>(xs) | reinterpret_cast<uintptr_t>(ws)) & (SG * sizeof(half) - 1)) == 0)) {
    int r = threadIdx.x;
    if (r < TM + TN) {
      int global_row = r < TM ? row + r : col + r - TM;
      bool valid = global_row < (r < TM ? m : n);
      const half* source = r < TM ? xs : ws;
      if (valid) source += size_t(global_row) * groups + first;
      copy_async<SG * sizeof(half)>(&tile.scales[buffer][r][0], source, valid);
    }
  } else {
    for (int index = threadIdx.x; index < (TM + TN) * SG; index += 128) {
      int r = index / SG, g = index % SG;
      int global_row = r < TM ? row + r : col + r - TM;
      bool valid = global_row < (r < TM ? m : n) && first + g < groups;
      const half* source = r < TM ? xs : ws;
      tile.scales[buffer][r][g] = valid ? source[size_t(global_row) * groups + first + g] : __float2half(0.f);
    }
  }
  asm volatile("cp.async.commit_group;");
}

template<int GroupSize, int Bits, int TM, int TN> __device__ __forceinline__ unsigned staged_word(
    const Staging<GroupSize, Bits, TM, TN>& tile, int buffer, int row, int group, int part) {
  constexpr int GroupWords = (GroupSize / 32) * Bits;
  int offset = group * GroupWords + part;
  return tile.codes[buffer][row][((offset / 4) ^ (row & 7)) * 4 + offset % 4];
}

template<int GroupSize, int Bits, int TM, int NI, bool LiveM8 = false, int TN = 64, bool Aligned = false>
__device__ __forceinline__ void staged_dots(
    float (&acc)[NI][4], Staging<GroupSize, Bits, TM, TN>& tile,
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    int row, int col, int m, int n, int groups) {
  static_assert(!LiveM8 || TM == 16, "M8 live-row specialization requires TM16");
  static_assert(TN == 64 || (TN == 32 && TM == 16 && NI == 1 && LiveM8), "N32 requires M8 geometry");
  constexpr int SG = Staging<GroupSize, Bits, TM, TN>::Groups, WarpsN = 64 / TM;
  constexpr int Subs = GroupSize / 32;
  int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int sr = (threadIdx.x / 32 / WarpsN) * 16;
  int sc = TM + (threadIdx.x / 32 % WarpsN) * NI * 8;
  stage<GroupSize, Bits, TM, TN, Aligned>(tile, 0, 0, x, xs, w, ws, row, col, m, n, groups);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();
  for (int first = 0, buffer = 0; first < groups; first += SG, buffer ^= 1) {
    if (first + SG < groups)
      stage<GroupSize, Bits, TM, TN, Aligned>(tile, buffer ^ 1, first + SG, x, xs, w, ws, row, col, m, n, groups);
    #pragma unroll
    for (int k = 0; k < SG; ++k) {
      if (first + k >= groups) break;
      unsigned a[Subs][4];
      #pragma unroll
      for (int sub = 0; sub < Subs; ++sub) {
        int part = (Bits == 4 ? t >> 1 : t) + sub * Bits;
        a[sub][0] = staged_word<GroupSize>(tile, buffer, sr + g, k, part);
        a[sub][1] = LiveM8 ? 0u : staged_word<GroupSize>(tile, buffer, sr + g + 8, k, part);
        a[sub][2] = staged_word<GroupSize>(tile, buffer, sr + g, k, part + Bits / 2);
        a[sub][3] = LiveM8 ? 0u : staged_word<GroupSize>(tile, buffer, sr + g + 8, k, part + Bits / 2);
        if constexpr (Bits == 4) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) a[sub][j] = signed_bytes(a[sub][j], t & 1);
        }
      }
      float s0 = __half2float(tile.scales[buffer][sr + g][k]);
      float s1 = LiveM8 ? 0.f : __half2float(tile.scales[buffer][sr + g + 8][k]);
      #pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        int sum[4] = {};
        #pragma unroll
        for (int sub = 0; sub < Subs; ++sub) {
          int part = (Bits == 4 ? t >> 1 : t) + sub * Bits;
          unsigned b[2] = {staged_word<GroupSize>(tile, buffer, sc + ni * 8 + g, k, part),
                           staged_word<GroupSize>(tile, buffer, sc + ni * 8 + g, k, part + Bits / 2)};
          if constexpr (Bits == 4) {
            b[0] = signed_bytes(b[0], t & 1);
            b[1] = signed_bytes(b[1], t & 1);
          }
          int d[4];
          mma<Bits>(d, a[sub], b);
          if constexpr (Subs == 1) {
            sum[0] = d[0]; sum[1] = d[1];
            if constexpr (!LiveM8) { sum[2] = d[2]; sum[3] = d[3]; }
          } else {
            #pragma unroll
            for (int j = 0; j < (LiveM8 ? 2 : 4); ++j) sum[j] += d[j];
          }
        }
        int c = sc + ni * 8 + t * 2;
        float w0 = __half2float(tile.scales[buffer][c][k]);
        float w1 = __half2float(tile.scales[buffer][c + 1][k]);
        acc[ni][0] = __fmaf_rn(float(sum[0]), __fmul_rn(s0, w0), acc[ni][0]);
        acc[ni][1] = __fmaf_rn(float(sum[1]), __fmul_rn(s0, w1), acc[ni][1]);
        if constexpr (!LiveM8) {
          acc[ni][2] = __fmaf_rn(float(sum[2]), __fmul_rn(s1, w0), acc[ni][2]);
          acc[ni][3] = __fmaf_rn(float(sum[3]), __fmul_rn(s1, w1), acc[ni][3]);
        }
      }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
  }
}

template<int GroupSize, typename T, int Bits> __global__ void quantize(
    const T* input, const float* smooth, unsigned char* output, half* scales,
    int m, int k, int groups) {
  static_assert(GroupSize == 32 || GroupSize == 64, "Unsupported GroupSize");
  constexpr int Subs = GroupSize / 32;
  int lane = threadIdx.x & 31;
  size_t index = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (index >= size_t(m) * groups) return;
  int row = index / groups, group = index % groups;
  float v[Subs], a = 0.f;
  #pragma unroll
  for (int sub = 0; sub < Subs; ++sub) {
    int col = group * GroupSize + sub * 32 + lane;
    v[sub] = col < k ? float(input[size_t(row) * k + col]) : 0.f;
    if (smooth && col < k) v[sub] = float(T(__fdiv_rn(v[sub], smooth[col])));
    if constexpr (Subs == 1) a = fabsf(v[0]);
    else a = fmaxf(a, fabsf(v[sub]));
  }
  for (int offset = 16; offset; offset /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, offset));
  half hs = __float2half_rn(fmaxf(__fdiv_rn(a, float((1 << (Bits - 1)) - 1)), 1.e-5f));
  if (lane == 0) scales[index] = hs;
  #pragma unroll
  for (int sub = 0; sub < Subs; ++sub) {
    int q = code(v[sub], __half2float(hs), Bits);
    if constexpr (Bits == 4) {
      int next = __shfl_down_sync(0xffffffff, q, 1);
      if (!(lane & 1)) output[index * (GroupSize / 2) + sub * 16 + lane / 2] = (q & 15) | ((next & 15) << 4);
    } else {
      reinterpret_cast<signed char*>(output)[index * GroupSize + sub * 32 + lane] = q;
    }
  }
}

} // namespace twinquant_integer_core

// GS32 compatibility aliases for moe.cu and prefill_refused.cu.
namespace twinquant_integer {
using twinquant_integer_core::signed_bytes;
using twinquant_integer_core::fast_i2f_exact;
using twinquant_integer_core::mma;
using twinquant_integer_core::copy_async;
using twinquant_integer_core::code;

template<int Bits> __device__ __forceinline__ unsigned word(
    const unsigned char* q, int row, int group, int part, int rows, int groups) {
  return twinquant_integer_core::word<32, Bits>(q, row, group, part, rows, groups);
}

template<int Bits, int NI, bool LiveM8 = false> __device__ __forceinline__ void dots(
    float (&acc)[NI][4], const unsigned char* x, const half* xs,
    const unsigned char* w, const half* ws, int row, int col,
    int m, int n, int groups) {
  twinquant_integer_core::dots<32, Bits, NI, LiveM8>(acc, x, xs, w, ws, row, col, m, n, groups);
}

template<int Bits, int TM, int TN = 64>
using Staging = twinquant_integer_core::Staging<32, Bits, TM, TN>;

template<int Bits, int TM, int NI, bool LiveM8 = false, int TN = 64, bool Aligned = false>
__device__ __forceinline__ void staged_dots(
    float (&acc)[NI][4], Staging<Bits, TM, TN>& tile,
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    int row, int col, int m, int n, int groups) {
  twinquant_integer_core::staged_dots<32, Bits, TM, NI, LiveM8, TN, Aligned>(
      acc, tile, x, xs, w, ws, row, col, m, n, groups);
}
} // namespace twinquant_integer
