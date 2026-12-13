#pragma once

#include "integer_common.cuh"

namespace twinquant_m8_stage {

// Parameterized M=8 N=32 double-buffered staging for INT4 (256B/row, 48 shared rows)
// and INT8 (512B/row, 40 compact live shared rows), supporting both GS32 and GS64.
template<int GroupSize, int Bits, int RowVectors, bool CompactM8, int TM = 16, int TN = 32>
struct alignas(16) M8StageTile {
  static_assert(GroupSize == 32 || GroupSize == 64, "Unsupported GroupSize");
  static_assert(TM == 16 && TN == 32, "M8 stage tile requires TM=16, TN=32");
  static constexpr int SharedInputRows = CompactM8 ? (TM / 2) : TM;
  static constexpr int GroupBytes = (GroupSize / 8) * Bits;
  static constexpr int Groups = (RowVectors * 16) / GroupBytes;
  unsigned codes[2][SharedInputRows + TN][RowVectors * 4];
  half scales[2][SharedInputRows + TN][Groups];
};

template<int GroupSize, int Bits, int RowVectors, bool CompactM8>
__device__ __forceinline__ void load_stage(
    M8StageTile<GroupSize, Bits, RowVectors, CompactM8>& tile, int buffer, int first,
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    int row, int col, int m, int n, int groups) {
  using Tile = M8StageTile<GroupSize, Bits, RowVectors, CompactM8>;
  constexpr int SG = Tile::Groups;
  constexpr int InputRows = Tile::SharedInputRows;
  constexpr int TotalRows = InputRows + 32;
  constexpr int GroupBytes = Tile::GroupBytes;

  for (int index = threadIdx.x; index < TotalRows * RowVectors; index += 128) {
    int r = index / RowVectors, v = index % RowVectors;
    int global_row = r < InputRows ? row + r : col + r - InputRows;
    int offset = first * GroupBytes + v * 16;
    bool valid = global_row < (r < InputRows ? m : n) && offset < groups * GroupBytes;
    const unsigned char* source = r < InputRows ? x : w;
    if (valid) source += size_t(global_row) * groups * GroupBytes + offset;
    unsigned* target = &tile.codes[buffer][r][(v ^ (r & 7)) * 4];
    if ((reinterpret_cast<uintptr_t>(source) & 15) == 0)
      twinquant_integer_core::copy_async<16>(target, source, valid);
    else {
      #pragma unroll
      for (int part = 0; part < 4; ++part)
        twinquant_integer_core::copy_async<4>(target + part, source + 4 * part, valid);
    }
  }
  if (groups % SG == 0 &&
      ((reinterpret_cast<uintptr_t>(xs) | reinterpret_cast<uintptr_t>(ws)) & (SG * sizeof(half) - 1)) == 0) {
    int r = threadIdx.x;
    if (r < TotalRows) {
      int global_row = r < InputRows ? row + r : col + r - InputRows;
      bool valid = global_row < (r < InputRows ? m : n);
      const half* source = r < InputRows ? xs : ws;
      if (valid) source += size_t(global_row) * groups + first;
      #pragma unroll
      for (int chunk = 0; chunk < SG * int(sizeof(half)) / 16; ++chunk)
        twinquant_integer_core::copy_async<16>(&tile.scales[buffer][r][chunk * 8], source + chunk * 8, valid);
    }
  } else {
    for (int index = threadIdx.x; index < TotalRows * SG; index += 128) {
      int r = index / SG, g = index % SG;
      int global_row = r < InputRows ? row + r : col + r - InputRows;
      bool valid = global_row < (r < InputRows ? m : n) && first + g < groups;
      const half* source = r < InputRows ? xs : ws;
      tile.scales[buffer][r][g] = valid ? source[size_t(global_row) * groups + first + g] : __float2half(0.f);
    }
  }
  asm volatile("cp.async.commit_group;");
}

template<int GroupSize, int Bits, int RowVectors, bool CompactM8>
__device__ __forceinline__ unsigned staged_word(
    const M8StageTile<GroupSize, Bits, RowVectors, CompactM8>& tile,
    int buffer, int row, int group, int part) {
  constexpr int GroupWords = (GroupSize / 32) * Bits;
  int offset = group * GroupWords + part;
  return tile.codes[buffer][row][((offset / 4) ^ (row & 7)) * 4 + offset % 4];
}

template<int GroupSize, int Bits, int RowVectors, bool CompactM8>
__device__ __forceinline__ void staged_dots_m8(
    float (&acc)[1][4], M8StageTile<GroupSize, Bits, RowVectors, CompactM8>& tile,
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    int row, int col, int m, int n, int groups) {
  using Tile = M8StageTile<GroupSize, Bits, RowVectors, CompactM8>;
  constexpr int SG = Tile::Groups, Subs = GroupSize / 32;
  int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int sc = Tile::SharedInputRows + (threadIdx.x / 32) * 8;
  load_stage<GroupSize, Bits, RowVectors, CompactM8>(tile, 0, 0, x, xs, w, ws, row, col, m, n, groups);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();
  for (int first = 0, buffer = 0; first < groups; first += SG, buffer ^= 1) {
    if (first + SG < groups)
      load_stage<GroupSize, Bits, RowVectors, CompactM8>(tile, buffer ^ 1, first + SG, x, xs, w, ws, row, col, m, n, groups);
    #pragma unroll
    for (int k = 0; k < SG; ++k) {
      if (first + k >= groups) break;
      unsigned a[Subs][4];
      #pragma unroll
      for (int sub = 0; sub < Subs; ++sub) {
        int part = (Bits == 4 ? t >> 1 : t) + sub * Bits;
        a[sub][0] = staged_word<GroupSize, Bits, RowVectors, CompactM8>(tile, buffer, g, k, part);
        a[sub][1] = 0u;
        a[sub][2] = staged_word<GroupSize, Bits, RowVectors, CompactM8>(tile, buffer, g, k, part + Bits / 2);
        a[sub][3] = 0u;
        if constexpr (Bits == 4) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) a[sub][j] = twinquant_integer_core::signed_bytes(a[sub][j], t & 1);
        }
      }
      float s0 = __half2float(tile.scales[buffer][g][k]);
      int sum[2] = {};
      #pragma unroll
      for (int sub = 0; sub < Subs; ++sub) {
        int part = (Bits == 4 ? t >> 1 : t) + sub * Bits;
        unsigned b[2] = {
            staged_word<GroupSize, Bits, RowVectors, CompactM8>(tile, buffer, sc + g, k, part),
            staged_word<GroupSize, Bits, RowVectors, CompactM8>(tile, buffer, sc + g, k, part + Bits / 2)};
        if constexpr (Bits == 4) {
          b[0] = twinquant_integer_core::signed_bytes(b[0], t & 1);
          b[1] = twinquant_integer_core::signed_bytes(b[1], t & 1);
        }
        int d[4];
        twinquant_integer_core::mma<Bits>(d, a[sub], b);
        if constexpr (Subs == 1) { sum[0] = d[0]; sum[1] = d[1]; }
        else { sum[0] += d[0]; sum[1] += d[1]; }
      }
      int c = sc + t * 2;
      float w0 = __half2float(tile.scales[buffer][c][k]);
      float w1 = __half2float(tile.scales[buffer][c + 1][k]);
      acc[0][0] = __fmaf_rn(float(sum[0]), __fmul_rn(s0, w0), acc[0][0]);
      acc[0][1] = __fmaf_rn(float(sum[1]), __fmul_rn(s0, w1), acc[0][1]);
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
  }
}

template<int GroupSize, typename T, int Bits, int RowVectors, bool CompactM8>
__global__ void gemm_m8_staged(
    const unsigned char* x, const half* xs, const unsigned char* w, const half* ws,
    const unsigned char* h, const half* hs, const unsigned char* a, const half* as,
    const float* bias, T* output, int m, int n, int groups, int rank_groups, bool native) {
  int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int col = blockIdx.x * 32 + warp * 8;
  float acc[1][4] = {};
  __shared__ M8StageTile<GroupSize, Bits, RowVectors, CompactM8> tile;
  staged_dots_m8<GroupSize, Bits, RowVectors, CompactM8>(acc, tile, x, xs, w, ws, 0, blockIdx.x * 32, 8, n, groups);
  float low[1][4] = {};
  twinquant_integer_core::dots<GroupSize, Bits, 1, true>(low, h, hs, a, as, 0, col, m, n, rank_groups);
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int r = lane >> 2;
    int c = col + (lane & 3) * 2 + i;
    if (c >= n) continue;
    float value = acc[0][i];
    if (native) {
      float l = float(T(__half2float(__float2half_rn(low[0][i]))));
      value = __fadd_rn(float(T(value)), l);
      value = float(T(value));
    } else {
      value = __fadd_rn(low[0][i], value);
    }
    if (bias) value = __fadd_rn(value, native ? float(T(bias[c])) : bias[c]);
    output[size_t(r) * n + c] = T(value);
  }
}

} // namespace twinquant_m8_stage
