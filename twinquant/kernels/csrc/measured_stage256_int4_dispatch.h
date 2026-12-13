#pragma once
#include <cstdint>

namespace twinquant_measured_stage256_int4 {
inline bool choose(int64_t gs, int64_t bits, int64_t m, int64_t n, int64_t k,
                   int64_t rank, bool fused, int64_t tile, int64_t type, bool native) {
  if (!fused || bits != 4 || m != 8 || rank != 64 || tile != 16) return false;
  if (gs == 32 && ((type == 2 && native) || (type == 1 && !native)))
    return n >= 1024 && (n % 32 == 0) && k >= 2048 && (k % 256 == 0);
  if (gs == 64 && type == 2 && native)
    return n >= 1024 && (n % 32 == 0) && k >= 2048 && (k % 512 == 0);
  return false;
}
} // namespace twinquant_measured_stage256_int4
