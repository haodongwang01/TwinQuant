#pragma once
#include <cstdint>

namespace twinquant_measured_compact_stage512 {
inline bool choose(int64_t gs, int64_t bits, int64_t m, int64_t n, int64_t k,
                   int64_t rank, bool fused, int64_t tile, int64_t type, bool native) {
  if (!fused || bits != 8 || m != 8 || rank != 64 || tile != 32 || type != 2 || !native)
    return false;
  return (gs == 32 && n >= 1024 && (n % 32 == 0) && k >= 4096 && (k % 512 == 0)) ||
         (gs == 64 && n >= 1024 && (n % 32 == 0) && k >= 4096 && (k % 512 == 0));
}
} // namespace twinquant_measured_compact_stage512
