#pragma once
#include <cstdint>

namespace twinquant_aligned_staging {
// Called only after full operand validation. These are actual view pointers.
inline bool eligible(int64_t gs, int64_t bits, int64_t m, int64_t groups,
                     int64_t tile, uintptr_t x, uintptr_t xs,
                     uintptr_t w, uintptr_t ws) {
  if ((gs != 32 && gs != 64) || (bits != 4 && bits != 8) || m <= 8 ||
      groups <= 0 || (tile != 16 && tile != 32 && tile != 64) ||
      !x || !xs || !w || !ws) return false;
  const int64_t staging_groups = (gs == 32 ? 32 : 16) / bits;
  const uintptr_t scale_mask = staging_groups * sizeof(uint16_t) - 1;
  return groups % staging_groups == 0 && ((x | w) & uintptr_t(15)) == 0 &&
         ((xs | ws) & scale_mask) == 0;
}
}
