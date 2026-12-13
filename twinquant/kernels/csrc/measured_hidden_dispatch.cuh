#pragma once
#include <cstdint>

// G61's44 measured hidden shape/batch pairs; no extrapolation to other casts.
namespace twinquant_measured_hidden {
struct Choice { bool complete=false; int dp_chunk=0; };
inline Choice choose(int64_t gs,int64_t bits,int64_t m,int64_t k,int64_t rank,
                     bool bfloat,bool branch_major) {
  if (!(m==1 || m==2 || m==4 || m==8)) return {};
  if (branch_major ? !(rank==128 || rank==192) : rank!=64) return {};
  bool measured=false;
  if (gs==32) {
    measured=(!bfloat && bits==4 && k==4096) ||
      (bfloat && ((bits==4 && branch_major && k==5120) ||
                  (!branch_major && ((bits==4 && k==8192) || (bits==8 && k==25600)))));
  } else if (gs==64 && bfloat) {
    measured=(bits==4 && k==4096) || (bits==8 && !branch_major && k==12288);
  }
  if (!measured) return {};
  int chunk=0;
  if (!branch_major) {
    if (gs==32 && bits==4) {
      if (k==4096 && m==1) chunk=2;
      else if ((k==4096 && m==2) || (k==8192 && m==1)) chunk=1;
    } else if (gs==64 && ((bits==4 && k==4096 && m<=2) || (bits==8 && k==12288 && m==1))) chunk=1;
  }
  return {true,chunk};
}

// One existing-GEMM choice measured independently in G59, with all overrides retained.
inline int output_tile(int64_t gs,int64_t bits,int64_t m,int64_t n,int64_t k,
                       int64_t rank,bool fused,int tile,bool native,bool bfloat) {
  return gs==32 && bits==8 && m==8 && n==5120 && k==25600 && rank==64 &&
         fused && tile==32 && native && bfloat ? 16 : tile;
}
}
