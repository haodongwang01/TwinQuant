#pragma once

// H200 candidate policy, measured on the deployed GS32/GS64 shapes.
// Path: 0 original, 1 direct DP4A, 2 MMA partials, 3 DP4A partials, 4 complete-group DP4A.
// Unmeasured shapes/batches keep the original implementation.
namespace twinquant_tiny_policy {
struct Choice { int path=0; int lanes=8; int prefetch=1; int elements=8; bool vector_scales=false; };
inline Choice choose(int gs,int bits,int m,int n,int k,int rank,bool fused,int tile,bool packed_fp16=false) {
  if (tile<=0 || m>8) return {};
  // Explicit private experiment controls; ordinary callers use 16/32/64.
  const int coop_lanes=(tile-1000)/100,coop_chunks=(tile-1000)%100;
  if ((coop_lanes==4 || coop_lanes==8 || coop_lanes==16) &&
      (coop_chunks==2 || coop_chunks==4 || coop_chunks==8)) return {4,coop_lanes,coop_chunks};
  if (tile==508 || tile==516) return {1,8,tile-500,8,true};
  if (tile==608 || tile==616) return {1,8,tile-600,4,true};
  if (tile==408 || tile==416) return {1,8,tile-400,4};
  if (tile==200) return {1,8};
  if (tile==304 || tile==308 || tile==316 || tile==332) return {1,8,tile-300};
  if (tile==104 || tile==108 || tile==116) return {2,tile-100};
  if (tile==204 || tile==208 || tile==216) return {m<=2 ? 3 : 2,tile-200};
  if (!fused || rank!=64 || m<1 || m>8) return {};
  const bool exact_bucket = (m==1 || m==2 || m==4 || m==8);
  // G59: previously omitted Llama K/V; exact FP16 packed-mode measurements
  // cover resident and192-MiB streaming weights. No dtype/mode extrapolation.
  if (exact_bucket && packed_fp16 && gs==32 && bits==4 && k==4096 && n==1024)
    return m==1 ? Choice{4,16,8} : Choice{4,8,8};
  // G40: G26 measured both resident and 192-MiB streaming for M4/M8.
  if (m==4) {
    if (gs==32 && bits==4 && k==5120 && n==1024) return {4,8,8};
    if (gs==32 && bits==4 && k==4096 && n==4096) return {4,4,8};
    if (gs==32 && bits==8 && k==25600 && n==5120) return {4,4,2};
    if (gs==64 && bits==4 && k==4096 && n==1024) return {4,8,4};
  }
  if (m==8 && gs==32 && bits==4 && k==5120 && n==1024) return {4,4,8};
  // G29: both resident and >2x-L2 streaming measurements support these
  // exact deployed M1/M2 cases. No change for unmeasured shapes or M4/M8.
  if (exact_bucket && m<=2) {
    if (gs==32 && bits==4) {
      if (k==5120 && n==1024) return {4,16,4};
      if ((k==8192 && n==5120) || (k==4096 && n==4096)) return {4,8,8};
      if (m==2 && k==5120 && n==8192) return {4,4,8};
      if (m==1 && k==5120 && n==25600) return {4,4,4};
      if (m==1 && k==4096 && n==14336) return {4,8,4};
    }
    if (gs==32 && bits==8 && k==25600 && n==5120)
      return m==1 ? Choice{4,16,4} : Choice{4,8,4};
    if (gs==64 && bits==4 && k==4096) {
      if (n==1024) return {4,16,4};
      if (m==2 && n==4096) return {4,4,4};
      if (m==2 && n==12288) return {4,4,2};
    }
  }
  if (exact_bucket && gs==32 && bits==4 && m==1 && k==5120 && n==25600) return {1,8,8,8,true};
  if (exact_bucket && gs==32 && bits==4 && m==1 && k==4096 && n==14336) return {1,8,16,8,true};
  if (exact_bucket && gs==32 && bits==8 && m==2 && k==25600 && n==5120) return {1,8,8,8,true};
  if (gs==64 && k>=1024 && (k%64)==0) {
    const int groups = k / 64;
    if (bits==8) {
      if (m==1) return {4, (groups>=128 && n<=8192) ? 16 : 8, 2};
      if (m==2) return {4, 8, 2};
      return {};
    }
    if (bits==4) {
      if (n<=2048) {
        if (m<=2) return {4, 16, 4};
        if (m<=4) return {4, 8, 4};
        return {4, 4, 4};
      }
      if (n<=8192) {
        if (m<=2) return {4, 8, 4};
        if (m<=4) return {4, 4, 4};
        if (m<=6) return {4, 4, 2};
        return {};
      }
      if (m==1) return {4, 8, 4};
      if (m==2) return {4, 4, 4};
      return {};
    }
  }
  // Adaptive geometry-driven cooperative decode for general GS32 shapes & buckets M=1..8.
  if (gs==32 && k>=1024 && (k%128)==0) {
    const int groups = k / 32;
    if (bits==8) {
      if (m==1) return {4, (groups>=256 && n<=8192) ? 16 : 8, 4};
      if (m==2) return {4, 8, 4};
      if (m<=4) return {4, 8, 2};
      return {};
    }
    if (bits==4) {
      if (n<=2048) {
        if (m<=2) return {4, 16, 4};
        if (m<=4) return {4, 8, 8};
        return {4, 4, 8};
      }
      if (n<=8192) {
        if (m<=2) return {4, 8, 4};
        if (m<=4) return {4, 4, 8};
        if (m<=6) return {4, 4, 4};
        return {};
      }
      if (m==1) return {4, 8, 8};
      if (m<=4) return {4, 4, 4};
    }
  }
  return {};
}
}
