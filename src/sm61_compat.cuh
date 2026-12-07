// sm61_compat.cuh — Pascal GP102 (sm_61, Quadro P6000) native device primitives for sFNX.
//
// Pure Pascal sm_61 implementations (zero Volta sm_70+ PTX or Tensor Core code):
//   * fnx_nanosleep:          clock64() back-off spin
//   * fnx_match_any:          warp-uniform __shfl_sync / __ballot_sync match loop
//   * fnx_ld_acquire_sys_u32: ld.global.cv.u32 + membar.sys host-flag acquire load
#pragma once

__device__ __forceinline__ void fnx_nanosleep(unsigned ns) {
    // ~1.5 cycles a ns at P6000 boost (1.5-1.7 GHz); only a back-off, so the exact length does not matter
    const long long t0 = clock64();
    const long long cycles = (long long) ns * 3 / 2;
    while (clock64() - t0 < cycles) {
    }
}

// The lanes of `mask` whose v equals this lane's v. Every lane in mask calls it together (the callers
// pass the full warp, with out-of-range lanes holding a sentinel value).
__device__ __forceinline__ unsigned fnx_match_any(unsigned mask, unsigned v) {
    unsigned left = mask, mine = 0;
    while (left) {   // warp-uniform: `left` is built from ballots only
        const int leader = __ffs(left) - 1;
        const unsigned lv = __shfl_sync(mask, v, leader);
        const unsigned same = __ballot_sync(mask, v == lv);
        if (v == lv) mine = same;
        left &= ~same;
    }
    return mine;
}

// System-scope acquire load of a 32-bit flag written by the host (pinned UVA memory, src/engine.cu).
__device__ __forceinline__ unsigned fnx_ld_acquire_sys_u32(const volatile unsigned* flag) {
    unsigned f;
    asm volatile("ld.global.cv.u32 %0, [%1];\n\tmembar.sys;" : "=r"(f) : "l"(flag) : "memory");
    return f;
}
