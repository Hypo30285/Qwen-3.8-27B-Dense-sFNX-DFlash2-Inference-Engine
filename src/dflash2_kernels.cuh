// Pascal (sm_61) CUDA kernels for DFlash 2 block-diffusion drafting (FNX_MODEL=27b).
// All kernels enforce: 0 HFMA2/HMUL2/HADD2/HMMA, 0 trap, <= 48 KB SMEM, STACK:0.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "dflash2.hpp"
#include "s27_impl.hpp"

namespace fnx {

// Block reduction over 128 threads (4 warps) using 4 floats of shared memory.
__device__ __forceinline__ float df_sum128(float v, float* sh) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) s += sh[w];
    __syncthreads();
    return s;
}

// RMSNorm over T rows of N floats starting at row0 of src, writing optional FP32 dst and/or split-Q8 (tq, td).
static __global__ void __launch_bounds__(1024)
k_df_rms_norm_q8(const float* __restrict__ src, const float* __restrict__ w, float* __restrict__ dst,
                 int8_t* __restrict__ tq, float* __restrict__ td, float eps, int row0) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* x = src + (size_t) (row0 + t) * N;
    float q = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = x[i];
        q += v * v;
    }
    const float s = rsqrtf(s27_block_sum(q, sh) / (float) N + eps);
    const int lane = threadIdx.x & 31;
    for (int bl = threadIdx.x >> 5; bl < N / 32; bl += blockDim.x >> 5) {
        const int i = bl * 32 + lane;
        const float v = x[i] * s * w[i];
        if (dst) dst[(size_t) t * N + i] = v;
        if (!tq) continue;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax / 127.0f;
        tq[(size_t) t * N + i] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
        if (lane == 0) td[(size_t) t * (N / 32) + bl] = __half2float(__float2half(d));
    }
}

// Quantize T rows of N FP32 values directly into split-Q8 (tq, td).
static __global__ void __launch_bounds__(256)
k_df_f32_to_q8(const float* __restrict__ src, int8_t* __restrict__ tq, float* __restrict__ td) {
    const int bl = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int i = bl * 32 + lane;
    const float v = src[(size_t) t * N + i];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    tq[(size_t) t * N + i] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (lane == 0) td[(size_t) t * (N / 32) + bl] = __half2float(__float2half(d));
}

// Convert C rows of N FP32 values to FP16 (starting at src + row0 * N).
static __global__ void __launch_bounds__(256)
k_df_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = __float2half(src[i]);
}

// Accumulate dst[i] += src[i].
static __global__ void __launch_bounds__(256)
k_df_add_inplace(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] += src[i];
}

// Fused DFlash2 dynamic grouped causal conv (kernel_size = 2, group_size = 16, H = N = 5120).
// Preserves exact llama.cpp FP32 operation order (__fadd_rn / __fmul_rn, no FMA contraction).
// Grid: dim3(N / 256, B), Block: 256 (8 warps = 8 contiguous 32-element Q8_1 blocks).
template <int SIDE, bool DO_Q8, bool ADD_RES>
static __global__ void __launch_bounds__(256)
k_df_conv_k2(const float* __restrict__ hidden, const float* __restrict__ dynamic, const float* __restrict__ base,
             float* __restrict__ dst, int8_t* __restrict__ tq, float* __restrict__ td) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int h = b * 32 + lane;
    const int t = blockIdx.y;
    const int g = h / DF_CG;

    const float* base_side = base + (size_t) SIDE * (2 * N);
    const float b0 = base_side[h];
    const float b1 = base_side[N + h];

    const float* dyn_p = dynamic + (size_t) t * DF_CPROJ + (size_t) SIDE * (2 * DF_NGROUPS) + g;
    const float c0 = dyn_p[0];
    const float c1 = dyn_p[DF_NGROUPS];

    const float w0 = __fadd_rn(c0, b0);
    const float v0 = hidden[(size_t) t * N + h];
    const float t0 = __fmul_rn(w0, v0);

    const float w1 = __fadd_rn(c1, b1);
    const float v1 = (t > 0) ? hidden[(size_t) (t - 1) * N + h] : 0.0f;
    const float t1 = __fmul_rn(w1, v1);

    const float out = __fadd_rn(t0, t1);
    if constexpr (ADD_RES) {
        dst[(size_t) t * N + h] += out;
    } else if (dst) {
        dst[(size_t) t * N + h] = out;
    }
    if constexpr (DO_Q8) {
        float amax = fabsf(out);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax / 127.0f;
        tq[(size_t) t * N + h] = amax == 0.0f ? 0 : (int8_t) roundf(out / d);
        if (lane == 0) td[(size_t) t * (N / 32) + b] = __half2float(__float2half(d));
    }
}

// Write injected context K/V rows into one DFlash2 layer's circular KV ring buffer [DF_KV_CAP][2][DF_NKV][DF_HD].
// Input kv_raw: [T][2 * DF_NKV * DF_HD] FP32 stacked [K_heads | V_heads].
// Grid: dim3(2 * DF_NKV, T), Block: DF_HD (128).
static __global__ void __launch_bounds__(DF_HD)
k_df_inject_kv(const float* __restrict__ kv_raw, const float* __restrict__ kn, __half* __restrict__ kv_layer_pool,
               const int* __restrict__ pos0p, int pos0_val, float eps, float rope_base) {
    __shared__ float sh[4];
    __shared__ float x[DF_HD];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int pos = (pos0p ? *pos0p : pos0_val) + t;
    const int slot = pos % DF_KV_CAP;
    const float* row = kv_raw + (size_t) t * (2 * DF_NKV * DF_HD);
    __half* dst_slot = kv_layer_pool + (size_t) slot * (2 * DF_NKV * DF_HD);
    if (h >= DF_NKV) {
        const int vh = h - DF_NKV;
        dst_slot[(size_t) (DF_NKV + vh) * DF_HD + i] = __float2half_rn(row[(size_t) (DF_NKV + vh) * DF_HD + i]);
        return;
    }
    const float v = row[(size_t) h * DF_HD + i];
    const float ms = df_sum128(v * v, sh) / (float) DF_HD;
    x[i] = v * rsqrtf(ms + eps) * kn[i];
    __syncthreads();
    if (i < DF_NROT / 2) {
        const float theta = (float) pos * powf(rope_base, -2.0f * (float) i / (float) DF_NROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = x[i], x1 = x[i + DF_NROT / 2];
        x[i] = x0 * cs - x1 * sn;
        x[i + DF_NROT / 2] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    dst_slot[(size_t) h * DF_HD + i] = __float2half_rn(x[i]);
}

// Prepare noise-block Q, K, V: Q normed+RoPE'd in-place in qkv; K normed+RoPE'd -> blk_kv; V -> blk_kv.
// Grid: dim3(DF_NQ + 2 * DF_NKV, B), Block: DF_HD (128).
static __global__ void __launch_bounds__(DF_HD)
k_df_blk_prep(float* __restrict__ qkv, const float* __restrict__ qn, const float* __restrict__ kn,
              __half* __restrict__ blk_kv, const int* __restrict__ pos0p, float eps, float rope_base) {
    __shared__ float sh[4];
    __shared__ float x[DF_HD];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0p + t;
    float* row = qkv + (size_t) t * DF_QKV;
    if (h >= DF_NQ + DF_NKV) {
        const int vh = h - DF_NQ - DF_NKV;
        blk_kv[(size_t) t * (2 * DF_NKV * DF_HD) + (size_t) (DF_NKV + vh) * DF_HD + i] =
            __float2half_rn(row[(size_t) (DF_NQ + DF_NKV + vh) * DF_HD + i]);
        return;
    }
    const bool is_q = h < DF_NQ;
    float* p = is_q ? (row + (size_t) h * DF_HD) : (row + (size_t) (DF_NQ + (h - DF_NQ)) * DF_HD);
    const float* w = is_q ? qn : kn;
    const float v = p[i];
    const float ms = df_sum128(v * v, sh) / (float) DF_HD;
    x[i] = v * rsqrtf(ms + eps) * w[i];
    __syncthreads();
    if (i < DF_NROT / 2) {
        const float theta = (float) pos * powf(rope_base, -2.0f * (float) i / (float) DF_NROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = x[i], x1 = x[i + DF_NROT / 2];
        x[i] = x0 * cs - x1 * sn;
        x[i + DF_NROT / 2] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    if (is_q) p[i] = x[i];
    else blk_kv[(size_t) t * (2 * DF_NKV * DF_HD) + (size_t) (h - DF_NQ) * DF_HD + i] = __float2half_rn(x[i]);
}

// Non-causal SWA GQA attention for DFlash2 noise block [B] over injected KV ring [0, pos0) + blk_kv [0, B).
// Exact SWA window: p0 in [max(0, (pos0 + t) - (swa_window - 1)), pos0 - 1] union noise block [pos0, pos0 + B - 1].
// Grid: dim3(DF_ASPLIT, B, DF_NKV), Block: 128 (4 warps, 4 dims per lane via uint2 loads).
static __global__ void __launch_bounds__(128, 4)
k_df_attn(const float* __restrict__ qkv, const __half* __restrict__ kv_layer_pool, const __half* __restrict__ blk_kv,
          const int* __restrict__ pos0p, int B, int swa_window, float* __restrict__ part) {
    const int s = blockIdx.x, t = blockIdx.y, kvh = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = *pos0p;
    const int p1 = pos0 + t;
    const int ctx_lo = max(0, p1 - (swa_window - 1));
    const int n_ctx = max(0, pos0 - ctx_lo);
    const int total = n_ctx + B;
    const int chunk = (total + DF_ASPLIT - 1) / DF_ASPLIT;
    const int i0 = s * chunk;
    const int i1 = min(total, i0 + chunk);

    __shared__ union {
        float sq[DF_QPK][4][32];
        struct {
            float wm[4], wl[4], wa[4][DF_HD];
        } red;
    } smem;

    const float* qrow = qkv + (size_t) t * DF_QKV;
    constexpr float kq_scale = 0.08838834764831845f;   // 1 / sqrt(128)
    for (int hh = 0; hh < DF_QPK; ++hh) {
        const int h = kvh * DF_QPK + hh;
        const int d = threadIdx.x;
        smem.sq[hh][d & 3][d >> 2] = qrow[(size_t) h * DF_HD + d] * kq_scale;
    }
    __syncthreads();

    float m[DF_QPK], l[DF_QPK], acc[DF_QPK][4];
#pragma unroll
    for (int hh = 0; hh < DF_QPK; ++hh) {
        m[hh] = -INFINITY;
        l[hh] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[hh][j] = 0.f;
    }

    for (int idx = i0 + warp; idx < i1; idx += 4) {
        const __half* k_base;
        const __half* v_base;
        if (idx < n_ctx) {
            const int slot = (ctx_lo + idx) % DF_KV_CAP;
            const __half* base = kv_layer_pool + (size_t) slot * (2 * DF_NKV * DF_HD);
            k_base = base + (size_t) kvh * DF_HD + lane * 4;
            v_base = base + (size_t) (DF_NKV + kvh) * DF_HD + lane * 4;
        } else {
            const int bt = idx - n_ctx;
            const __half* base = blk_kv + (size_t) bt * (2 * DF_NKV * DF_HD);
            k_base = base + (size_t) kvh * DF_HD + lane * 4;
            v_base = base + (size_t) (DF_NKV + kvh) * DF_HD + lane * 4;
        }
        const uint2 kr = *reinterpret_cast<const uint2*>(k_base);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kr);
        const float2 kf0 = __half22float2(k2[0]), kf1 = __half22float2(k2[1]);
        const float kf[4] = {kf0.x, kf0.y, kf1.x, kf1.y};

        const uint2 vr = *reinterpret_cast<const uint2*>(v_base);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vr);
        const float2 vf0 = __half22float2(v2[0]), vf1 = __half22float2(v2[1]);
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};

#pragma unroll
        for (int hh = 0; hh < DF_QPK; ++hh) {
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) d = fmaf(smem.sq[hh][j][lane], kf[j], d);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            const float mn = fmaxf(m[hh], d);
            const float c = __expf(m[hh] - mn);
            const float e = __expf(d - mn);
            l[hh] = l[hh] * c + e;
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[hh][j] = fmaf(acc[hh][j], c, e * vf[j]);
            m[hh] = mn;
        }
    }

#pragma unroll
    for (int hh = 0; hh < DF_QPK; ++hh) {
        __syncthreads();
        if (lane == 0) smem.red.wm[warp] = m[hh], smem.red.wl[warp] = l[hh];
#pragma unroll
        for (int j = 0; j < 4; ++j) smem.red.wa[warp][lane * 4 + j] = acc[hh][j];
        __syncthreads();
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, smem.red.wm[w]);
        const int h = kvh * DF_QPK + hh;
        float* out = part + (((size_t) t * DF_NQ + h) * DF_ASPLIT + s) * (DF_HD + 2);
        const int d = threadIdx.x;
        float a = 0.f;
        if (M != -INFINITY) {
#pragma unroll
            for (int w = 0; w < 4; ++w) a += smem.red.wa[w][d] * __expf(smem.red.wm[w] - M);
        }
        out[d] = a;
        if (d == 0) {
            float L = 0.f;
            if (M != -INFINITY) {
#pragma unroll
                for (int w = 0; w < 4; ++w) L += smem.red.wl[w] * __expf(smem.red.wm[w] - M);
            }
            out[DF_HD] = M;
            out[DF_HD + 1] = L;
        }
    }
}

// Merge attention splits (ungated) and quantize directly into split-Q8 (tq, td) of rows [B][DF_NQ * DF_HD].
// Grid: dim3(B, DF_NQ), Block: DF_HD (128 = 4 warps = 4 Q8_1 blocks per head).
static __global__ void __launch_bounds__(DF_HD)
k_df_attn_merge_q8(const float* __restrict__ part, int8_t* __restrict__ tq, float* __restrict__ td) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* ps = part + ((size_t) t * DF_NQ + h) * DF_ASPLIT * (DF_HD + 2);
    float M = -INFINITY;
#pragma unroll
    for (int s = 0; s < DF_ASPLIT; ++s) M = fmaxf(M, ps[(size_t) s * (DF_HD + 2) + DF_HD]);
    float a = 0.f, L = 0.f;
#pragma unroll
    for (int s = 0; s < DF_ASPLIT; ++s) {
        const float* p = ps + (size_t) s * (DF_HD + 2);
        if (p[DF_HD] == -INFINITY) continue;
        const float e = __expf(p[DF_HD] - M);
        a = fmaf(p[d], e, a);
        L = fmaf(p[DF_HD + 1], e, L);
    }
    const float v = a / L;
    const size_t idx = ((size_t) t * DF_NQ + h) * DF_HD + d;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = amax / 127.0f;
    tq[idx] = amax == 0.0f ? 0 : (int8_t) roundf(v / sc);
    if ((d & 31) == 0)
        td[(size_t) t * (DF_NQ * DF_HD / 32) + h * (DF_HD / 32) + (d >> 5)] = __half2float(__float2half(sc));
}

}  // namespace fnx
