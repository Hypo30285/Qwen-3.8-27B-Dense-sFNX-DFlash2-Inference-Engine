// Prompt chunk attention for Pascal sm_61 (GP102, 48 KB SMEM, zero WMMA / FP16 math).
// Partial (acc, max, sum) per head goes to part[owner card][row][head of ATT_OWN][HD + 2];
// k_pf_attn_merge merges across cards and applies the gate.
namespace {

constexpr int AP_THREADS = 256;
constexpr int AP_W = HD + 2;             // floats per partial: acc, max, sum
constexpr int AP61_PC = 64, AP61_KD = 32, AP61_KLD = AP61_PC + 1;
constexpr size_t AP_SMEM = sizeof(size_t) * (2 * AP61_PC) +
                           sizeof(float) * (ATT_QPK * HD + AP61_KD * AP61_KLD + ATT_QPK * AP61_PC + 7 * 16);
static_assert(AP_SMEM <= 48 * 1024, "k_pf_attn smem must fit 48 KB on sm_61");
static_assert(AP_THREADS == HD && HD % AP61_KD == 0 && AP61_KD == KV8_GROUP, "sm_61 k_pf_attn tile geometry");
static_assert(ATT_QPK <= 16, "a KV head's query heads fit in 16 slots");

__global__ void __launch_bounds__(AP_THREADS, 3) k_pf_attn(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                        const __half* __restrict__ vc, KvPages g, const int* __restrict__ pos0p,
                                                        const int* __restrict__ cells, const int* __restrict__ n_cells, int card,
                                                        int C, int r0, float* __restrict__ part) {
    // Pascal sm_61 FP32-FMA tiled online-softmax prompt attention (zero FP16 math, zero HMMA, ~24.6 KB SMEM):
    // 64 KV positions per tile, K streamed in KD=32 (= KV8_GROUP) slices into bank-conflict-free ks[32][65],
    // 4 head-groups x 2 position-halves (100% balanced for ATT_QPK=12), and register-accumulated P * V.
    extern __shared__ __align__(16) unsigned char ap_smem[];
    size_t* row_off = reinterpret_cast<size_t*>(ap_smem);                    // [AP61_PC]
    size_t* sc_off = row_off + AP61_PC;                                      // [AP61_PC]
    float* qs = reinterpret_cast<float*>(sc_off + AP61_PC);                  // [ATT_QPK][HD]
    float* ks = qs + ATT_QPK * HD;                                           // [AP61_KD][AP61_KLD]
    float* ps = ks + AP61_KD * AP61_KLD;                                     // [ATT_QPK][AP61_PC]
    float* sm = ps + ATT_QPK * AP61_PC;                                      // [16]
    float* sz = sm + 16;                                                     // [16]
    float* ssc = sz + 16;                                                    // [16]
    float* s_mx = ssc + 16;                                                  // [16][2]
    float* s_ps = s_mx + 32;                                                 // [16][2]

    const int t = r0 + blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * QSA_MAXSEL : nullptr;
    const int ctx = list ? n_cells[t] : kv_owned(*pos0p + t, card);

    for (int e = tid; e < ATT_QPK * HD; e += AP_THREADS) {
        const int r = e / HD, d = e % HD;
        qs[e] = qg[((size_t) t * NQH + kvh * ATT_QPK + r) * 2 * HD + d];
    }
    if (tid < 16) {
        sm[tid] = -INFINITY;
        sz[tid] = 0.f;
    }
    float o[ATT_QPK] = {};
    __syncthreads();

    const float scale = rsqrtf((float) HD);
    constexpr int AP61_HPG = (ATT_QPK + 3) / 4;
    const int hg = warp >> 1, ph = warp & 1, p_lane = ph * 32 + lane;
    const int kp = tid >> 2, kd8 = tid & 3;

    for (int c0 = 0; c0 < ctx; c0 += AP61_PC) {
        const int np = min(AP61_PC, ctx - c0);
        if (tid < np) {
            const int pos = list ? list[c0 + tid] : (c0 + tid);
            if (g.q8) {
                row_off[tid] = kvq_row(g, pos) + (size_t) kvh * HD;
                sc_off[tid] = kvq_scale(g, pos) + ((size_t) kvh * HD) / KV8_GROUP;
            } else {
                row_off[tid] = kvp_row(g, pos) + (size_t) kvh * HD;
            }
        }
        __syncthreads();

        float sacc[AP61_HPG] = {};
        for (int d0 = 0; d0 < HD; d0 += AP61_KD) {
            if (kp < np) {
                if (g.q8) {
                    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(
                        reinterpret_cast<const int8_t*>(kc) + row_off[kp] + d0 + kd8 * 8));
                    const float sc = __half2float(__ldg(kc + sc_off[kp] + (d0 >> 5)));
                    const uint32_t qw[2] = {qv.x, qv.y};
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        ks[(kd8 * 8 + w * 4 + 0) * AP61_KLD + kp] = (float) (int8_t) (qw[w] & 0xFFu) * sc;
                        ks[(kd8 * 8 + w * 4 + 1) * AP61_KLD + kp] = (float) (int8_t) ((qw[w] >> 8) & 0xFFu) * sc;
                        ks[(kd8 * 8 + w * 4 + 2) * AP61_KLD + kp] = (float) (int8_t) ((qw[w] >> 16) & 0xFFu) * sc;
                        ks[(kd8 * 8 + w * 4 + 3) * AP61_KLD + kp] = (float) (int8_t) (qw[w] >> 24) * sc;
                    }
                } else {
                    const uint4 kv4 = __ldg(reinterpret_cast<const uint4*>(kc + row_off[kp] + d0 + kd8 * 8));
                    const uint32_t hw[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        ks[(kd8 * 8 + w * 2 + 0) * AP61_KLD + kp] = __half2float(__ushort_as_half((uint16_t) (hw[w] & 0xFFFFu)));
                        ks[(kd8 * 8 + w * 2 + 1) * AP61_KLD + kp] = __half2float(__ushort_as_half((uint16_t) (hw[w] >> 16)));
                    }
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) ks[(kd8 * 8 + k) * AP61_KLD + kp] = 0.f;
            }
            __syncthreads();
#pragma unroll 4
            for (int d = 0; d < AP61_KD; ++d) {
                const float kv = ks[d * AP61_KLD + p_lane];
#pragma unroll
                for (int k = 0; k < AP61_HPG; ++k) {
                    const int hh = hg * AP61_HPG + k;
                    if (hh < ATT_QPK) sacc[k] = fmaf(qs[hh * HD + d0 + d], kv, sacc[k]);
                }
            }
            __syncthreads();
        }

        float sv[AP61_HPG];
#pragma unroll
        for (int k = 0; k < AP61_HPG; ++k) {
            const int hh = hg * AP61_HPG + k;
            if (hh < ATT_QPK) {
                sv[k] = p_lane < np ? sacc[k] * scale : -INFINITY;
                const float lmx = wmax(sv[k]);
                if (lane == 0) s_mx[hh * 2 + ph] = lmx;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < AP61_HPG; ++k) {
            const int hh = hg * AP61_HPG + k;
            if (hh < ATT_QPK) {
                const float mx = fmaxf(s_mx[hh * 2 + 0], s_mx[hh * 2 + 1]);
                const float mn = fmaxf(sm[hh], mx);
                const float w = p_lane < np ? __expf(sv[k] - mn) : 0.f;
                ps[hh * AP61_PC + p_lane] = w;
                const float lps = wsum(w);
                if (lane == 0) s_ps[hh * 2 + ph] = lps;
            }
        }
        __syncthreads();
        if (tid < ATT_QPK) {
            const float mo = sm[tid];
            const float mx = fmaxf(s_mx[tid * 2 + 0], s_mx[tid * 2 + 1]);
            const float mn = fmaxf(mo, mx);
            const float sc = mo == -INFINITY ? 0.f : __expf(mo - mn);
            ssc[tid] = sc;
            sz[tid] = sz[tid] * sc + (s_ps[tid * 2 + 0] + s_ps[tid * 2 + 1]);
            sm[tid] = mn;
        }
        __syncthreads();

#pragma unroll
        for (int hh = 0; hh < ATT_QPK; ++hh) o[hh] *= ssc[hh];
        if (g.q8) {
            const int8_t* vq = reinterpret_cast<const int8_t*>(vc);
            const int sc_dim = tid >> 5;
#pragma unroll 2
            for (int p = 0; p < np; ++p) {
                const float vval = (float) __ldg(vq + row_off[p] + tid) * __half2float(__ldg(vc + sc_off[p] + sc_dim));
#pragma unroll
                for (int hh = 0; hh < ATT_QPK; ++hh) o[hh] = fmaf(ps[hh * AP61_PC + p], vval, o[hh]);
            }
        } else {
#pragma unroll 2
            for (int p = 0; p < np; ++p) {
                const float vval = __half2float(__ldg(vc + row_off[p] + tid));
#pragma unroll
                for (int hh = 0; hh < ATT_QPK; ++hh) o[hh] = fmaf(ps[hh * AP61_PC + p], vval, o[hh]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < ATT_QPK; ++r) {
        const int h = kvh * ATT_QPK + r, k = h / ATT_OWN, hl = h % ATT_OWN;
        float* dst = part + (((size_t) k * C + t) * ATT_OWN + hl) * AP_W;
        dst[tid] = o[r];
        if (tid == 0) {
            dst[HD] = sm[r];
            dst[HD + 1] = sz[r];
        }
    }
}

// this card's heads: its own partial and the others' (from card g + 1 in slot 0, g + 2 in slot 1, ...), merged; the gate
__global__ void __launch_bounds__(HD) k_pf_attn_merge(const float* __restrict__ own, const float* __restrict__ recv,
                                                      const float* __restrict__ qg, float* __restrict__ out, int C, int card) {
    const int t = blockIdx.x, hl = blockIdx.y, i = threadIdx.x;
    const size_t at = ((size_t) t * ATT_OWN + hl) * AP_W;
    float m = own[at + HD], z = own[at + HD + 1], a = own[at + i];
#pragma unroll
    for (int k = 0; k < NCARD - 1; ++k) {
        const float* src = recv + (size_t) k * C * ATT_OWN * AP_W + at;
        att_merge(m, z, a, src[HD], src[HD + 1], src[i]);
    }
    const int hg = card * ATT_OWN + hl;
    out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
}

}  // namespace
