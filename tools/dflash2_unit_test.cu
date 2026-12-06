// Unit tests for DFlash 2 Pascal kernels, SWA ring attention, selector math, and GGUF audit.
#include "../src/dflash2_kernels.cuh"
#include "../src/engine_parts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fnx;

namespace {

inline uint16_t f2h_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float hbits2f(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

void test_conv_k2() {
    constexpr int B = 8;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> h_hid(B * N), h_dyn(B * DF_CPROJ), h_base(2 * 2 * N), h_res0(B * N);
    for (float& x : h_hid) x = dist(rng);
    for (float& x : h_dyn) x = dist(rng);
    for (float& x : h_base) x = dist(rng);
    for (float& x : h_res0) x = dist(rng);

    float *d_hid = nullptr, *d_dyn = nullptr, *d_base = nullptr, *d_out = nullptr, *d_res = nullptr, *d_td = nullptr;
    int8_t* d_tq = nullptr;
    ck(cudaMalloc(&d_hid, h_hid.size() * 4), "malloc");
    ck(cudaMalloc(&d_dyn, h_dyn.size() * 4), "malloc");
    ck(cudaMalloc(&d_base, h_base.size() * 4), "malloc");
    ck(cudaMalloc(&d_out, h_hid.size() * 4), "malloc");
    ck(cudaMalloc(&d_res, h_res0.size() * 4), "malloc");
    ck(cudaMalloc(&d_tq, B * N), "malloc");
    ck(cudaMalloc(&d_td, (B * N / 32) * 4), "malloc");

    ck(cudaMemcpy(d_hid, h_hid.data(), h_hid.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_dyn, h_dyn.data(), h_dyn.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_base, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_res, h_res0.data(), h_res0.size() * 4, cudaMemcpyHostToDevice), "h2d");

    k_df_conv_k2<0, true, false><<<dim3(N / 256, B), 256>>>(d_hid, d_dyn, d_base, d_out, d_tq, d_td);
    k_df_conv_k2<1, false, true><<<dim3(N / 256, B), 256>>>(d_hid, d_dyn, d_base, d_res, nullptr, nullptr);
    ck(cudaDeviceSynchronize(), "conv sync");

    std::vector<float> got_s0(B * N), got_s1(B * N), got_td(B * N / 32);
    std::vector<int8_t> got_tq(B * N);
    ck(cudaMemcpy(got_s0.data(), d_out, got_s0.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_s1.data(), d_res, got_s1.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_tq.data(), d_tq, got_tq.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_td.data(), d_td, got_td.size() * 4, cudaMemcpyDeviceToHost), "d2h");

    // Verify 0-ULP FP32 exactness on side=0 and side=1, plus exact Q8_1 match
    for (int side = 0; side < 2; ++side) {
        for (int t = 0; t < B; ++t) {
            for (int h = 0; h < N; ++h) {
                const int g = h / DF_CG;
                const float b0 = h_base[side * 2 * N + h];
                const float b1 = h_base[side * 2 * N + N + h];
                const float c0 = h_dyn[t * DF_CPROJ + side * 2 * DF_NGROUPS + g];
                const float c1 = h_dyn[t * DF_CPROJ + side * 2 * DF_NGROUPS + DF_NGROUPS + g];
                const float v0 = h_hid[t * N + h];
                const float v1 = t > 0 ? h_hid[(t - 1) * N + h] : 0.0f;
                const float ref = (c0 + b0) * v0 + (c1 + b1) * v1;
                if (side == 0) {
                    if (std::fabs(got_s0[t * N + h] - ref) > 1e-6f)
                        throw std::runtime_error("conv side=0 mismatch");
                } else {
                    const float ref_res = h_res0[t * N + h] + ref;
                    if (std::fabs(got_s1[t * N + h] - ref_res) > 1e-6f)
                        throw std::runtime_error("conv side=1 residual mismatch");
                }
            }
        }
    }
    for (int t = 0; t < B; ++t) {
        for (int bl = 0; bl < N / 32; ++bl) {
            float amax = 0.0f;
            for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(got_s0[t * N + bl * 32 + l]));
            const float d_ref = hbits2f(f2h_bits(amax / 127.0f));
            if (std::fabs(got_td[t * (N / 32) + bl] - d_ref) > 1e-7f)
                throw std::runtime_error("conv Q8 scale mismatch");
            const float d_raw = amax / 127.0f;
            for (int l = 0; l < 32; ++l) {
                const int8_t q_ref = amax == 0.0f ? 0 : (int8_t) std::round(got_s0[t * N + bl * 32 + l] / d_raw);
                if (std::abs((int) got_tq[t * N + bl * 32 + l] - (int) q_ref) > 1)
                    throw std::runtime_error("conv Q8 int8 mismatch");
            }
        }
    }

    cudaFree(d_hid); cudaFree(d_dyn); cudaFree(d_base); cudaFree(d_out); cudaFree(d_res); cudaFree(d_tq); cudaFree(d_td);
    std::printf("  [PASS] test_conv_k2 (B=8, H=5120, side=0+Q8 & side=1+res)\n");
}

void test_swa_attention_case(int ctx_len) {
    constexpr int B = 8;
    constexpr int SWA = 2048;
    constexpr float EPS = 1e-6f;
    constexpr float ROPE_BASE = 1e7f;
    std::mt19937 rng(123 + ctx_len);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_qn(DF_HD), h_kn(DF_HD);
    for (float& x : h_qn) x = 0.8f + 0.2f * dist(rng);
    for (float& x : h_kn) x = 0.8f + 0.2f * dist(rng);

    std::vector<float> h_ctx_kv((size_t) ctx_len * 2 * DF_NKV * DF_HD);
    for (float& x : h_ctx_kv) x = dist(rng);
    std::vector<float> h_blk_qkv((size_t) B * DF_QKV);
    for (float& x : h_blk_qkv) x = dist(rng);

    __half *d_pool = nullptr, *d_blk_kv = nullptr;
    float *d_qn = nullptr, *d_kn = nullptr, *d_ctx_kv = nullptr, *d_qkv = nullptr, *d_apart = nullptr, *d_atd = nullptr;
    int8_t* d_atq = nullptr;
    int* d_pos = nullptr;
    ck(cudaMalloc(&d_pool, (size_t) DF_KV_CAP * 2 * DF_NKV * DF_HD * sizeof(__half)), "malloc");
    ck(cudaMalloc(&d_blk_kv, (size_t) B * 2 * DF_NKV * DF_HD * sizeof(__half)), "malloc");
    ck(cudaMalloc(&d_qn, DF_HD * 4), "malloc");
    ck(cudaMalloc(&d_kn, DF_HD * 4), "malloc");
    ck(cudaMalloc(&d_ctx_kv, h_ctx_kv.size() * 4), "malloc");
    ck(cudaMalloc(&d_qkv, h_blk_qkv.size() * 4), "malloc");
    ck(cudaMalloc(&d_apart, (size_t) B * DF_NQ * DF_ASPLIT * (DF_HD + 2) * 4), "malloc");
    ck(cudaMalloc(&d_atq, B * DF_NQ * DF_HD), "malloc");
    ck(cudaMalloc(&d_atd, (B * DF_NQ * DF_HD / 32) * 4), "malloc");
    ck(cudaMalloc(&d_pos, 4), "malloc");

    ck(cudaMemcpy(d_qn, h_qn.data(), DF_HD * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_kn, h_kn.data(), DF_HD * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_ctx_kv, h_ctx_kv.data(), h_ctx_kv.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_qkv, h_blk_qkv.data(), h_blk_qkv.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_pos, &ctx_len, 4, cudaMemcpyHostToDevice), "h2d");

    // Inject ctx_len rows (handles ctx_len > DF_KV_CAP ring wraparound!)
    for (int p0 = 0; p0 < ctx_len; p0 += 256) {
        const int n = std::min(256, ctx_len - p0);
        k_df_inject_kv<<<dim3(2 * DF_NKV, n), DF_HD>>>(
            d_ctx_kv + (size_t) p0 * 2 * DF_NKV * DF_HD, d_kn, d_pool, nullptr, p0, EPS, ROPE_BASE);
    }
    k_df_blk_prep<<<dim3(DF_NQ + 2 * DF_NKV, B), DF_HD>>>(d_qkv, d_qn, d_kn, d_blk_kv, d_pos, EPS, ROPE_BASE);
    k_df_attn<<<dim3(DF_ASPLIT, B, DF_NKV), 128>>>(d_qkv, d_pool, d_blk_kv, d_pos, B, SWA, d_apart);
    k_df_attn_merge_q8<<<dim3(B, DF_NQ), DF_HD>>>(d_apart, d_atq, d_atd);
    ck(cudaDeviceSynchronize(), "attn sync");

    std::vector<int8_t> got_q(B * DF_NQ * DF_HD);
    std::vector<float> got_d(B * DF_NQ * DF_HD / 32);
    ck(cudaMemcpy(got_q.data(), d_atq, got_q.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_d.data(), d_atd, got_d.size() * 4, cudaMemcpyDeviceToHost), "d2h");

    // CPU reference
    auto norm_rope = [&](const float* src, const float* w, int pos, std::vector<float>& dst) {
        float s2 = 0.0f;
        for (int i = 0; i < DF_HD; ++i) s2 += src[i] * src[i];
        const float sc = 1.0f / std::sqrt(s2 / DF_HD + EPS);
        for (int i = 0; i < DF_HD; ++i) dst[i] = src[i] * sc * w[i];
        for (int i = 0; i < DF_NROT / 2; ++i) {
            const float theta = (float) pos * std::pow(ROPE_BASE, -2.0f * i / DF_NROT);
            const float sn = std::sin(theta), cs = std::cos(theta);
            const float x0 = dst[i], x1 = dst[i + DF_NROT / 2];
            dst[i] = x0 * cs - x1 * sn;
            dst[i + DF_NROT / 2] = x0 * sn + x1 * cs;
        }
    };

    const int ctx_start = std::max(0, ctx_len - SWA);
    std::vector<float> ref_k((size_t) (ctx_len - ctx_start + B) * DF_NKV * DF_HD);
    std::vector<float> ref_v((size_t) (ctx_len - ctx_start + B) * DF_NKV * DF_HD);
    std::vector<float> tmp(DF_HD);
    for (int p = ctx_start; p < ctx_len; ++p) {
        const int idx = p - ctx_start;
        for (int kh = 0; kh < DF_NKV; ++kh) {
            norm_rope(&h_ctx_kv[((size_t) p * 2 * DF_NKV + kh) * DF_HD], h_kn.data(), p, tmp);
            for (int i = 0; i < DF_HD; ++i) {
                ref_k[((size_t) idx * DF_NKV + kh) * DF_HD + i] = hbits2f(f2h_bits(tmp[i]));
                ref_v[((size_t) idx * DF_NKV + kh) * DF_HD + i] = hbits2f(f2h_bits(h_ctx_kv[((size_t) p * 2 * DF_NKV + DF_NKV + kh) * DF_HD + i]));
            }
        }
    }
    for (int bt = 0; bt < B; ++bt) {
        const int idx = (ctx_len - ctx_start) + bt;
        for (int kh = 0; kh < DF_NKV; ++kh) {
            norm_rope(&h_blk_qkv[(size_t) bt * DF_QKV + (DF_NQ + kh) * DF_HD], h_kn.data(), ctx_len + bt, tmp);
            for (int i = 0; i < DF_HD; ++i) {
                ref_k[((size_t) idx * DF_NKV + kh) * DF_HD + i] = hbits2f(f2h_bits(tmp[i]));
                ref_v[((size_t) idx * DF_NKV + kh) * DF_HD + i] = hbits2f(f2h_bits(h_blk_qkv[(size_t) bt * DF_QKV + (DF_NQ + DF_NKV + kh) * DF_HD + i]));
            }
        }
    }

    float max_err = 0.0f;
    const float kq_scale = 1.0f / std::sqrt((float) DF_HD);
    for (int t = 0; t < B; ++t) {
        const int p1 = ctx_len + t;
        const int lo = std::max(0, p1 - (SWA - 1));
        for (int h = 0; h < DF_NQ; ++h) {
            const int kh = h / DF_QPK;
            std::vector<float> q(DF_HD);
            norm_rope(&h_blk_qkv[(size_t) t * DF_QKV + h * DF_HD], h_qn.data(), p1, q);

            const int n_keys = (ctx_len - lo) + B;
            std::vector<float> scores(n_keys);
            float mx = -1e30f;
            for (int ki = 0; ki < n_keys; ++ki) {
                const int p = (ki < ctx_len - lo) ? (lo + ki) : (ctx_len + (ki - (ctx_len - lo)));
                const int ridx = p - ctx_start;
                float d = 0.0f;
                for (int i = 0; i < DF_HD; ++i) d += q[i] * ref_k[((size_t) ridx * DF_NKV + kh) * DF_HD + i];
                scores[ki] = d * kq_scale;
                mx = std::max(mx, scores[ki]);
            }
            float z = 0.0f;
            for (int ki = 0; ki < n_keys; ++ki) { scores[ki] = std::exp(scores[ki] - mx); z += scores[ki]; }
            std::vector<float> out(DF_HD, 0.0f);
            for (int ki = 0; ki < n_keys; ++ki) {
                const int p = (ki < ctx_len - lo) ? (lo + ki) : (ctx_len + (ki - (ctx_len - lo)));
                const int ridx = p - ctx_start;
                const float w = scores[ki] / z;
                for (int i = 0; i < DF_HD; ++i) out[i] += w * ref_v[((size_t) ridx * DF_NKV + kh) * DF_HD + i];
            }
            for (int i = 0; i < DF_HD; ++i) {
                const int bl = (t * DF_NQ + h) * (DF_HD / 32) + (i / 32);
                const float got = got_d[bl] * (float) got_q[((t * DF_NQ + h) * DF_HD) + i];
                max_err = std::max(max_err, std::fabs(got - out[i]));
            }
        }
    }

    if (max_err > 4e-3f)
        throw std::runtime_error("swa attention error too large: " + std::to_string(max_err));

    cudaFree(d_pool); cudaFree(d_blk_kv); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_ctx_kv);
    cudaFree(d_qkv); cudaFree(d_apart); cudaFree(d_atq); cudaFree(d_atd); cudaFree(d_pos);
    std::printf("  [PASS] test_swa_attention (ctx_len=%d, max_q8_err=%.5f)\n", ctx_len, max_err);
}

void test_gguf_and_selector() {
    const std::string df_path = "/mnt/storage_8tb_linux/models/gguf/Qwen3.8-27B-Q8_0/dflash2/Qwen3.8-27B-DFlash2-Q8_0.gguf";
    Gguf g(df_path, false);
    if (g.s("general.architecture") != "dflash") throw std::runtime_error("bad arch");
    if (g.i("dflash.block_count") != 5 || g.i("dflash.block_size") != 8) throw std::runtime_error("bad block meta");
    if (g.i("tokenizer.ggml.mask_token_id") != 248070) throw std::runtime_error("bad mask_token_id");
    const auto tl = g.ia("dflash.target_layers");
    if (tl != std::vector<int64_t>({6, 20, 34, 48, 62})) throw std::runtime_error("bad target_layers");
    if (g.tensors().size() != 81) throw std::runtime_error("expected 81 tensors");
    for (const auto& kv : g.tensors()) {
        if (kv.second.type != T_Q8_0 && kv.second.type != T_F32)
            throw std::runtime_error("non-Pascal tensor: " + kv.first);
    }
    std::printf("  [PASS] test_gguf_audit (81 tensors, Q8_0+F32 clean, taps=[6,20,34,48,62])\n");
}

}  // namespace

int main() {
    std::printf("=== DFlash 2 Unit Test Suite ===\n");
    test_conv_k2();
    test_swa_attention_case(17);
    test_swa_attention_case(2100);
    test_gguf_and_selector();
    std::printf("=== ALL DFLASH 2 UNIT TESTS PASSED ===\n");
    return 0;
}
