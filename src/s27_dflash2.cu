// DFlash 2 (block-diffusion speculative drafter) weight loader, TP=2 BAR1 P2P runtime, and CPU selector.
#include "dflash2_kernels.cuh"
#include "engine_parts.hpp"
#include "env.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace fnx {

#if FNX_27B

namespace {

inline float df_h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            int ee = 0;
            uint32_t mm = m;
            while (!(mm & 1024u)) { mm <<= 1; --ee; }
            u = (s << 31) | ((uint32_t) (ee + 127 - 14) << 23) | ((mm & 1023u) << 13);
        }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 112u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct DfUp {
    DFlash2Card& c;
    template <typename T>
    T* put(const void* host, size_t bytes) {
        void* d = nullptr;
        ck(cudaMalloc(&d, bytes), "dflash2 cudaMalloc");
        c.allocs.push_back(d);
        ck(cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice), "dflash2 upload");
        return static_cast<T*>(d);
    }

    const float* f32(const Tensor& t) {
        if (t.type != T_F32) throw std::runtime_error("dflash2: " + t.name + " must be F32");
        return put<float>(t.data, t.nbytes);
    }

    DW finish_q8s(int n_out, int n_in, const std::vector<uint8_t>& raw) {
        if (n_in % 32 != 0) throw std::runtime_error("dflash2: Q8_0 cols must be multiple of 32");
        const int nb = n_in / 32;
        const size_t rb = (size_t) nb * 34;
        std::vector<int8_t> q((size_t) n_out * n_in);
        std::vector<uint16_t> d((size_t) n_out * nb);
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* src = raw.data() + (size_t) r * rb;
            int8_t* qr = q.data() + (size_t) r * n_in;
            uint16_t* dr = d.data() + (size_t) r * nb;
            for (int b = 0; b < nb; ++b) {
                std::memcpy(&dr[b], src + (size_t) b * 34, 2);
                std::memcpy(&qr[b * 32], src + (size_t) b * 34 + 2, 32);
            }
        }
        DW w;
        w.type = T_Q8_0;
        w.n_in = n_in;
        w.n_out = n_out;
        w.row_bytes = rb;
        w.s.q = put<int8_t>(q.data(), q.size());
        w.s.d = put<uint16_t>(d.data(), d.size() * sizeof(uint16_t));
        return w;
    }

    DW q8_rows(const Tensor& t, int r0, int r1) {
        if (t.type != T_Q8_0) throw std::runtime_error("dflash2: " + t.name + " must be Q8_0");
        const size_t rb = t.row_bytes();
        const int rows = r1 - r0;
        std::vector<uint8_t> raw((size_t) rows * rb);
        std::memcpy(raw.data(), t.data + (size_t) r0 * rb, raw.size());
        return finish_q8s(rows, (int) t.ne[0], raw);
    }

    DW q8_cols(const Tensor& t, int c0, int c1) {
        if (t.type != T_Q8_0) throw std::runtime_error("dflash2: " + t.name + " must be Q8_0");
        if (c0 % 32 != 0 || c1 % 32 != 0) throw std::runtime_error("dflash2: col slice must align to 32");
        const int rows = (int) t.ne[1], cols = c1 - c0;
        const size_t src_rb = t.row_bytes();
        const size_t dst_rb = (size_t) (cols / 32) * 34;
        const size_t off = (size_t) (c0 / 32) * 34;
        std::vector<uint8_t> raw((size_t) rows * dst_rb);
        for (int r = 0; r < rows; ++r)
            std::memcpy(raw.data() + (size_t) r * dst_rb, t.data + (size_t) r * src_rb + off, dst_rb);
        return finish_q8s(rows, cols, raw);
    }

    DW q8_rows2(const Tensor& t1, int a0, int a1, const Tensor& t2, int b0, int b1) {
        if (t1.type != T_Q8_0 || t2.type != T_Q8_0 || t1.ne[0] != t2.ne[0])
            throw std::runtime_error("dflash2: q8_rows2 shape/type mismatch");
        const size_t rb = t1.row_bytes();
        const int r1 = a1 - a0, r2 = b1 - b0;
        std::vector<uint8_t> raw((size_t) (r1 + r2) * rb);
        std::memcpy(raw.data(), t1.data + (size_t) a0 * rb, (size_t) r1 * rb);
        std::memcpy(raw.data() + (size_t) r1 * rb, t2.data + (size_t) b0 * rb, (size_t) r2 * rb);
        return finish_q8s(r1 + r2, (int) t1.ne[0], raw);
    }

    DW q8_rows3(const Tensor& t1, int a0, int a1, const Tensor& t2, int b0, int b1, const Tensor& t3, int c0, int c1) {
        if (t1.type != T_Q8_0 || t2.type != T_Q8_0 || t3.type != T_Q8_0 || t1.ne[0] != t2.ne[0] || t1.ne[0] != t3.ne[0])
            throw std::runtime_error("dflash2: q8_rows3 shape/type mismatch");
        const size_t rb = t1.row_bytes();
        const int r1 = a1 - a0, r2 = b1 - b0, r3 = c1 - c0;
        std::vector<uint8_t> raw((size_t) (r1 + r2 + r3) * rb);
        size_t o = 0;
        std::memcpy(raw.data() + o, t1.data + (size_t) a0 * rb, (size_t) r1 * rb);
        o += (size_t) r1 * rb;
        std::memcpy(raw.data() + o, t2.data + (size_t) b0 * rb, (size_t) r2 * rb);
        o += (size_t) r2 * rb;
        std::memcpy(raw.data() + o, t3.data + (size_t) c0 * rb, (size_t) r3 * rb);
        return finish_q8s(r1 + r2 + r3, (int) t1.ne[0], raw);
    }
};

void df_q80_dequant_row(const uint8_t* row, int rank, float* out) {
    const int nb = rank / 32;
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row + (size_t) b * 34, 2);
        const float d = df_h2f(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(row + (size_t) b * 34 + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) qs[j];
    }
}

float df_q80_dot_f32(const uint8_t* row, const float* cond, int rank) {
    const int nb = rank / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row + (size_t) b * 34, 2);
        const float d = df_h2f(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(row + (size_t) b * 34 + 2);
        float bsum = 0.0f;
        for (int j = 0; j < 32; ++j) bsum += (float) qs[j] * cond[b * 32 + j];
        sum += d * bsum;
    }
    return sum;
}

void df_ring_sum(CardBuf& b, float* x, int T, const int* ctl, int call) {
    ring_call_check(call, "df_ring_sum");
    if (b.ring32) {
        ring_sum(b.ring, x, T, (const unsigned*) (ctl + 1), call, b.st);
        return;
    }
    k_ring3<<<R3_BLOCKS, 256, 0, b.st>>>(b.r3, x, T, (const unsigned*) (ctl + 1), call);
    ck(cudaGetLastError(), "dflash2 k_ring3");
}

}  // namespace

DFlash2::DFlash2(const Model& m, const std::string& gguf_path) : g(gguf_path, false) {
    if (g.s("general.architecture") != "dflash")
        throw std::runtime_error("dflash2: expected general.architecture='dflash', got '" + g.s("general.architecture") + "'");
    if (DF_NQH % NCARD != 0 || DF_NKVH % NCARD != 0)
        throw std::runtime_error("dflash2: FNX_NCARD must divide 32 and 8 evenly (2 or 4)");

    n_layer = (int) g.i("dflash.block_count");
    if (n_layer < 1 || n_layer > DF_NL_MAX)
        throw std::runtime_error("dflash2: unsupported block_count " + std::to_string(n_layer));
    if ((int) g.i("dflash.embedding_length") != N || (int) g.i("dflash.feed_forward_length") != FFD)
        throw std::runtime_error("dflash2: embedding/FFN dimension mismatch vs 27B target");
    if ((int) g.i("dflash.attention.head_count") != DF_NQH || (int) g.i("dflash.attention.head_count_kv") != DF_NKVH ||
        (int) g.i("dflash.attention.key_length") != DF_HD || (int) g.i("dflash.attention.value_length") != DF_HD)
        throw std::runtime_error("dflash2: attention geometry mismatch (expect 32Q/8KV, HD=128)");

    block_size = (int) g.i("dflash.block_size");
    if (block_size < 2 || block_size > MAXT)
        throw std::runtime_error("dflash2: block_size must be in 2.." + std::to_string(MAXT));
    conv_kernel = (int) g.i("dflash.conv_kernel_size");
    conv_group = (int) g.i("dflash.conv_group_size");
    if (conv_kernel != DF_CK || conv_group != DF_CG)
        throw std::runtime_error("dflash2: expected conv_kernel=2, conv_group=16");
    selector_rank = (int) g.i("dflash.selector_rank");
    selector_top_k = (int) g.i("dflash.selector_top_k");
    if (selector_rank <= 0 || selector_rank % 32 != 0 || selector_top_k <= 0 || selector_top_k > TOPK_N)
        throw std::runtime_error("dflash2: invalid selector_rank/selector_top_k");

    swa_window = g.has("dflash.attention.sliding_window") ? (int) g.i("dflash.attention.sliding_window") : 2048;
    if (swa_window + MAXT > DF_KV_CAP)
        throw std::runtime_error("dflash2: sliding_window exceeds DF_KV_CAP");
    mask_token_id = (int) g.i("tokenizer.ggml.mask_token_id");
    eps = (float) g.num("dflash.attention.layer_norm_rms_epsilon");
    rope_base = g.has("dflash.rope.freq_base") ? (float) g.num("dflash.rope.freq_base") : 1e7f;
    logit_scale = g.has("dflash.logit_scale") ? (float) g.num("dflash.logit_scale") : 0.0f;
    softcap = g.has("dflash.final_logit_softcapping") ? (float) g.num("dflash.final_logit_softcapping") : 0.0f;
    softcap_post = g.has("dflash.selector_softcap_after_correction") && g.i("dflash.selector_softcap_after_correction") != 0;
    causal = g.has("dflash.attention.causal") && g.i("dflash.attention.causal") != 0;
    if (causal) throw std::runtime_error("dflash2: expected non-causal block attention");

    p_min = (float) env_num("FNX_DF2_PMIN", 0.0);
    p_cum_min = (float) env_num("FNX_DF2_PCUM", 0.30);
    min_drafts = (int) std::max<long long>(1, std::min<long long>(block_size - 1, env_int("FNX_DF2_MIN_DRAFTS", 2)));

    const std::vector<int64_t> tl = g.ia("dflash.target_layers");
    if (tl.empty() || (int) tl.size() > DF_NTAP_MAX)
        throw std::runtime_error("dflash2: invalid target_layers count");
    std::fill(std::begin(tap_slot), std::end(tap_slot), -1);
    for (size_t i = 0; i < tl.size(); ++i) {
        const int lid = (int) tl[i];
        if (lid < 0 || lid >= NL || tap_slot[lid] >= 0)
            throw std::runtime_error("dflash2: bad target_layer id " + std::to_string(lid));
        target_layers.push_back(lid);
        tap_slot[lid] = (int) i;
    }

    // Verify Pascal-clean tensor types (Q8_0 and F32 only)
    for (const auto& kv : g.tensors()) {
        if (kv.second.type != T_Q8_0 && kv.second.type != T_F32)
            throw std::runtime_error("dflash2: forbidden non-Pascal tensor type on " + kv.first);
    }

    vocab = m.vocab;
    const Tensor& prev_t = g.t("selector_predecessor.weight");
    const Tensor& next_t = g.t("selector_successor.weight");
    if (prev_t.type != T_Q8_0 || next_t.type != T_Q8_0 ||
        prev_t.ne[0] != selector_rank || prev_t.ne[1] != vocab ||
        next_t.ne[0] != selector_rank || next_t.ne[1] != vocab)
        throw std::runtime_error("dflash2: selector weight shape/type mismatch");
    sel_prev_q8 = prev_t.data;
    sel_next_q8 = next_t.data;
    sel_row_bytes = prev_t.row_bytes();

    const Tensor& fc_t = g.t("fc.weight");
    if (fc_t.ne[0] != (int64_t) target_layers.size() * N || fc_t.ne[1] != N)
        throw std::runtime_error("dflash2: fc.weight shape mismatch");

    cards.resize(NCARD);
    size_t vram_card0 = 0;
    for (int c = 0; c < NCARD; ++c) {
        const CardW& cw = m.cards[c];
        DFlash2Card& dc = cards[c];
        dc.dev = cw.dev;
        ck(cudaSetDevice(dc.dev), "dflash2 cudaSetDevice");
        size_t fr0 = 0, tot0 = 0;
        ck(cudaMemGetInfo(&fr0, &tot0), "dflash2 meminfo");

        DfUp up{dc};
        dc.enc_norm = up.f32(g.t("enc.output_norm.weight"));
        dc.out_norm = up.f32(g.t("output_norm.weight"));
        for (size_t k = 0; k < target_layers.size(); ++k)
            dc.fc_slices.push_back(up.q8_cols(fc_t, (int) k * N, (int) (k + 1) * N));
        if (c == 0) dc.selector_hidden = up.q8_rows(g.t("selector_hidden.weight"), 0, selector_rank);

        dc.L.resize(n_layer);
        for (int l = 0; l < n_layer; ++l) {
            auto T = [&](const char* suf) -> const Tensor& {
                return g.t("blk." + std::to_string(l) + "." + suf);
            };
            DFlash2LayerW& dl = dc.L[l];
            dl.attn_norm = up.f32(T("attn_norm.weight"));
            dl.ffn_norm = up.f32(T("ffn_norm.weight"));
            dl.q_norm = up.f32(T("attn_q_norm.weight"));
            dl.k_norm = up.f32(T("attn_k_norm.weight"));
            dl.attn_conv_base = up.f32(T("attn_conv_base"));
            dl.ffn_conv_base = up.f32(T("ffn_conv_base"));
            dl.attn_conv_proj = up.q8_rows(T("attn_conv_proj.weight"), 0, DF_CPROJ);
            dl.ffn_conv_proj = up.q8_rows(T("ffn_conv_proj.weight"), 0, DF_CPROJ);

            const int q_lo = c * DF_NQ * DF_HD, q_hi = (c + 1) * DF_NQ * DF_HD;
            const int kv_lo = c * DF_NKV * DF_HD, kv_hi = (c + 1) * DF_NKV * DF_HD;
            dl.wqkv = up.q8_rows3(T("attn_q.weight"), q_lo, q_hi, T("attn_k.weight"), kv_lo, kv_hi, T("attn_v.weight"), kv_lo, kv_hi);
            dl.wkv.type = T_Q8_0;
            dl.wkv.n_in = N;
            dl.wkv.n_out = 2 * DF_NKV * DF_HD;
            dl.wkv.row_bytes = dl.wqkv.row_bytes;
            dl.wkv.s.q = dl.wqkv.s.q + (size_t) (DF_NQ * DF_HD) * N;
            dl.wkv.s.d = dl.wqkv.s.d + (size_t) (DF_NQ * DF_HD) * (N / 32);

            dl.wo = up.q8_cols(T("attn_output.weight"), q_lo, q_hi);
            dl.ffn_gu = up.q8_rows2(T("ffn_gate.weight"), cw.fd0, cw.fd1, T("ffn_up.weight"), cw.fd0, cw.fd1);
            dl.ffn_down = up.q8_cols(T("ffn_down.weight"), cw.fd0, cw.fd1);
        }

        size_t fr1 = 0, tot1 = 0;
        ck(cudaMemGetInfo(&fr1, &tot1), "dflash2 meminfo");
        if (c == 0) vram_card0 = (fr0 > fr1 ? fr0 - fr1 : 0) >> 20;
    }

    std::fprintf(stderr, "27b: dflash2 loaded (%d layers, B=%d, SWA=%d, taps=[", n_layer, block_size, swa_window);
    for (size_t i = 0; i < target_layers.size(); ++i)
        std::fprintf(stderr, "%s%d", i ? "," : "", target_layers[i]);
    std::fprintf(stderr, "], ~%zu MiB/card, CPU selector 0 MiB VRAM)\n", vram_card0);
}

DFlash2::~DFlash2() {
    for (DFlash2Card& dc : cards) {
        if (cudaSetDevice(dc.dev) == cudaSuccess) {
            for (void* p : dc.allocs) cudaFree(p);
        }
        dc.allocs.clear();
    }
}

void DFlash2::select_drafts(int anchor_id, int n_draft, const float* gate_host,
                            const std::vector<std::vector<std::pair<float, int>>>& topk_rows,
                            std::vector<int>& out_drafts,
                            std::vector<std::vector<std::pair<int, double>>>* out_probs,
                            float temp, uint64_t* rng_state) const {
    out_drafts.clear();
    if (out_probs) out_probs->clear();
    if (n_draft <= 0 || n_draft >= block_size) return;

    const int K = selector_top_k;
    const int R = selector_rank;
    std::vector<float> prev_emb((size_t) R);
    std::vector<float> cond((size_t) R);
    std::vector<float> scores((size_t) K);
    std::vector<double> probs((size_t) K);
    std::vector<int> sorted_idx((size_t) K);

    const bool sample = (temp > 0.0f && rng_state != nullptr);
    const float use_temp = sample ? temp : 1.0f;

    double p_cum = 1.0;
    int pred_tok = anchor_id;
    for (int m = 0; m < n_draft; ++m) {
        if (pred_tok < 0 || pred_tok >= vocab) break;
        const auto& row = topk_rows[(size_t) m];
        if ((int) row.size() < K) break;

        df_q80_dequant_row(sel_prev_q8 + (size_t) pred_tok * sel_row_bytes, R, prev_emb.data());
        const float* g = gate_host + (size_t) m * R;
        for (int r = 0; r < R; ++r) cond[r] = prev_emb[r] * g[r];

        for (int k = 0; k < K; ++k) {
            const int cid = row[(size_t) k].second;
            float unary = row[(size_t) k].first;
            if (logit_scale != 0.0f) unary *= logit_scale;
            if (softcap > 0.0f && !softcap_post) unary = softcap * std::tanh(unary / softcap);
            float sc = df_q80_dot_f32(sel_next_q8 + (size_t) cid * sel_row_bytes, cond.data(), R) + unary;
            if (softcap > 0.0f && softcap_post) sc = softcap * std::tanh(sc / softcap);
            scores[(size_t) k] = sc;
        }

        int pick = (int) std::distance(scores.begin(), std::max_element(scores.begin(), scores.end()));
        const double smax = scores[(size_t) pick];
        double sum = 0.0;
        for (int k = 0; k < K; ++k) {
            probs[(size_t) k] = std::exp(((double) scores[(size_t) k] - smax) / (double) use_temp);
            sum += probs[(size_t) k];
        }
        for (int k = 0; k < K; ++k) probs[(size_t) k] /= sum;

        if (sample) {
            for (int k = 0; k < K; ++k) sorted_idx[(size_t) k] = k;
            std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
                return row[(size_t) a].second < row[(size_t) b].second;
            });

            // SplitMix64 uniform [0, 1) draw using caller rng_state
            uint64_t z = (*rng_state += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            double u = (double) (z >> 11) * 0x1.0p-53;
            for (int k : sorted_idx) {
                u -= probs[(size_t) k];
                if (u < 0.0) {
                    pick = k;
                    break;
                }
            }
        }

        const double p_step = probs[(size_t) pick];
        p_cum *= p_step;
        if (m >= min_drafts && ((p_min > 0.0f && p_step < (double) p_min) || (p_cum_min > 0.0f && p_cum < (double) p_cum_min)))
            break;

        if (sample && out_probs) {
            auto& qv = out_probs->emplace_back();
            qv.reserve((size_t) K);
            for (int k = 0; k < K; ++k) qv.emplace_back(row[(size_t) k].second, probs[(size_t) k]);
        }

        pred_tok = row[(size_t) pick].second;
        out_drafts.push_back(pred_tok);
    }
}

void Engine::dflash2_attach(const DFlash2& df) {
    if (mtp_) throw std::runtime_error("dflash2_attach: cannot attach both MTP and DFlash2");
    if (df.cards.size() != (size_t) NCARD) throw std::runtime_error("dflash2_attach: card count mismatch");
    df_ = &df;
    const size_t kv_halves = (size_t) df.n_layer * DF_KV_CAP * (2 * DF_NKV * DF_HD);

    std::vector<float> mask_host((size_t) (df.block_size - 1) * N);
    if (df.block_size > 1) {
        embed_token(df.mask_token_id, 0, mask_host.data());
        for (int t = 1; t < df.block_size - 1; ++t)
            std::memcpy(mask_host.data() + (size_t) t * N, mask_host.data(), (size_t) N * sizeof(float));
    }

    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const int ffs = w.fd1 - w.fd0;
        ck(cudaSetDevice(b.dev), "dflash2 attach set");

        DFlash2Buf* db = new DFlash2Buf();
        own([db] { delete db; });
        b.df = db;
        b.df_kv_bytes = kv_halves * sizeof(__half);

        for (size_t k = 0; k < df.target_layers.size(); ++k) db->taps[k] = dalloc<float>((size_t) MAXT * N);
        db->inj_enc = dalloc<float>((size_t) MAXT * N);
        db->inj_tmp = dalloc<float>((size_t) MAXT * N);
        db->inj_kv = dalloc<float>((size_t) MAXT * 2 * DF_NKV * DF_HD);
        db->inj_xq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(N));
        db->inj_xtq = dalloc<int8_t>((size_t) MAXT * N);
        db->inj_xtd = dalloc<float>((size_t) MAXT * N / 32);
        q8_twin(db->inj_xq, (size_t) MAXT * q8_1_bytes(N), db->inj_xtq, db->inj_xtd);
        own([q = (const void*) db->inj_xq] { q8_untwin(q); });
        db->inj_ctl = dalloc<int>(1);

        db->R = dalloc<float>((size_t) MAXT * N);
        if (df.block_size > 1) {
            db->mask_emb = dalloc<float>((size_t) (df.block_size - 1) * N);
            ck(cudaMemcpy(db->mask_emb, mask_host.data(), mask_host.size() * sizeof(float), cudaMemcpyHostToDevice),
               "dflash2 mask_emb");
        }
        db->norm = dalloc<float>((size_t) MAXT * N);
        db->dyn = dalloc<float>((size_t) MAXT * DF_CPROJ);
        db->qkv = dalloc<float>((size_t) MAXT * DF_QKV);
        db->apart = dalloc<float>((size_t) MAXT * DF_NQ * DF_ASPLIT * (DF_HD + 2));
        db->gu = dalloc<float>((size_t) MAXT * 2 * ffs);
        db->bo = dalloc<float>((size_t) MAXT * N);
        if (c == 0) db->gate = dalloc<float>((size_t) MAXT * df.selector_rank);
        db->head_logits = b.head_logits;
        db->blk_kv = dalloc<__half>((size_t) MAXT * 2 * DF_NKV * DF_HD);

        db->xq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(N));
        db->xtq = dalloc<int8_t>((size_t) MAXT * N);
        db->xtd = dalloc<float>((size_t) MAXT * N / 32);
        q8_twin(db->xq, (size_t) MAXT * q8_1_bytes(N), db->xtq, db->xtd);

        const int acols = DF_NQ * DF_HD;
        db->aq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(acols));
        db->atq = dalloc<int8_t>((size_t) MAXT * acols);
        db->atd = dalloc<float>((size_t) MAXT * acols / 32);
        q8_twin(db->aq, (size_t) MAXT * q8_1_bytes(acols), db->atq, db->atd);

        db->hq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(ffs));
        db->htq = dalloc<int8_t>((size_t) MAXT * ffs);
        db->htd = dalloc<float>((size_t) MAXT * ffs / 32);
        q8_twin(db->hq, (size_t) MAXT * q8_1_bytes(ffs), db->htq, db->htd);

        db->head_xq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(N));
        db->head_xtq = dalloc<int8_t>((size_t) MAXT * N);
        db->head_xtd = dalloc<float>((size_t) MAXT * N / 32);
        q8_twin(db->head_xq, (size_t) MAXT * q8_1_bytes(N), db->head_xtq, db->head_xtd);

        for (const void* q : {(const void*) db->xq, (const void*) db->aq, (const void*) db->hq, (const void*) db->head_xq})
            own([q] { q8_untwin(q); });

        db->tk_v = dalloc<float>((size_t) MAXT * TOPK_N);
        db->tk_i = dalloc<int>((size_t) MAXT * TOPK_N);
        db->tk_err = dalloc<unsigned>(1);
        db->ctl = dalloc<int>(2);
        db->zero_pen = dalloc<int>(MAXT);
        db->dummy_par = dalloc<float>((size_t) MAXT * 3);

        for (size_t l = 0; l < b.lanes.size(); ++l) {
            b.lanes[l].df_kv = dalloc<__half>(kv_halves);
        }
        b.df_kv = b.lanes[(size_t) cur_].df_kv;
    }

    if (!h_.R0) {
        h_.R0 = halloc<float>((size_t) MAXT * ROW_W);
        h_.ctl = halloc<int>(2);
    }
    if (!h_.mtp_emb) {
        h_.mtp_emb = halloc<float>((size_t) MAXT * N);
        h_.mtp_ctl = halloc<int>(2);
        h_.mtp_tk_v = halloc<float>((size_t) NCARD * MAXT * TOPK_N);
        h_.mtp_tk_i = halloc<int>((size_t) NCARD * MAXT * TOPK_N);
        h_.mtp_tk_err = halloc<unsigned>(NCARD);
    }
    if (!h_.df_inj_ctl) {
        h_.df_inj_ctl = halloc<int>(1);
    }
    if (!h_.err) {
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
    dflash2_prefill_alloc();
}

int Engine::dflash2_max_drafts() const { return df_ ? df_->block_size - 1 : 0; }

void Engine::dflash2_enqueue_inject(int T) {
    const int n_tap = (int) df_->target_layers.size();
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        DFlash2Buf& db = *b.df;
        const DFlash2Card& dc = df_->cards[c];
        ck(cudaSetDevice(b.dev), "df_inj set");

        for (int s = 0; s < n_tap; ++s) {
            k_df_f32_to_q8<<<dim3(N / 256, T), 256, 0, b.st>>>(db.taps[s], db.inj_xtq, db.inj_xtd);
            q8s_gemv(dc.fc_slices[s].s, N, N, db.inj_xq, s == 0 ? db.inj_enc : db.inj_tmp, N, T, b.st);
            if (s > 0)
                k_df_add_inplace<<<(unsigned) (((size_t) T * N + 255) / 256), 256, 0, b.st>>>(db.inj_enc, db.inj_tmp, (size_t) T * N);
        }
        k_df_rms_norm_q8<<<T, 1024, 0, b.st>>>(db.inj_enc, dc.enc_norm, nullptr, db.inj_xtq, db.inj_xtd, df_->eps, 0);
        for (int dl = 0; dl < df_->n_layer; ++dl) {
            q8s_gemv(dc.L[dl].wkv.s, 2 * DF_NKV * DF_HD, N, db.inj_xq, db.inj_kv, 2 * DF_NKV * DF_HD, T, b.st);
            __half* kv_layer = b.df_kv + (size_t) dl * DF_KV_CAP * (2 * DF_NKV * DF_HD);
            k_df_inject_kv<<<dim3(2 * DF_NKV, T), DF_HD, 0, b.st>>>(db.inj_kv, dc.L[dl].k_norm, kv_layer, db.inj_ctl, 0, df_->eps, df_->rope_base);
        }
        ck(cudaGetLastError(), "dflash2_enqueue_inject");
    }
}

void Engine::dflash2_inject(int n_rows, int pos0) {
    if (!df_) throw std::runtime_error("dflash2_inject: no DFlash2 model attached");
    if (n_rows < 1 || n_rows > MAXT) throw std::runtime_error("dflash2_inject: n_rows out of 1..MAXT");
    if (pos0 < 0 || pos0 + n_rows > max_ctx_) throw std::runtime_error("dflash2_inject: positions out of context");

    const std::vector<int> key = {cur_};
    if (cb_[0]->df_inj_graphs[(size_t) n_rows].key != key || !cb_[0]->df_inj_graphs[(size_t) n_rows].exec) {
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "df_inj cap set");
            ck(cudaStreamBeginCapture(b->st, cudaStreamCaptureModeRelaxed), "df_inj begin capture");
        }
        dflash2_enqueue_inject(n_rows);
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "df_inj end set");
            cudaGraph_t g;
            ck(cudaStreamEndCapture(b->st, &g), "df_inj end capture");
            install_graph(b->df_inj_graphs[(size_t) n_rows], g, key);
        }
    }

    *h_.df_inj_ctl = pos0;
    on_cards([&](int c) {
        CardBuf& b = *cb_[c];
        ck(cudaMemcpyAsync(b.df->inj_ctl, h_.df_inj_ctl, sizeof(int), cudaMemcpyHostToDevice, b.st), "df_inj ctl");
        ck(cudaGraphLaunch(b.df_inj_graphs[(size_t) n_rows].exec, b.st), "df_inj launch");
    });
}

void Engine::dflash2_enqueue_draft(int B, int n_draft) {
    const float eps = df_->eps;
    const float rope_base = df_->rope_base;
    const long long fast_k = env_int("FNX_DF2_FASTHEAD", 0);

    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        if (B > 1 && b.df->mask_emb) {
            ck(cudaSetDevice(b.dev), "df_draft mask set");
            ck(cudaMemcpyAsync(b.df->R + N, b.df->mask_emb, (size_t) (B - 1) * N * sizeof(float), cudaMemcpyDeviceToDevice, b.st),
               "df_draft mask_emb");
        }
    }

    for (int dl = 0; dl < df_->n_layer; ++dl) {
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& b = *cb_[c];
            DFlash2Buf& db = *b.df;
            const DFlash2LayerW& L = df_->cards[c].L[dl];
            ck(cudaSetDevice(b.dev), "df_draft attn set");

            k_df_rms_norm_q8<<<B, 1024, 0, b.st>>>(db.R, L.attn_norm, db.norm, db.xtq, db.xtd, eps, 0);
            q8s_gemv(L.attn_conv_proj.s, DF_CPROJ, N, db.xq, db.dyn, DF_CPROJ, B, b.st);
            k_df_conv_k2<0, true, false><<<dim3(N / 256, B), 256, 0, b.st>>>(db.norm, db.dyn, L.attn_conv_base, nullptr, db.xtq, db.xtd);
            q8s_gemv(L.wqkv.s, DF_QKV, N, db.xq, db.qkv, DF_QKV, B, b.st);
            k_df_blk_prep<<<dim3(DF_NQ + 2 * DF_NKV, B), DF_HD, 0, b.st>>>(db.qkv, L.q_norm, L.k_norm, db.blk_kv, db.ctl, eps, rope_base);
            __half* kv_layer = b.df_kv + (size_t) dl * DF_KV_CAP * (2 * DF_NKV * DF_HD);
            k_df_attn<<<dim3(DF_ASPLIT, B, DF_NKV), 128, 0, b.st>>>(db.qkv, kv_layer, db.blk_kv, db.ctl, B, df_->swa_window, db.apart);
            k_df_attn_merge_q8<<<dim3(B, DF_NQ), DF_HD, 0, b.st>>>(db.apart, db.atq, db.atd);
            q8s_gemv(L.wo.s, N, DF_NQ * DF_HD, db.aq, db.bo, N, B, b.st);
            df_ring_sum(b, db.bo, B, db.ctl, 2 * dl);
            k_df_conv_k2<1, false, true><<<dim3(N / 256, B), 256, 0, b.st>>>(db.bo, db.dyn, L.attn_conv_base, db.R, nullptr, nullptr);
        }
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& b = *cb_[c];
            DFlash2Buf& db = *b.df;
            const CardW& w = m_.cards[c];
            const DFlash2LayerW& L = df_->cards[c].L[dl];
            const int ffs = w.fd1 - w.fd0;
            ck(cudaSetDevice(b.dev), "df_draft ffn set");

            k_df_rms_norm_q8<<<B, 1024, 0, b.st>>>(db.R, L.ffn_norm, db.norm, db.xtq, db.xtd, eps, 0);
            q8s_gemv(L.ffn_conv_proj.s, DF_CPROJ, N, db.xq, db.dyn, DF_CPROJ, B, b.st);
            k_df_conv_k2<0, true, false><<<dim3(N / 256, B), 256, 0, b.st>>>(db.norm, db.dyn, L.ffn_conv_base, nullptr, db.xtq, db.xtd);
            q8s_gemv(L.ffn_gu.s, 2 * ffs, N, db.xq, db.gu, 2 * ffs, B, b.st);
            swiglu_stacked_q8_1(db.gu, db.hq, ffs, B, b.st);
            q8s_gemv(L.ffn_down.s, N, ffs, db.hq, db.bo, N, B, b.st);
            df_ring_sum(b, db.bo, B, db.ctl, 2 * dl + 1);
            k_df_conv_k2<1, false, true><<<dim3(N / 256, B), 256, 0, b.st>>>(db.bo, db.dyn, L.ffn_conv_base, db.R, nullptr, nullptr);
        }
    }

    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        DFlash2Buf& db = *b.df;
        const CardW& w = m_.cards[c];
        const DFlash2Card& dc = df_->cards[c];
        ck(cudaSetDevice(b.dev), "df_draft head set");

        k_df_rms_norm_q8<<<n_draft, 1024, 0, b.st>>>(db.R, dc.out_norm, nullptr, db.head_xtq, db.head_xtd, eps, 1);
        if (c == 0) {
            q8s_gemv(dc.selector_hidden.s, df_->selector_rank, N, db.head_xq, db.gate, df_->selector_rank, n_draft, b.st);
        }
        if (fast_k > 0 && w.out_6p2.hi && w.out_cent_f16 && w.out_cluster_off && w.out_n_clusters > 0) {
            vhead_df2_fast_topk_6p2(w.out_6p2, w.out_cent_f16, w.out_cluster_off, w.out_n_clusters,
                                    std::min((int) fast_k, w.out_n_clusters), db.head_xq, n_draft, w.v0,
                                    db.tk_v, db.tk_i, db.tk_err, b.vh_work, b.st);
        } else if (fast_k == 0 && w.out_6p2.hi) {
            vhead_all_logits_6p2(w.out_6p2, db.head_xq, db.head_logits, n_draft, b.st);
            fnx::top_tokens(db.head_logits, w.v1 - w.v0, n_draft, w.v0, db.zero_pen, db.zero_pen, db.zero_pen, 1, db.dummy_par,
                            db.tk_v, db.tk_i, db.tk_err, b.st);
        } else if (w.out_6p2.hi) {
            vhead_top_tokens_6p2(w.out_6p2, db.head_xq, n_draft, w.v0, nullptr, nullptr, nullptr, 0, nullptr,
                                 db.tk_v, db.tk_i, db.tk_err, b.vh_work, b.st);
        } else {
            q8s_gemv(w.out.s, w.v1 - w.v0, N, db.head_xq, db.head_logits, w.v1 - w.v0, n_draft, b.st);
            fnx::top_tokens(db.head_logits, w.v1 - w.v0, n_draft, w.v0, db.zero_pen, db.zero_pen, db.zero_pen, 1, db.dummy_par,
                            db.tk_v, db.tk_i, db.tk_err, b.st);
        }
        ck(cudaGetLastError(), "dflash2_enqueue_draft");
    }
}

void Engine::dflash2_draft(int pos0, int anchor_tok, std::vector<int>& out_drafts,
                           std::vector<std::vector<std::pair<int, double>>>* out_probs,
                           float temp, uint64_t* rng_state) {
    if (!df_) throw std::runtime_error("dflash2_draft: no DFlash2 model attached");
    const int B = df_->block_size;
    const int n_draft = B - 1;
    if (pos0 < 0 || pos0 + B > max_ctx_) {
        out_drafts.clear();
        if (out_probs) out_probs->clear();
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    embed_token(anchor_tok, pos0, h_.mtp_emb);

    h_.mtp_ctl[0] = pos0;
    h_.mtp_ctl[1] = (int) ring_tag();

    const std::vector<int> key = {cur_};
    if (cb_[0]->df_graph.key != key || !cb_[0]->df_graph.exec) {
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "df_draft cap set");
            ck(cudaStreamBeginCapture(b->st, cudaStreamCaptureModeRelaxed), "df_draft begin capture");
        }
        dflash2_enqueue_draft(B, n_draft);
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "df_draft end set");
            cudaGraph_t g;
            ck(cudaStreamEndCapture(b->st, &g), "df_draft end capture");
            install_graph(b->df_graph, g, key);
        }
    }

    // Re-use h_.R0 staging for selector_gate download (n_draft * selector_rank <= MAXT * N)
    float* gate_host = h_.R0;
    on_cards([&](int c) {
        CardBuf& b = *cb_[c];
        DFlash2Buf& db = *b.df;
        ck(cudaMemsetAsync(db.tk_err, 0, 4, b.st), "df_draft err0");
        ck(cudaMemcpyAsync(db.R, h_.mtp_emb, (size_t) N * sizeof(float), cudaMemcpyHostToDevice, b.st), "df_draft emb");
        ck(cudaMemcpyAsync(db.ctl, h_.mtp_ctl, 2 * sizeof(int), cudaMemcpyHostToDevice, b.st), "df_draft ctl");
        ck(cudaEventRecord(b.ev0, b.st), "df_draft ev0");
        ck(cudaGraphLaunch(b.df_graph.exec, b.st), "df_draft launch");
        ck(cudaEventRecord(b.ev1, b.st), "df_draft ev1");
        ck(cudaMemcpyAsync(h_.mtp_tk_v + (size_t) c * MAXT * TOPK_N, db.tk_v, (size_t) n_draft * TOPK_N * sizeof(float),
                           cudaMemcpyDeviceToHost, b.st), "df_draft tk_v");
        ck(cudaMemcpyAsync(h_.mtp_tk_i + (size_t) c * MAXT * TOPK_N, db.tk_i, (size_t) n_draft * TOPK_N * sizeof(int),
                           cudaMemcpyDeviceToHost, b.st), "df_draft tk_i");
        ck(cudaMemcpyAsync(&h_.err[c], b.err, sizeof(unsigned), cudaMemcpyDeviceToHost, b.st), "df_draft r3 err");
        ck(cudaMemcpyAsync(&h_.mtp_tk_err[c], db.tk_err, sizeof(unsigned), cudaMemcpyDeviceToHost, b.st), "df_draft tk err");
        if (c == 0) {
            ck(cudaMemcpyAsync(gate_host, db.gate, (size_t) n_draft * df_->selector_rank * sizeof(float),
                               cudaMemcpyDeviceToHost, b.st), "df_draft gate");
        }
    });

    unsigned err = 0;
    unsigned tk_err = 0;
    float gpu_ms = 0.f;
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cb_[c]->dev), "df_draft sync set");
        ck(cudaStreamSynchronize(cb_[c]->st), "df_draft sync");
        err |= h_.err[c];
        tk_err |= h_.mtp_tk_err[c];
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, cb_[c]->ev0, cb_[c]->ev1), "df_draft elapsed");
        gpu_ms = std::max(gpu_ms, ms);
    }
    last_draft_gpu_ms = gpu_ms;
    if (const char* e = window_error(err, true)) throw std::runtime_error(std::string("dflash2_draft: ") + e);
    if (tk_err & 16u) throw std::runtime_error("dflash2_draft: draft logits hold NaN or inf");

    std::vector<std::vector<std::pair<float, int>>> topk_rows((size_t) n_draft);
    for (int m = 0; m < n_draft; ++m) {
        auto& r = topk_rows[(size_t) m];
        r.reserve((size_t) NCARD * TOPK_N);
        for (int c = 0; c < NCARD; ++c) {
            for (int k = 0; k < TOPK_N; ++k) {
                const size_t at = ((size_t) c * MAXT + m) * TOPK_N + k;
                r.emplace_back(h_.mtp_tk_v[at], h_.mtp_tk_i[at]);
            }
        }
        std::sort(r.begin(), r.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        r.resize((size_t) df_->selector_top_k);
    }

    df_->select_drafts(anchor_tok, n_draft, gate_host, topk_rows, out_drafts, out_probs, temp, rng_state);
    last_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

#endif  // FNX_27B

}  // namespace fnx
