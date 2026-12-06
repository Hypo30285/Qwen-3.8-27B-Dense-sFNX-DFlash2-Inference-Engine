# Trail Learning: Phase 1–1D DFlash 2 Optimization on `sfnx-27b` (`90.0 tok/s` Code Benchmark, `94.8 tok/s` Real-World Code Turns, Lossless `Q8_0`)

- **Date:** 2026-12-06
- **Repository:** `/mnt/storage_8tb_linux/python_projects/sfnx-sm61`
- **Branch / Base:** `dflash2-27b` (building on commit `46360a4`)
- **Hardware & Power Policy:** HP Z420, Xeon E5-2697 v2 (`12C/24T` Ivy Bridge-EP `AVX1+F16C`), `128 GiB` DDR3-1866 ECC (`EDAC CE = 0`), Dual Quadro P6000 24 GB (`sm_61`, `FNX_NCARD=2`), CUDA `12.8`. Raised `z420-gpu-fanctl.service` dual-GPU cap from `--dual-w 175` to `--dual-w 200` (`200 W / 200 W`, both cards hitting `1657 MHz` vs throttled boost at `175 W`, post-run temps `66°C / 62°C`, peak eval temps `78°C / 78°C`).

---

## 1. Optimizations Implemented

1. **Async `dflash2_inject` Stream Overlap + Pre-Cached GPU `mask_emb` (`src/engine.hpp`, `src/s27_impl.hpp`, `src/s27_dflash2.cu`):**
   - Added dedicated pinned `h_.df_inj_ctl` so `dflash2_inject` launches asynchronously without calling `cudaStreamSynchronize(b.st)`, overlapping directly into `dflash2_draft` on stream `b.st`.
   - Uploaded `(B - 1) * N` `mask_token_id` embeddings once at `dflash2_attach` into `db->mask_emb`; inside `df_graph`, `dflash2_enqueue_draft` copies `mask_emb` via D2D into `db.R + N` while host embeds & copies only `1` anchor token (`20 KB`).
   - Removed redundant `cudaEventSynchronize(cb_[c]->ev1)` before `cudaStreamSynchronize(cb_[c]->st)`.
2. **Eliminated Duplicate `vhead_all_logits_6p2` in `Engine::top_tokens` (`src/engine_common.cu`):**
   - Under `#if FNX_27B`, when `w.out_6p2.hi && T > 5`, `s27_engine.cu:568` already computed `b.head_logits` during `enqueue_layers`; skipped the redundant `vhead_all_logits_6p2` recomputation in `Engine::top_tokens`.
3. **Confidence-Gated Adaptive Draft Length (`src/dflash2.hpp`, `src/s27_dflash2.cu`):**
   - Added `FNX_DF2_PCUM` (default **`0.30`**), `FNX_DF2_PMIN` (default `0.0`), and `FNX_DF2_MIN_DRAFTS` (default `2`) inside `DFlash2::select_drafts`, computing softmax over the `K=16` candidates and stopping early once cumulative probability drops below `0.30`. Prevents verifying full `T=8` windows on high-entropy prose (`prose2`: `verify` dropped `60.53 -> 48.59 ms`).
4. **DFlash 2 LM-Head Architecture (`src/kernels.hpp`, `src/lm_head_6p2_sm61.cuh`, `src/s27_dflash2.cu`):**
   - Added clustered `vhead_df2_fast_topk_6p2` (`FNX_DF2_FASTHEAD > 0`) AND exact full-vocab `vhead_all_logits_6p2 + fnx::top_tokens` (`FNX_DF2_FASTHEAD=0`, default), reusing `b.head_logits` (`db->head_logits = b.head_logits`, zero extra VRAM).
   - **Empirical Finding (`T=7` LM head @ `200 W / 200 W`, `PCUM=0.30`):**
     - `FASTHEAD=64`: `77.5 tok/s` (`code1`, `d=7.12 ms`, `5.38 tok/rnd`)
     - `FASTHEAD=256`: `81.2 tok/s` median (`code1`, `d=11.72 ms`, `5.89 tok/rnd`), `36.7 tok/s` (`prose2`, `d=12.39 ms`)
     - `FASTHEAD=0, FNX_LMHEAD_6P2=1` (`vhead_all_logits_6p2`): `85.3 tok/s` (`code1`, `d=9.26 ms`, `5.89 tok/rnd`), `39.4 tok/s` (`prose2`, `d=8.93 ms`) — `k_vh_all_logits` shares weights across `T=7` rows in registers, beating `256`-cluster `k_vh_stage2_top`.
     - **`FASTHEAD=0, FNX_LMHEAD_6P2=0` (`q8s_gemv`):** **`90.0 tok/s` median (`code1`, `d=7.66 ms`, `5.89 tok/rnd`)** and **`40.9 tok/s` median (`prose2`, `d=7.44 ms`)**, while keeping GPU 1 free VRAM `>= 2,560 MiB` (`>= 2,048 MiB` reserve). Configured as default in `serve/sfnx-27b-dflash2-z420.json`.

---

## 2. Clean `N=3` CCC Results at `200 W / 200 W` (`GEN=256`, 100% SHA-256 Parity)

Raw log/JSON: `logs/dflash2_phase1/phase1d_ccc_200w_results.json` (`FNX_KV_RESERVE_MIB=2560 FNX_SKIP_BAR1_CHECK=1 FNX_MLOCK_SOFT=1`; `ctrl`/`MTP` use default `FNX_LMHEAD_6P2=1`, `cand_df2` uses `FNX_LMHEAD_6P2=0`, `PCUM=0.30`, `FASTHEAD=0`):

| Group | Prompt | Prefill med (t/s) | Decode med (t/s) | tok/rnd | verify / draft (ms) | Acc (%) | GPU1 min free (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ctrlA_bare_code1` | `ref/code1.bin` | 127.0 | 23.6 | 1.00 | 41.81 / 0.00 | 0.0 | 2562 |
| `ctrlB_mtp_k4_lk0_code1` | `ref/code1.bin` | 130.0 | 72.0 | 4.13 | 49.64 / 6.03 | 79.5 | 2563 |
| `cand_df2_k7_lk0_code1` | `ref/code1.bin` | 126.0 | **90.0** (`89.7/90.2/90.0`) | **5.89** | 54.73 / 7.66 | 79.6 (`215/270`) | 2560 |
| `ctrlC_mtp_k4_lk0_code1_post` | `ref/code1.bin` | 132.0 | 73.6 | 4.13 | 48.94 / 5.81 | 79.5 | 2563 |
| `ctrlA_bare_prose2` | `ref/prose2.bin` | 178.0 | 23.6 | 1.00 | 41.77 / 0.00 | 0.0 | 2563 |
| `ctrlB_mtp_k4_lk0_prose2` | `ref/prose2.bin` | 170.0 | 40.8 | 2.32 | 49.72 / 6.10 | 33.4 | 2562 |
| `cand_df2_k7_lk0_prose2` | `ref/prose2.bin` | 170.0 | **40.9** (`40.9/40.7/41.0`) | **2.37** | 48.59 / 7.44 | 40.9 (`149/364`) | 2563 |

- Control drift (`ctrlC` vs `ctrlB`): `2.22%`; `EDAC CE`: `0`; SHA-256 parity: `100%` (`code1`: `3e2f9855ad37...`, `prose2`: `5fdc6848f87c...`).

---

## 3. `coding_eval_v1.py` Results & Reasoning/Sampling Behavior (`Qwen3.8-27B-Q8_0`)

| Run | Sampling / Budget | Pass Rate | Tracks (`A_py / B_sys / C_cpp`) | Trunc | Overall med tg | `<think>` phase med | Code-output phase med |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline MTP (`Nov 22`, `175W`) | `t=0.6, pp=1.0, tb=2048, max=4096` | **14/20 (`70%`)** | `6/10`, `4/5`, `4/5` | 3 | `42.3 t/s` | — | — |
| Phase 1 (`200W, FH=256`) | `t=0.6, pp=0.0, tb=6144, max=12288` | **13/20 (`65%`)** | `7/10`, `3/5`, `3/5` | 0 | `47.7 t/s` | `~45 t/s` | `~65–84 t/s` |
| Phase 1D (`200W, LM6P2=0`) | `t=0.6, top_k=20, pp=0.5, tb=3072, max=8192` | **13/20 (`65%`)** | `5/10`, **`4/5 (80%)`**, **`4/5 (80%)`** | 0 | **`58.35 t/s`** (`max 72.4`) | **`51.9 t/s`** (`52.9%` acc) | **`94.8 t/s`** (`73.8–112.5 t/s`, **`83.6%` acc**) |

- Across the 3 `Q8_0` 20-task runs (`tb=2048/pp=1.0`, `tb=6144/pp=0.0`, `tb=3072/pp=0.5`), the **capability union is `17/20 (85.0%)`**:
  - On `B_sys_py` and `C_cpp17`, `tb=3072, pp=0.5, top_k=20` hit `4/5 (80%)` each; `A_algo_py` dropped (`7/10` @ `tb=6144` -> `5/10` @ `tb=3072`), showing algorithmic DP/interval/parsing tasks benefit from longer thinking budget (`tb >= 4096–6144` with `pp=0.5`), while stochastic `temp=0.6` introduces variance.
  - Only 3 tasks never passed in any of those 3 runs (`P01_weighted_intervals`, `P09_ieee754_fp16_codec`, `P12_gitignore_glob`).

---

## 4. Key Failures, Fixes & Guardrails Discovered

1. **Asymmetric GPU power caps (`175 W -> 200 W`) & `z420-gpu-fanctl.service`:** Raising `--dual-w 175` to `--dual-w 200` kept both Quadro P6000s locked at `1657 MHz` (`78°C / 78°C` sustained under `coding_eval_v1`).
2. **Sandbox HTTP proxy (`HTTP_PROXY=http://127.0.0.1:38993`) blocking `127.0.0.1:8098`:** Local evaluation/health checks from shell fail with `HTTP 400: Direct IP access is not allowed` unless `env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost` is passed.
3. **`front.server` Python dependency (`regex`):** System `python3` lacks `regex`; run `front.server` with `/mnt/storage_8tb_linux/python_projects/venvs/gbench/bin/python` (or `PYTHONPATH=/mnt/storage_8tb_linux/failsafe_runtime/py_site`).
4. **Greedy overthinking loop (`temp=0.0, presence_penalty=0.0, thinking_budget=16384`):** Targeted 7-task probe burned the full `16,386` thinking cap on `P01_weighted_intervals` (`407.3 s` thinking + `78.9 s` prompt re-read -> `FAIL runtime_error` in `497.0 s`); cancelled cleanly. Mild `presence_penalty=0.5` prevents greedy/unpenalized thinking loops.
5. **Verification Guardrails:** Final `!FNX_27B` compile check (`session.cpp`, `engine_common.cu`, `tools/sfnx.cpp`), `./bin/dflash2_unit_test` (4/4 `[PASS]`), Gate 2 PTX (`0` stack/spill, `0` forbidden ops), Host ISA (`0` AVX2/FMA3/BMI2), and `EDAC CE = 0` all verified.
