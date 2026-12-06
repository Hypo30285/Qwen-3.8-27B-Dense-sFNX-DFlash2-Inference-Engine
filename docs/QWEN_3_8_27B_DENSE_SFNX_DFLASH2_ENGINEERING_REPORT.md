# Qwen 3.8 27B Dense sFNX DFlash2 Inference Engine

- **Date:** 2026-12-06
- **Author / Maintainer:** Tom (HP Z420 Workstation Lab)
- **Repository Target:** `Hypo30285/Qwen-3.8-27B-Dense-sFNX-DFlash2-Inference-Engine` (branch `dflash2-27b` / `main`)
- **Upstream Lineage:** Built on [johnfink8/sfnx](https://github.com/johnfink8/sfnx) (base commit `9808733`) and [Hypo30285/Pascal-GP102-sFNX-Port](https://github.com/Hypo30285/Pascal-GP102-sFNX-Port) (`7ae04cf`; commits `46360a4`, `022a5c0`, `08916c0`)
- **Target & Draft Models:** `Qwen3.8-27B-Q8_0.gguf` (`27.05 GiB`) + `Qwen3.8-27B-DFlash2-Q8_0.gguf` (`1.92 GiB` / `2,056,414,816` bytes, 100% lossless `Q8_0` target verification)

---

## 1. Executive Summary

This document specifies the architecture, kernel optimizations, sampling/reasoning fixes, and verification results for the **Qwen 3.8 27B Dense sFNX DFlash2 Inference Engine** running tensor-parallel (`TP=2`) across two 2016 NVIDIA Quadro P6000 (`GP102`, `sm_61`) GPUs inside a 2013 HP Z420 Workstation (`Xeon E5-2697 v2`).

By combining a native Pascal `sm_61` BAR1 peer-to-peer port of the 5-layer **DFlash 2** block-parallel speculative drafter (`B=8`) with full-context penalty windows (`penalty_last_n=4096`) and calibrated `"medium"` reasoning control, the engine eliminates the classic speed-vs-accuracy trade-off:

- **100.0% Coding Accuracy (`coding_eval_v1`):** **`20/20 PASS`** (`A_algo_py`: `10/10`, `B_sys_py`: `5/5`, `C_cpp17`: `5/5`), **`0` truncations**, and **`17/20` (`85%`)** natural end-of-thinking closures.
- **Peak & End-to-End Speculative Throughput (Lossless `Q8_0`):**
  - Pure code benchmark (`ref/code1.bin`, `N=3` median): **`90.0 tok/s`** (`89.7 / 90.2 / 90.0`, `5.89 tok/round`, `79.6%` draft acceptance) vs `23.6 tok/s` unspeculated (`3.81x` speedup) and `72.0–73.6 tok/s` NextN MTP (`K=4`).
  - Real `coding_eval_v1` (`20` problems): **`68.3 tok/s`** end-to-end client decode median (`48.0–86.1 tok/s` range), **`70.00 tok/s`** engine median on natural/code turns (**`79.10–94.8 tok/s`** on post-`</think>` code output), and **`194.6 tok/s`** prompt processing (`pp`).
  - Total 20-problem wall time dropped **`2.76x`** (`5,639.76 s` to **`2,043.35 s` / `34.1 min`**).
- **Overnight Agent-Swarm Readiness:** Configured for **`65,536` token context** (`85,760` F16 KV positions allocated) + **`16,384 MiB` conversation KV cache**, symmetrical `200 W / 200 W` GPU caps (`77–79°C`, `78–81%` fan), **`2,464–2,515 MiB` free VRAM on GPU 1** (display reserve strictly `>= 2,048 MiB`), `3,297 MiB` free on GPU 0, **`EDAC CE = 0`**, and `100%` 256-token SHA-256 greedy output parity.

---

## 2. HP Z420 Hardware Platform & Compiler Guardrails

Running modern dense/hybrid 27B reasoning models at high speed on legacy workstation hardware requires working strictly within hardware constraints:

| Subsystem | Specification | Key Engineering Constraints |
|---|---|---|
| **Host CPU** | Dual-ring / single-socket Intel Xeon E5-2697 v2 (`12C / 24T`, Ivy Bridge-EP) | `AVX1 + F16C` only — **zero `AVX2`, `FMA3`, or `BMI2`** |
| **System RAM** | `128 GiB` DDR3-1866 ECC RDIMM | Hardware ECC monitored continuously (`EDAC mc0/mc1 CE = 0`) |
| **GPUs (TP=2)** | Dual NVIDIA Quadro P6000 24 GB GDDR5X (`GP102`, `sm_61`, Slot 2 + Slot 5 `PCIe 3.0 x16`) | Native INT8 `__dp4a` (`30.58 TOPS` peak); **zero `FP16`/`BF16`/`HMMA` Tensor Cores**; `48 KB/block` shared memory |
| **Interconnect** | PCIe Gen3 x16 BAR1 Peer-to-Peer (`k_ring3`) | Measured `7.1–7.2 GB/s` P2P store ring (`19.5 us` per `T=8` AllReduce sum) |
| **Toolchain & Power** | CUDA `12.8` (`/mnt/samsung_storage/toolchains/cuda128`), `z420-gpu-fanctl --dual-w 200` | Equalized `200 W / 200 W` prevents `175 W -> 150 W` boost droop, holding `1645–1657 MHz` under load |
| **Quantization Rule** | Pure `Q8_0` (`block_q8_0` / split `Q8S`) + `F32` norms | Zero `IQ*` LUT quants, zero odd-bit `Q3_K`/`Q5_K`, zero `BF16`/`FP16` math (`stack=0`, `spill=0`) |

---

## 3. Engine Architecture (`sfnx-27b` + Native TP=2 DFlash 2)

Full credit for the original `sFNX` tensor-parallel runtime, CUDA-graphed Gated DeltaNet + GQA hybrid trunk, NextN MTP pipeline, BAR1 P2P ring (`k_ring3`), and OpenAI/Anthropic HTTP server (`front/`) belongs to **John Fink (`johnfink8/sfnx`)**.

### 3.1 Pascal `sm_61` Foundation (`sm61-port`)

1. **Warp / Timing Compatibility (`src/sm61_compat.cuh`):** Emulates `__nanosleep` via `clock64()` polling and `__match_any_sync` via ballot + `__ffs` leader loops so all CUDA kernels compile cleanly for `ARCH=61` with `STACK:0` and `LOCAL:0`.
2. **48 KB Shared-Memory GDN Recurrence (`k_gdn_ch_rec61` in `src/gdn_prompt.cuh`):** Fits within Pascal's `48 KB/block` shared-memory limit (`256` threads, `REG:210 STACK:0`), preserving sequential `k` reduction parity (`1.57e-7` to `1.04e-6` max relative error across all 48 Gated DeltaNet layers).
3. **INT8 `__dp4a` Prefill GEMM (`k_pf_q8s_dp4a` in `src/s27_prefill.cu`):** Executes tiled INT8 `__dp4a` prefill directly over split `Q8_0` weights without `sm_70` Tensor Core `f16` dequantization.
4. **Decode & Speculative Verify Optimizations (`src/s27_attn.cuh`, `src/s27_engine.cu`, `src/dense.cuh`):**
   - **6x GQA KV-Cache Sharing (`k_s27_attn`, `REG:96 STACK:0`):** Shares paged KV `uint4` loads in shared memory across all 6 query heads per card.
   - **In-Place `q8_1` Split-Twin Quantization (`k_s27_merge`, `k_norm_cat`, `k_add_norm`):** Eliminates dead `FP32` global stores and redundant D2D `cudaMemcpyAsync` transfers.
   - **4-Row Register Weight Sharing (`Q8S_R=4` for `T=3..4`):** Cuts multi-token verification latency by `21–22%`, achieving `376.2 GB/s` per card in `bin/s27_probe`.

### 3.2 Native Dual-P6000 TP=2 DFlash 2 Drafter

Rather than relying solely on sequential MTP (`K=4`), `sfnx-27b` natively loads `Qwen3.8-27B-DFlash2-Q8_0.gguf` (`81` tensors: `32 F32 + 49 Q8_0`, `0` `BF16/F16/IQ*/Q3_K/Q5_K`) to draft up to `B-1 = 7` speculative tokens in a single parallel drafter pass:

- **Target & Tap Geometry:** Target trunk (`Qwen3.8-27B-Q8_0`, `N=5120`, `NL=64`, `FFD=17408`, `V=248320`) taps un-normed residuals at `target_layers=[6, 20, 34, 48, 62]` during prefill (`src/s27_prefill.cu`) and target verification (`src/s27_engine.cu`), running `dflash.fc` (`25600 -> 5120`) directly into the drafter's staging tensor (`~1,062 MiB/card` total VRAM footprint for the 5-layer drafter + KV ring).
- **Pascal `sm_61` DFlash 2 Kernels (`src/dflash2_kernels.cuh`, `src/dflash2.hpp`, `src/s27_dflash2.cu`):**
  - `k_df_conv_k2`: Depthwise causal `conv1d` (`conv_kernel=2`, `conv_group=16`) sharded across TP halves (`side=0/1`).
  - `k_df_inject_kv` / `k_df_blk_prep` / `k_df_attn` / `k_df_attn_merge_q8`: 2,048-token sliding-window KV ring (`SWA=2048`, `F16` KV) with **full NeoX RoPE** (`DF_HD=128`, `DF_NROT=128`, `base=1e7` — distinct from the 27B trunk's partial RoPE `HD=256, NROT=64`), zero attention output gate, and `10` BAR1 P2P `k_ring3` AllReduce sums across the 5 layers.
  - `dflash2_inject(used, p)` (`src/session.cpp`): Synchronizes the drafter SWA KV ring on accepted tokens both mid-stream and before exit (`done == true`) so multi-turn conversations remain coherent.
- **Zero-VRAM Factorized CPU Selector (`AVX1 + F16C`):** Evaluates `dflash.selector.u_proj` / `v_proj` / `norms` (`rank=256`, `top_k=16`) in host RAM (`0 MiB` VRAM), then scores the `B-1 = 7` masked positions (`mask_token_id=248070`) in parallel.
- **CLI & Serving (`tools/sfnx.cpp`, `tools/s27_run.cpp`):** Enabled via `--dflash2 MODEL.gguf --spec 7 --batch 1` (`--lookup 0` recommended to avoid redundant verify overhead).

---

## 4. Speed Optimizations (Phase 1–1D: `75.0 -> 90.0 tok/s`)

1. **Async `dflash2_inject` + Pre-Cached GPU `mask_emb` (`src/engine.hpp`, `src/s27_impl.hpp`, `src/s27_dflash2.cu`):**
   - Added a dedicated pinned completion control (`h_.df_inj_ctl`) so `dflash2_inject` overlaps asynchronously with `dflash2_draft` on stream `b.st` without a per-round `cudaStreamSynchronize`.
   - Uploaded `(B - 1) * N` `mask_token_id` embeddings once at `dflash2_attach` into `db->mask_emb`; inside the CUDA graph (`df_graph`), `dflash2_enqueue_draft` performs a fast D2D copy for masked slots while copying only `1` anchor token (`20 KB`) from host.
2. **Eliminated Duplicate `vhead_all_logits_6p2` Launch (`src/engine_common.cu`):**
   - Under `FNX_27B` when `w.out_6p2.hi && T > 5`, `s27_engine.cu` already writes `b.head_logits` during `enqueue_layers`; skipped the redundant LM-head recomputation inside `Engine::top_tokens`.
3. **Confidence-Gated Adaptive Draft Length (`FNX_DF2_PCUM=0.30`, `FNX_DF2_MIN_DRAFTS=2`):**
   - Computes softmax over `top_k=16` selector candidates per draft slot and stops adding speculative draft rows once cumulative confidence falls below `0.30` (`min 2` drafts). On high-entropy prose (`ref/prose2.bin`), target verify latency dropped from `61.49 ms` to `48.59 ms` (boosting prose decode from `30.7 tok/s` to **`40.9 tok/s`**).
4. **Empirical `T=7` LM-Head Optimization (`FNX_LMHEAD_6P2=0`):**
   - Reused `db->head_logits = b.head_logits` (`0` extra VRAM) and benchmarked four `T=7` LM-head paths at `200 W / 200 W` (`PCUM=0.30`):
     - `FNX_DF2_FASTHEAD=64` (`vhead_df2_fast_topk_6p2`): `77.5 tok/s` (`code1`, `d=7.12 ms`)
     - `FNX_DF2_FASTHEAD=256`: `81.2 tok/s` (`code1`, `d=11.72 ms`), `36.7 tok/s` (`prose2`)
     - `FNX_DF2_FASTHEAD=0, FNX_LMHEAD_6P2=1` (`vhead_all_logits_6p2`): `85.3 tok/s` (`code1`, `d=9.26 ms`), `39.4 tok/s` (`prose2`)
     - **`FNX_DF2_FASTHEAD=0, FNX_LMHEAD_6P2=0` (`q8s_gemv`):** **`90.0 tok/s` median (`code1`, `d=7.66 ms`)** and **`40.9 tok/s` median (`prose2`, `d=7.44 ms`)** — beating clustered `FASTHEAD` and `6p2` while maintaining 100% full-vocab exactness.
5. **Symmetrical `200 W / 200 W` Power Cap (`z420-gpu-fanctl.service --dual-w 200`):**
   - Eliminated asymmetric GPU 1 throttling (`175 W / 150 W` under default limits), locking both Quadro P6000s at `1645–1657 MHz` (`77–79°C` sustained, `78–81%` fan).

---

## 5. Accuracy & Agent-Swarm Optimizations (`65% -> 80% -> 100.0%`)

Despite `100%` greedy parity in synthetic tests, initial `coding_eval_v1.py` runs scored only `65%` (`13/20`) because **`20/20` problems hit the thinking token budget cap (`hit_tb = 100%`)** mid-sentence across `tb=2048`, `3072`, `6144`, and `16384`. Three root causes solved this completely:

1. **Full-Context Penalty Window (`PENALTY_LAST_N_DEFAULT = 64 -> 4096`):**
   - `front/engine_limits.py:16` defaults `penalty_last_n` to `64` (~40 words) whenever clients omit it (`front/server.py:916-920`), whereas `Engine::PEN_CAP` (`src/engine.hpp:67`) supports up to `4096`. Consequently, `presence_penalty` could not detect or break 200–1,000-token reasoning loops inside `<think>`.
   - **Fix:** Set `"penalty_last_n": 4096` and `"presence_penalty": 1.0` in `serve/sfnx-27b-dflash2-z420.json` (`temperature=0.6, top_p=0.95, top_k=20`). On the 6 hardest previously-failing tasks (`P01, P02, P06, P09, P10, P12`), Probe A jumped immediately to `5/6 PASS (83.3%)`, and full 20-task evaluation reached **`16/20 PASS (80.0%)`**.
2. **Reasoning Effort Calibration (`xhigh -> medium`):**
   - With `reasoning_effort` unset, `front/chat_template.jinja` defaults to `'xhigh'`, injecting a prompt directive that induced 12K+ token overthinking marathons (`17/20` tasks hit `tb=12288`, `5,639.76 s` total runtime, and `4` logic/tie-break slips on `A_algo_py`).
   - **Fix:** Set `"reasoning_effort": "medium"` in `serve/sfnx-27b-dflash2-z420.json` while keeping `thinking_budget=12288` / `max_tokens=20480` headroom. Accuracy rose from `16/20 (80.0%)` to **`20/20 PASS (100.0%)`**, **`17/20` (`85%`) closed `</think>` naturally**, end-to-end `tg` median jumped `48.2 -> 68.3 tok/s`, and total wall time dropped **`2.76x`** (`5,639.76 s -> 2,043.35 s`).
3. **Multi-Turn DFlash 2 Tail Injection & RNG Seeding (`src/session.cpp:553-578`):**
   - Added tail `if (e_.has_dflash2()) e_.dflash2_inject(used, p);` before returning on `done == true`, and changed `df_rng = rng()` so draft sampling does not reuse a static `seed ^ 0x85ebca6bULL` across fixed-seed turns.
4. **Overnight Context, KV Cache & Display Headroom (`serve/sfnx-27b-dflash2-z420.json`):**
   - Raised `--max-context` from `32768` to **`65536`** (`85,760` KV positions allocated in VRAM) and enabled `--conversation-cache-mib 16384`.
   - Raised `FNX_KV_RESERVE_MIB` from `2560` to **`2816`** after observing desktop compositor growth dip `GPU 1` free VRAM to `2,008 MiB` during long runs; at `2816`, `GPU 1` stayed strictly at **`2,464–2,515 MiB` free** (`>= 2,048 MiB` safety margin).

---

## 6. Verification Gates & Complete Benchmark Tables

### 6.1 Compiler, PTX, Host ISA & Unit Test Gates

| Gate | Scope & Check | Result |
|---|---|---|
| **Gate 1A (`FNX_MODEL=27b`)** | `./z420_build.sh bin/dflash2_unit_test bin/s27_run bin/sfnx bin/s27_ring_test` | `rc=0`, `0` warnings in DFlash 2 / `session.cpp` |
| **Gate 1B (`-DFNX_27B=0`)** | Build non-27B paths (`session.cpp`, `engine_common.cu`, `tools/sfnx.cpp`) | `rc=0`, `dflash2_attach` stub clean |
| **Gate 2 (PTX `nvcc -Xptxas=-v`)** | 18 `k_df_*` DFlash 2 kernels (`sm_61`) | `fp16_math=0`, `mma=0`, `ld_acquire_sys=0`, `trap=0`, `dp4a=320`, `stack=0`, `spill=0`, max `regs=62`, max `smem=2080 B` |
| **Gate 2 (Host ISA)** | `objdump -d bin/s27_run` | `0` `AVX2`, `0` `FMA3`, `0` `BMI2` instructions |
| **Gate 3 (CUDA Unit + BAR1 Ring)** | `./bin/dflash2_unit_test` & `./bin/s27_ring_test` | `4/4 [PASS]` (`test_conv_k2`, `test_swa_attention` 17 & 2100, `test_gguf_audit`); `s27_ring_test: ok`, `0` err bits |
| **Gate 4 (`front/` Regression Suite)** | `pytest front/test_context_overflow.py front/test_request_accounting.py front/test_server.py` | `252 passed, 469 subtests passed` (`rc=0`) |

### 6.2 `N=3` Control-Candidate-Control Speed & Parity (`200 W / 200 W`, `GEN=256`, SHA-256)

Log artifact: `logs/dflash2_phase1/phase1d_ccc_200w_results.json` (`FNX_KV_RESERVE_MIB=2560`, `FNX_SKIP_BAR1_CHECK=1`, `FNX_MLOCK_SOFT=1`, `EDAC CE = 0`).

| Group | Prompt | Prefill med (`t/s`) | Decode med (`t/s`) | `tok/rnd` | Verify / Draft (`ms`) | Acc (`%`) | GPU 1 Min Free (`MiB`) | 256-Tok SHA-256 Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ctrlA_bare_code1` | `ref/code1.bin` | 127.0 | 23.6 | 1.00 | 41.81 / 0.00 | 0.0 | 2,562 | `3e2f9855ad37...` (baseline) |
| `ctrlB_mtp_k4_lk0_code1` | `ref/code1.bin` | 130.0 | 72.0 | 4.13 | 49.64 / 6.03 | 79.5 | 2,563 | `100%` exact match |
| **`cand_df2_k7_lk0_code1`** | `ref/code1.bin` | 126.0 | **90.0** (`89.7/90.2/90.0`) | **5.89** | 54.73 / 7.66 | **79.6** (`215/270`) | 2,560 | **`100%` exact match** |
| `ctrlC_mtp_k4_lk0_code1_post` | `ref/code1.bin` | 132.0 | 73.6 | 4.13 | 48.94 / 5.81 | 79.5 | 2,563 | `100%` exact match (`2.22%` drift) |
| `ctrlA_bare_prose2` | `ref/prose2.bin` | 178.0 | 23.6 | 1.00 | 41.77 / 0.00 | 0.0 | 2,563 | `5fdc6848f87c...` (baseline) |
| `ctrlB_mtp_k4_lk0_prose2` | `ref/prose2.bin` | 170.0 | 40.8 | 2.32 | 49.72 / 6.10 | 33.4 | 2,562 | `100%` exact match |
| **`cand_df2_k7_lk0_prose2`** | `ref/prose2.bin` | 170.0 | **40.9** (`40.9/40.7/41.0`) | **2.37** | 48.59 / 7.44 | **40.9** (`149/364`) | 2,563 | **`100%` exact match** |

### 6.3 `coding_eval_v1` Optimization Progression (`Qwen3.8-27B-Q8_0`)

| Configuration | Pass Rate | Tracks (`A_algo_py` / `B_sys_py` / `C_cpp17`) | Natural `</think>` | `med pp` (`t/s`) | `med tg` (`t/s`) | Wall (`s`) | Trunc |
|---|---|---|---|---:|---:|---:|---:|
| Nov 22 MTP Baseline (`175W, pln=64, pp=1.0, tb=2K/4K`) | `14/20 (70.0%)` | `6/10` / `4/5` / `4/5` | `0/20` | — | `42.3` | — | `3` |
| DFlash 2 Phase 1 (`200W, FH=256, pln=64, pp=0.0, tb=6K/12K`) | `13/20 (65.0%)` | `7/10` / `3/5` / `3/5` | `0/20` | — | `47.7` | — | `0` |
| DFlash 2 Phase 1D (`200W, LM6P2=0, pln=64, pp=0.5, tb=3K/8K`) | `13/20 (65.0%)` | `5/10` / `4/5` / `4/5` | `0/20` | — | `58.35` *(94.8 code)* | — | `0` |
| DFlash 2 Probe A (`6 hardest, pln=4096, pp=1.0, xhigh, tb=12K/20K`) | `5/6 (83.3%)` | `4/5` / `1/1` / `—` | `0/6` | `96.45` | `45.0` | `1,994.93` | `0` |
| DFlash 2 Full (`64K ctx, pln=4096, pp=1.0, xhigh, tb=12K/20K`) | `16/20 (80.0%)` | `6/10` / `5/5` / `5/5` | `3/20` | `174.6` | `48.2` *(78.0 code)* | `5,639.76` | `0` |
| DFlash 2 Medium Probe (`6 tasks, pln=4096, pp=1.0, medium`) | `6/6 (100.0%)` | `5/5` / `1/1` / `—` | `4/6` | `203.3` | `69.55` | `854.42` | `0` |
| **DFlash 2 Final (`64K ctx, 16G cache, pln=4096, pp=1.0, medium`)** | **`20/20 (100.0%)`** | **`10/10` / `5/5` / `5/5`** | **`17/20`** | **`194.6`** | **`68.3`** *(79.1 code)* | **`2,043.35`** | **`0`** |

### 6.4 Complete 20-Problem Final Breakdown (`coding_eval_v1_qwen38_27b_dflash2_64k_pln4096_medium.json`)

| Problem | Track | Result | `pp` (`t/s`) | `tg` (`t/s`) | Completion Tokens | Wall (`s`) | Natural `</think>` |
|---|---|---|---:|---:|---:|---:|---|
| `P01_weighted_intervals` | `A_algo_py` | **PASS** | 188.8 | 61.2 | 5,967 | 99.0 | Yes |
| `P02_expr_eval` | `A_algo_py` | **PASS** | 190.2 | 70.0 | 9,301 | 135.3 | Yes |
| `P03_exact_linear_solver` | `A_algo_py` | **PASS** | 214.5 | 75.8 | 3,835 | 52.0 | Yes |
| `P04_scc_dag_longest_path` | `A_algo_py` | **PASS** | 180.6 | 48.0 | 13,172 | 276.1 | No (`hit_tb`) |
| `P05_lru_ttl_byte_cache` | `A_algo_py` | **PASS** | 212.1 | 76.4 | 2,512 | 35.2 | Yes |
| `P06_streaming_csv_utf8` | `A_algo_py` | **PASS** | 211.7 | 68.5 | 11,028 | 162.8 | Yes |
| `P07_myers_diff_patch` | `A_algo_py` | **PASS** | 201.2 | 80.7 | 3,958 | 50.7 | Yes |
| `P08_polygon_clip_area` | `A_algo_py` | **PASS** | 203.0 | 68.1 | 4,416 | 66.5 | Yes |
| `P09_ieee754_fp16_codec` | `A_algo_py` | **PASS** | 6.9 | 65.6 | 13,507 | 276.4 | No (`hit_tb`) |
| `P10_semver_resolver` | `A_algo_py` | **PASS** | 212.8 | 66.0 | 2,744 | 43.7 | Yes |
| `P11_fix_bounded_pq` | `B_sys_py` | **PASS** | 188.2 | 66.0 | 2,190 | 36.4 | Yes |
| `P12_gitignore_glob` | `B_sys_py` | **PASS** | 6.2 | 58.9 | 13,509 | 299.6 | No (`hit_tb`) |
| `P13_binary_tlv_decoder` | `B_sys_py` | **PASS** | 183.3 | 73.8 | 2,737 | 39.9 | Yes |
| `P14_sql_window_engine` | `B_sys_py` | **PASS** | 183.0 | 70.6 | 3,514 | 52.4 | Yes |
| `P15_hybrid_rate_limiter` | `B_sys_py` | **PASS** | 192.9 | 62.3 | 3,916 | 65.4 | Yes |
| `P16_cpp_spsc_ring` | `C_cpp17` | **PASS** | 188.8 | 58.5 | 3,618 | 63.8 | Yes |
| `P17_cpp_quant_dot` | `C_cpp17` | **PASS** | 199.4 | **86.1** | 3,275 | 41.8 | Yes |
| `P18_cpp_aligned_arena` | `C_cpp17` | **PASS** | 197.5 | 70.0 | 3,939 | 58.8 | Yes |
| `P19_cpp_fix_interval_set` | `C_cpp17` | **PASS** | 209.5 | 72.2 | 4,346 | 64.1 | Yes |
| `P20_cpp_aho_corasick` | `C_cpp17` | **PASS** | 196.3 | 63.1 | 7,293 | 117.9 | Yes |

- **Telemetry Summary (`20/20` run):** `GPU 0`: `3,297 MiB` free VRAM (`54°C -> 77°C`); `GPU 1`: `2,464–2,515 MiB` free VRAM (`56°C -> 77°C`); CPU Package `42°C -> 45°C`; `EDAC CE delta = 0`.
- **Engine Server Breakdown (`serve/sfnx-27b-dflash2-z420.log`):**
  - Natural + code-output turns (`n=20`): median **`70.00 tok/s`** (`58.5–86.1`, `70.5%` DFlash 2 draft acceptance).
  - Turn-2 wrap-up code output (`n=3`): median **`79.10 tok/s`**.
  - `12K+` think-budget turns (`n=3`): median **`58.30 tok/s`** (`65.1%` draft acceptance).

---

## 7. Key Dead Ends & Guardrails Learned

1. **Clustered `FASTHEAD` vs Full `q8s_gemv`:** Even 256-cluster `vhead_df2_fast_topk_6p2` (`81.2 tok/s`) and `6+2` `vhead_all_logits_6p2` (`85.3 tok/s`) were slower at `T=7` than direct `q8s_gemv` (`FNX_LMHEAD_6P2=0`, **`90.0 tok/s`**) on Pascal `GP102`.
2. **Unpenalized Greedy Decoding Trap:** `temperature=0.0, presence_penalty=0.0, thinking_budget=16384` burned all `16,386` thinking tokens in an unbreakable loop on `P01_weighted_intervals` (`497.0 s`, `FAIL`). Always pair `presence_penalty=1.0` with `penalty_last_n=4096`.
3. **Never Modify `max_new` Segment Caps in `front/server.py`:** Capping `engine.generate(..., seg_cap, ...)` at `budget - thought` inside `front/server.py` broke 28 upstream assertions across `test_context_overflow.py`, `test_request_accounting.py`, and `test_server.py`. Kept `front/server.py` untouched (`252 passed`).
4. **Display Reserve Floor Under Desktop Compositors:** Raising `FNX_KV_RESERVE_MIB` from `2560` to `2816` gives an extra `256 MiB` buffer on display `GPU 1` (`2,464–2,515 MiB` free vs dipping to `2,008 MiB`) while retaining `85,760` KV positions (`65,536+` context).
5. **Loopback Proxy Isolation:** Environments defining `HTTP_PROXY` / `http_proxy` must unset them (`no_proxy=127.0.0.1,localhost`) when hitting local `http://127.0.0.1:8098` endpoints or running `front/` HTTP tests.

---

## 8. Reproducibility & Overnight Deployment Configuration

### 8.1 Build (HP Z420 Pascal `sm_61` + Ivy Bridge)

```bash
cd /mnt/storage_8tb_linux/python_projects/sfnx-sm61
./z420_build.sh bin/sfnx bin/s27_run bin/dflash2_unit_test bin/s27_ring_test
```

### 8.2 Verified Production Serve Config (`serve/sfnx-27b-dflash2-z420.json`)

```json
{
 "exe": "bin/sfnx",
 "args": [
  "--native", "/mnt/storage_8tb_linux/models/gguf/Qwen3.8-27B-Q8_0/Qwen3.8-27B-Q8_0.gguf",
  "--dflash2", "/mnt/storage_8tb_linux/models/gguf/Qwen3.8-27B-Q8_0/dflash2/Qwen3.8-27B-DFlash2-Q8_0.gguf",
  "--max-context", "65536",
  "--spec", "7",
  "--lookup", "0",
  "--conversation-cache-mib", "16384",
  "--batch", "1"
 ],
 "env": {
  "FNX_KV_RESERVE_MIB": "2816",
  "FNX_SKIP_BAR1_CHECK": "1",
  "FNX_MLOCK_SOFT": "1",
  "FNX_LMHEAD_6P2": "0"
 },
 "tokenizer": "data/tokenizer",
 "model_name": "qwen3.8-27b-q8_0-dflash2-z420",
 "port": 8098,
 "gpu": [0, 1],
 "sampling": {
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "presence_penalty": 1.0,
  "penalty_last_n": 4096
 },
 "reasoning_effort": "medium",
 "reasoning_close_retry": true
}
```

### 8.3 Launch Server & Run Benchmark

```bash
# Start OpenAI + Anthropic compatible server (64K ctx + 16 GiB KV cache)
/mnt/storage_8tb_linux/python_projects/venvs/gbench/bin/python -m front.server \
  --engine sfnx --config serve/sfnx-27b-dflash2-z420.json --host 127.0.0.1 --port 8098

# Run 20-task coding benchmark
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY no_proxy=127.0.0.1,localhost \
  /mnt/storage_8tb_linux/python_projects/venvs/gbench/bin/python \
  "/home/tom/projects/Local AI Harness/bench/coding_eval_v1.py" \
  --engine sfnx --base-url http://127.0.0.1:8098/v1 \
  --model-label qwen3.8-27b-q8_0-dflash2-z420 \
  --thinking-budget 12288 --max-tokens 20480 \
  --temperature 0.6 --top-p 0.95 --presence-penalty 1.0
```
