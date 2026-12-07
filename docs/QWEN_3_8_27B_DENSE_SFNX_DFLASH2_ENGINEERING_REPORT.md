# Qwen 3.8 27B Dense sFNX DFlash2 Inference Engine

- **Date:** 2026-12-06
- **Author / Maintainer:** Tom (HP Z420 Workstation Lab)
- **Repository:** `Hypo30285/Qwen-3.8-27B-Dense-sFNX-DFlash2-Inference-Engine` (branch `dflash2-27b` / `main`)
- **Upstream Credit:** Ported from [johnfink8/sfnx](https://github.com/johnfink8/sfnx) (base commit `9808733`) via [Hypo30285/Pascal-GP102-sFNX-Port](https://github.com/Hypo30285/Pascal-GP102-sFNX-Port). Full credit for the upstream tensor-parallel `sFNX` engine, PCIe BAR1 P2P store ring (`k_ring3`), CUDA-graphed Gated DeltaNet + GQA architecture, NextN MTP pipeline, and `front/` server belongs to **John Fink (`@johnfink8`)**.
- **Models:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (`Qwen3.8-27B-Q8_0.gguf`, `27.05 GiB`, `N=5120`, `NL=64`, `FFD=17408`, `V=248320`, via [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) + [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) by **z-lab / Inco AI** (Apache-2.0, `Qwen3.8-27B-DFlash2-Q8_0.gguf`, `1.92 GiB` / `2,056,414,816` bytes, 81 tensors: `32 F32 + 49 Q8_0`)

---

## 1. Executive Summary

This report documents the complete **2-GPU Pascal (`sm_61`) + Ivy Bridge** build, kernel optimizations, native `TP=2` DFlash 2 drafter port, and accuracy tuning for the **Qwen 3.8 27B Dense sFNX DFlash2 Inference Engine** running on a 2013 **HP Z420 Workstation** (`Xeon E5-2697 v2` + Dual **NVIDIA Quadro P6000 24 GB**, `48 GiB` total VRAM).

Starting from a baseline `10.6 tok/s` layer split in `llama.cpp`, systematic GPU-CPU kernel co-design, symmetrical power equalization, DFlash 2 block-parallel speculative drafting (`B=8`), full-context presence penalties (`penalty_last_n=4096`), phase-aware `<think>` temperature (`T_think=0.9 -> T_ans=0.6`), and dynamic `reasoning_effort="auto"` routing delivered frontier-class reasoning and coding accuracy without sacrificing lossless `Q8_0` target verification:

- **100.0% Coding Accuracy (`coding_eval_v1`):** **`20/20 PASS`** (`A_algo_py`: `10/10`, `B_sys_py`: `5/5`, `C_cpp17`: `5/5`), **`0` truncations**, and **`17/20` (`85%`)** natural `</think>` closures.
- **93.3% -> 96.7% Post-Cutoff LiveCodeBench `v5_v6` (`N=30` Stratified):** **`28/30 (93.3%) pass@1`** (`10/10` Easy, `10/10` Medium, `8/10` Hard), rising to **`29/30 (96.7%)`** with execution-verified self-repair (`9/10` Hard after rescuing `abc389_g` on Repair 2; `51.6 tok/s` median `first_tg`, `199.2 tok/s` `pp`, `10,005.64 s` wall, **`EDAC CE = 0`**).
- **AIME 2024 Olympiad Math (`N=10` A/B Pilot):** Phase-aware `think_temperature=0.9 -> 0.6` raised accuracy from **`8/10 (80.0%)`** to **`9/10 (90.0%)`** (`+10.0 pp`, `0` regressions) while cutting wall time **`8.6%`** (`1,806.68 s -> 1,651.11 s`).
- **Peak & End-to-End Speculative Speed (Lossless `Q8_0`):**
  - Pure code benchmark (`ref/code1.bin`, `N=3` CCC @ `200 W / 200 W`): **`90.0 tok/s`** (`89.7/90.2/90.0`, `5.89 tok/round`, `79.6%` acceptance) — **`8.5x`** faster than `llama.cpp -sm layer` bare (`10.6 tok/s`), **`3.81x`** faster than `sfnx-27b` bare (`23.6 tok/s`), and **`+25.0%`** over `sfnx-27b` NextN MTP (`72.0 tok/s`).
  - High-entropy prose (`ref/prose2.bin`, `N=3` CCC): **`40.9 tok/s`** (`+33.2%` over initial unfiltered DFlash 2 `30.7 tok/s`), beating NextN MTP (`40.8 tok/s`).
  - Real 20-problem `coding_eval_v1`: **`68.3 tok/s`** end-to-end client decode median (`48.0–86.1 tok/s`), **`70.00 tok/s`** engine median on natural turns (**`79.10–94.8 tok/s`** on code output), and **`194.6 tok/s`** prompt processing (`pp`). Total wall time fell **`2.76x`** (`5,639.76 s` to **`2,043.35 s` / `34.1 min`**).
- **Overnight Agent-Swarm Readiness:** `65,536`-token context (`85,760` F16 KV positions allocated) + `16,384 MiB` conversation KV cache, symmetrical `200 W / 200 W` GPU limits (`77–79°C`, `78–81%` fan), **`3,297 MiB`** free VRAM on GPU 0 and **`2,464–2,515 MiB`** free on display GPU 1 (`>= 2,048 MiB` safety reserve), **`EDAC CE = 0`**, and `100%` 256-token SHA-256 parity.

![Qwen 3.8 27B Dense Decode Speed Journey on Dual Quadro P6000](charts/01_decode_optimization_journey.png)

---

## 2. HP Z420 Hardware Platform & Compiler Constraints

Running dense hybrid architectures (Gated DeltaNet + GQA) on workstation hardware built in 2013–2016 requires respecting both CPU ISA limits and Pascal `GP102` SM constraints:

| Subsystem | Live HP Z420 Hardware | Hard Architectural Guardrails |
|---|---|---|
| **Host CPU** | Intel Xeon E5-2697 v2 (`12C / 24T`, Ivy Bridge-EP) | `AVX1 + F16C` only; **zero `AVX2`, `FMA3`, or `BMI2`** (`-march=ivybridge -mavx -mf16c -mno-avx2 -mno-fma -DGGML_BMI2=OFF`) |
| **System RAM** | `128 GiB` DDR3-1866 ECC RDIMM | Linux page cache keeps the `27.05 GiB` `Qwen3.8-27B-Q8_0.gguf` warm (`2.0 s` load); hardware ECC checked (`mc0=0, mc1=0`) |
| **GPUs (`TP=2`)** | Dual NVIDIA Quadro P6000 24 GB GDDR5X (`GP102`, `sm_61`, Slot 2 + Slot 5 `PCIe 3.0 x16`) | Native INT8 `__dp4a` (`30.58 TOPS` peak); **zero `FP16`/`BF16`/`HMMA` Tensor Cores**; `48 KB/block` shared memory |
| **P2P Ring** | PCIe Gen3 x16 BAR1 Peer-to-Peer (`k_ring3`) | Measured **`7.1–7.2 GB/s`** across full `24 GiB` address space (`19.5 us` per `T=8` AllReduce sum; `0` errors) |
| **Toolchain & Power** | CUDA `12.8` (`/mnt/samsung_storage/toolchains/cuda128`), `gcc 13.4`, `z420-gpu-fanctl --dual-w 200` | Symmetrical `200 W / 200 W` prevents Slot-2 straggler boost droop, locking both GPUs at `1645–1657 MHz` (`77–79°C`) |
| **Quantization** | Strict even-bit linear `Q8_0` (`Q8S`) + `F32` norms | Zero `IQ*` LUT quants, zero odd-bit `Q3_K`/`Q5_K`, zero `BF16`/`FP16` math (`stack=0`, `spill=0`) |

---

## 3. Complete Chronological Optimization Sequence (Nov 15 to Dec 6, 2026)

Reconstructed directly from Git commits (`a46200c..db5c392`), DevVault engineering records, and benchmark logs:

### Stage 0–3: Dual-P6000 `sm_61` + Ivy Bridge Port & Kernel Fusion (`10.6 -> 50.4 / 72.0 tok/s`, Nov 15–16)

1. **`llama.cpp` `-sm layer` Baseline (`10.6 tok/s` bare -> `25.4 tok/s` with DFlash 2):** Layer-splitting leaves one Quadro P6000 idle at every step. Tensor parallelism (`TP=2`) across both cards is required to engage all `~860 GB/s` aggregate GDDR5X bandwidth simultaneously.
2. **Initial Pascal `sm_61` & BAR1 Ring Port (`a46200c`, `d5ffcb4`, `32.0 tok/s` MTP):**
   - Implemented `src/sm61_compat.cuh` (`__nanosleep` via `clock64()`, `__match_any_sync` via `__ballot_sync` + `__ffs`) so `ARCH=61` builds with `STACK:0`.
   - Verified 64-bit volatile `k_ring3` BAR1 P2P stores work across the full `24 GiB` P6000 VRAM address space (`0` errors, `7.03 / 6.26 GB/s` bidirectional).
   - Retiled `73 KB` Volta GDN prompt chunk recurrence to `k_gdn_ch_rec61` (`47,748 B <= 48 KB`, `256` threads, `REG:210 STACK:0`, preserving exact reduction order within `1.57e-7..1.04e-6` relative error across 48 GDN layers).
   - Enforced `-DGGML_BMI2=OFF` to eliminate Haswell `shlx` `SIGILL` traps on Ivy Bridge.
   - Verified `300/300 (100.0%)` Top-1 logit agreement against `llama.cpp` CUDA (`KL mean 1.28e-4`).
3. **INT8 `__dp4a` Prefill GEMM & Page-Cached GGUF Loader (`eb638ab`, `4556032`, `378 tok/s` pp):**
   - Replaced V100's `k_q8s_f16 + cublasGemmEx(CUDA_R_16F)` fallback (`95–117 tok/s`) with `k_pf_quant_q8 + k_pf_q8s_dp4a<BN, TC>` (`REG:64 STACK:0`, transposed `sw[8][BM+1]` / `sx[8][BN+1]` avoiding 4-way bank conflicts), reaching **`378 tok/s` (`512` tok) and `361 tok/s` (`8,192` tok)**.
   - Added host `Q8_0` slice splitting (`Up::finish_slice` in `src/model.cpp`), eliminating `58 GB` of redundant D2H/cudaFree traffic (`45.2 s -> 28.4 s`), and disabled `O_DIRECT` for `FNX_27B` so the `27.05 GiB` model stays in DDR3 page cache (`2.0 s` read).
4. **Equalized Power Limits (`150W/135W -> 150W/150W`, `+25.6% -> 40.2 tok/s`):**
   - Equalized `z420-gpu-power-cap` to `150 W / 150 W`, eliminating GPU 1 (`Slot 2`) straggler throttling inside every `k_ring3` spin barrier (`128` AllReduces per verify window).
5. **GQA KV Sharing, In-Place `q8_1` Twins, `Q8S_R=4` & MTP Calibration (`4a15054`, `bf78ee5`, `5a06ec0`, `44.6 -> 50.4 / 72.0 tok/s`):**
   - **`k_s27_attn` (`src/s27_attn.cuh`, `REG:96 STACK:0`):** Shared paged `uint4` KV loads in shared memory across all 6 query heads per KV head (`6x` less KV global reads; unrolled epilogue avoided `240 B` stack spills).
   - **Fused In-Place `q8_1` Split Twins (`k_s27_merge`, `k_norm_cat`, `k_add_norm`):** Removed standalone `k_quantize` calls, dead `FP32` stores (`b.att`, `b.mtp_cat`), and redundant D2D copies.
   - **4-Row Register Weight Sharing (`Q8S_R=4` for `T=3, 4` in `src/dense.cuh`):** Cut `T=3` (`56.97 -> 45.11 ms`) and `T=4` (`64.65 -> 50.08 ms`) verify windows by `21–22%`, reaching **`376.2 GB/s` per card (`93.8%` of raw GP102 DRAM bandwidth)**.
   - **Blocking Event Sync + Calibrated MTP Cost Model (`ROUND_MS=43.3, DRAFT_CALL_MS=1.35`):** Cut CPU spin from `100%` of a Xeon core to `< 0.5%`, cut trunk passes `12.4%` (`209 -> 178`), lifting MTP decode to **`47.8 tok/s` (`temp=0.6`) / `50.4 tok/s` (greedy) / `72.0 tok/s` (`code1`)**.

### Stage 4: Native `TP=2` DFlash 2 Block-Parallel Drafter (`46360a4`, `75.0 tok/s`, Dec 5)

Ported [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (**z-lab / Inco AI**, Apache-2.0; `Qwen3.8-27B-DFlash2-Q8_0.gguf`, `81` tensors: `32 F32 + 49 Q8_0`, `0 BF16/F16/IQ*/Q3_K/Q5_K`) natively into `sfnx-27b` (`src/dflash2.hpp`, `src/dflash2_kernels.cuh`, `src/s27_dflash2.cu`, `src/s27_prefill.cu`, `src/s27_engine.cu`, `tools/sfnx.cpp`):

- **Target Feature Taps (`target_layers=[6, 20, 34, 48, 62]`):** Captures un-normed trunk residuals during prefill (`s27_prefill.cu`) and decode/verify (`s27_engine.cu`), running `dflash.fc` (`25600 -> 5120`) directly across the sharded 5-layer drafter (`~1,062 MiB/card`).
- **Pascal DFlash 2 Kernels (`src/dflash2_kernels.cuh`):**
  - `k_df_conv_k2`: Depthwise causal `conv1d` (`conv_kernel=2`, `conv_group=16`, TP-half specialized).
  - `k_df_inject_kv` / `k_df_blk_prep` / `k_df_attn` / `k_df_attn_merge_q8`: `2,048`-token sliding-window F16 KV ring (`SWA=2048`) with **full NeoX RoPE** (`DF_HD=128`, `DF_NROT=128`, `base=1e7` — distinct from the trunk's partial RoPE `HD=256, NROT=64`), zero attention gate, and `10` BAR1 P2P `k_ring3` sums across the 5 layers.
- **Zero-VRAM CPU Factorized Selector (`AVX1 + F16C`):** Evaluates `dflash.selector.u_proj` / `v_proj` / `norms` (`rank=256`, `top_k=16`) in host RAM (`0 MiB` VRAM), scoring `B-1 = 7` masked positions (`mask_token_id=248070`) in parallel (`--dflash2 MODEL.gguf --spec 7 --lookup 0 --batch 1`). Initial port delivered **`75.0 tok/s`** (`code1`, `5.76 tok/rnd`), while unfiltered `T=8` verify dropped `prose2` to `30.7 tok/s`.

### Stage 5: Phase 1–1D Speed Optimizations & `200 W / 200 W` (`022a5c0`, `90.0 tok/s`, Dec 6)

1. **Symmetrical `200 W / 200 W` Cap (`z420-gpu-fanctl.service --dual-w 200`):** Locked both Quadro P6000s at `1645–1657 MHz` (`77–79°C`, `78–81%` fan).
2. **Async `dflash2_inject` + Pre-Cached GPU `mask_emb`:** Added pinned `h_.df_inj_ctl` so `dflash2_inject` overlaps asynchronously with `dflash2_draft` without a per-round `cudaStreamSynchronize`; uploaded `(B - 1) * N` `mask_token_id` embeddings once at attach (`df_graph` uses fast D2D copies + `20 KB` anchor H2D).
3. **Eliminated Duplicate `vhead_all_logits_6p2`:** Skipped redundant LM-head recomputation in `Engine::top_tokens` whenever `enqueue_layers` already populated `b.head_logits`.
4. **Confidence-Gated Draft Length (`FNX_DF2_PCUM=0.30`, `FNX_DF2_MIN_DRAFTS=2`):** Stops adding speculative draft rows once cumulative selector softmax drops below `0.30`, cutting prose verify latency `61.49 -> 48.59 ms` and lifting `prose2` **`30.7 -> 40.9 tok/s` (+33.2%)**.
5. **Empirical `T=7` LM-Head Sweep (`FNX_LMHEAD_6P2=0` Winner):** Reused `db->head_logits = b.head_logits` (`0` extra VRAM) and tested all four `T=7` LM-head paths at `200 W / 200 W`:
   - `FASTHEAD=64` (`vhead_df2_fast_topk_6p2`): `77.5 tok/s` (`code1`, `d=7.12 ms`)
   - `FASTHEAD=256`: `81.2 tok/s` (`code1`, `d=11.72 ms`), `36.7 tok/s` (`prose2`)
   - `FASTHEAD=0, FNX_LMHEAD_6P2=1` (`vhead_all_logits_6p2`): `85.3 tok/s` (`code1`, `d=9.26 ms`), `39.4 tok/s` (`prose2`)
   - **`FASTHEAD=0, FNX_LMHEAD_6P2=0` (`q8s_gemv`):** **`90.0 tok/s` median (`code1`, `d=7.66 ms`, `5.89 tok/rnd`)** and **`40.9 tok/s` (`prose2`, `d=7.44 ms`)**.

### Stage 6: Accuracy, Thinking & Overnight Swarm Fixes (`08916c0`, `65% -> 80% -> 100.0%`, Dec 6)

Despite `100%` SHA-256 greedy parity, initial `coding_eval_v1.py` runs scored `65%` (`13/20`) because **`20/20` problems burned their full thinking budget (`hit_tb = 100%`)** across `tb=2048`, `3072`, `6144`, and `16384`. Three targeted fixes solved accuracy and wall time together:

1. **Full-Context Penalty Window (`PENALTY_LAST_N_DEFAULT = 64 -> 4096`):** `front/engine_limits.py:16` defaulted `penalty_last_n` to `64` (~40 words) when clients omitted it (`front/server.py:916-920`), whereas `Engine::PEN_CAP = 4096` (`src/engine.hpp:67`). Setting `"penalty_last_n": 4096` and `"presence_penalty": 1.0` in `serve/sfnx-27b-dflash2-z420.json` broke macro `<think>` loops immediately, lifting Probe A to `5/6 (83.3%)` and full eval to **`16/20 PASS (80.0%)`**.
2. **Reasoning Effort Calibration (`xhigh -> medium`):** Unset `reasoning_effort` defaults to `'xhigh'` in `front/chat_template.jinja`, inducing 12K+ token overthinking marathons (`17/20` hit `tb=12288`, `94.0 min` wall time). Setting **`"reasoning_effort": "medium"`** in `serve/sfnx-27b-dflash2-z420.json` lifted accuracy from `16/20 (80.0%)` to **`20/20 PASS (100.0%)`**, allowed **`17/20` (`85%`)** to close `</think>` naturally, raised overall decode `48.2 -> 68.3 tok/s`, and cut 20-task wall time **`2.76x`** (`5,639.76 s -> 2,043.35 s`).
3. **Multi-Turn Drafter State & Memory Headroom (`src/session.cpp`, `serve/sfnx-27b-dflash2-z420.json`):** Added tail `if (e_.has_dflash2()) e_.dflash2_inject(used, p);` before `break` on `done == true` (`src/session.cpp:553-556`), replaced deterministic `s.seed ^ 0x85ebca6bULL` draft seeding with `rng()` (`src/session.cpp:578`), set `--max-context 65536` + `--conversation-cache-mib 16384`, and raised `FNX_KV_RESERVE_MIB` `2560 -> 2816` (`2,464–2,515 MiB` free on display GPU 1).

![coding_eval_v1 Speed vs Accuracy Pareto Trajectory](charts/02_accuracy_vs_speed_pareto.png)

### Stage 7: Phase-Aware `<think>` Temperature, Dynamic Effort Routing & LiveCodeBench `v5_v6` (`4d3b276..db5c392`, Dec 6)

1. **Lossless Phase-Aware `<think>` Temperature (`4d3b276`, `05b8e45`):** Inspired by **`@raspy135`** and **`@0xBakeer`** ([post](https://x.com/raspy135/status/2129449673832472901)), implemented `Sampling.think_temperature` in `src/session.hpp`, `src/session.cpp`, `tools/sfnx.cpp`, and `front/server.py` (tracking `<think>=248068` and `</think>=248069` per token across DFlash 2 speculative verification and target emission with zero extra prefill and exact target-distribution sampling). Raising `<think>` exploration to `0.9` while keeping answer generation at `0.6` improved AIME 2024 `N=10` from **`8/10 (80.0%)` -> `9/10 (90.0%)`** and cut total wall time **`8.6%`**, so `serve/sfnx-27b-dflash2-z420.json` now defaults to `"think_temperature": 0.9` / `"temperature": 0.6`.
2. **Dynamic `reasoning_effort="auto"` & 24K Hard Budget (`ccad751`):** Added `classify_reasoning_effort` in `front/server.py` (OpenAI, Anthropic, and Responses routes) to route trivial queries to `"low"` (`4,096` think cap), standard requests to `"medium"` (`16,384` cap), and hard algorithmic/math/debugging prompts to `"high"` (`24,576` cap) without slowing short/routine turns (`4–95 s` @ `52–76 tok/s`).
3. **Execution-Verified Self-Repair & Hard Coding Validation (`ccad751`, `db5c392`):** Added `bench/accuracy_harness.py` (`run_verified_code_loop`, up to 2 sandbox-guided repair retries) and `bench/livecodebench_eval.py`. Validated across `30` stratified post-cutoff LiveCodeBench `v5_v6` tasks (`10` Easy, `10` Medium, `10` Hard): **`28/30 (93.3%) pass@1`** and **`29/30 (96.7%)`** after Repair 2. Evaluated `run_majority_vote` (`maj@3` at `24K` budget) on `AIME24_63`, confirmed zero gain for `3×` latency, and removed majority voting (`db5c392`) so single-pass decode + execution-verified self-repair remains the clean optimum.

![AIME 2024 Phase-Aware Temperature A/B and LiveCodeBench v5_v6 Results](charts/05_aime_and_livecodebench_results.png)

---

## 4. Verification Gates & Complete Benchmark Evidence

### 4.1 Compiler, PTX, Host ISA & Unit Test Gates

| Gate | Scope & Check | Verified Result |
|---|---|---|
| **Gate 1A (`FNX_MODEL=27b`)** | `./z420_build.sh bin/dflash2_unit_test bin/s27_run bin/sfnx bin/s27_ring_test` | `rc=0`, `0` warnings in DFlash 2 / `session.cpp` |
| **Gate 1B (`-DFNX_27B=0`)** | Build non-27B paths (`session.cpp`, `engine_common.cu`, `tools/sfnx.cpp`) | `rc=0`, `dflash2_attach` stub clean |
| **Gate 2 (PTX `nvcc -Xptxas=-v`)** | 18 `k_df_*` DFlash 2 kernels (`sm_61`) | `fp16_math=0`, `mma=0`, `ld_acquire_sys=0`, `trap=0`, `dp4a=320`, `stack=0`, `spill=0`, max `regs=62`, max `smem=2080 B` |
| **Gate 2 (Host ISA)** | `objdump -d bin/s27_run` | `0` `AVX2`, `0` `FMA3`, `0` `BMI2` instructions |
| **Gate 3 (CUDA Unit + BAR1 Ring)** | `./bin/dflash2_unit_test` & `./bin/s27_ring_test` | `4/4 [PASS]` (`test_conv_k2`, `test_swa_attention` 17 & 2100, `test_gguf_audit`); `s27_ring_test: ok`, `0` err bits |
| **Gate 4 (`front/` Regression Suite)** | `pytest front/test_context_overflow.py front/test_request_accounting.py front/test_server.py front/test_dynamic_effort.py` | **`257 passed`** (`252` upstream, `469` subtests + `5` dynamic effort/repair tests, `rc=0`) |

### 4.2 `N=3` Control-Candidate-Control Speed & Parity (`200 W / 200 W`, `GEN=256`, SHA-256)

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

![Dual Quadro P6000 VRAM Partition and Per-Round Latency](charts/04_dual_p6000_vram_and_latency.png)

### 4.3 `coding_eval_v1` Optimization Progression (`Qwen3.8-27B-Q8_0`)

| Configuration | Pass Rate | Tracks (`A_algo_py` / `B_sys_py` / `C_cpp17`) | Natural `</think>` | `med pp` (`t/s`) | `med tg` (`t/s`) | Wall (`s`) | Trunc |
|---|---|---|---|---:|---:|---:|---:|
| Nov 22 MTP Baseline (`175W, pln=64, pp=1.0, tb=2K/4K`) | `14/20 (70.0%)` | `6/10` / `4/5` / `4/5` | `0/20` | — | `42.3` | — | `3` |
| DFlash 2 Phase 1 (`200W, FH=256, pln=64, pp=0.0, tb=6K/12K`) | `13/20 (65.0%)` | `7/10` / `3/5` / `3/5` | `0/20` | — | `47.7` | — | `0` |
| DFlash 2 Phase 1D (`200W, LM6P2=0, pln=64, pp=0.5, tb=3K/8K`) | `13/20 (65.0%)` | `5/10` / `4/5` / `4/5` | `0/20` | — | `58.35` *(94.8 code)* | — | `0` |
| DFlash 2 Probe A (`6 hardest, pln=4096, pp=1.0, xhigh, tb=12K/20K`) | `5/6 (83.3%)` | `4/5` / `1/1` / `—` | `0/6` | `96.45` | `45.0` | `1,994.93` | `0` |
| DFlash 2 Full (`64K ctx, pln=4096, pp=1.0, xhigh, tb=12K/20K`) | `16/20 (80.0%)` | `6/10` / `5/5` / `5/5` | `3/20` | `174.6` | `48.2` *(78.0 code)* | `5,639.76` | `0` |
| DFlash 2 Medium Probe (`6 tasks, pln=4096, pp=1.0, medium`) | `6/6 (100.0%)` | `5/5` / `1/1` / `—` | `4/6` | `203.3` | `69.55` | `854.42` | `0` |
| **DFlash 2 Final (`64K ctx, 16G cache, pln=4096, pp=1.0, medium`)** | **`20/20 (100.0%)`** | **`10/10` / `5/5` / `5/5`** | **`17/20`** | **`194.6`** | **`68.3`** *(79.1 code)* | **`2,043.35`** | **`0`** |

### 4.4 Complete 20-Problem Final Breakdown (`coding_eval_v1_qwen38_27b_dflash2_64k_pln4096_medium.json`)

![Final 20/20 coding_eval_v1 Per-Problem Speed and Wall-Time Reduction](charts/03_per_problem_20of20_breakdown.png)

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
- **Engine Server Breakdown (`serve/sfnx-27b-dflash2-z420.log`):** Natural + code-output turns (`n=20`): median **`70.00 tok/s`** (`58.5–86.1`, `70.5%` acceptance); turn-2 wrap-up code output (`n=3`): median **`79.10 tok/s`**; `12K+` think-budget turns (`n=3`): median **`58.30 tok/s`** (`65.1%` acceptance).

### 4.5 Phase-Aware `<think>` Temperature A/B Pilot (`AIME 2024`, `N=10`, Problems `60–69`)

Log artifacts: `logs/dflash2_phase1/aime2024_n10_t06_baseline.json` vs `logs/dflash2_phase1/aime2024_n10_t09_06_phase_temp.json` (`thinking_budget=12288`, `max_tokens=20480`, `top_p=0.95`, `presence_penalty=1.0`, `penalty_last_n=4096`, `seed=42`).

| Arm | Pass Rate | `</think>` Nat | `med pp` (`t/s`) | `med tg` (`t/s`) | Total Wall (`s`) | Delta vs Arm A |
|---|---:|---:|---:|---:|---:|---|
| **Arm A (`T=0.6` Uniform)** | `8/10 (80.0%)` | `4/10` | `125.9` | `61.3` | `1,806.68` (`180.7 s/prob`) | Baseline |
| **Arm B (`T_think=0.9 -> T_ans=0.6`)** | **`9/10 (90.0%)`** | `4/10` | **`149.6`** | `58.9` | **`1,651.11` (`165.1 s/prob`)** | **`+10.0 pp`**, `-8.6%` wall, **`0` reg**, `EDAC CE=0` |

- **Flipped Problem:** `AIME24_61` (`2024 AIME I Problem 10`) moved from `FAIL (pred=21 / gold=113)` to **`PASS (113/113)`** (`59.7 tok/s`); all 8 Arm A passes stayed `PASS`.
- **Lone Remaining Miss (`AIME24_63`, `Problem 12`):** Missed by 1 (`384` vs `385`) on both `12K` arms and in a follow-up `24K` `maj@3` check (`3/3` voted `384`, `1,812.2 s`, `EDAC CE = 0`).

### 4.6 Post-Cutoff LiveCodeBench `v5_v6` Validation (`N=30` Stratified: `10` Easy / `10` Medium / `10` Hard)

Log artifact: `logs/dflash2_phase1/lcb_v5v6_z420_le1234.json` (`livecodebench/code_generation_lite`, rev `0fe84c39`, `max_retries=2`, `reasoning_effort="auto"`, `24,576` high think cap, `max_tokens=32768`, `think_temperature=0.9 -> 0.6`). Grading uses LiveCodeBench's `run_test` inside the bubblewrap sandbox (`lcb._grader_self_check` PASS).

| Difficulty Tier | Samples | `Pass@1` | `+ Repair 1` | `+ Repair 2` | Notes |
|---|---:|---:|---:|---:|---|
| **Easy** | `10` | **`10/10 (100.0%)`** | `10/10` | **`10/10 (100.0%)`** | `4.0–37.3 s` wall, `52.2–76.3 tok/s` |
| **Medium** | `10` | **`10/10 (100.0%)`** | `10/10` | **`10/10 (100.0%)`** | `[17/30] 3629` needed `12,830` tok (`> 12K` cap) |
| **Hard** | `10` | **`8/10 (80.0%)`** | `8/10` | **`9/10 (90.0%)`** | `[30/30] abc389_g` (*Odd Even Graph*, 43 tests) rescued on Repair 2 (`643.5 s`) |
| **Total (`v5_v6`)** | **`30`** | **`28/30 (93.3%)`** | `28/30 (93.3%)` | **`29/30 (96.7%)`** | Med `first_tg`: **`51.6 t/s`**, `pp`: **`199.2 t/s`**, wall: `10,005.64 s`, **`EDAC CE = 0`** |

- **Lone Remaining Miss (`[09/30] arc192_b`, *Fennec VS. Snuke 2*, Hard, `2025-02-09`):** Failed all 3 attempts (`Wrong answer`, `Fennec != Snuke`) due to alternating parity edge-case rules between `N=10` and `N=2`. Every Hard solve consumed `24.7K–26.9K` tokens, confirming the `24K` `"high"` budget tier directly enabled the `80% -> 90%` Hard accuracy.

---

## 5. Key Dead Ends & Guardrails Learned

1. **V100 `f16` Prefill Path on Pascal (`95–117 vs 378 tok/s`):** Dequantizing `Q8_0` to `FP16` and calling `cublasGemmEx` falls back to slow FP32 SIMT on `sm_61`; native `__dp4a` tiled GEMM (`k_pf_q8s_dp4a`) is mandatory.
2. **Stack Spills & Bank Conflicts:** `128`-thread `k_gdn_ch_rec61` spilled `264 B` (`STACK:264`), `sw[BM][8]` caused 4-way shared-memory bank conflicts (`143 tok/s`), and runtime-bounded `for (hh < nh)` in `k_s27_attn` spilled `240 B`. Fixed all three to `REG<=210 STACK:0`.
3. **8 TB HDD `O_DIRECT` Timeout:** Keeping `O_DIRECT` active for `FNX_27B` bypassed the `128 GiB` Linux page cache and caused `> 90 s` restarts; disabling `O_DIRECT` on `27B` dropped reads to `2.0 s`.
4. **Clustered `FASTHEAD` vs Full `q8s_gemv` (`81.2 vs 90.0 tok/s`):** At `T=7`, 256-cluster `vhead_df2_fast_topk_6p2` and `6+2` `vhead_all_logits_6p2` both trailed direct `q8s_gemv` (`FNX_LMHEAD_6P2=0`, `90.0 tok/s`).
5. **Unpenalized Greedy Thinking Loops:** `temp=0.0, pp=0.0, tb=16384` burned all `16,386` thinking tokens on `P01_weighted_intervals` (`497.0 s`, `FAIL`). Always pair `presence_penalty=1.0` with `penalty_last_n=4096`.
6. **Leave `front/server.py` `max_new` Segment Sizing Unchanged:** Capping `engine.generate(..., seg_cap, ...)` at `budget - thought` broke 28 upstream `front/` assertions requiring full `max_new - n` and single-segment passes.
7. **Desktop Compositor Reserve & Loopback Proxies:** `FNX_KV_RESERVE_MIB=2816` guarantees `>= 2,464 MiB` free on display GPU 1; local HTTP calls must unset `HTTP_PROXY`/`http_proxy` for `127.0.0.1:8098`.
8. **`maj@3` Majority Voting Dropped in Favor of Self-Repair (`AIME24_63`, `1,812.2 s`):** Sampling 3 independent `24K` chains (`3×` wall time) agreed `3/3` on the same systematic `384` counting miss vs `385`, adding `0` accuracy. Removed `run_majority_vote` (`db5c392`) and retained execution-verified self-repair (`0` overhead on `pass@1` hits; rescued Hard `abc389_g` on LiveCodeBench).

---

## 6. Reproducibility & Overnight Deployment Configuration

### 6.1 Build (`sm_61` Dual-P6000 + Ivy Bridge)

```bash
cd /mnt/storage_8tb_linux/python_projects/sfnx-sm61
./z420_build.sh bin/sfnx bin/s27_run bin/dflash2_unit_test bin/s27_ring_test
```

### 6.2 Verified Overnight Production Config (`serve/sfnx-27b-dflash2-z420.json`)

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
  "think_temperature": 0.9,
  "top_p": 0.95,
  "top_k": 20,
  "presence_penalty": 1.0,
  "penalty_last_n": 4096
 },
 "reasoning_effort": "auto",
 "reasoning_budget_tokens": 24576,
 "reasoning_close_retry": true
}
```

### 6.3 Launch Server & Run Evaluations

```bash
/mnt/storage_8tb_linux/python_projects/venvs/gbench/bin/python -m front.server \
  --engine sfnx --config serve/sfnx-27b-dflash2-z420.json --host 127.0.0.1 --port 8098

# 1. Local 20-task coding suite (Python + C++17)
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY no_proxy=127.0.0.1,localhost \
  /mnt/storage_8tb_linux/python_projects/venvs/gbench/bin/python bench/coding_eval_v1.py \
  --engine sfnx --base-url http://127.0.0.1:8098/v1 --model-label qwen3.8-27b-q8_0-dflash2-z420

# 2. Post-cutoff LiveCodeBench v5_v6 (stratified N=30 with 2-retry self-repair)
HF_HOME=/mnt/storage_8tb_linux/downloads/hf_cache \
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY no_proxy=127.0.0.1,localhost \
  /mnt/storage_8tb_linux/python_projects/venvs/gbench/bin/python bench/livecodebench_eval.py \
  --base-url http://127.0.0.1:8098/v1 --version v5_v6 --limit 30 --max-retries 2 \
  --max-wall-s 0 --max-tokens 32768 --out-json logs/dflash2_phase1/lcb_v5v6_z420_le1234.json

# 3. AIME 2024 Olympiad math benchmark (phase-aware T_think=0.9 -> T_ans=0.6)
HF_HOME=/mnt/storage_8tb_linux/downloads/hf_cache \
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY no_proxy=127.0.0.1,localhost \
  /mnt/storage_8tb_linux/python_projects/venvs/gbench/bin/python bench/aime2024_eval.py \
  --base-url http://127.0.0.1:8098/v1 --limit 10 --temperature 0.6 --think-temperature 0.9 \
  --thinking-budget 12288 --max-tokens 20480 --out-json logs/dflash2_phase1/aime2024_n10_t09_06_phase_temp.json
```

---

## 7. Credits & Attribution

- **Core `sFNX` Engine:** **John Fink (`@johnfink8`)** — [johnfink8/sfnx](https://github.com/johnfink8/sfnx) (MIT License); `front/` HTTP server ported from **Niko1221** — [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License).
- **DFlash 2 Speculative Drafter Architecture & Weights:** **z-lab / Inco AI** — [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (Apache License 2.0).
- **Base Model & Target GGUF:** **Qwen Team, Alibaba Cloud** — [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache License 2.0) & **Unsloth** — [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF).
- **Phase-Aware `<think>` Temperature (`T_think=0.9 -> T_ans=0.6`):** Inspired by **`@raspy135`** and **`@0xBakeer`** ([post](https://x.com/raspy135/status/2129449673832472901)).
- **Benchmarks & Tooling:** **LiveCodeBench** (`livecodebench/code_generation_lite`, MIT License), **AIME 2024** (`AI-MO/aimo-validation-aime`), and **llama.cpp** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT License).
