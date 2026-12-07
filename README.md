# Qwen 3.8 27B Dense sFNX DFlash2 Inference Engine

![sFNX](front/web/sphynx.svg)

**Tensor-Parallel (`TP=2`) Pascal `sm_61` + Ivy Bridge Port & Native DFlash 2 Speculative Engine on Dual NVIDIA Quadro P6000 (48 GiB Total VRAM) in a 2013 HP Z420 Workstation.**

- **Full Engineering Report:** [docs/QWEN_3_8_27B_DENSE_SFNX_DFLASH2_ENGINEERING_REPORT.md](docs/QWEN_3_8_27B_DENSE_SFNX_DFLASH2_ENGINEERING_REPORT.md)
- **Chart Generator Script:** [docs/charts/generate_charts.py](docs/charts/generate_charts.py)
- **Production Overnight Serve Config:** [serve/sfnx-27b-dflash2-z420.json](serve/sfnx-27b-dflash2-z420.json)
- **Upstream Credit:** Derived from **[johnfink8/sfnx](https://github.com/johnfink8/sfnx)** (base commit `9808733`) via [Hypo30285/Pascal-GP102-sFNX-Port](https://github.com/Hypo30285/Pascal-GP102-sFNX-Port). Full credit for the core `sFNX` tensor-parallel engine, custom PCIe BAR1 P2P store ring (`k_ring3`), CUDA-graphed Gated DeltaNet + GQA hybrid trunk, NextN MTP pipeline, and `front/` OpenAI/Anthropic HTTP server belongs to **John Fink (`@johnfink8`)**. Every Pascal `sm_61` kernel port, Ivy Bridge host adaptation, DFlash 2 `TP=2` implementation, and accuracy/swarm tuning documented here was custom-built and benchmarked on our 2-GPU HP Z420 hardware.

---

## Headline Results (`Qwen3.8-27B-Q8_0` + `Qwen3.8-27B-DFlash2-Q8_0`, `200 W / 200 W`)

| Metric | Verified Result | Notes |
|---|---:|---|
| **Coding Accuracy (`coding_eval_v1`)** | **`20/20 PASS (100.0%)`** | `A_algo_py`: `10/10`, `B_sys_py`: `5/5`, `C_cpp17`: `5/5`, `0` truncations, `17/20` natural `</think>` |
| **LiveCodeBench `v5_v6` (`N=30` Stratified)** | **`28/30 (93.3%)` `pass@1` -> `29/30 (96.7%)` w/ Repair** | `10/10` Easy, `10/10` Medium, `8/10 -> 9/10` Hard (`abc389_g` rescued on `r2`), `51.6 tok/s` med `first_tg`, `10,005.6 s`, `EDAC CE = 0` |
| **AIME 2024 Olympiad Math (`N=10` A/B)** | **`8/10 (80.0%)` -> `9/10 (90.0%)`** | `+10.0 pp` & `-8.6%` wall time (`1,806.7 s -> 1,651.1 s`) via lossless `think_temperature=0.9 -> 0.6` (`AIME24_61` FAIL -> PASS) |
| **Pure Code Decode (`ref/code1.bin`, `N=3`)** | **`90.0 tok/s`** | `89.7/90.2/90.0` (`5.89 tok/round`, `79.6%` acc, **`8.5x`** vs `llama.cpp -sm layer` bare `10.6 t/s`, **`3.81x`** vs `sfnx` bare `23.6 t/s`) |
| **End-to-End `coding_eval_v1` Speed** | **`68.3` / `194.6 tok/s`** | Median `tg` / `pp`; natural turns **`70.0 tok/s`**, code output **`79.1–94.8 tok/s`**, `2,043.35 s` (`34.1 min`) total wall (**`2.76x`** faster than `xhigh`) |
| **DP4A Prompt Prefill (`k_pf_q8s_dp4a`)** | **`378 tok/s` (`512`) / `361 tok/s` (`8K`)** | Native Pascal `__dp4a` INT8 GEMM (`3.2–3.9x` faster than V100 `f16` fallback on `sm_61`) |
| **Lossless `Q8_0` Fidelity** | **`100%` Exact Parity** | `100%` 256-token SHA-256 greedy parity; `300/300` Top-1 logit match vs `llama.cpp` CUDA (`KL mean 1.28e-4`) |
| **Overnight Agent-Swarm Config** | **`65,536` ctx + `16 GiB` KV cache** | `85,760` F16 KV positions, `77–79°C`, GPU 0 `3,297 MiB` free, GPU 1 (display) `2,515 MiB` free, **`EDAC CE = 0`** |

![Qwen 3.8 27B Dense Decode Speed Journey on Dual Quadro P6000](docs/charts/01_decode_optimization_journey.png)

![coding_eval_v1 Speed vs Accuracy Pareto Trajectory](docs/charts/02_accuracy_vs_speed_pareto.png)

---

## HP Z420 Workstation Platform (`2-GPU` Custom Target)

Unlike the upstream 3-GPU Tesla V100 (`sm_70`) MoE configuration, this engine is compiled specifically for legacy workstation hardware with zero Tensor Cores and no `AVX2`:

| Component | Hardware / Toolchain Specification | Engineering Impact |
|---|---|---|
| **GPUs (`TP=2`)** | Dual NVIDIA Quadro P6000 24 GB GDDR5X (`GP102`, `sm_61`, Slot 2 + Slot 5 `PCIe 3.0 x16`) | Zero `FP16`/`BF16`/`HMMA` Tensor Cores; relies on `__dp4a` INT8 (`30.58 TOPS`), `48 KB/block` shared memory, and `7.1–7.2 GB/s` BAR1 P2P stores (`k_ring3`) |
| **Host CPU** | Intel Xeon E5-2697 v2 (`12C / 24T`, Ivy Bridge-EP) | `AVX1 + F16C` only — strictly compiled with `-march=ivybridge -mavx -mf16c -mno-avx2 -mno-fma -DGGML_BMI2=OFF` (zero `AVX2/FMA3/BMI2` instructions) |
| **System Memory** | `128 GiB` DDR3-1866 ECC RDIMM | Linux page cache holds full `27.05 GiB` target GGUF (`2.0 s` read); hardware ECC checked (`EDAC CE = 0`) |
| **Power & Cooling** | Equalized `200 W / 200 W` via `z420-gpu-fanctl.service` | Eliminates `135 W / 150 W` Slot-2 straggler lag in BAR1 spin locks; holds `1645–1657 MHz` at `77–79°C` |
| **Compiler** | CUDA `12.8` (`/mnt/samsung_storage/toolchains/cuda128`) + `gcc 13.4` | All kernels verified `stack=0`, `spill=0`, `fp16_math=0`, `mma=0`, `ld_acquire_sys=0`, `trap=0` |

---

## Complete Optimization Sequence (Nov 15 to Dec 6, 2026)

| Stage & Date | Commit(s) | Key Change | Measured Impact |
|---|---|---|---|
| **0. `llama.cpp` `-sm layer` Baseline (Dec 5)** | — | Layer split across Dual P6000 (1 GPU active at a time) | `10.6 tok/s` bare, `25.4 tok/s` with DFlash 2 |
| **1. Initial `sm_61` + Ivy Bridge Port (Nov 15)** | `a46200c`, `d5ffcb4` | Emulated `__nanosleep` & `__match_any_sync` (`src/sm61_compat.cuh`); added `48 KB` `k_gdn_ch_rec61`; `-DGGML_BMI2=OFF`; verified full-24 GB BAR1 P2P stores (`0` bad words) | **`32.0 tok/s`** MTP decode (`150W / 135W`); **`21.7 tok/s`** bare `TP=2` (`100%` `300/300` logit parity) |
| **2. `dp4a` Prefill & Page-Cached Loader (Nov 15)** | `eb638ab`, `4556032` | Native INT8 `__dp4a` tiled prefill GEMM `k_pf_q8s_dp4a` (`REG:64, sw[8][65]`); host `Q8_0` slice split (`-37%` load time); disabled `O_DIRECT` on 8 TB HDD | **`378 tok/s`** prefill (`512` tok) & **`361 tok/s`** (`8K` tok), `3.2–3.9x` faster; `2.0 s` GGUF read |
| **3. Power Equalization, Kernel Fusion & MTP Tuning (Nov 16)** | `4a15054`, `bf78ee5`, `5a06ec0` | Symmetrical `150W/150W` cap (`+25.6%` -> `40.2 t/s`); `6x` GQA KV sharing `k_s27_attn`; fused in-place `q8_1` twins (`k_s27_merge`/`k_norm_cat`/`k_add_norm`); `T=3..4` `Q8S_R=4` register sharing (`376.2 GB/s` DRAM read = `93.8%` GP102 peak); calibrated `ROUND_MS=43.3` MTP cost model | **`44.6 -> 47.8` (`temp=0.6`) -> `50.4 tok/s` (greedy)**; `72.0 tok/s` on `code1`; `70.0%` (`14/20`) on `coding_eval_v1` |
| **4. Native `TP=2` DFlash 2 Drafter Port (Dec 5)** | `46360a4` | Added 5-layer `Q8_0` DFlash 2 drafter (`B=8`, `taps=[6,20,34,48,62]`, `conv_k2`, `SWA=2048` full NeoX RoPE, BAR1 `k_ring3`) + `0 MiB` VRAM AVX1 CPU factorized selector (`rank=256, top_k=16`) | **`75.0 tok/s`** (`code1`, `5.76 tok/rnd`, `d=16.38 ms`); `30.7 tok/s` (`prose2`); `100%` SHA-256 parity |
| **5. Phase 1–1D Speed Optimization & `200W/200W` (Dec 6)** | `022a5c0` | Raised cap to `200W/200W` (`1657 MHz`); async `dflash2_inject` via `h_.df_inj_ctl` + pre-cached `mask_emb`; removed duplicate `vhead_all_logits_6p2`; confidence cutoff `FNX_DF2_PCUM=0.30`; switched DFlash 2 `T=7` LM head from `FASTHEAD=256` (`81.2`) & `6p2` (`85.3`) to `q8s_gemv` (`FNX_LMHEAD_6P2=0`) | **`90.0 tok/s`** (`code1`, `5.89 tok/rnd`, `d=7.66 ms`); **`40.9 tok/s`** (`prose2`, `+33.2%`); `65%` (`13/20`) on `coding_eval_v1` (`94.8 tok/s` code turns) |
| **6. Full-Window Penalties, `medium` Effort & `64K` Cache (Dec 6)** | `08916c0` | Fixed `PENALTY_LAST_N_DEFAULT=64 -> 4096` (`80.0% = 16/20`); set `"reasoning_effort": "medium"` clearing `xhigh` overthinking loops; added tail `dflash2_inject` + per-turn `rng()` in `src/session.cpp`; `--max-context 65536`, `--conversation-cache-mib 16384`, `FNX_KV_RESERVE_MIB=2816` | **`20/20 PASS (100.0%)`**, `17/20` natural `</think>`, **`68.3 tok/s`** end-to-end (`79.1` code / `194.6` pp), `2.76x` shorter wall time (`34.1 min`) |
| **7. Phase-Aware `<think>` Temp, `auto` Effort & LiveCodeBench `v5_v6` (Dec 6)** | `4d3b276..db5c392` | Added lossless `think_temperature` (`0.9` in `<think>` -> `0.6` in answer, `248068`/`248069`) with DFlash 2 parity; added `reasoning_effort="auto"` router (`low`/`4K`, `medium`/`16K`, `high`/`24K+`); added execution-verified self-repair harness (tested & dropped `maj@k`) | AIME 2024 `N=10`: **`8/10 -> 9/10` (`90.0%`)**, `-8.6%` wall; LiveCodeBench `v5_v6` `N=30`: **`28/30 (93.3%) pass@1` -> `29/30 (96.7%)`** (`10/10 E, 10/10 M, 9/10 H`) |

![AIME 2024 Phase-Aware Temperature A/B and LiveCodeBench v5_v6 Results](docs/charts/05_aime_and_livecodebench_results.png)

---

## Custom 2-GPU Pascal Architecture & Codebase Map

| File | Role in the 2-GPU Pascal + DFlash 2 Build |
|---|---|
| `src/sm61_compat.cuh` | Pascal `sm_61` warp primitives (`__nanosleep`, `__match_any_sync`) with zero stack spills |
| `src/gdn_prompt.cuh` | `k_gdn_ch_rec61`: 48 KB shared-memory Gated DeltaNet prompt chunk recurrence (`REG:210 STACK:0`) |
| `src/s27_prefill.cu` | `k_pf_q8s_dp4a<BN, TC>`: `__dp4a` INT8 tiled prefill + `target_layers=[6,20,34,48,62]` DFlash tap capture |
| `src/s27_attn.cuh`, `src/s27_engine.cu`, `src/dense.cuh` | `6x` GQA KV sharing, in-place `q8_1` twin quantization, `Q8S_R=4` register reuse, `cudaEventBlockingSync`, verify tap hooks |
| `src/dflash2.hpp`, `src/dflash2_kernels.cuh`, `src/s27_dflash2.cu` | GGUF `Q8_0`/`F32` audit, TP=2 5-layer drafter (`~1,062 MiB/card`), causal `conv1d`, `SWA=2048` full NeoX RoPE, `FNX_DF2_PCUM=0.30` selector (`0 MiB` VRAM), async `dflash2_inject` |
| `src/session.cpp`, `src/session.hpp` | Speculative sampling loop, lossless phase-aware `think_temperature` (`248068`/`248069`), tail `dflash2_inject(used, p)`, per-turn `df_rng = rng()` |
| `front/server.py`, `front/test_dynamic_effort.py` | OpenAI/Anthropic/Responses server, `think_temperature` plumbing, `classify_reasoning_effort` (`reasoning_effort="auto"` -> `4K`/`16K`/`24K+`) |
| `tools/dflash2_unit_test.cu`, `tools/sfnx.cpp`, `tools/s27_run.cpp` | CUDA unit suite (`conv_k2`, `swa_attention` 17 & 2100, GGUF audit) + `--dflash2` & `think_temperature=` CLI wiring |
| `bench/accuracy_harness.py`, `bench/coding_eval_v1.py`, `bench/aime2024_eval.py`, `bench/livecodebench_eval.py` | Verification harnesses: execution-verified self-repair loop (`run_verified_code_loop`), 20-task coding suite, AIME 2024 & LiveCodeBench `v5_v6` runners |
| `z420_build.sh`, `serve/sfnx-27b-dflash2-z420.json` | Reproducible CUDA `12.8` (`ARCH=61`) + Ivy Bridge build script and verified overnight `64K` serve config (`auto` effort, `24K` hard cap, `T_think=0.9->0.6`) |

![Dual Quadro P6000 VRAM Partition and Per-Round Latency](docs/charts/04_dual_p6000_vram_and_latency.png)

---

## Build, Verification Gates & Running

```bash
# 1. Build 2-GPU Pascal sm_61 binaries (CUDA 12.8 + Ivy Bridge)
cd /mnt/storage_8tb_linux/python_projects/sfnx-sm61
./z420_build.sh bin/sfnx bin/s27_run bin/dflash2_unit_test bin/s27_ring_test

# 2. Run unit & BAR1 peer-to-peer ring verification
./bin/dflash2_unit_test
FNX_SKIP_BAR1_CHECK=1 ./bin/s27_ring_test

# 3. Serve Qwen3.8-27B-Q8_0 + DFlash 2 (65,536 ctx, 16 GiB KV cache, pln=4096, effort=auto, 24K high budget, T_think=0.9->0.6)
/mnt/storage_8tb_linux/python_projects/venvs/gbench/bin/python -m front.server \
  --engine sfnx --config serve/sfnx-27b-dflash2-z420.json --host 127.0.0.1 --port 8098
```

Verified Build & Safety Gates:
- `Gate 1A/1B`: Zero build warnings in DFlash 2 / `session.cpp`; `!FNX_27B` (`-DFNX_27B=0`) compiles cleanly.
- `Gate 2 PTX / Host ISA`: `18` `k_df_*` kernels show `fp16_math=0, mma=0, ld_acquire_sys=0, trap=0, dp4a=320, stack=0, spill=0`; `objdump -d bin/s27_run` shows `0` `AVX2/FMA3/BMI2` instructions.
- `Gate 3/4`: `4/4` CUDA unit tests PASS; `s27_ring_test: ok`; **`257` unit tests passed** in `front/` pytest (`252` upstream across `test_context_overflow.py`, `test_request_accounting.py`, `test_server.py` + `5` in `test_dynamic_effort.py`); `EDAC CE = 0`.

---

## Credits & Attribution

- **Core `sFNX` Engine:** **John Fink (`@johnfink8`)** — [johnfink8/sfnx](https://github.com/johnfink8/sfnx) (MIT License); `front/` HTTP server ported from **Niko1221** — [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License).
- **DFlash 2 Speculative Drafter Architecture & Weights:** **z-lab / Inco AI** — [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (Apache License 2.0).
- **Base Model & Target GGUF:** **Qwen Team, Alibaba Cloud** — [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache License 2.0) & **Unsloth** — [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF).
- **Phase-Aware `<think>` Temperature (`T_think=0.9 -> T_ans=0.6`):** Inspired by **`@raspy135`** and **`@0xBakeer`** ([post](https://x.com/raspy135/status/2129449673832472901)).
- **Benchmarks & Tooling:** **LiveCodeBench** (`livecodebench/code_generation_lite`, MIT License), **AIME 2024** (`AI-MO/aimo-validation-aime`), and **llama.cpp** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT License).

---

## Documentation Index

- **Complete 2-GPU Engineering Report (with all tables & charts):** [docs/QWEN_3_8_27B_DENSE_SFNX_DFLASH2_ENGINEERING_REPORT.md](docs/QWEN_3_8_27B_DENSE_SFNX_DFLASH2_ENGINEERING_REPORT.md)
- **Z420 Development Trail Learnings:** [.trail/learnings/](.trail/learnings/)
- **Upstream `johnfink8/sfnx` Reference Docs (V100 Baseline Only):** [docs/design.md](docs/design.md), [docs/memory.md](docs/memory.md), [docs/benchmarks.md](docs/benchmarks.md), [docs/verification.md](docs/verification.md), [docs/config.md](docs/config.md)
