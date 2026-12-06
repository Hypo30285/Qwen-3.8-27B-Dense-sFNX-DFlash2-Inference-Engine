# Qwen 3.8 27B Dense sFNX DFlash2 Inference Engine

<p align="start"><img src="front/web/sphynx.svg" width="96" alt="sFNX"></p>

> **Full Engineering Document:** [docs/QWEN_3_8_27B_DENSE_SFNX_DFLASH2_ENGINEERING_REPORT.md](docs/QWEN_3_8_27B_DENSE_SFNX_DFLASH2_ENGINEERING_REPORT.md)
>
> **Upstream Credit:** This repository extends the `sm61-port` (`Hypo30285/Pascal-GP102-sFNX-Port`) hardware port of **[johnfink8/sfnx](https://github.com/johnfink8/sfnx)** (base commit [`9808733`](https://github.com/johnfink8/sfnx/commit/9808733)). Full credit for the `sFNX` tensor-parallel engine, custom PCIe BAR1 P2P ring (`k_ring3`), CUDA-graphed Gated DeltaNet + GQA hybrid architecture, NextN MTP speculative verification, and OpenAI/Anthropic serving stack belongs to **[John Fink (`@johnfink8`)](https://github.com/johnfink8)**.

### Headline Results (`Qwen3.8-27B-Q8_0` + `Qwen3.8-27B-DFlash2-Q8_0` on Dual Quadro P6000 `200 W / 200 W`)

| Metric | Verified Result | Notes |
|---|---:|---|
| **Coding Accuracy (`coding_eval_v1`)** | **`20/20 PASS (100.0%)`** | `A_algo_py`: `10/10`, `B_sys_py`: `5/5`, `C_cpp17`: `5/5`, `0` truncated, `17/20` natural `</think>` |
| **Pure Code Speculative Decode (`ref/code1.bin`, `N=3`)** | **`90.0 tok/s`** | `5.89 tok/round`, `79.6%` DFlash 2 acceptance, 100% lossless 256-tok SHA-256 parity |
| **End-to-End `coding_eval_v1` Decode / Prefill** | **`68.3` / `194.6 tok/s`** | `70.00 tok/s` natural turns, **`79.10–94.8 tok/s`** code output, `2,043.35 s` wall (`2.76x` faster) |
| **Prose Decode (`ref/prose2.bin`, `N=3`)** | **`40.9 tok/s`** | `FNX_DF2_PCUM=0.30` confidence truncation + `FNX_LMHEAD_6P2=0` `q8s_gemv` |
| **Overnight Context, Cache & Thermal Safety** | **`65,536` ctx (`16 GiB` cache)** | `85,760` KV positions, `77–79°C`, GPU 1 `2,464–2,515 MiB` free, **`EDAC CE = 0`** |

### Key DFlash 2 & Overnight Swarm Additions (`dflash2-27b` over `sm61-port`)
- **Native Dual-P6000 `TP=2` DFlash 2 Drafter (`src/dflash2.hpp`, `src/dflash2_kernels.cuh`, `src/s27_dflash2.cu`, `src/s27_prefill.cu`, `src/s27_engine.cu`):** Shards the 5-layer `Q8_0` DFlash 2 drafter across both Quadro P6000s (`~1,062 MiB/card`, `taps=[6,20,34,48,62]`, causal `conv_kernel=2`, 2,048-token SWA F16 KV ring with full NeoX RoPE, BAR1 P2P `k_ring3`) paired with a zero-VRAM AVX1+F16C host selector (`rank=256, top_k=16`).
- **Phase 1–1D Speed Optimizations (`022a5c0`):** Async `dflash2_inject` via pinned `h_.df_inj_ctl`, GPU-cached `mask_emb`, elimination of duplicate `vhead_all_logits_6p2` in `Engine::top_tokens`, adaptive cumulative probability cutoff (`FNX_DF2_PCUM=0.30`), and `q8s_gemv` full-vocab LM head (`FNX_LMHEAD_6P2=0`, `90.0 tok/s`).
- **Accuracy & Multi-Turn Swarm Fixes (`08916c0`):** Full-context `penalty_last_n=4096` (`front/engine_limits.py` defaulted to `64`), `"reasoning_effort": "medium"` (eliminating `xhigh` overthinking loops), tail `dflash2_inject(used, p)` + per-turn `rng()` in `src/session.cpp`, `--max-context 65536`, `--conversation-cache-mib 16384`, and `FNX_KV_RESERVE_MIB=2816` in [`serve/sfnx-27b-dflash2-z420.json`](serve/sfnx-27b-dflash2-z420.json).

### Quick Start (`./z420_build.sh` + Serve)

```bash
./z420_build.sh bin/sfnx bin/s27_run bin/dflash2_unit_test bin/s27_ring_test
/mnt/storage_8tb_linux/python_projects/venvs/gbench/bin/python -m front.server \
  --engine sfnx --config serve/sfnx-27b-dflash2-z420.json --host 127.0.0.1 --port 8098
```

---

### Pascal GP102 (`ARCH=61`, `FNX_MODEL=27b`, `FNX_NCARD=2`) Foundation (`sm61-port`)
- **Hardware:** Dual NVIDIA Quadro P6000 24 GB GDDR5X (`GP102`, `sm_61`, `150 W` equalized power cap, `PCIe 3.0 x16` Slot 2 + Slot 5, `BAR1 P2P` ring) + Intel Xeon E5-2697 v2 (`12C/24T` Ivy Bridge `AVX + F16C`, `-mno-avx2 -mno-fma`, `128 GB` DDR3-1866 ECC RAM).
- **Model:** `Qwen3.8-27B-Q8_0.gguf` (`29.05 GB`, `100%` `Q8_0` weights + `blk.64` NextN MTP head + `mmproj-F16.gguf` vision encoder, `65,536` context window across `4` lanes).
- **What `sm61-port` Adds (`./z420_build.sh`):**
  1. **`src/sm61_compat.cuh`:** `__nanosleep` (`clock64()` poll on `sm_61`) and `__match_any_sync` (ballot + `__ffs` leader loop) emulations so the entire `sFNX` codebase compiles cleanly for `ARCH=61` with `STACK:0 LOCAL:0` across every kernel.
  2. **`k_gdn_ch_rec61` (`src/gdn_prompt.cuh`):** `48 KB` shared-memory (`256` threads, `REG:210 STACK:0`) prompt chunk recurrence for Pascal's `48 KB/block` shared-memory limit, preserving exact sequential `k` reduction order (`1.57e-7..1.04e-6` max relative error vs row-by-row reference across all 48 GDN layers).
  3. **`k_pf_q8s_dp4a<BN, TC>` (`src/s27_prefill.cu`):** Native GP102 `__dp4a` INT8 tiled prefill GEMM (`BN ∈ {16, 32, 48, 64}`, `REG:53..64 STACK:0`, padded shared-memory tiles) directly over the split `Q8_0` weight layout, bypassing `sm_70` Tensor Core `f16` dequantization (`378 tok/s` prefill at `512` tokens, `361 tok/s` at `8,192` tokens).
  4. **Decode & Speculative Verification Optimizations (`src/s27_attn.cuh`, `src/s27_engine.cu`, `src/dense.cuh`, `src/session.cpp`):**
     - **6× GQA KV-Cache Sharing (`k_s27_attn`, `REG:96 STACK:0`):** Shares each KV head's paged `uint4` loads in shared memory across all 6 query heads per card (`6×` reduction in KV-cache global memory reads).
     - **In-Place `q8_1` Split-Twin Quantization & Zero Dead Stores (`k_s27_merge`, `k_norm_cat`, `k_add_norm`):** Writes `(b.xtq, b.xtd)` directly in place, eliminating `k_quantize` launches, dead `FP32` global writes (`b.att`, `b.mtp_cat`), and redundant D2D `cudaMemcpyAsync` nodes.
     - **4-Row Register Weight Sharing (`Q8S_R=4` for `T=3, 4` in `src/dense.cuh`):** Cuts `T=3` (`56.97` → `45.11 ms`) and `T=4` (`64.65` → `50.08 ms`) speculative verify windows by `21–22%`, reaching **`376.2 GB/s` per card (`93.8%` of raw GP102 DRAM read ceiling)** in `bin/s27_probe`.
     - **Calibrated NextN MTP Cost Model (`ROUND_MS=43.3, DRAFT_ROW_MS=2.15, DRAFT_CALL_MS=1.35`):** Tuned `Session::generate`'s dynamic `chain_len` planner for the dense 27B's `32:1` trunk-to-draft ratio (`47.8 tok/s` at `temp=0.6`, **`50.4 tok/s`** at `temp=0.0` greedy, `32.3–34.7 tok/s` sustained out to `53,752` total context tokens).

| Stage (`Qwen3.8-27B-Q8_0`, 512-tok generation on Dual Quadro P6000) | Decode (`tok/s`) | Decode Time (`512` tok) | Drafts Accepted / Offered | Verify Rounds |
| :--- | :---: | :---: | :---: | :---: |
| **1. Initial `sm_61` Port (`150W / 135W` asymmetric cap)** | `32.0 tok/s` | `15,998.0 ms` | `303 / 618` (`49.0%`) | `209` |
| **2. Equalized `150W / 150W` Power Limit (`1430–1506 MHz` both GPUs)** | `40.2 tok/s` | `12,739.4 ms` | `303 / 618` (`49.0%`) | `209` |
| **3. GQA KV-Sharing + Fused `q8_1` Twins + `T=3..4` `Q8S_R=4` (`commit 4a15054`)** | `44.6 tok/s` | `11,471.3 ms` | `303 / 618` (`49.0%`) | `209` |
| **4. Calibrated MTP Cost Model (`ROUND_MS=43.3`, `temp=0.6`, `commit bf78ee5`)** | **`47.8 tok/s`** (`+49.4%`) | `10,704.5 ms` | `329 / 640` (`51.4%`) | `183` |
| **5. Dead-Store / Graph Cleanup (`temp=0.0` greedy, `commit 5a06ec0`)** | **`50.4 tok/s`** (`+57.5%`) | `10,156.0 ms` | `334 / 722` (`46.3%`) | **`178`** |

---

## Original Upstream `sFNX` README (`johnfink8/sfnx`)

**Qwen3.8-Flash-Next at 382 tokens a second on a code edit, for $1,800 of used GPUs.**

Three Tesla V100-32GB cards at ~$600 each, on PCIe Gen3 with no NVLink. Six conversations at once, each holding the
full 262,144-token context, served by sFNX's own OpenAI chat and responses, Anthropic messages, tools and picture
front end (`front/`). Unsloth's UD-Q4_K_XL in prod; Q8_0 runs too with part of its experts in RAM.

**Every layer is split across all three cards**, so one request reads weights from all three cards' memory at the same
time. Splitting by layers — llama.cpp's default — passes one small activation per card boundary and works over any
link, but for one request the cards take turns: two of three idle. Splitting every layer buys all three cards'
bandwidth and costs a sum across them twice per layer, which NCCL cannot pay for over PCIe. So sFNX does the sums
itself: GPU threads storing into the next card's memory inside the window's CUDA graph, around a ring. Engines that
split tensors assume NVLink, and split attention by heads, which needs 2, 4 or 8 cards — not 3.

| What it splits | How |
| --- | --- |
| Experts (512 a layer) | a third of each expert's FF width per card |
| Recurrent (Gated DeltaNet) layers | 16 value heads per card |
| Attention K/V | by position: blocks of 4 dealt round-robin, partial results merged |
| Output head | a third of the vocabulary per card |
| Copied on every card | hyper-connection mixes, router, embeddings |

## Speed

UD-Q4_K_XL at prod's config (`serve/sfnx.json`), one request through `front/` unless the row says otherwise. Every run
behind these numbers, with its method: [docs/benchmarks.md](docs/benchmarks.md).

| Workload | |
| --- | --- |
| Code edit, greedy | 367–382 tok/s |
| New code, greedy | 200–229 tok/s |
| Prose sampled at temperature 1.0 | 139 tok/s |
| Six conversations decoding at once (1k-word prompts) | 280–291 tok/s combined, ~47 each |
| The same six with ~160k tokens of context each | 237.6 tok/s combined, ~40 each |
| 114k-token prompt, cold read | 3,373 tok/s |
| Warm turn (+2k on a 30k conversation), first token | 0.95 s median |

A range is the spread across runs, not a confidence interval; the 382 in the headline is the top of three greedy
code-edit runs. The gap between the first row and the third is the drafts: one verify window costs about the same
whether it accepts one token or sixteen, and code drafts where prose does not.

## Fewer cards

Three cards are what sFNX is made for. It also builds for **two** (`make FNX_NCARD=2`, `serve/sfnx-2card.json`): each
layer split in halves, a third of the experts in RAM, chosen by the engine at start. Ahead of Strata on the same two
cards, by less than on three. Its sums between the cards are fp16 by default, as on three, which leaves the code and
edit prompts slightly over the exactness bar (code KL 7.5e-4 against 6.1e-4, edit 7.1e-6 against 5.2e-6; the same top-1 as fp32) on two; `FNX_RING_F32=1` sends fp32, within the bar but with a ~30% penalty on
one request's decode:

| One request, two cards | sFNX (fp16 sums) | sFNX, fp32 sums | Strata |
| --- | --- | --- | --- |
| Code edit | 209–211 tok/s | 153–154 | 131–135 |
| New code | 137–163 tok/s | 107–112 | 94–99 |
| Prose, prod's sampling | 109–119 tok/s | 90–94 | 65–68 |
| 114k-token prompt, cold read | 42.1 s | 42.7 s | 53.7 s |

Two cards hold a third of the experts in RAM, and every expert keeps a pinned copy there, so RAM can be the limit
before VRAM: `FNX_NGRAM=disk` leaves the model's 28.8 GB n-gram table (54.4 GB in Q8_0 builds) on an SSD instead of
locked in RAM, for ~1% of decode and 7–12% of a cold prompt read here, the logits unchanged. Q8_0 as
`serve/sfnx-q8.json` serves it goes from 173 GiB resident to 123
([docs/memory.md](docs/memory.md#the-n-gram-table-on-disk)).

For **one** card, use Strata: it computes part of the experts a card cannot hold on the CPU, and was 2–3x sFNX's
decode and 4–5x its prompt reading there. Both, with the method: [docs/benchmarks.md](docs/benchmarks.md#two-cards-and-one-card).

## More cards (untested on hardware)

It also builds for **four, six or eight** cards (`make FNX_NCARD=4`; `serve/sfnx-4card.json` for four): every layer in
quarters, sixths or eighths by the same rule as two and three. Those are the counts the model's shapes allow: the
attention's 24 query heads and the 48 recurrent value heads divide evenly, every card keeps at least one 32-value block
of each expert's FF width, and every card can be a CUDA peer of every other (eight peers a card at most). Five and seven
are refused at build time; twelve would leave some cards a single FF block and needs more peers than CUDA gives;
twenty-four would leave some cards none.

**Nobody has run these counts.** They compile, and two checks run on the CPU: the split rule reproduces the two- and
three-card splits exactly and covers every head and FF block on every supported count (static checks in
`src/card_split.hpp`), and the prompt path's ring plan matches the two- and three-card step sequences and completes
consecutive sums on every supported count (`bin/pf_ring_plan_test`). Decode's sums go between cards as fp16 pairs on every count;
`FNX_RING_F32=1` sends fp32, more exact and ~30% slower on one request ([docs/config.md](docs/config.md#card-count)). How to validate a count:
[docs/verification.md](docs/verification.md#other-card-counts).

## Other GPUs (RTX 3090s at a tester's; the rest never run)

`make ARCH=86` builds for RTX 3090s (compute capability 8.6); the default, 70, is this box's V100s. `ARCH=80`, `89`,
`90`, `100` and `120` (A100, Ada, H100, Blackwell) build too, but nobody has run them; Turing (75) is refused, short of
the shared memory a prompt kernel takes ([docs/config.md](docs/config.md#other-gpus)). A tester runs three and four RTX
3090s on PCIe Gen4 with no NVLink and reports ~178 tok/s for one request on three, 152–200 on four, their own measurements on their own
prompts ([docs/verification.md](docs/verification.md#rtx-3090s)). `lab.sh exact` has not run there, so an sm_86
build's logits are not yet held to the bar.

Splitting every layer needs every card to write into every other, and GeForce drivers refuse that. The tester's box
runs a community patch of NVIDIA's open kernel modules that allows it, with Resizable BAR at full size on every card
(the patch needs it; one card needed its maker's ReBAR VBIOS), CUDA 12.9 (12.8 hung at start) and some experts in RAM
on 24 GB cards. Workstation and datacenter cards generally allow it with NVIDIA's own driver (`nvidia-smi topo -p2p r`
says for a given box). There is no fallback for a box without it: a layer split, as Strata does, runs anywhere.

The engine checks each card as it loads, before anything is placed on it, and refuses one that is not the build's arch,
sits in a translated IOMMU domain or has a BAR1
smaller than its memory. Before the first window it writes across every link between the cards and stops, naming the
pair, if anything does not arrive; a link under 1 GB/s gets a warning. What a box needs and what each refusal says: [docs/config.md](docs/config.md#other-gpus).

## The 27B (dense)

`make FNX_MODEL=27b` builds sFNX for Qwen3.8-27B, the family's dense model, at Q8_0 (`serve/sfnx-27b.json`): the same
front end, lanes, drafts, conversation cache and pictures, from an engine of its own behind the same interface
([docs/config.md](docs/config.md#model)). Every layer splits across the three cards as Flash-Next's does, except
attention, which splits by heads: the 27B's 4 KV heads let each card keep the K/V of the heads it reads.

| Workload, one request through the lab's runs unless the row says otherwise | |
| --- | --- |
| Code edit, greedy | 318 tok/s |
| New code, greedy | 157 tok/s |
| Prose, prod's sampling | 114 tok/s |
| Six conversations decoding at once, with drafts | 224 tok/s combined (`bin/batch_test`, `ref/long2` and `ref/code1`) |
| Prompt reading: 8k / 32k / 62k / 114k tokens | 2,435 / 2,264 / 1,965 / 1,602 tok/s |

Its logits are held to the widest gap between llama.cpp's own ways of running the 27B (its CPU backend, its CUDA
with and without int8 products of quantized activations), a bar 4–30x tighter than Flash-Next's. Code, the edit and
the picture are within it, with top-1 agreement of 100% / 100% / 99.5%; the 62k prompt agrees on every top-1 and sits
at 1.27x its KL. llama.cpp decodes the 27B Q8_0 at ~24 tok/s on this box, one request. On two of these cards
(`make FNX_MODEL=27b FNX_NCARD=2`) sFNX decodes the code edit at 255, new code at 133 and prose at 88 tok/s.
1Cat-vLLM run on the same two cards with the same prompts and its DFlash2 drafts gives 224, 150 and 69 on Qwen's FP8
(the bytes of Q8_0), 252, 184 and 78 on NVFP4 (31% fewer), and reads a 62k prompt at 1,421–1,470 tok/s against
sFNX's 1,511. Without drafts the two engines are within 7% (38.9 against 41.8 tok/s). Details:
[docs/benchmarks.md](docs/benchmarks.md#qwen38-27b), [docs/verification.md](docs/verification.md#the-27b).

## Running it

Needs CUDA 12.9 (`make CUDA=path` for a toolkit other than `/usr/local/cuda`), g++-14, llama.cpp at a37cc46 checked
out (or linked) as `llama.cpp/` (`make LLAMA=path` for elsewhere), the front end's venv (`.venv`, from `pyproject.toml`; see [front/README.md](front/README.md)), the draft
layer's files in `data/mtp-rt/`, and a `models` link to the folder holding the GGUFs — `UD-Q4_K_XL/`, `Q8_0/` and
`mmproj-F16.gguf`.
Every path in the configs and scripts is relative to the checkout. The cards' IOMMU groups must be identity domains
and every pair of cards must be CUDA peers: the ring writes between cards, and the engine checks the cards and their
links at start and refuses to run otherwise ([docs/config.md](docs/config.md#boot-requirement)).

```bash
ln -s /path/to/Qwen3.8-Flash-Next models
python3.14 -m venv .venv && .venv/bin/pip install .   # the front end's packages (pyproject.toml)
make -j32                    # bin/sfnx and the picture encoder; ~2 min from scratch on this box
make install                 # the systemd unit for this checkout and user: port 8080, enabled at boot
sudo systemctl start sfnx    # ~80 s to load; the API is on port 8080
```

`serve/run.sh` runs the same config as a transient unit on port 8095; `serve/run.sh serve/sfnx-q8.json` the Q8_0
build. For two cards: `make FNX_NCARD=2 -j32 bin/sfnx`, then `serve/run.sh serve/sfnx-2card.json`; for four,
`FNX_NCARD=4` and `serve/sfnx-4card.json` (a build refuses to start on any other number of cards). For RTX 3090s,
`make ARCH=86` (llama.cpp's build too: a make stops if `llama.cpp/build` was made for another arch). A config of your own lives outside the checkout:
`make install CONFIG=/etc/sfnx/sfnx.json` (or `~/sfnx.json`, any path) makes it the service's. Engine settings,
and the files they read: [docs/config.md](docs/config.md).

## Layout

| | |
| --- | --- |
| `src/` | the engine: kernels (`.cuh`), `engine_common.cu` (what both models share), each model's layers and prompt path (`engine.cu` and `prefill.cu` for Flash-Next, `s27_engine.cu` and `s27_prefill.cu` for the 27B), `model.cpp`, `session.cpp`, `batch.cpp`; the start-up checks (`card_check.hpp`, `peer_probe.cu`) |
| `tools/` | the engine process, the lab harness, the checks, probes and benchmarks |
| `front/` | the Python serving layer and web UI (from Strata's `serve/`, MIT) |
| `serve/` | configs, the systemd unit's template, run scripts, served tests |
| `vision/` | the picture encoder, on llama.cpp's mtmd |
| `ref/`, `data/` | reference prompts and llama.cpp's tools; tokenizer, draft vocabulary, routing profile |

## Limits

- Two models (Flash-Next; the 27B as a build of its own, at Q8_0 only, on two or three cards; four build and are
  untested), measured on one box: three `sm_70` cards (or two; four, six or eight build but are untested). RTX 3090s
  (`ARCH=86`) run at a tester's, not yet checked against llama.cpp; 80, 89, 90, 100 and 120 build but have never run,
  and Turing is refused. No FP8, and no CUDA 13 (it drops `sm_70`).
- Every pair of cards must be CUDA peers over PCIe: GeForce cards need a community driver patch and full Resizable BAR
  for that, and there is no fallback for a box without it.
- Not tied to one quantization, but a GGUF has to keep its embeddings, shared expert and draft-layer projections at
  Q8_0, and its routed experts in a type the kernels have ([docs/design.md](docs/design.md)); anything else throws at
  load. Both quants above are held to the same exactness bar ([docs/verification.md](docs/verification.md)).
- VRAM is essentially full at idle: 238 MiB free on cards 0 and 1, 2,492 MiB on card 2 beside the picture encoder.
- Prompts are read one at a time; the other lanes keep decoding between a read's chunks.
- Six lanes of temperature-1.0 prose decode ~5% under one-row-a-lane batching (`FNX_BATCH_DRAFTS=0`).
- A prompt re-read on a lane that held another conversation can differ in its last bits (~1e-4 first-token KL), and
  greedy text can part at a near-tie. Not traced; two fresh engines agree exactly.

## Docs

| | |
| --- | --- |
| [docs/design.md](docs/design.md) | the split, the ring, decode, the prompt path, the conversation cache, pictures |
| [docs/memory.md](docs/memory.md) | the K/V arena, experts in RAM, what Q8_0 costs, and the n-gram table on disk for boxes short of RAM |
| [docs/benchmarks.md](docs/benchmarks.md) | every speed measurement, with its method |
| [docs/verification.md](docs/verification.md) | exactness against llama.cpp, the test inventory, the lab |
| [docs/config.md](docs/config.md) | engine settings, config files, where this API differs from Strata's |
