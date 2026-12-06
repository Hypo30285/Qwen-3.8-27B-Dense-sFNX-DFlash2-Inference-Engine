# Trail Learning: Reaching 100.0% (20/20) Coding Accuracy & 68.3 tok/s End-to-End Speed on `sfnx-27b` + DFlash 2

- **Date:** 2026-12-06
- **Repository:** `/mnt/storage_8tb_linux/python_projects/sfnx-sm61`
- **Branch / Base:** `dflash2-27b` (building on commit `022a5c0`)
- **Model & Engine:** `Qwen3.8-27B-Q8_0` + `Qwen3.8-27B-DFlash2-Q8_0.gguf`, Dual Quadro P6000 (`200 W / 200 W`, `sm_61`, CUDA `12.8`), `128 GiB` DDR3-1866 ECC (`EDAC CE = 0`)

---

## 1. Root Causes Identified

1. **`PENALTY_LAST_N_DEFAULT = 64` Blinded `presence_penalty` (`front/engine_limits.py:16`, `front/server.py:916-920`):**
   - `coding_eval_v1.py` omits `penalty_last_n`, so `front/server.py` injected `penalty_last_n=64` (~40 words) on every request while `Engine::PEN_CAP = PENALTY_LAST_N_MAX = 4096` (`src/engine.hpp:67`).
   - Macro-level 200–1,000-token reasoning loops inside `<think>` never hit the 64-token window, causing `100%` of tasks (`20/20`) across `tb=2048`, `3072`, `6144`, and even `tb=16384` to stall inside `<think>` until forced budget wrap-up.
   - **Fix:** Added `"penalty_last_n": 4096` and `"presence_penalty": 1.0` to `serve/sfnx-27b-dflash2-z420.json`.

2. **Implicit `reasoning_effort = 'xhigh'` Default Forced 12K+ Thinking Marathons (`front/chat_template.jinja`):**
   - When `reasoning_effort` is unset, `front/chat_template.jinja` injects:
     `Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.`
   - Under `xhigh` (even with `penalty_last_n=4096` and `tb=12288`), `17/20` tasks burned all `12,288` thinking tokens (`94.0 min` wall time), scoring **`16/20 (80.0%)`**.
   - **Fix:** Added `"reasoning_effort": "medium"` at the top level of `serve/sfnx-27b-dflash2-z420.json` (while preserving `thinking_budget=12288` / `max_tokens=20480` headroom). Switching to `"medium"` boosted accuracy from `16/20 (80.0%)` to **`20/20 (100.0%)`**, allowed `17/20` tasks to close `</think>` naturally (`hit_tb=3`), raised overall median decode throughput `48.2 -> 68.3 tok/s`, and cut total 20-task wall time **`2.76x`** (`5639.76 s -> 2043.35 s`).

3. **DFlash 2 Multi-Turn State & RNG Seeding Fixes (`src/session.cpp`):**
   - Added tail `if (e_.has_dflash2()) e_.dflash2_inject(used, p);` inside the `if (done)` exit branch (`src/session.cpp:553-556`) so the DFlash 2 SWA KV ring stays synchronized across conversation continuations.
   - Changed `uint64_t df_rng = rng();` (`src/session.cpp:578`) to eliminate identical draft-sampling RNG seeds on fixed-seed requests (`seed=42`).

4. **Extended Overnight Context, Conversation Cache & Display Reserve (`serve/sfnx-27b-dflash2-z420.json`):**
   - Upgraded `--max-context 32768 -> 65536` and added `--conversation-cache-mib 16384`.
   - Raised `FNX_KV_RESERVE_MIB` `2560 -> 2816` (`85,760` KV positions = `65,536+` full context) after observing `GPU 1` free VRAM dip to `2,008 MiB` under desktop compositor load at `2560 MiB`. With `2816`, `GPU 1` remained safely at **`2,464–2,515 MiB` free** (`GPU 0`: **`3,297 MiB` free**).

5. **Unit Test Guardrail on `front/server.py`:**
   - Attempting to cap per-segment `engine.generate(..., seg_cap, ...)` at `budget - thought` inside `front/server.py` broke 28 upstream assertions in `front/test_context_overflow.py`, `front/test_request_accounting.py`, and `front/test_server.py` that require `max_new - n` and single-segment passes. Reverted `front/server.py`; `252 passed, 469 subtests passed` with loopback proxy unset.

---

## 2. Accuracy & Speed Progression (`coding_eval_v1.py`, `Qwen3.8-27B-Q8_0`)

| Configuration | `pass` | `A_algo_py` | `B_sys_py` | `C_cpp17` | Natural `</think>` | `med pp` | `med tg` | Wall (`s`) | Log JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Nov 22 MTP (`pln=64, pp=1.0, tb=2K/4K`) | `14/20 (70.0%)` | — | — | — | `0/20` | — | `42.3` | — | — |
| DFlash 2 Phase 1 (`FH=256, pln=64, pp=0.0, tb=6K/12K`) | `13/20 (65.0%)` | — | — | — | `0/20` | — | `47.7` | — | `logs/dflash2_phase1/coding_eval_v1_qwen38_27b_dflash2_200w_t06.json` |
| DFlash 2 Phase 1D (`LM6P2=0, pln=64, pp=0.5, tb=3K/8K`) | `13/20 (65.0%)` | `5/10` | `4/5` | `4/5` | `0/20` | — | `58.35` *(94.8 code)* | — | `logs/dflash2_phase1/coding_eval_v1_qwen38_27b_dflash2_200w_t06_pp05_tb3k.json` |
| DFlash 2 6-Fail Probe A (`pln=4096, pp=1.0, xhigh, tb=12K/20K`) | `5/6 (83.3%)` | `4/5` | `1/1` | — | `0/6` | `96.45` | `45.0` | `1994.93` | `logs/dflash2_phase1/probeA_pln4096_pp10_tb12k.json` |
| DFlash 2 Full (`pln=4096, pp=1.0, xhigh, tb=12K/20K`) | **`16/20 (80.0%)`** | `6/10` | `5/5` | `5/5` | `3/20` | `174.6` | `48.2` *(78.0 code)* | `5639.76` | `logs/dflash2_phase1/coding_eval_v1_qwen38_27b_dflash2_64k_pln4096.json` |
| DFlash 2 6-Task Probe (`pln=4096, pp=1.0, medium, tb=12K/20K`) | **`6/6 (100.0%)`** | `5/5` | `1/1` | — | `4/6` | `203.3` | `69.55` | `854.42` | `logs/dflash2_phase1/probe_effort_medium_6tasks.json` |
| **DFlash 2 Final (`pln=4096, pp=1.0, medium, tb=12K/20K, 64K ctx`)** | **`20/20 (100.0%)`** | **`10/10`** | **`5/5`** | **`5/5`** | **`17/20`** | **`194.6`** | **`68.3`** *(70.0 nat / 79.1 code)* | **`2043.35`** | `logs/dflash2_phase1/coding_eval_v1_qwen38_27b_dflash2_64k_pln4096_medium.json` |

---

## 3. Final Verified Telemetry & Overnight Config (`serve/sfnx-27b-dflash2-z420.json`)

- **Accuracy:** **`20/20 (100.0%)`**, `truncated_count = 0`, `total_completion_tokens = 118,777`.
- **Speed (`serve/sfnx-27b-dflash2-z420.log`):**
  - Client medians: `pp = 194.6 t/s`, `tg = 68.3 t/s` (`48.0–86.1 t/s` range).
  - Engine natural/code turns (`n=20`): `70.00 tok/s` median (`58.5–86.1`, `70.5%` DFlash 2 acceptance); turn-2 wrap code output (`n=3`): `79.10 tok/s` median; `12K+` think-budget turns (`n=3`): `58.30 tok/s` median (`65.1%` acceptance).
- **Hardware & Safety:**
  - `GPU 0` (`200 W` cap): `3,297 MiB` free VRAM (`77°C` after eval, `79°C` / `78–81%` fan under peak load).
  - `GPU 1` (`200 W` cap, display): `2,464–2,515 MiB` free VRAM (`77°C` after eval, well above `>= 2,048 MiB` reserve).
  - `EDAC CE delta = 0` (`mc0=0, mc1=0`).
  - `bin/sfnx-27b.bak_7ae04cf` preserved intact.
- **Note for Local Tooling:** Sandbox `HTTP_PROXY` intercepts `127.0.0.1`; prefix loopback `curl` / `pytest` / eval invocations with `env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost`.
