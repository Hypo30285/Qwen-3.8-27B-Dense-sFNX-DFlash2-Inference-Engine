#!/usr/bin/env python3
"""Execution-verified AIME 2024 math benchmark (AI-MO/aimo-validation-aime) for sFNX.

Supports standard sampling as well as phase-aware think_temperature
(e.g., T=0.9 inside <think>...</think>, cooling to T=0.6 for final output).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path


def read_edac_ce() -> int:
    total = 0
    edac_root = Path("/sys/devices/system/edac/mc")
    if not edac_root.exists():
        return 0
    for ce_file in edac_root.glob("mc*/ce_count"):
        try:
            total += int(ce_file.read_text(encoding="utf-8").strip())
        except Exception:
            pass
    return total


def query_hardware_telemetry() -> dict:
    gpus = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.free,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "vram_used_mib": float(parts[2]),
                    "vram_free_mib": float(parts[3]),
                    "temp_c": float(parts[4]),
                    "power_w": float(parts[5]),
                })
    except Exception:
        pass

    cpu_pkg_c = None
    try:
        out = subprocess.check_output(["sensors"], text=True, timeout=5)
        m = re.search(r"Package id 0:\s+\+([0-9.]+)", out)
        if m:
            cpu_pkg_c = float(m.group(1))
    except Exception:
        pass

    return {"gpus": gpus, "cpu_pkg_c": cpu_pkg_c, "edac_ce": read_edac_ce()}


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("boxed{")
        if idx == -1:
            return None
        start = idx + len("boxed{")
    else:
        start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def parse_aime_int(content: str) -> int | None:
    cleaned = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    candidate = extract_last_boxed(cleaned)
    if candidate is None:
        m = re.findall(r"(?:final\s+answer\s*(?:is|:)\s*|answer\s*(?:is|:)\s*)([+-]?\d+)", cleaned, flags=re.I)
        if m:
            candidate = m[-1]
        else:
            lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            if lines:
                nums = re.findall(r"\b(\d{1,3})\b", lines[-1])
                if nums:
                    candidate = nums[-1]
    if candidate is None:
        return None
    candidate = candidate.replace(",", "").replace("$", "").strip()
    m = re.search(r"(-?\d+)", candidate)
    if not m:
        return None
    val = int(m.group(1))
    return val if 0 <= val <= 999 else None


def load_aime2024(limit: int) -> list[dict]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", "/mnt/storage_8tb_linux/downloads/hf_cache")
    import datasets

    ds = datasets.load_dataset("AI-MO/aimo-validation-aime", split="train")
    rows = [dict(r) for r in ds if "2024" in str(r.get("url", ""))]
    rows.sort(key=lambda r: int(r["id"]))
    return rows[:limit] if limit > 0 else rows


def parse_sfnx_log(log_path: str, offset: int) -> tuple[int, list[dict]]:
    if not log_path or not os.path.exists(log_path):
        return offset, []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        chunk = f.read()
        end_offset = f.tell()
    entries = []
    pat = re.compile(
        r"prompt\s+(\d+)\s+tokens\s*=\s*(\d+)\s+reused\s*\+\s*(\d+)\s+read\s+in\s+(\d+)\s+ms,\s+"
        r"(\d+)\s+generated\s+in\s+(\d+)\s+ms\s*\(([\d.]+)\s+tok/s\)"
    )
    for m in pat.finditer(chunk):
        entries.append({
            "prompt_tokens": int(m.group(1)),
            "reused": int(m.group(2)),
            "read": int(m.group(3)),
            "prompt_ms": int(m.group(4)),
            "generated": int(m.group(5)),
            "decode_ms": int(m.group(6)),
            "tg_tps": float(m.group(7)),
        })
    return end_offset, entries


def detect_model_id(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    return models[0]["id"] if models else "qwen3.8-27b-q8_0-dflash2-z420"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8098/v1")
    ap.add_argument("--model-label", default="qwen3.8-27b-q8_0-dflash2-z420")
    ap.add_argument("--server-log", default="/mnt/storage_8tb_linux/python_projects/sfnx-sm61/serve/sfnx-27b-dflash2-z420.log")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--think-temperature", type=float, default=-1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=1.0)
    ap.add_argument("--penalty-last-n", type=int, default=4096)
    ap.add_argument("--thinking-budget", type=int, default=12288)
    ap.add_argument("--max-tokens", type=int, default=20480)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    rows = load_aime2024(args.limit)
    model_id = detect_model_id(args.base_url)
    log_off = os.path.getsize(args.server_log) if args.server_log and os.path.exists(args.server_log) else 0
    hw_before = query_hardware_telemetry()

    label = f"T={args.temperature}" if args.think_temperature < 0 else f"T_think={args.think_temperature}->T_ans={args.temperature}"
    print(f"[AIME 2024 | {label}] Running {len(rows)} problems against {args.base_url} (model={model_id})", flush=True)

    results = []
    for idx, row in enumerate(rows, 1):
        gold = int(str(row["answer"]).strip())
        prob_id = f"AIME24_{row['id']}"
        short_url = str(row["url"]).rsplit("/", 2)[-2:]
        sys_msg = (
            "You are an expert olympiad mathematician. Solve the problem rigorously, "
            "verify your arithmetic carefully, and place ONLY the final integer answer (between 0 and 999) inside \\boxed{}."
        )
        body: dict = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"Problem:\n{row['problem']}\n\nShow clear reasoning and put the final integer answer in \\boxed{{...}}."},
            ],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.presence_penalty,
            "penalty_last_n": args.penalty_last_n,
            "seed": args.seed,
            "stream": False,
            "strata_checkpoint": False,
        }
        if args.think_temperature >= 0.0:
            body["think_temperature"] = args.think_temperature
        if args.thinking_budget > 0:
            body["thinking_budget_tokens"] = args.thinking_budget

        req = urllib.request.Request(
            f"{args.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_s = time.monotonic() - t0

        choice = data["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish_reason = choice.get("finish_reason") or ""
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}

        log_off, segs = parse_sfnx_log(args.server_log, log_off)
        comp_tok = int(usage.get("completion_tokens") or sum(s["generated"] for s in segs) or 0)
        prompt_tok = int(usage.get("prompt_tokens") or (segs[0]["prompt_tokens"] if segs else 0))

        dec_ms = sum(s["decode_ms"] for s in segs)
        pp_ms = sum(s["prompt_ms"] for s in segs)
        pp_tps = round(float(timings.get("prompt_per_second") or ((prompt_tok * 1000.0 / pp_ms) if pp_ms > 0 else 0.0)), 1)
        tg_tps = round(float(timings.get("predicted_per_second") or ((comp_tok * 1000.0 / dec_ms) if dec_ms > 0 else (comp_tok / wall_s))), 1)

        pred = parse_aime_int(content)
        passed = (pred == gold)
        hit_tb = "I have thought about this long enough" in reasoning
        think_turn_tps = segs[0]["tg_tps"] if segs else tg_tps
        ans_turn_tps = segs[-1]["tg_tps"] if len(segs) > 1 else tg_tps

        results.append({
            "idx": idx,
            "pid": prob_id,
            "source": "/".join(short_url),
            "gold": gold,
            "pred": pred,
            "passed": passed,
            "finish_reason": finish_reason,
            "natural_think_close": not hit_tb,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "pp_tps": pp_tps,
            "tg_tps": tg_tps,
            "think_turn_tps": think_turn_tps,
            "ans_turn_tps": ans_turn_tps,
            "wall_s": round(wall_s, 3),
            "content_tail": content[-400:],
            "reasoning_tail": reasoning[-300:],
        })
        status = "PASS" if passed else f"FAIL(pred={pred}, gold={gold})"
        close_tag = "nat" if not hit_tb else "wrap"
        print(
            f"  [{idx:02d}/{len(rows)}] {prob_id:10s} {status:24s} tg={tg_tps:5.1f} tok={comp_tok:5d} [{close_tag}] ({wall_s:.1f}s)",
            flush=True,
        )

    hw_after = query_hardware_telemetry()
    pass_cnt = sum(1 for r in results if r["passed"])
    nat_cnt = sum(1 for r in results if r["natural_think_close"])
    trunc_cnt = sum(1 for r in results if r["finish_reason"] == "length")
    med_tg = round(statistics.median(r["tg_tps"] for r in results), 2)
    med_pp = round(statistics.median(r["pp_tps"] for r in results), 2)
    total_wall = round(sum(r["wall_s"] for r in results), 2)
    edac_delta = hw_after["edac_ce"] - hw_before["edac_ce"]

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_label": args.model_label,
        "temperature": args.temperature,
        "think_temperature": args.think_temperature if args.think_temperature >= 0 else None,
        "top_p": args.top_p,
        "presence_penalty": args.presence_penalty,
        "penalty_last_n": args.penalty_last_n,
        "thinking_budget": args.thinking_budget,
        "max_tokens": args.max_tokens,
        "limit": len(results),
        "pass_count": pass_cnt,
        "pass_rate_pct": round(100.0 * pass_cnt / len(results), 1),
        "natural_think_close_count": nat_cnt,
        "truncated_count": trunc_cnt,
        "median_pp_tps": med_pp,
        "median_tg_tps": med_tg,
        "total_wall_s": total_wall,
        "edac_ce_delta": edac_delta,
        "hw_before": hw_before,
        "hw_after": hw_after,
        "problems": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"==> [{label}] {pass_cnt}/{len(results)} PASS ({summary['pass_rate_pct']}%) | nat_close={nat_cnt}/{len(results)} | "
        f"med pp={med_pp} tg={med_tg} | wall={total_wall}s ({total_wall/len(results):.1f}s/prob) | EDAC delta={edac_delta}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
