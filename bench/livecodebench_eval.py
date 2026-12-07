#!/usr/bin/env python3
"""Stratified LiveCodeBench (`code_generation_lite`) evaluation with self-repair loop for sFNX."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/storage_8tb_linux/downloads/hf_cache")

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from accuracy_harness import detect_model_id, run_verified_code_loop  # noqa: E402
from gbench.runners.eval_suites import lcb  # noqa: E402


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


def select_stratified_problems(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """Deterministically stratify across easy/medium/hard and interleave so early stops stay balanced."""
    buckets: dict[str, list[dict]] = {"easy": [], "medium": [], "hard": []}
    other: list[dict] = []
    for row in rows:
        diff = str(row.get("difficulty") or "").strip().lower()
        if diff in buckets:
            buckets[diff].append(row)
        else:
            other.append(row)

    rng = random.Random(seed)
    for diff in ("easy", "medium", "hard"):
        buckets[diff].sort(key=lambda r: str(r.get("question_id") or r.get("question_title") or ""))
        rng.shuffle(buckets[diff])
    other.sort(key=lambda r: str(r.get("question_id") or r.get("question_title") or ""))
    rng.shuffle(other)

    target = len(rows) if limit <= 0 else min(limit, len(rows))
    per_tier = max(1, target // 3)
    selected_tiers: dict[str, list[dict]] = {
        diff: buckets[diff][:per_tier] for diff in ("easy", "medium", "hard")
    }
    interleaved: list[dict] = []
    for i in range(per_tier):
        for diff in ("easy", "medium", "hard"):
            if i < len(selected_tiers[diff]) and len(interleaved) < target:
                interleaved.append(selected_tiers[diff][i])

    seen = {id(r) for r in interleaved}
    leftovers: list[dict] = []
    max_rem = max([len(buckets[d]) for d in ("easy", "medium", "hard")] + [len(other)])
    for i in range(per_tier, max_rem):
        for pool in (buckets["easy"], buckets["medium"], buckets["hard"], other):
            if i < len(pool) and id(pool[i]) not in seen:
                leftovers.append(pool[i])
                seen.add(id(pool[i]))
    for row in leftovers:
        if len(interleaved) >= target:
            break
        interleaved.append(row)
    return interleaved


def build_summary(
    args: argparse.Namespace,
    model_id: str,
    hw_before: dict,
    hw_after: dict,
    results: list[dict],
    total_wall_s: float,
    stopped_early_reason: str | None,
) -> dict:
    n = len(results)
    p1 = sum(1 for r in results if r["pass_at_1"])
    pr1 = sum(1 for r in results if r["pass_after_repair_1"])
    pr2 = sum(1 for r in results if r["pass_after_repair_2"])

    by_diff: dict[str, dict] = {}
    for diff in ("easy", "medium", "hard"):
        sub = [r for r in results if r["difficulty"] == diff]
        if sub:
            by_diff[diff] = {
                "total": len(sub),
                "pass_at_1": sum(1 for r in sub if r["pass_at_1"]),
                "pass_after_repair_1": sum(1 for r in sub if r["pass_after_repair_1"]),
                "pass_after_repair_2": sum(1 for r in sub if r["pass_after_repair_2"]),
            }

    all_tg = [a["tg_tps"] for r in results for a in r["attempts"] if a["tg_tps"] > 0]
    first_tg = [r["first_tg_tps"] for r in results if r["first_tg_tps"] > 0]
    all_pp = [a["pp_tps"] for r in results for a in r["attempts"] if a["pp_tps"] > 0]

    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "benchmark": "livecodebench/code_generation_lite",
        "version": args.version,
        "dataset_revision": lcb._LCB_REVISION,
        "base_url": args.base_url,
        "model_id": model_id,
        "temperature": args.temperature,
        "think_temperature": args.think_temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "presence_penalty": args.presence_penalty,
        "penalty_last_n": args.penalty_last_n,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "max_retries": args.max_retries,
        "limit": args.limit,
        "max_wall_s": args.max_wall_s,
        "completed_count": n,
        "pass_at_1_count": p1,
        "pass_at_1_pct": round(100.0 * p1 / n, 1) if n else 0.0,
        "pass_after_repair_1_count": pr1,
        "pass_after_repair_1_pct": round(100.0 * pr1 / n, 1) if n else 0.0,
        "pass_after_repair_2_count": pr2,
        "pass_after_repair_2_pct": round(100.0 * pr2 / n, 1) if n else 0.0,
        "by_difficulty": by_diff,
        "median_first_tg_tps": round(statistics.median(first_tg), 1) if first_tg else 0.0,
        "median_attempt_tg_tps": round(statistics.median(all_tg), 1) if all_tg else 0.0,
        "median_pp_tps": round(statistics.median(all_pp), 1) if all_pp else 0.0,
        "total_wall_s": round(total_wall_s, 2),
        "stopped_early_reason": stopped_early_reason,
        "edac_ce_delta": hw_after["edac_ce"] - hw_before["edac_ce"],
        "hw_before": hw_before,
        "hw_after": hw_after,
        "problems": results,
    }


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8098/v1")
    ap.add_argument("--version", default="v5_v6")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--max-wall-s", type=float, default=5700.0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--think-temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=1.0)
    ap.add_argument("--penalty-last-n", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    err = lcb._grader_self_check()
    if err is not None:
        print(f"[LCB] Grader self-check FAILED: {err}", file=sys.stderr, flush=True)
        return 2

    ds = lcb._load_lcb_lite(args.version)
    all_rows = [dict(r) for r in ds]
    selected = select_stratified_problems(all_rows, args.limit, args.seed)
    model_id = detect_model_id(args.base_url)
    out_path = Path(args.out_json)

    results: list[dict] = []
    prior_wall_s = 0.0
    done_qids: set[str] = set()
    hw_before = query_hardware_telemetry()
    if args.resume and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        results = list(existing.get("problems") or [])
        prior_wall_s = float(existing.get("total_wall_s") or 0.0)
        if existing.get("hw_before"):
            hw_before = existing["hw_before"]
        done_qids = {str(r.get("question_id")) for r in results}

    diff_counts = {
        d: sum(1 for r in selected if str(r.get("difficulty") or "").strip().lower() == d)
        for d in ("easy", "medium", "hard")
    }
    cap_label = f"{args.max_wall_s:.0f}s" if args.max_wall_s > 0 else "none"
    resume_note = f" | resuming={len(done_qids)} done" if done_qids else ""
    print(
        f"[LCB {args.version} | {model_id}] Stratified {len(selected)} problems "
        f"(easy={diff_counts['easy']}, medium={diff_counts['medium']}, hard={diff_counts['hard']}) "
        f"| retries={args.max_retries} | cap={cap_label} | effort={args.reasoning_effort}{resume_note}",
        flush=True,
    )

    t_start = time.monotonic()
    stopped_early_reason: str | None = None

    for idx, row in enumerate(selected, 1):
        qid = str(row.get("question_id") or f"q_{idx}")
        if qid in done_qids:
            continue
        elapsed = time.monotonic() - t_start
        if args.max_wall_s > 0 and elapsed >= args.max_wall_s:
            stopped_early_reason = f"max_wall_s ({args.max_wall_s:.0f}s) reached at {elapsed:.1f}s before problem {idx}"
            print(f"[LCB] Stopping cleanly: {stopped_early_reason}", flush=True)
            break
        title = str(row.get("question_title") or "")
        diff = str(row.get("difficulty") or "").strip().lower()
        contest_date = str(row.get("contest_date") or "")
        question_content = str(row.get("question_content") or "")
        starter_code = str(row.get("starter_code") or "")
        fn_name = lcb._func_name(row.get("metadata"), qid)

        public_tests = lcb._decode_test_cases(row.get("public_test_cases"), "public_test_cases", qid)
        private_tests = lcb._decode_test_cases(row.get("private_test_cases"), "private_test_cases", qid)
        gold_payload = {
            "task": "generation",
            "question_id": qid,
            "fn_name": fn_name,
            "tests": public_tests + private_tests,
        }

        initial_messages = [
            {"role": "system", "content": lcb._SYSTEM_MESSAGE_GENERIC},
            {"role": "user", "content": lcb._generation_prompt(question_content, starter_code)},
        ]

        def grade_fn(resp_text: str, gp: dict = gold_payload) -> tuple[bool, dict | None]:
            return lcb._judge_lcb_sample(resp_text, gp)

        def repair_messages_fn(prev_content: str, meta: dict | None, qtext: str = question_content, scode: str = starter_code) -> list[dict]:
            code = lcb._extract_code(prev_content)
            meta_json, _kind = lcb._self_repair_metadata(meta)
            msgs = lcb._self_repair_prompt(qtext, code, False, meta_json)
            if scode and len(msgs) >= 2:
                msgs[1]["content"] += f"\n\nReminder: Keep the exact starter signature:\n```python\n{scode}\n```"
            return msgs

        loop_res = run_verified_code_loop(
            args.base_url,
            model_id,
            initial_messages,
            grade_fn,
            repair_messages_fn,
            max_retries=args.max_retries,
            base_seed=args.seed,
            temperature=args.temperature,
            think_temperature=args.think_temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            penalty_last_n=args.penalty_last_n,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
        )

        record = {
            "idx": idx,
            "question_id": qid,
            "question_title": title,
            "difficulty": diff,
            "contest_date": contest_date,
            "fn_name": fn_name,
            "num_tests": len(gold_payload["tests"]),
            **loop_res,
        }
        results.append(record)

        r1_str = "PASS" if record["pass_after_repair_1"] else "FAIL"
        r2_str = "PASS" if record["pass_after_repair_2"] else "FAIL"
        p1_str = "PASS" if record["pass_at_1"] else "FAIL"
        print(
            f"  [{idx:02d}/{len(selected)}] {qid:14s} ({diff:6s}) "
            f"pass@1={p1_str} r1={r1_str} r2={r2_str} "
            f"att={record['attempts_used']} tg={record['first_tg_tps']:5.1f} "
            f"tok={record['total_tokens']:5d} ({record['total_wall_s']:5.1f}s)",
            flush=True,
        )

        hw_now = query_hardware_telemetry()
        summary = build_summary(
            args, model_id, hw_before, hw_now, results, prior_wall_s + (time.monotonic() - t_start), stopped_early_reason
        )
        write_json_atomic(out_path, summary)

    hw_after = query_hardware_telemetry()
    total_wall_s = prior_wall_s + (time.monotonic() - t_start)
    final_summary = build_summary(
        args, model_id, hw_before, hw_after, results, total_wall_s, stopped_early_reason
    )
    write_json_atomic(out_path, final_summary)

    print(
        f"==> [LCB {args.version}] completed={final_summary['completed_count']}/{len(selected)} | "
        f"pass@1={final_summary['pass_at_1_count']}/{final_summary['completed_count']} ({final_summary['pass_at_1_pct']}%) | "
        f"repair1={final_summary['pass_after_repair_1_count']}/{final_summary['completed_count']} ({final_summary['pass_after_repair_1_pct']}%) | "
        f"repair2={final_summary['pass_after_repair_2_count']}/{final_summary['completed_count']} ({final_summary['pass_after_repair_2_pct']}%) | "
        f"med_tg={final_summary['median_first_tg_tps']} | wall={final_summary['total_wall_s']}s | "
        f"EDAC delta={final_summary['edac_ce_delta']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
