#!/usr/bin/env python3
"""Generate publication-grade engineering charts for the Qwen 3.8 27B Dense
sFNX DFlash2 Inference Engine (Dual Quadro P6000 Pascal sm_61 + HP Z420)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path("/mnt/storage_8tb_linux/python_projects/sfnx-sm61")
OUT_DIR = REPO / "docs" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.8,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)

NAVY = "#0f172a"
SLATE = "#475569"
BLUE = "#2563eb"
CYAN = "#0891b2"
TEAL = "#0d9488"
EMERALD = "#059669"
AMBER = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"
GRAY = "#94a3b8"


def load_json(rel: str) -> dict:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def chart_01_decode_journey(gate4: dict, p1d: dict) -> None:
    g4 = gate4["groups"]
    p1 = p1d["groups"]

    stages = [
        ("llama.cpp -sm layer\n(Bare, Dec 5)", 10.6, GRAY),
        ("sfnx-27b Bare TP=2\n(200W, No Draft)", p1["ctrlA_bare_code1"]["median_decode_tps"], "#64748b"),
        ("llama.cpp -sm layer\n(+ DFlash2, Dec 5)", 25.4, "#64748b"),
        ("sfnx-27b MTP Initial\n(150W/135W, Nov 15)", 32.0, BLUE),
        ("sfnx-27b MTP\n(150W/150W, Nov 16)", 40.2, BLUE),
        ("sfnx-27b MTP\n(GQA+Q8S_R=4, 4a15054)", 44.6, BLUE),
        ("sfnx-27b MTP Calib\n(Greedy 50.4 / code1)", p1["ctrlB_mtp_k4_lk0_code1"]["median_decode_tps"], CYAN),
        ("sfnx-27b DFlash2 Port\n(K=7 Init, 46360a4)", g4["cand_df2_k7_lk0_code1"]["median_decode_tps"], TEAL),
        ("DFlash2 FASTHEAD=256\n(200W, PCUM=0.30)", 81.2, TEAL),
        ("DFlash2 6+2 Full\n(200W, PCUM=0.30)", 85.3, EMERALD),
        ("DFlash2 Final Phase 1D\n(q8s_gemv + PCUM=0.30)", p1["cand_df2_k7_lk0_code1"]["median_decode_tps"], "#047857"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.suptitle(
        "Qwen 3.8 27B Dense (Lossless Q8_0) — Dual Quadro P6000 Decode Speed Journey",
        fontsize=14.5,
        fontweight="bold",
        color=NAVY,
        y=1.01,
    )

    labels = [s[0] for s in stages]
    vals = [s[1] for s in stages]
    colors = [s[2] for s in stages]
    y = np.arange(len(stages))

    bars = ax1.barh(y, vals, color=colors, height=0.68, edgecolor="#1e293b", linewidth=0.5, zorder=3)
    bars[-1].set_edgecolor("#f59e0b")
    bars[-1].set_linewidth(2.2)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.1, color=NAVY)
    ax1.set_xlabel("Decode Throughput (tok/s)", color=NAVY)
    ax1.set_title("A. Chronological Dual-P6000 Progression (Bare -> MTP -> DFlash 2)", color=NAVY, pad=10)
    ax1.set_xlim(0, 114)
    ax1.grid(axis="y", visible=False)

    for idx, (bar, v) in enumerate(zip(bars, vals)):
        suffix = ""
        if idx == 6:
            suffix = "  (code1 | 50.4 gen)"
        elif idx >= 7:
            suffix = "  (code1)"
        weight = "bold" if idx in (6, 7, 10) else "normal"
        col = "#065f46" if idx == 10 else NAVY
        ax1.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f} t/s{suffix}",
                 va="center", ha="left", fontsize=8.8, fontweight=weight, color=col)

    # Open whitespace in bottom-right of Panel A (x=54..108, y=0.6..3.6)
    ax1.annotate(
        "90.0 tok/s Final:\n8.5x vs llama.cpp bare\n3.81x vs sfnx TP=2 bare\n+25.0% vs MTP K=4",
        xy=(90.0, len(stages) - 1),
        xytext=(58, 1.5),
        fontsize=9.1,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ecfdf5", edgecolor="#059669", lw=1.3),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6, connectionstyle="arc3,rad=0.22"),
        zorder=5,
    )

    comp_labels = ["Bare TP=2\n(K=0)", "MTP K=4\n(ctrlB, 200W)", "DFlash2 Initial\n(K=7, Unfiltered)", "DFlash2 Phase 1D\n(PCUM=0.30, GEMV)"]
    code_vals = [
        p1["ctrlA_bare_code1"]["median_decode_tps"],
        p1["ctrlB_mtp_k4_lk0_code1"]["median_decode_tps"],
        g4["cand_df2_k7_lk0_code1"]["median_decode_tps"],
        p1["cand_df2_k7_lk0_code1"]["median_decode_tps"],
    ]
    prose_vals = [
        p1["ctrlA_bare_prose2"]["median_decode_tps"],
        p1["ctrlB_mtp_k4_lk0_prose2"]["median_decode_tps"],
        g4["cand_df2_k7_lk0_prose2"]["median_decode_tps"],
        p1["cand_df2_k7_lk0_prose2"]["median_decode_tps"],
    ]

    x = np.arange(len(comp_labels))
    w = 0.35
    b1 = ax2.bar(x - w / 2, code_vals, width=w, label="Code (ref/code1.bin)", color=BLUE, edgecolor=NAVY, lw=0.6, zorder=3)
    b2 = ax2.bar(x + w / 2, prose_vals, width=w, label="Prose (ref/prose2.bin)", color=AMBER, edgecolor=NAVY, lw=0.6, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(comp_labels, fontsize=9.0, color=NAVY)
    ax2.set_ylabel("Median Decode Throughput (tok/s, N=3 CCC)", color=NAVY)
    ax2.set_title("B. Workload Balance: Code vs High-Entropy Prose", color=NAVY, pad=10)
    ax2.set_ylim(0, 114)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.3)

    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=BLUE)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#b45309")

    # Open whitespace above Bare TP=2 (x=-0.4..0.6, y=75..92) cleanly clear of 72.0
    ax2.annotate(
        "PCUM=0.30 + q8s_gemv\nrecovers +33.2% prose\nspeed (30.7 -> 40.9 t/s)",
        xy=(3 + w / 2, 46.5),
        xytext=(-0.35, 81.5),
        fontsize=8.5,
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fffbeb", edgecolor="#d97706", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.4, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_decode_optimization_journey.png")
    plt.close(fig)


def chart_02_accuracy_vs_speed(df2_t06: dict, df2_p1d: dict, df2_pln4k_xh: dict, df2_pln4k_med: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.suptitle(
        "coding_eval_v1 (20 Tasks) — Accuracy vs Decode Throughput & Per-Track Pass Rates",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=1.01,
    )

    points = [
        ("Nov 22 MTP\n(pln=64, 175W)", 42.3, 70.0, GRAY, "o", (-15, 18)),
        ("DF2 Phase 1\n(FH=256, pln=64)", df2_t06["median_tg_tps"], df2_t06["pass_rate_pct"], BLUE, "s", (-15, -36)),
        ("DF2 Phase 1D\n(q8s_gemv, pln=64)", df2_p1d["median_tg_tps"], df2_p1d["pass_rate_pct"], CYAN, "D", (-38, 18)),
        ("DF2 pln=4096\n(xhigh, 94.0 min)", df2_pln4k_xh["median_tg_tps"], df2_pln4k_xh["pass_rate_pct"], PURPLE, "^", (-18, 22)),
        ("DF2 Final\n(pln=4096, medium,\n34.1 min)", df2_pln4k_med["median_tg_tps"], df2_pln4k_med["pass_rate_pct"], EMERALD, "*", (-128, -42)),
    ]

    ax1.axhline(80.0, color=AMBER, linestyle="--", linewidth=1.4, label="80% Target Threshold", zorder=1)
    ax1.fill_between([37, 74], 80.0, 108.0, color="#ecfdf5", alpha=0.55, zorder=0)

    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    for i in range(len(points) - 1):
        ax1.annotate(
            "",
            xy=(xs[i + 1], ys[i + 1]),
            xytext=(xs[i], ys[i]),
            arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=1.6, ls="--", shrinkA=7, shrinkB=9),
            zorder=2,
        )

    for label, x, y, col, marker, offset in points:
        ms = 320 if marker == "*" else 115
        ax1.scatter([x], [y], s=ms, color=col, marker=marker, edgecolor=NAVY, linewidth=1.0, zorder=4)
        ax1.annotate(
            f"{label}\n{y:.0f}% @ {x:.1f} t/s",
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold" if marker == "*" else "normal",
            color="#065f46" if marker == "*" else NAVY,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#ffffff" if marker != "*" else "#ecfdf5", edgecolor=col, alpha=0.95, lw=1.1),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9) if marker == "*" else None,
            zorder=5,
        )

    ax1.set_xlim(37.5, 73.5)
    ax1.set_ylim(54, 107)
    ax1.set_xlabel("Overall Client Median Decode Speed (tok/s)", color=NAVY)
    ax1.set_ylabel("Single-Shot Pass Rate (%)", color=NAVY)
    ax1.set_title("A. Speed-Accuracy Pareto Trajectory", color=NAVY, pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.2)

    def pct(d: dict, key: str) -> float:
        a, b = d["tracks"][key].split("/")
        return 100.0 * int(a) / int(b)

    tracks = ["A_algo_py\n(10 Tasks)", "B_sys_py\n(5 Tasks)", "C_cpp17\n(5 Tasks)", "Overall\n(20 Tasks)"]
    keys = ["A_algo_py", "B_sys_py", "C_cpp17"]

    s1 = [pct(df2_p1d, k) for k in keys] + [df2_p1d["pass_rate_pct"]]
    s2 = [pct(df2_pln4k_xh, k) for k in keys] + [df2_pln4k_xh["pass_rate_pct"]]
    s3 = [pct(df2_pln4k_med, k) for k in keys] + [df2_pln4k_med["pass_rate_pct"]]

    xt = np.arange(len(tracks))
    wt = 0.25
    r1 = ax2.bar(xt - wt, s1, width=wt, label="pln=64 (Phase 1D, 13/20)", color=GRAY, edgecolor=NAVY, lw=0.6, zorder=3)
    r2 = ax2.bar(xt, s2, width=wt, label="pln=4096 + xhigh (16/20)", color=PURPLE, edgecolor=NAVY, lw=0.6, zorder=3)
    r3 = ax2.bar(xt + wt, s3, width=wt, label="pln=4096 + medium (20/20)", color=EMERALD, edgecolor=NAVY, lw=0.6, zorder=3)

    ax2.set_xticks(xt)
    ax2.set_xticklabels(tracks, fontsize=9.4, color=NAVY)
    ax2.set_ylabel("Pass Rate (%)", color=NAVY)
    ax2.set_ylim(0, 128)
    ax2.set_title("B. Track Pass Rate Progression (A/B/C)", color=NAVY, pad=10)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.6)

    for bars in (r1, r2, r3):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_accuracy_vs_speed_pareto.png")
    plt.close(fig)


def chart_03_per_problem(df2_xh: dict, df2_med: dict) -> None:
    med_probs = df2_med["problems"]
    xh_map = {p["pid"]: p for p in df2_xh["problems"]}

    pids = [p["pid"] for p in med_probs][::-1]
    med_list = list(reversed(med_probs))

    track_col = {"A_algo_py": BLUE, "B_sys_py": TEAL, "C_cpp17": PURPLE}
    cols = [track_col[p["track"]] for p in med_list]
    tgs = [p["tg_tps"] for p in med_list]
    med_walls = [p["wall_s"] for p in med_list]
    xh_walls = [xh_map[p["pid"]]["wall_s"] for p in med_list]
    xh_pass = [xh_map[p["pid"]]["passed"] for p in med_list]
    nat_close = ["I have thought about this long enough" not in p.get("reasoning_tail", "") for p in med_list]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 9.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Final 20/20 (100%) coding_eval_v1 Breakdown — Speed & Wall-Time Reduction (medium vs xhigh)",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=1.01,
    )

    y = np.arange(len(pids))
    bars = ax1.barh(y, tgs, color=cols, height=0.66, edgecolor=NAVY, lw=0.5, zorder=3)
    ax1.axvline(df2_med["median_tg_tps"], color=EMERALD, linestyle="--", lw=1.6, zorder=4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(pids, fontsize=9.3, color=NAVY)
    ax1.set_xlabel("Final Run Decode Speed (tok/s, medium effort)", color=NAVY)
    ax1.set_title("A. Per-Problem Decode Speed (All 20 PASS)", color=NAVY, pad=10)
    ax1.set_xlim(0, 122)
    ax1.grid(axis="y", visible=False)

    for b, tg, nat in zip(bars, tgs, nat_close):
        tag = "PASS | nat </think>" if nat else "PASS | 12K budget"
        ax1.text(tg + 1.2, b.get_y() + b.get_height() / 2, f"{tg:.1f}  ({tag})",
                 va="center", ha="left", fontsize=8.1, color=NAVY)

    h = 0.36
    b_xh = ax2.barh(y + h / 2, xh_walls, height=h, color="#cbd5e1", edgecolor=SLATE, lw=0.5, label=f"pln=4096 xhigh (16/20, {df2_xh['total_wall_s']:.0f}s total)", zorder=3)
    ax2.barh(y - h / 2, med_walls, height=h, color=EMERALD, edgecolor=NAVY, lw=0.5, label=f"pln=4096 medium (20/20, {df2_med['total_wall_s']:.0f}s total)", zorder=3)
    ax2.set_xlabel("End-to-End Problem Wall Time (seconds)", color=NAVY)
    ax2.set_title("B. Wall-Time Drop (xhigh 94.0 min -> medium 34.1 min, 2.76x Faster)", color=NAVY, pad=10)
    ax2.set_xlim(0, 425)
    ax2.grid(axis="y", visible=False)

    for b, w_xh, ok in zip(b_xh, xh_walls, xh_pass):
        if not ok:
            ax2.text(w_xh + 4, b.get_y() + b.get_height() / 2, "xhigh FAIL -> fixed",
                     va="center", ha="left", fontsize=8.0, fontweight="bold", color=RED)

    # Combined clean legend at bottom outside plots
    legend_handles = [
        mpatches.Patch(color=BLUE, label="A_algo_py (10/10)"),
        mpatches.Patch(color=TEAL, label="B_sys_py (5/5)"),
        mpatches.Patch(color=PURPLE, label="C_cpp17 (5/5)"),
        plt.Line2D([0], [0], color=EMERALD, ls="--", lw=1.6, label=f"Median tg = {df2_med['median_tg_tps']:.1f} t/s"),
        mpatches.Patch(color="#cbd5e1", label=f"pln=4096 xhigh (16/20, {df2_xh['total_wall_s']:.0f}s)"),
        mpatches.Patch(color=EMERALD, label=f"pln=4096 medium (20/20, {df2_med['total_wall_s']:.0f}s)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.045), ncol=3,
               frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.2)

    plt.tight_layout(rect=[0, 0.03, 1, 0.99])
    plt.savefig(OUT_DIR / "03_per_problem_20of20_breakdown.png")
    plt.close(fig)


def chart_04_vram_and_latency(gate4: dict, p1d: dict, df2_med: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.2, 1.0]})
    fig.suptitle(
        "Dual Quadro P6000 (48 GiB Total VRAM) Allocation & Per-Round Speculative Latency",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=1.01,
    )

    gpus = ["GPU 1\n(Slot 2, Display)", "GPU 0\n(Slot 5, Compute)"]
    y = np.arange(2)

    disp = np.array([792.0, 6.0])
    df2_card = np.array([1062.0, 1062.0])
    free_vram = np.array([
        df2_med["hw_after"]["gpus"][1]["vram_free_mib"],
        df2_med["hw_after"]["gpus"][0]["vram_free_mib"],
    ])
    used_reported = np.array([
        df2_med["hw_after"]["gpus"][1]["vram_used_mib"],
        df2_med["hw_after"]["gpus"][0]["vram_used_mib"],
    ])
    trunk_and_kv = used_reported - disp - df2_card

    ax1.barh(y, trunk_and_kv, height=0.50, color=BLUE, edgecolor=NAVY, lw=0.6, label="27B Q8_0 Shard + 85,760 F16 KV + CUDA Graphs")
    ax1.barh(y, df2_card, left=trunk_and_kv, height=0.50, color=CYAN, edgecolor=NAVY, lw=0.6, label="DFlash 2 Drafter (5 Layers + SWA=2048, ~1,062 MiB/card)")
    ax1.barh(y, disp, left=trunk_and_kv + df2_card, height=0.50, color=AMBER, edgecolor=NAVY, lw=0.6, label="Desktop / Xwayland Display (~792 MiB on GPU 1)")
    ax1.barh(y, free_vram, left=used_reported, height=0.50, color="#bbf7d0", edgecolor=EMERALD, lw=1.2, hatch="//", label="Free VRAM Headroom (Reserve >= 2,048 MiB on GPU 1)")
    ax1.axvline(24435.0 - 2048.0, color=RED, linestyle="--", lw=1.5, label="2,048 MiB Display Reserve Boundary")

    ax1.set_yticks(y)
    ax1.set_yticklabels(gpus, fontsize=9.8, color=NAVY)
    ax1.set_xlabel("VRAM per Quadro P6000 (MiB, Total ~24,436 MiB)", color=NAVY)
    ax1.set_title("A. Live 65K-Context VRAM Partition (EDAC CE = 0)", color=NAVY, pad=10)
    ax1.set_xlim(0, 29500)
    ax1.grid(axis="y", visible=False)

    ax1.text(trunk_and_kv[0] / 2, 0, f"{trunk_and_kv[0]:.0f} MiB", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
    ax1.text(trunk_and_kv[1] / 2, 1, f"{trunk_and_kv[1]:.0f} MiB", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
    ax1.text(used_reported[0] + free_vram[0] + 350, 0, f"{free_vram[0]:.0f} MiB free\n(OK > 2,048)", va="center", ha="left", color="#065f46", fontweight="bold", fontsize=8.8)
    ax1.text(used_reported[1] + free_vram[1] + 350, 1, f"{free_vram[1]:.0f} MiB free\n(3.22 GiB)", va="center", ha="left", color="#065f46", fontweight="bold", fontsize=8.8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.4)

    g4 = gate4["groups"]
    p1 = p1d["groups"]
    rows = [
        ("Bare TP=2\n(1.00 tok/rnd)", p1["ctrlA_bare_code1"]["median_verify_gpu_ms"], p1["ctrlA_bare_code1"]["median_draft_ms"], 1.00, p1["ctrlA_bare_code1"]["median_decode_tps"]),
        ("MTP K=4\n(4.13 tok/rnd)", p1["ctrlB_mtp_k4_lk0_code1"]["median_verify_gpu_ms"], p1["ctrlB_mtp_k4_lk0_code1"]["median_draft_ms"], 4.13, p1["ctrlB_mtp_k4_lk0_code1"]["median_decode_tps"]),
        ("DFlash2 Init\n(5.76 tok/rnd)", g4["cand_df2_k7_lk0_code1"]["median_verify_gpu_ms"], g4["cand_df2_k7_lk0_code1"]["median_draft_ms"], 5.76, g4["cand_df2_k7_lk0_code1"]["median_decode_tps"]),
        ("DFlash2 Opt\n(5.89 tok/rnd)", p1["cand_df2_k7_lk0_code1"]["median_verify_gpu_ms"], p1["cand_df2_k7_lk0_code1"]["median_draft_ms"], 5.89, p1["cand_df2_k7_lk0_code1"]["median_decode_tps"]),
    ]

    xr = np.arange(len(rows))
    ver = np.array([r[1] for r in rows])
    drf = np.array([r[2] for r in rows])
    tot = ver + drf
    tps = [r[4] for r in rows]

    ax2.bar(xr, ver, width=0.52, color=BLUE, edgecolor=NAVY, lw=0.6, label="Target Verify (64L TP=2 Trunk)", zorder=3)
    ax2.bar(xr, drf, bottom=ver, width=0.52, color=EMERALD, edgecolor=NAVY, lw=0.6, label="Draft Block Generation", zorder=3)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([r[0] for r in rows], fontsize=9.2, color=NAVY)
    ax2.set_ylabel("Per-Round Latency (ms)", color=NAVY)
    ax2.set_ylim(0, 92)
    ax2.set_title("B. Speculative Round Latency (ref/code1.bin)", color=NAVY, pad=10)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.8)

    for i, (v, d, t, tp) in enumerate(zip(ver, drf, tot, tps)):
        ax2.text(i, v / 2, f"{v:.1f} ms", ha="center", va="center", color="white", fontweight="bold", fontsize=8.6)
        if d > 1.0:
            ax2.text(i, v + d / 2, f"{d:.1f}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
        ax2.text(i, t + 1.8, f"{t:.1f} ms\n({tp:.1f} t/s)", ha="center", va="bottom", color="#065f46" if i == 3 else NAVY,
                 fontweight="bold" if i == 3 else "normal", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_dual_p6000_vram_and_latency.png")
    plt.close(fig)


def chart_05_aime_and_livecodebench(aime_a: dict, aime_b: dict, lcb: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.suptitle(
        "Stage 7 Accuracy Validation — Phase-Aware <think> Temp (AIME 2024) & LiveCodeBench v5_v6",
        fontsize=14.2,
        fontweight="bold",
        color=NAVY,
        y=1.01,
    )

    # Panel A: AIME 2024 N=10 Phase-Aware Temperature A/B
    arm_labels = [
        f"Arm A: Uniform T=0.6\n({aime_a['pass_count']}/{aime_a['limit']} PASS)",
        f"Arm B: T_think=0.9 -> T_ans=0.6\n({aime_b['pass_count']}/{aime_b['limit']} PASS)",
    ]
    arm_pcts = [aime_a["pass_rate_pct"], aime_b["pass_rate_pct"]]
    arm_walls = [aime_a["total_wall_s"], aime_b["total_wall_s"]]
    arm_tgs = [aime_a["median_tg_tps"], aime_b["median_tg_tps"]]

    xa = np.arange(len(arm_labels))
    bars_a = ax1.bar(xa, arm_pcts, width=0.50, color=[BLUE, EMERALD], edgecolor=NAVY, lw=0.8, zorder=3)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(arm_labels, fontsize=9.6, color=NAVY)
    ax1.set_ylabel("AIME 2024 N=10 Pass Rate (%)", color=NAVY)
    ax1.set_ylim(0, 118)
    ax1.set_title("A. AIME 2024 (N=10): Phase-Aware Temp A/B", color=NAVY, pad=10)
    ax1.grid(axis="x", visible=False)

    for i, (bar, pct, wall_s, tg) in enumerate(zip(bars_a, arm_pcts, arm_walls, arm_tgs)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 2.5,
            f"{pct:.1f}%\n({wall_s:.0f}s | {tg:.1f} t/s)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold" if i == 1 else "normal",
            color="#065f46" if i == 1 else NAVY,
        )

    ax1.annotate(
        "+10.0 pp Accuracy & -8.6% Wall Time\nFlipped AIME24_61 (FAIL -> PASS)\n0 Regressions | EDAC CE = 0",
        xy=(1.0, 90.0),
        xytext=(0.12, 30.0),
        fontsize=9.0,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ecfdf5", edgecolor=EMERALD, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.4, connectionstyle="arc3,rad=-0.18"),
        zorder=5,
    )

    # Panel B: LiveCodeBench v5_v6 (N=30 Stratified)
    bd = lcb["by_difficulty"]
    tiers = [
        ("Easy\n(10)", bd["easy"]["pass_at_1"], bd["easy"]["pass_after_repair_2"], bd["easy"]["total"]),
        ("Medium\n(10)", bd["medium"]["pass_at_1"], bd["medium"]["pass_after_repair_2"], bd["medium"]["total"]),
        ("Hard\n(10)", bd["hard"]["pass_at_1"], bd["hard"]["pass_after_repair_2"], bd["hard"]["total"]),
        ("Overall\n(30)", lcb["pass_at_1_count"], lcb["pass_after_repair_2_count"], lcb["completed_count"]),
    ]

    xb = np.arange(len(tiers))
    wb = 0.34
    p1_vals = [100.0 * t[1] / t[3] for t in tiers]
    r2_vals = [100.0 * t[2] / t[3] for t in tiers]

    bars_p1 = ax2.bar(
        xb - wb / 2,
        p1_vals,
        width=wb,
        color=CYAN,
        edgecolor=NAVY,
        lw=0.7,
        label=f"Pass@1 ({lcb['pass_at_1_count']}/{lcb['completed_count']} = {lcb['pass_at_1_pct']:.1f}%)",
        zorder=3,
    )
    bars_r2 = ax2.bar(
        xb + wb / 2,
        r2_vals,
        width=wb,
        color=EMERALD,
        edgecolor=NAVY,
        lw=0.7,
        label=f"+ Self-Repair r2 ({lcb['pass_after_repair_2_count']}/{lcb['completed_count']} = {lcb['pass_after_repair_2_pct']:.1f}%)",
        zorder=3,
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels([t[0] for t in tiers], fontsize=9.6, color=NAVY)
    ax2.set_ylabel("Pass Rate (%)", color=NAVY)
    ax2.set_ylim(0, 126)
    ax2.set_title("B. LiveCodeBench v5_v6 (N=30 Stratified, Effort=auto, 24K Hard Cap)", color=NAVY, pad=10)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.1)

    for i, (b1, b2, t) in enumerate(zip(bars_p1, bars_r2, tiers)):
        v1 = 100.0 * t[1] / t[3]
        v2 = 100.0 * t[2] / t[3]
        ax2.text(
            b1.get_x() + b1.get_width() / 2,
            v1 + 2.2,
            f"{v1:.1f}%\n({t[1]}/{t[3]})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=NAVY,
        )
        ax2.text(
            b2.get_x() + b2.get_width() / 2,
            v2 + 2.2,
            f"{v2:.1f}%\n({t[2]}/{t[3]})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#065f46",
        )

    ax2.annotate(
        f"Rescued Hard abc389_g (43 tests) on r2\n"
        f"Med tg: {lcb['median_first_tg_tps']:.1f} t/s | pp: {lcb['median_pp_tps']:.1f} t/s | EDAC CE: {lcb['edac_ce_delta']}",
        xy=(2.17, 90.0),
        xytext=(0.15, 22.0),
        fontsize=8.8,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ecfdf5", edgecolor=EMERALD, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.4, connectionstyle="arc3,rad=0.20"),
        zorder=5,
    )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_aime_and_livecodebench_results.png")
    plt.close(fig)


def main() -> None:
    gate4 = load_json("logs/dflash2_fast_gates/gate4_ccc_results.json")
    p1d = load_json("logs/dflash2_phase1/phase1d_ccc_200w_results.json")
    df2_t06 = load_json("logs/dflash2_phase1/coding_eval_v1_qwen38_27b_dflash2_200w_t06.json")
    df2_p1d = load_json("logs/dflash2_phase1/coding_eval_v1_qwen38_27b_dflash2_200w_t06_pp05_tb3k.json")
    df2_xh = load_json("logs/dflash2_phase1/coding_eval_v1_qwen38_27b_dflash2_64k_pln4096.json")
    df2_med = load_json("logs/dflash2_phase1/coding_eval_v1_qwen38_27b_dflash2_64k_pln4096_medium.json")
    aime_a = load_json("logs/dflash2_phase1/aime2024_n10_t06_baseline.json")
    aime_b = load_json("logs/dflash2_phase1/aime2024_n10_t09_06_phase_temp.json")
    lcb = load_json("logs/dflash2_phase1/lcb_v5v6_z420_le1234.json")

    chart_01_decode_journey(gate4, p1d)
    chart_02_accuracy_vs_speed(df2_t06, df2_p1d, df2_xh, df2_med)
    chart_03_per_problem(df2_xh, df2_med)
    chart_04_vram_and_latency(gate4, p1d, df2_med)
    chart_05_aime_and_livecodebench(aime_a, aime_b, lcb)

    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"generated {p.name}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
