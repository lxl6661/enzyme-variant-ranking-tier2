#!/usr/bin/env python3
"""Render Supporting Figure S7: Active Learning, Within-Site Ranking, Substitution Bias & MSA Deviation Diagnostics.

Strict 2x2 GridSpec, width = 176.0 mm (<= 177.8 mm), 600 DPI Arial TrueType (100% public PG20):
  Panel a (Top-Left): 5-Round Active-Learning Directed Evolution (Round 0 -> Round 4, B=20/round, 94,746 variants).
  Panel b (Top-Right): Within-Site Multi-AA Ranking Across 4,926 Held-Out Sites (>= 10 AAs/site).
  Panel c (Bottom-Left): Top-20 Substitution Chemistry Bias (F5_stab W/F LoF Trap vs. Kish-LCB) & 3D Orthogonality.
  Panel d (Bottom-Right): MSA Conservation Pruning Trap vs. Strict Invariance & Deviation-First Priority (PG20 20 MSAs).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.gridspec import GridSpec
import numpy as np

IS_WIN = os.name == "nt"
if IS_WIN and "WINDIR" in os.environ:
    font_dir = Path(os.environ["WINDIR"]) / "Fonts"
    for fn in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
        fp = font_dir / fn
        if fp.exists():
            fm.fontManager.addfont(str(fp))

WIDTH_MM = 176.0
HEIGHT_MM = 154.0
WIDTH_IN = WIDTH_MM / 25.4
HEIGHT_IN = HEIGHT_MM / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 6.0,
    "axes.labelsize": 6.2,
    "axes.titlesize": 6.7,
    "xtick.labelsize": 5.65,
    "ytick.labelsize": 5.6,
    "legend.fontsize": 5.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

DEFAULT_DATA = {
    "panel_a": {
        "Kish_UCB_AL": [(20, 6.40), (40, 12.40), (60, 18.80), (80, 24.70), (100, 30.15)],
        "Kish_LCB_AL": [(20, 6.40), (40, 12.60), (60, 18.95), (80, 24.10), (100, 29.60)],
        "Kish_Mean_GP_AL": [(20, 6.40), (40, 11.90), (60, 17.30), (80, 23.50), (100, 29.75)],
        "A1_AL": [(20, 6.15), (40, 12.45), (60, 18.50), (80, 23.90), (100, 29.70)],
        "RF_5fam_AL": [(20, 6.15), (40, 11.85), (60, 17.28), (80, 22.79), (100, 27.95)],
        "BestRoute_AL": [(20, 6.15), (40, 12.05), (60, 17.45), (80, 22.45), (100, 27.25)],
        "Ridge_5fam_AL": [(20, 6.15), (40, 8.10), (60, 13.45), (80, 20.00), (100, 26.00)],
        "S1_Greedy": [(20, 5.30), (40, 10.55), (60, 15.10), (80, 18.60), (100, 22.35)],
        "EVOLVEpro_Ridge_ESM2": [(20, 5.30), (40, 6.85), (60, 11.25), (80, 16.10), (100, 20.80)],
        "Random_AL": [(20, 2.11), (40, 4.09), (60, 6.39), (80, 8.35), (100, 10.62)],
    },
    "panel_b": [
        ("Kish-LCB (A2)", 0.3123, 0.2528, 0.3626, 18.68, "#B91C1C"),
        ("A1 (5-fam)", 0.3114, 0.2522, 0.3609, 18.72, "#1F4E79"),
        ("Kish 0-label (0L)", 0.3071, 0.2425, 0.3603, 18.47, "#0F766E"),
        ("S1 (ESM-2)", 0.2867, 0.2273, 0.3337, 17.05, "#CA5A79"),
        ("SaProt (F4)", 0.2796, 0.2176, 0.3294, 16.96, "#3B82F6"),
        ("BestRoute-100", 0.2714, 0.2115, 0.3249, 16.91, "#D97706"),
        ("F5 Stability (ΔΔG)", 0.2069, 0.1672, 0.2443, 16.34, "#64748B"),
    ],
    "panel_c": {
        "arms": ["F5\n(ΔΔG)", "S1\n(ESM-2)", "A1\n(5-fam)", "Kish-LCB", "Kish-LCB\n+Guard", "True DMS\nTop-1%"],
        "bulky": [58.25, 20.75, 20.00, 19.50, 19.75, 24.42],
        "wf": [14.75, 4.75, 2.50, 2.00, 2.00, 9.16],
        "lof": [14.00, 11.00, 4.25, 3.50, 3.50, 0.00],
        "top10": [22.75, 26.75, 32.25, 32.50, 33.00, 100.00],
    },
    "panel_d": {
        "labels": ["Strict Invar.\n(h < 0.30 &\nWT = mode)", "Naive\nh < 0.50", "Naive\nh < 0.60", "Naive\nh < 0.70"],
        "sites_pruned": [19.74, 36.86, 47.49, 60.83],
        "top1_lost": [11.25, 25.97, 32.68, 43.03],
        "top1_lost_lo": [2.17, 15.04, 21.03, 30.39],
        "top1_lost_hi": [24.08, 39.60, 46.15, 56.66],
        "dev_ef": 2.18,
        "dev_ef_ci": (1.58, 2.85),
        "dev_sites_pct": 40.16,
    },
}


def load_data(report_json: Path) -> dict:
    d = json.loads(json.dumps(DEFAULT_DATA))
    if not report_json.is_file():
        return d
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    al_sum = rep.get("active_learning_5round", {}).get("summary", [])
    if al_sum:
        for arm_k in list(d["panel_a"].keys()):
            rows = sorted([r for r in al_sum if r["arm"] == arm_k], key=lambda x: int(x["cum_budget"]))
            if len(rows) == 5:
                d["panel_a"][arm_k] = [(int(r["cum_budget"]), float(r["mean_top10_hits"])) for r in rows]

    ws = rep.get("within_site_and_bias", {})
    ws_sum = {r["arm"]: r for r in ws.get("within_site_summary", [])}
    if ws_sum:
        mapping = [
            ("Kish_LCB", "Kish-LCB (A2)", "#B91C1C"),
            ("A1", "A1 (5-fam)", "#1F4E79"),
            ("Kish_0L", "Kish 0-label (0L)", "#0F766E"),
            ("S1", "S1 (ESM-2)", "#CA5A79"),
            ("SaProt", "SaProt (F4)", "#3B82F6"),
            ("BestRoute-100", "BestRoute-100", "#D97706"),
            ("F5_stab", "F5 Stability (ΔΔG)", "#64748B"),
        ]
        d["panel_b"] = [
            (
                disp,
                float(ws_sum[k]["mean_site_rho"]),
                float(ws_sum[k]["site_rho_ci95"][0]),
                float(ws_sum[k]["site_rho_ci95"][1]),
                float(ws_sum[k]["site_top1_decile_hit_pct"]),
                col,
            )
            for k, disp, col in mapping
            if k in ws_sum
        ]

    bias = ws.get("top20_substitution_bias", {})
    if bias:
        bkeys = ["F5_stab", "S1", "A1", "Kish_LCB", "Kish_LCB_Guard", "True_Top1pct"]
        if all(k in bias for k in bkeys):
            d["panel_c"]["bulky"] = [float(bias[k]["bulky_wilfy_pct"]) for k in bkeys]
            d["panel_c"]["wf"] = [float(bias[k]["wf_pct"]) for k in bkeys]
            d["panel_c"]["lof"] = [float(bias[k]["overall_lof_pct"]) for k in bkeys]
            d["panel_c"]["top10"] = [float(bias[k]["overall_top10_hit_pct"]) for k in bkeys]
    return d


def main() -> None:
    src_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Render Supporting Figure S7 (Active Learning, Within-Site Bias & MSA Deviation).")
    parser.add_argument("--report-json", type=Path, default=src_dir / "logs" / "recomputed_funnel_active_learning_report.json")
    parser.add_argument("--out-dir", type=Path, default=src_dir / "out_figures")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load_data(args.report_json)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=600)
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.130, right=0.968, top=0.925, bottom=0.088,
        hspace=0.40, wspace=0.42,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # Panel a: 5-Round Active Learning (Round 0 -> Round 4, B=20/round)
    a_styles = [
        ("Kish_UCB_AL", "Kish-UCB", "#0F766E", "--", "^", 1.55),
        ("Kish_LCB_AL", "Kish-LCB", "#B91C1C", "-", "D", 1.95),
        ("Kish_Mean_GP_AL", "Kish-GP (Kermut)", "#7C3AED", "-.", "s", 1.4),
        ("A1_AL", "A1 (5-fam)", "#1F4E79", ":", "o", 1.45),
        ("RF_5fam_AL", "RF (5-fam)", "#475569", "-", "p", 1.2),
        ("BestRoute_AL", "BestRoute", "#D97706", ":", "X", 1.3),
        ("Ridge_5fam_AL", "Ridge (5-fam)", "#F59E0B", "--", "v", 1.15),
        ("S1_Greedy", "S1 (ESM-2)", "#CA5A79", ":", "<", 1.15),
        ("EVOLVEpro_Ridge_ESM2", "EVOLVEpro (ESM2)", "#64748B", "-", "x", 1.35),
        ("Random_AL", "Random", "#94A3B8", "--", ".", 1.0),
    ]
    for arm_k, lbl, col, ls, mk, lw in a_styles:
        pts = d["panel_a"][arm_k]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax_a.plot(xs, ys, color=col, ls=ls, lw=lw, marker=mk, markersize=3.2, label=lbl, zorder=5 if "Kish" in lbl else 3)
    ax_a.annotate(
        "B=60: Kish-LCB 18.95 vs\nEVOLVEpro 11.25; B=100:\n+8.80 (P=0.0177), LoF 5.1 vs 15.5",
        xy=(60, 18.95), xytext=(18.5, 23.2),
        fontsize=5.55, fontweight="bold", color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#FCA5A5", lw=0.6),
        arrowprops=dict(arrowstyle="-|>", color="#B91C1C", lw=0.7),
        zorder=7,
    )
    ax_a.set_xticks([20, 40, 60, 80, 100])
    ax_a.set_xlim(16, 104)
    ax_a.set_ylim(0.0, 33.5)
    ax_a.set_xlabel("Cumulative assayed variants (Round 0–4, B=20/round)")
    ax_a.set_ylabel("Cumulative Top-10% DMS hits")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(color="#E2E8F0", lw=0.45, ls=":")
    ax_a.legend(loc="lower right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.95, handlelength=1.25, columnspacing=0.5, fontsize=5.50)
    ax_a.text(-0.22, 1.04, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_a.set_title("5-Round Active-Learning Evolution (Cohort B Pools)", loc="left", pad=8, fontweight="bold", color="#0F172A")

    # Panel b: Within-Site Multi-AA Ranking Across 4,926 Sites
    rows_b = d["panel_b"][::-1]
    yb = np.arange(len(rows_b), dtype=float)
    for yy, (lbl, r_v, lo_v, hi_v, t1_pct, col) in zip(yb, rows_b):
        ax_b.errorbar(
            [r_v], [yy],
            xerr=[[r_v - lo_v], [hi_v - r_v]],
            fmt="D", color=col, ecolor=col, elinewidth=1.25, capsize=2.2, markersize=4.2, zorder=4,
        )
        ax_b.text(hi_v + 0.005, yy, f"{r_v:.4f} (T1 {t1_pct:.1f}%)", va="center", ha="left", fontsize=5.55,
                  fontweight="bold" if "Kish" in lbl else "normal", color="#0F172A")
    ax_b.text(
        0.722, -0.62,
        "Kish-LCB within-site Δρ:\nvs S1: +0.0256 (P=0.0067)\nvs BestRoute: +0.0409 (P=0.0079)\nvs F5: +0.1054 (P=3.1e−5)",
        ha="right", va="bottom", fontsize=5.55, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.14", fc="#EFF6FF", ec="#93C5FD", lw=0.55),
        zorder=6,
    )
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in rows_b])
    ax_b.set_xlim(0.14, 0.73)
    ax_b.set_ylim(-0.85, len(rows_b) - 0.15)
    ax_b.set_xlabel("Mean within-site Spearman ρ (95% CI, 4,926 sites ≥10 AAs)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(axis="x", color="#E2E8F0", lw=0.45, ls=":")
    ax_b.text(-0.29, 1.04, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_b.set_title("Within-Site Multi-AA Ranking (PG20 Cohort B)", loc="left", pad=8, fontweight="bold", color="#0F172A")

    # Panel c: Substitution Chemistry Bias (Top-20 per Enzyme = 400 slots) & Axis Orthogonality
    pc = d["panel_c"]
    xc = np.arange(len(pc["arms"]), dtype=float)
    w_bar = 0.21
    b1 = ax_c.bar(xc - 1.5 * w_bar, pc["bulky"], width=w_bar, color="#64748B", edgecolor="#0F172A", lw=0.4, label="Bulky W/F/Y/I/L (%)")
    b2 = ax_c.bar(xc - 0.5 * w_bar, pc["wf"], width=w_bar, color="#D97706", edgecolor="#0F172A", lw=0.4, label="Aromatic W/F (%)")
    b3 = ax_c.bar(xc + 0.5 * w_bar, pc["lof"], width=w_bar, color="#B91C1C", edgecolor="#0F172A", lw=0.4, label="Bottom-25% LoF (%)")
    # Plot Top-10 precision only for first 5 arms (True DMS Top-1% is 100% by definition)
    t10_vals = pc["top10"][:-1]
    b4 = ax_c.bar(xc[:-1] + 1.5 * w_bar, t10_vals, width=w_bar, color="#0F766E", edgecolor="#0F172A", lw=0.4, label="Top-10% Hit Precision (%)")
    for idx_b, rect in enumerate(b1):
        val = pc["bulky"][idx_b]
        if idx_b in (0, 3, 5):
            dx = 0.06 if idx_b == 5 else 0.0
            ax_c.text(rect.get_x() + rect.get_width() / 2.0 + dx, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=5.55, fontweight="bold")
    for idx_b, rect in enumerate(b3):
        val = pc["lof"][idx_b]
        if idx_b in (0, 1, 3):
            ax_c.text(rect.get_x() + rect.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", rotation=90, fontsize=5.55, color="#7F1D1D", fontweight="bold")
    ax_c.text(
        5.50, 64.5,
        "Axis orthogonality (PG20):\n• ρ(F5, −ΔΔG) = +0.928\n• |ρ(F5, EasIFA)| = 0.062\n• W/F LoF FP: F5 9/59 (15.3%)\n  vs Kish-LCB 0/8 (0.0%)",
        ha="right", va="top", fontsize=5.55, fontweight="bold", color="#0F2F4F",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEFCE8", ec="#FDE047", lw=0.6),
        zorder=6,
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(pc["arms"], fontsize=5.55)
    ax_c.set_xlim(-0.68, 5.55)
    ax_c.set_ylim(0.0, 86.0)
    ax_c.set_ylabel("Share of Top-20 nominations (%)")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="y", color="#E2E8F0", lw=0.45, ls=":")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.95, handlelength=1.1, columnspacing=0.6, fontsize=5.55)
    ax_c.text(-0.22, 1.04, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_c.set_title("Stability W/F Over-Prescription vs. Kish-LCB & Orthogonality", loc="left", pad=8, fontweight="bold", color="#0F172A")

    # Panel d: MSA Conservation Pruning Trap vs Strict Invariance & Deviation-First (20 PG20 MSAs)
    pd_d = d["panel_d"]
    xd = np.arange(len(pd_d["labels"]), dtype=float)
    wd = 0.34
    bars_p = ax_d.bar(xd - wd / 2, pd_d["sites_pruned"], width=wd, color="#94A3B8", edgecolor="#0F172A", lw=0.45, label="Valid sites pruned (%)")
    yerr_lo = [v - lo for v, lo in zip(pd_d["top1_lost"], pd_d["top1_lost_lo"])]
    yerr_hi = [hi - v for v, hi in zip(pd_d["top1_lost"], pd_d["top1_lost_hi"])]
    bars_l = ax_d.bar(
        xd + wd / 2, pd_d["top1_lost"], width=wd,
        yerr=[yerr_lo, yerr_hi], capsize=2.2, error_kw={"elinewidth": 1.0, "ecolor": "#450A0A"},
        color=["#0F766E", "#F59E0B", "#EA580C", "#B91C1C"], edgecolor="#0F172A", lw=0.45,
        label="True Top-1% DMS hits lost (%)",
    )
    for rect, val in zip(bars_p, pd_d["sites_pruned"]):
        ax_d.text(rect.get_x() + rect.get_width() / 2.0 - 0.02, val + 1.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=5.55, color="#334155")
    for idx_l, (rect, val, hi) in enumerate(zip(bars_l, pd_d["top1_lost"], pd_d["top1_lost_hi"])):
        ax_d.text(rect.get_x() + rect.get_width() / 2.0 + 0.05, hi + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=5.55, fontweight="bold",
                  color="#0F766E" if idx_l == 0 else "#7F1D1D")
    ax_d.text(
        0.02, 0.97,
        f"Deviation-First (WT ≠ mode):\n• {pd_d['dev_sites_pct']:.1f}% of valid sites\n• {pd_d['dev_ef']:.2f}× [{pd_d['dev_ef_ci'][0]:.2f}×, {pd_d['dev_ef_ci'][1]:.2f}×]\n  Top-1% hit enrichment",
        transform=ax_d.transAxes, ha="left", va="top", fontsize=5.55, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.16", fc="#ECFDF5", ec="#6EE7B7", lw=0.6),
        zorder=6,
    )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(pd_d["labels"], fontsize=5.55)
    ax_d.set_ylim(0.0, 96.0)
    ax_d.set_ylabel("Percentage across 20 Cohort B MSAs (%)")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(axis="y", color="#E2E8F0", lw=0.45, ls=":")
    ax_d.legend(loc="upper right", bbox_to_anchor=(0.99, 0.98), frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.95, fontsize=5.55)
    ax_d.text(-0.22, 1.04, "d", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_d.set_title("Naive MSA Conservation Trap vs. Deviation-First Priority", loc="left", pad=8, fontweight="bold", color="#0F172A")

    stem = "FigS7_Funnel_Bias_and_ActiveLearning"
    fig.canvas.draw()
    fig.savefig(out_dir / f"{stem}.pdf", dpi=600)
    fig.savefig(out_dir / f"{stem}.png", dpi=600)
    plt.close(fig)
    print(f"SELF_CONTAINED_PASS: Saved {out_dir / (stem + '.pdf')} and {out_dir / (stem + '.png')}")


if __name__ == "__main__":
    main()
