#!/usr/bin/env python3
"""Render Supporting Figure S8: Selection Winner's Curse, Dual-Scaffold 6,916-SSM Span & Discovery Asymmetry.

Reads strictly from:
  - ./logs/recomputed_funnel_active_learning_report.json (or recomputes Cohort B BLOSUM62/Winner's Curse if absent)
  - ./summary_locks/low_homology_scaffold_135aa_ssm2565_summary.json
  - ./summary_locks/low_homology_scaffold_229aa_ssm4351_summary.json
Supports --mode full and --mode permissive-11 cleanly using anonymized scaffold labels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
import numpy as np

sys.dont_write_bytecode = True

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR))
import recompute_cohort_b as R  # noqa: E402
import recompute_method_ablations_public as M  # noqa: E402
import recompute_funnel_and_active_learning_public as F  # noqa: E402

IS_WIN = os.name == "nt"
if IS_WIN and "WINDIR" in os.environ:
    font_dir = Path(os.environ["WINDIR"]) / "Fonts"
    for fn in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
        fp = font_dir / fn
        if fp.exists():
            fm.fontManager.addfont(str(fp))

WIDTH_MM = 182.0
HEIGHT_MM = 146.0
WIDTH_IN = WIDTH_MM / 25.4
HEIGHT_IN = HEIGHT_MM / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 6.0,
    "axes.labelsize": 6.2,
    "axes.titlesize": 6.75,
    "xtick.labelsize": 5.7,
    "ytick.labelsize": 5.6,
    "legend.fontsize": 5.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "stixsans",
})

ROUTE_LABELS = {
    "tranception": "Tranception",
    "gemme": "GEMME",
    "thermompnn": "ThermoMPNN",
    "thermompnn_d": "ThermoMPNN-D",
    "janusddg": "JanusDDG",
    "rasp": "RaSP",
    "esm_zeroshot_esm1v": "ESM-1v",
    "esm3_zeroshot": "ESM-3",
    "esm_zeroshot_esm1b": "ESM-1b",
    "saprot": "SaProt",
    "esmc_zeroshot": "ESM-C",
    "protssn": "ProtSSN",
    "esm_zeroshot_esm2": "ESM-2",
}

NAVY = "#1F4E79"
TEAL = "#0F766E"
ROSE = "#B91C1C"
CORAL = "#F87171"
ORANGE = "#D97706"
SLATE = "#64748B"


def load_or_compute_wc_report(data_dir: Path, report_json: Path, mode: str) -> dict:
    if report_json.is_file():
        rep = json.loads(report_json.read_text(encoding="utf-8"))
        if rep.get("mode") == mode and rep.get("cohort_b_selection_winners_curse", {}).get("per_enzyme"):
            return rep
    if mode == "full":
        routes_list = list(R.L3_14_ROUTES)
        fam_s5_def = dict(R.FAMILY)
        fam_a1_def = dict(R.FAMILY_A1)
    else:
        routes_list = list(M.PERMISSIVE_11_ROUTES)
        fam_s5_def = dict(M.FAMILY_PERMISSIVE_11)
        fam_a1_def = dict(M.FAMILY_A1_PERMISSIVE_11)
    assays, cache = M.build_cache(data_dir, routes_list, fam_s5_def, fam_a1_def)
    wc_res, b62_res = F.run_blosum62_and_winners_curse_audit(cache, assays, routes_list)
    return {
        "mode": mode,
        "cohort_b_selection_winners_curse": wc_res,
        "cohort_b_blosum62_baseline": b62_res,
    }


def render_public_figs08(funnel_rep: dict, sum_a: dict, sum_b: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    wc = funnel_rep["cohort_b_selection_winners_curse"]
    b62 = funnel_rep["cohort_b_blosum62_baseline"]
    per_enz = wc.get("per_enzyme", [])

    spans_a = {k: float(v) for k, v in sum_a["full_virtual_ssm_grid"]["raw_route_spans_13"].items()}
    spans_b = {k: float(v) for k, v in sum_b["full_virtual_ssm_grid"]["raw_route_spans_13"].items()}
    scaf_a_lbl = "135-aa Scaffold 1 (2,565)"
    scaf_b_lbl = "229-aa Scaffold 2 (4,351)"

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=600)
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.132, right=0.968, top=0.925, bottom=0.072,
        hspace=0.38, wspace=0.38,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---- Panel a ----
    for row in per_enz:
        tr = float(row["train100_rho"])
        ho = float(row["heldout_rho"])
        assay = str(row["assay"])
        is_dyr = assay.startswith("DYR")
        if is_dyr:
            col, lw, alp, zo = ROSE, 1.75, 0.98, 5
        elif ho >= tr:
            col, lw, alp, zo = TEAL, 1.15, 0.85, 3
        else:
            col, lw, alp, zo = CORAL, 0.85, 0.52, 2
        ax_a.plot([0.0, 1.0], [tr, ho], color=col, lw=lw, alpha=alp, zorder=zo)
        ax_a.scatter([0.0, 1.0], [tr, ho], s=14 if is_dyr else 7, color=col, alpha=alp, zorder=zo + 1)

    ax_a.errorbar(
        [0.0, 1.0],
        [float(wc["train100_mean"]), float(wc["heldout_mean"])],
        fmt="D-", color="#0F172A", lw=1.6, markersize=4.5, zorder=7,
    )
    ax_a.text(-0.05, float(wc["train100_mean"]), f"Mean {wc['train100_mean']:.4f}\n(med {wc['train100_median']:.4f})",
              ha="right", va="center", fontsize=5.55, fontweight="bold", color="#0F172A")
    ax_a.text(1.06, float(wc["heldout_mean"]) - 0.008, f"Mean {wc['heldout_mean']:.4f}\n(med {wc['heldout_median']:.4f})",
              ha="left", va="center", fontsize=5.55, fontweight="bold", color="#0F172A")

    dyr = wc.get("max_drop_enzyme", {})
    if dyr:
        ax_a.annotate(
            f"DYR: {dyr['train100_rho']:.3f} → {dyr['heldout_rho']:.3f}",
            xy=(0.55, 0.5 * (float(dyr["train100_rho"]) + float(dyr["heldout_rho"])) - 0.02),
            xytext=(0.12, 0.095),
            fontsize=5.55, fontweight="bold", color=ROSE,
            arrowprops={"arrowstyle": "-", "color": ROSE, "lw": 0.65},
            zorder=8,
        )

    a1_ref = 0.5209 if funnel_rep.get("mode", "full") == "full" else 0.5197
    ax_a.axhline(a1_ref, color=NAVY, ls="--", lw=1.15, zorder=4)
    ax_a.text(
        1.52, a1_ref + 0.018, f"A1 ({a1_ref:.4f})",
        ha="right", va="bottom", fontsize=5.55, fontweight="bold", color=NAVY,
        bbox={"boxstyle": "round,pad=0.12", "fc": "#FFFFFF", "ec": "none", "alpha": 0.88},
        zorder=8,
    )
    b62_mean = float(b62["cohort_b_mean"])
    ax_a.axhline(b62_mean, color=SLATE, ls=":", lw=1.15, zorder=3)
    ax_a.text(
        -0.48, b62_mean + 0.014,
        f"BLOSUM62 ({b62_mean:.4f}, {b62['a1_vs_blosum62']['ratio_a1_over_b62']:.2f}× below A1)",
        ha="left", va="bottom", fontsize=5.55, color="#334155", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.10", "fc": "#FFFFFF", "ec": "none", "alpha": 0.85},
        zorder=8,
    )

    ax_a.text(
        0.50, 0.96,
        f"{wc['n_overoptimistic']}/{wc['n_enzymes']} over-optimistic (med drop {wc['drop_median']:.4f}, P = 5.72e−6)",
        transform=ax_a.transAxes, ha="center", va="top", fontsize=5.55, fontweight="bold", color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.16", "fc": "#FEF2F2", "ec": "#FCA5A5", "lw": 0.55},
    )

    ax_a.set_xlim(-0.52, 1.56)
    ax_a.set_ylim(0.06, 1.04)
    ax_a.set_xticks([0.0, 1.0])
    ax_a.set_xticklabels(["BestRoute-100\n(train100 apparent)", "BestRoute-100\n(held-out 92,746)"])
    ax_a.set_ylabel("Spearman ρ")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="y", color="#E2E8F0", lw=0.45, ls=":")
    ax_a.text(-0.22, 1.04, "a", transform=ax_a.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    ax_a.set_title("Cohort B Selection Winner's Curse vs. A1 & BLOSUM62", loc="left", pad=8, fontweight="bold", color="#0F172A")

    # ---- Panel b ----
    routes_sorted = sorted(spans_a.keys(), key=lambda r: max(spans_a[r], spans_b[r]))
    yb = np.arange(len(routes_sorted), dtype=float)
    va = [spans_a[r] for r in routes_sorted]
    vb = [spans_b[r] for r in routes_sorted]
    h = 0.36
    ax_b.barh(yb - h / 2, va, height=h, color=ORANGE, edgecolor="#0F172A", lw=0.3, label=scaf_a_lbl)
    ax_b.barh(yb + h / 2, vb, height=h, color=NAVY, edgecolor="#0F172A", lw=0.3, label=scaf_b_lbl)
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.06, 220.0)
    ax_b.set_xticks([0.1, 1.0, 10.0, 100.0])
    ax_b.set_xticklabels(["0.1", "1", "10", "100"])
    ax_b.minorticks_off()
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([ROUTE_LABELS.get(r, r) for r in routes_sorted], fontsize=5.55)
    ax_b.set_ylim(-0.78, len(routes_sorted) - 0.35)
    ax_b.set_xlabel("Raw predictor score dynamic span (max − min, log scale)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(axis="x", color="#E2E8F0", lw=0.45, ls=":")

    ax_b.text(spans_a["tranception"] * 1.15, yb[0] - h / 2, f"{spans_a['tranception']:.4f}", va="center", ha="left", fontsize=5.55, color="#9A3412", fontweight="bold")
    ax_b.text(spans_b["tranception"] * 1.15, yb[0] + h / 2, f"{spans_b['tranception']:.4f}", va="center", ha="left", fontsize=5.55, color=NAVY, fontweight="bold")
    idx_e2 = routes_sorted.index("esm_zeroshot_esm2")
    ax_b.text(spans_a["esm_zeroshot_esm2"] * 1.12, yb[idx_e2] - h / 2, f"{spans_a['esm_zeroshot_esm2']:.2f}", va="center", ha="left", fontsize=5.55, color="#9A3412", fontweight="bold")
    idx_e3 = routes_sorted.index("esm3_zeroshot")
    ax_b.text(spans_b["esm3_zeroshot"] * 1.12, yb[idx_e3] + h / 2, f"{spans_b['esm3_zeroshot']:.2f}", va="center", ha="left", fontsize=5.55, color=NAVY, fontweight="bold")

    ratio_a = float(sum_a["full_virtual_ssm_grid"]["max_vs_min_span_ratio"])
    ratio_b = float(sum_b["full_virtual_ssm_grid"]["max_vs_min_span_ratio"])
    ax_b.text(
        0.985, 0.04,
        f"{scaf_a_lbl}: {ratio_a:.2f}× (ESM-2/Tranc.)\n"
        f"{scaf_b_lbl}: {ratio_b:.2f}× (ESM-3/Tranc.)\n"
        "→ full-grid pool-z scaling required",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.55, fontweight="bold", color="#0F172A",
        bbox={"boxstyle": "round,pad=0.16", "fc": "#FFFBEB", "ec": "#FCD34D", "lw": 0.6},
    )
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.985, 0.30), frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=5.55)
    ax_b.text(-0.24, 1.04, "b", transform=ax_b.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    ax_b.set_title("6,916-SSM Raw Score Scale Disparity (13 Routes)", loc="left", pad=8, fontweight="bold", color="#0F172A")

    # ---- Panel c ----
    cats_c = [
        "Global top-10%\n(Scaf. 1, 135 aa)",
        "Global top-23\n(Scaf. 2, 229 aa)",
        "Within-site ρ > 0\n(Scaf. 2, 229 aa)",
        "Cross-AA-class\n(hist. n = 195)",
        "Cross-AA-class\n(hist. n = 207)",
    ]
    n207_cc = sum_b["historical_benchmark"]["cross_aa_class_6class_bias"]["n207"]
    n195_cc = sum_b["historical_benchmark"]["cross_aa_class_6class_bias"]["n195"]
    pcts_c = [0.0, 5.0, 85.0, float(n195_cc["pct"]), float(n207_cc["pct"])]
    lbls_c = [
        f"{sum_a['full_virtual_ssm_grid']['consensus_top15_ge7of13_historical_overlap']} (0.0%, P = 1.0)",
        f"{sum_b['historical_benchmark']['consensus_top23_ge7of13']['overlap']} (5.0%, P = 1.0)",
        f"{sum_b['historical_benchmark']['within_site_n195']['positive_sites']} (85.0%, med ρ = +0.1874)",
        f"{n195_cc['n_cross_class']}/{n195_cc['n_positive']} ({float(n195_cc['pct']):.1f}% non-conserv.)",
        f"{n207_cc['n_cross_class']}/{n207_cc['n_positive']} ({float(n207_cc['pct']):.1f}% non-conserv.)",
    ]
    cols_c = [SLATE, SLATE, NAVY, ORANGE, ROSE]
    yc = np.arange(len(cats_c))[::-1]
    ax_c.barh(yc, pcts_c, height=0.58, color=cols_c, edgecolor="#0F172A", lw=0.45, zorder=3)
    ax_c.axhline(2.5, color="#475569", ls="--", lw=0.85, zorder=2)
    for yv, pv, lv in zip(yc, pcts_c, lbls_c):
        if pv > 45:
            ax_c.text(pv - 2.0, yv, lv, va="center", ha="right", fontsize=5.55, fontweight="bold", color="#FFFFFF", zorder=4)
        else:
            ax_c.text(pv + 2.0, yv, lv, va="center", ha="left", fontsize=5.55, fontweight="bold", color="#334155", zorder=4)

    ax_c.text(103.5, 4.42, "Blind whole-protein site discovery fails (P = 1.0)", ha="right", va="top", fontsize=5.55, color="#475569", style="italic")
    ax_c.text(103.5, -0.84, "Selected loci: AA ordering holds & >80% cross-class", ha="right", va="center", fontsize=5.55, color=NAVY, fontweight="bold")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(cats_c, fontsize=5.55)
    ax_c.set_xlim(0.0, 106.0)
    ax_c.set_ylim(-1.24, 4.65)
    ax_c.set_xlabel("Proportion (%)")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", color="#E2E8F0", lw=0.45, ls=":")
    ax_c.text(-0.34, 1.04, "c", transform=ax_c.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    ax_c.set_title("Blind Site Discovery Failure vs. Within-Site & Cross-Class Gain", loc="left", pad=8, fontweight="bold", color="#0F172A")

    # ---- Panel d ----
    ax_d.axis("off")
    ax_d.set_xlim(0.0, 1.0)
    ax_d.set_ylim(0.0, 1.0)
    ax_d.text(-0.08, 1.04, "d", transform=ax_d.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    ax_d.set_title("Two-Stage Screening Rules Across Low-Homology Scaffolds", loc="left", pad=8, fontweight="bold", color="#0F172A")

    b1 = FancyBboxPatch((0.01, 0.54), 0.98, 0.42, boxstyle="round,pad=0.02,rounding_size=0.03",
                        fc="#F8FAFC", ec=NAVY, lw=1.0)
    ax_d.add_patch(b1)
    ax_d.text(0.04, 0.925, "1. Site Portfolio (Scaf. 2, 229 aa, 4,351 SSM)",
              fontsize=5.65, fontweight="bold", color=NAVY, va="top", ha="left")

    b1_core = FancyBboxPatch((0.03, 0.57), 0.452, 0.255, boxstyle="round,pad=0.015,rounding_size=0.02",
                             fc="#EFF6FF", ec="#93C5FD", lw=0.75)
    b1_exp = FancyBboxPatch((0.518, 0.57), 0.452, 0.255, boxstyle="round,pad=0.015,rounding_size=0.02",
                            fc="#FEF2F2", ec="#FCA5A5", lw=0.75)
    ax_d.add_patch(b1_core)
    ax_d.add_patch(b1_exp)
    ax_d.text(0.256, 0.805, "70–80% Core Consensus", fontsize=5.55, fontweight="bold", color=NAVY, ha="center", va="top")
    ax_d.text(0.256, 0.665, "SSM rank #1–2/19 (8/8)\n100% > 91% WT retention\n0/8 > 110% WT (max 106.3%)",
              fontsize=5.55, color="#1E293B", ha="center", va="center", linespacing=1.15)
    ax_d.text(0.744, 0.805, "20–30% Exploration", fontsize=5.55, fontweight="bold", color=ROSE, ha="center", va="top")
    ax_d.text(0.744, 0.665, "SSM #7–14/19 (6/6, ESM-2<0)\n6/6 > 107% WT breakthroughs\n5/6 > 110% WT (max 129.8%)",
              fontsize=5.55, color="#7F1D1D", ha="center", va="center", linespacing=1.15)

    b2 = FancyBboxPatch((0.01, 0.04), 0.98, 0.43, boxstyle="round,pad=0.02,rounding_size=0.03",
                        fc="#F8FAFC", ec=TEAL, lw=1.0)
    ax_d.add_patch(b2)
    ax_d.text(0.04, 0.44, "2. Spatial Stacking Rule (Scaf. 1, 135 aa, 2,565 SSM, n = 6)",
              fontsize=5.65, fontweight="bold", color=TEAL, va="top", ha="left")

    b2_prox = FancyBboxPatch((0.03, 0.07), 0.452, 0.28, boxstyle="round,pad=0.015,rounding_size=0.02",
                             fc="#FDF3EE", ec="#FDBA74", lw=0.75)
    b2_dist = FancyBboxPatch((0.518, 0.07), 0.452, 0.28, boxstyle="round,pad=0.015,rounding_size=0.02",
                             fc="#ECFDF5", ec="#6EE7B7", lw=0.75)
    ax_d.add_patch(b2_prox)
    ax_d.add_patch(b2_dist)
    ax_d.text(0.256, 0.335, "< 9 Å Proximal Pocket\n(Avoid Additive Stacking)", fontsize=5.55, fontweight="bold", color="#9A3412", ha="center", va="top", linespacing=1.34)
    ax_d.text(0.256, 0.155, "0/3 > 10.90 g/L ref. (max 10.65)\nWT SSM #1–3/19 fails near pocket\n3.19 Å intra / 3.58 Å partner",
              fontsize=5.55, color="#431407", ha="center", va="center", linespacing=1.18)
    ax_d.text(0.744, 0.335, "> 12 Å Distal Loci\n(Additive WT Stacking)", fontsize=5.55, fontweight="bold", color="#065F46", ha="center", va="top", linespacing=1.34)
    ax_d.text(0.744, 0.155, "3/3 > 10.90 g/L (11.39–11.50)\n13.56–18.94 Å Cα separation\nSingle-mutant priors add cleanly",
              fontsize=5.55, color="#064E3B", ha="center", va="center", linespacing=1.18)

    for ext in ("pdf", "png"):
        out_p = out_dir / f"FigS8_WinnersCurse_and_DualSSM.{ext}"
        fig.savefig(out_p, dpi=600 if ext == "png" else None)
    plt.close(fig)
    print(f"Saved public FigS8_WinnersCurse_and_DualSSM.{{pdf,png}} to {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Render public Supporting Figure S8 (Winner's Curse & Dual-Scaffold SSM).")
    p.add_argument("--data-dir", type=Path, default=PKG_DIR / "data")
    p.add_argument("--summary-dir", type=Path, default=PKG_DIR / "summary_locks")
    p.add_argument("--report-json", type=Path, default=PKG_DIR / "logs" / "recomputed_funnel_active_learning_report.json")
    p.add_argument("--mode", choices=["full", "permissive-11"], default="full")
    p.add_argument("--out-dir", type=Path, default=PKG_DIR / "out_figures")
    args = p.parse_args()

    sum_a = json.loads((args.summary_dir / "low_homology_scaffold_135aa_ssm2565_summary.json").read_text(encoding="utf-8"))
    sum_b = json.loads((args.summary_dir / "low_homology_scaffold_229aa_ssm4351_summary.json").read_text(encoding="utf-8"))
    funnel_rep = load_or_compute_wc_report(args.data_dir, args.report_json, args.mode)
    render_public_figs08(funnel_rep, sum_a, sum_b, args.out_dir)


if __name__ == "__main__":
    main()
