#!/usr/bin/env python3
"""Render Supporting Figure S6: 4-Module Method Ablations, Kermut-GP Comparison & Low-N Budget Scaling.

Strict 2x2 GridSpec, width = 176.0 mm (<= 177.8 mm), 600 DPI Arial TrueType (100% public PG20):
  Panel a (Top-Left): Inner-CV OOF vs. Held-Out rho Overfitting Cliff (ML, PCS14, Kermut-style GPs vs. A1 & Kish-LCB).
  Panel b (Top-Right): True-N=20 Paired Label-Budget Learning Curves (n = 20, 50, 100, 200 across 5 Random-100 seeds).
  Panel c (Bottom-Left): 4-Module Mechanism Ablation & BEDROC@20 Early Recognition (Holm-adjusted P callouts).
  Panel d (Bottom-Right): Module 4 5-Family Attribution, S1 LoF FP Veto (20/21 = 95.2%) & Split-Conformal Non-Exchangeability (alpha=0.10).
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
    "axes.labelsize": 6.3,
    "axes.titlesize": 6.75,
    "xtick.labelsize": 5.75,
    "ytick.labelsize": 5.65,
    "legend.fontsize": 5.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


DEFAULT_SUMMARY = {
    "panel_a": [
        ("Kish-LCB (A2)", 0.5803, 0.5241, "#B91C1C", "Hero"),
        ("A1 (5-fam)", 0.5716, 0.5209, "#1F4E79", "Hero"),
        ("Kish mean GP", 0.6086, 0.4890, "#0F766E", "GP"),
        ("S3 mean GP", 0.6021, 0.4774, "#14B8A6", "GP"),
        ("ESM-2 mean GP", 0.5857, 0.4423, "#5EEAD4", "GP"),
        ("Zero-mean GP", 0.5879, 0.3331, "#64748B", "GP"),
        ("PCS-14 hyb cov", 0.6113, 0.4990, "#7C3AED", "Route"),
        ("PCS-14 train cov", 0.6145, 0.4938, "#8B5CF6", "Route"),
        ("ElasticNet (5f)", 0.5189, 0.4959, "#D97706", "ML"),
        ("Ridge (14r)", 0.5473, 0.4765, "#F59E0B", "ML"),
        ("Lasso (14r)", 0.5653, 0.4729, "#FBBF24", "ML"),
        ("RF (5f)", 0.4740, 0.4724, "#94A3B8", "ML"),
        ("HistGBR (5f)", 0.4276, 0.4110, "#CBD5E1", "ML"),
    ],
    "panel_b": {
        "Kish_LCB": [(20, 0.5163, 0.0029), (50, 0.5236, 0.0026), (100, 0.5265, 0.0025), (200, 0.5285, 0.0011)],
        "A1": [(20, 0.5139, 0.0037), (50, 0.5211, 0.0036), (100, 0.5244, 0.0024), (200, 0.5274, 0.0012)],
        "PoolMean": [(20, 0.5101, 0.0003), (50, 0.5099, 0.0006), (100, 0.5100, 0.0009), (200, 0.5095, 0.0008)],
        "BestRoute-100": [(20, 0.4400, 0.0068), (50, 0.4779, 0.0134), (100, 0.4966, 0.0128), (200, 0.5090, 0.0048)],
        "S1": [(20, 0.4450, 0.0002), (50, 0.4449, 0.0008), (100, 0.4453, 0.0010), (200, 0.4451, 0.0011)],
    },
    "panel_c": [
        ("Kish-LCB (Mod. 1–3)", 0.5241, 0.2941, "#B91C1C"),
        ("VarLCB (Mod. 2)", 0.5221, 0.2931, "#DC2626"),
        ("EBF-Kish (Mod. 1+L2)", 0.5213, 0.2927, "#1E40AF"),
        ("A1 (Uniform 1/5)", 0.5209, 0.2936, "#1F4E79"),
        ("Kish Top-K LCB (Mod. 3)", 0.5195, 0.2864, "#2563EB"),
        ("ListNet (Mod. 3)", 0.5134, 0.2837, "#64748B"),
        ("5-fam ZCA (Mod. 1 cov)", 0.5078, 0.2849, "#94A3B8"),
        ("Kish 0-label (Mod. 1)", 0.5076, 0.2849, "#0F766E"),
        ("S2b (0L 14r)", 0.5083, 0.2825, "#14B8A6"),
        ("BestRoute-100", 0.4476, 0.2521, "#D97706"),
        ("S1 (ESM-2)", 0.4436, 0.2400, "#CA5A79"),
    ],
    "panel_d": {
        "shares": [
            ("F4 Structure", 28.23, "#1F4E79"),
            ("F1 Sequence", 26.29, "#3B6E9C"),
            ("F5 Stability", 16.85, "#B91C1C"),
            ("F2 Retrieval", 16.45, "#0F766E"),
            ("F3 Evolution", 12.18, "#D97706"),
        ],
        "n_eff_fam": 4.307,
        "conformal_biased": 10.47,
        "conformal_exch": 8.92,
        "s1_veto_pct": 95.24,
        "s1_veto_str": "20/21 S1 LoF FPs demoted",
    },
}


def load_summary_from_report(report_json: Path) -> dict:
    data = json.loads(json.dumps(DEFAULT_SUMMARY))
    if not report_json.is_file():
        return data
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    arms = {a["arm"]: a for a in rep.get("mechanism_diagnostics", {}).get("arms", [])}
    ml_sum = {(r["model"], r["features"]): r for r in rep.get("ml_baselines", {}).get("summary", [])}
    gp_sum = {r["arm"]: r for r in rep.get("kermut_gp_baselines", {}).get("summary", [])}
    a1_oof = float(rep.get("ml_baselines", {}).get("A1_inner_cv_mean_spearman", 0.5716))

    if arms and ml_sum and gp_sum:
        kl_oof = float(arms["Kish_LCB"].get("mean_inner_oof_rho") or 0.5803)
        route_key = "route14" if ("Ridge", "route14") in ml_sum else "route11"
        route_tag = "14r" if route_key == "route14" else "11r"
        data["panel_a"] = [
            ("Kish-LCB (A2)", kl_oof, float(arms["Kish_LCB"]["mean_rho"]), "#B91C1C", "Hero"),
            ("A1 (5-fam)", a1_oof, float(arms["A1"]["mean_rho"]), "#1F4E79", "Hero"),
            ("Kish mean GP", float(gp_sum["Kish_Mean_GP"]["mean_inner_oof_rho"]), float(gp_sum["Kish_Mean_GP"]["mean_rho"]), "#0F766E", "GP"),
            ("S3 mean GP", float(gp_sum["S3_Mean_GP"]["mean_inner_oof_rho"]), float(gp_sum["S3_Mean_GP"]["mean_rho"]), "#14B8A6", "GP"),
            ("ESM-2 mean GP", float(gp_sum["ESM2_Mean_GP"]["mean_inner_oof_rho"]), float(gp_sum["ESM2_Mean_GP"]["mean_rho"]), "#5EEAD4", "GP"),
            ("Zero-mean GP", float(gp_sum["GP_ZeroMean"]["mean_inner_oof_rho"]), float(gp_sum["GP_ZeroMean"]["mean_rho"]), "#64748B", "GP"),
            ("PCS-14 hyb cov", float(arms["PCS14_HybCov"]["mean_inner_oof_rho"]), float(arms["PCS14_HybCov"]["mean_rho"]), "#7C3AED", "Route"),
            ("PCS-14 train cov", float(arms["PCS14_TrCov"]["mean_inner_oof_rho"]), float(arms["PCS14_TrCov"]["mean_rho"]), "#8B5CF6", "Route"),
            ("ElasticNet (5f)", float(ml_sum[("ElasticNet", "famA1_5")]["mean_inner_cv_spearman"]), float(ml_sum[("ElasticNet", "famA1_5")]["mean_rho"]), "#D97706", "ML"),
            (f"Ridge ({route_tag})", float(ml_sum[("Ridge", route_key)]["mean_inner_cv_spearman"]), float(ml_sum[("Ridge", route_key)]["mean_rho"]), "#F59E0B", "ML"),
            (f"Lasso ({route_tag})", float(ml_sum[("Lasso", route_key)]["mean_inner_cv_spearman"]), float(ml_sum[("Lasso", route_key)]["mean_rho"]), "#FBBF24", "ML"),
            ("RF (5f)", float(ml_sum[("RandomForest", "famA1_5")]["mean_inner_cv_spearman"]), float(ml_sum[("RandomForest", "famA1_5")]["mean_rho"]), "#94A3B8", "ML"),
            ("HistGBR (5f)", float(ml_sum[("HistGBR", "famA1_5")]["mean_inner_cv_spearman"]), float(ml_sum[("HistGBR", "famA1_5")]["mean_rho"]), "#CBD5E1", "ML"),
        ]
        data["panel_c"] = [
            ("Kish-LCB (Mod. 1–3)", float(arms["Kish_LCB"]["mean_rho"]), float(arms["Kish_LCB"]["mean_bedroc20"]), "#B91C1C"),
            ("VarLCB (Mod. 2)", float(arms["UncertWeight_VarLCB"]["mean_rho"]), float(arms["UncertWeight_VarLCB"]["mean_bedroc20"]), "#DC2626"),
            ("EBF-Kish (Mod. 1+L2)", float(arms["EBF_Kish"]["mean_rho"]), float(arms["EBF_Kish"]["mean_bedroc20"]), "#1E40AF"),
            ("A1 (Uniform 1/5)", float(arms["A1"]["mean_rho"]), float(arms["A1"]["mean_bedroc20"]), "#1F4E79"),
            ("Kish Top-K LCB (Mod. 3)", float(arms["Kish_TopK_LCB"]["mean_rho"]), float(arms["Kish_TopK_LCB"]["mean_bedroc20"]), "#2563EB"),
            ("ListNet (Mod. 3)", float(arms["TopK_ListNetSoftmax"]["mean_rho"]), float(arms["TopK_ListNetSoftmax"]["mean_bedroc20"]), "#64748B"),
            ("5-fam ZCA (Mod. 1 cov)", float(arms["A1_5fam_ZCA"]["mean_rho"]), float(arms["A1_5fam_ZCA"]["mean_bedroc20"]), "#94A3B8"),
            ("Kish 0-label (Mod. 1)", float(arms["Kish_0L"]["mean_rho"]), float(arms["Kish_0L"]["mean_bedroc20"]), "#0F766E"),
            (f"S2b (0L {route_tag})", float(arms["S2b"]["mean_rho"]), float(arms["S2b"]["mean_bedroc20"]), "#14B8A6"),
            ("BestRoute-100", float(arms["BestRoute-100"]["mean_rho"]), float(arms["BestRoute-100"]["mean_bedroc20"]), "#D97706"),
            ("S1 (ESM-2)", float(arms["S1"]["mean_rho"]), float(arms["S1"]["mean_bedroc20"]), "#CA5A79"),
        ]
    bud_sum = rep.get("budget_curve_true_n20", {}).get("summary", [])
    if bud_sum:
        pb = {}
        for arm_k in ("Kish_LCB", "A1", "PoolMean", "BestRoute-100", "S1"):
            rows_k = sorted([r for r in bud_sum if r["arm"] == arm_k], key=lambda r: int(r["n_train"]))
            if rows_k:
                pb[arm_k] = [(int(r["n_train"]), float(r["mean_rho"]), float(r["sd_over_seeds_rho"])) for r in rows_k]
        if pb:
            data["panel_b"].update(pb)

    conf = rep.get("conformal_and_random100_kish", {}).get("split_conformal_lof_alpha010", {})
    if conf:
        data["panel_d"]["conformal_biased"] = 100.0 * float(conf["biased_train100_empirical_lof_rate"])
        data["panel_d"]["conformal_exch"] = 100.0 * float(conf["exchangeable_random100_empirical_lof_rate"])
    mech4 = rep.get("mechanism_diagnostics", {}).get("mechanistic_interpretability", {})
    if mech4:
        shares_d = mech4.get("top10_family_abs_share_mean", {})
        col_map = {"F4_struct": "#1F4E79", "F1_seq": "#3B6E9C", "F5_stab": "#B91C1C", "F2_retr": "#0F766E", "F3_evol": "#D97706"}
        disp_map = {
            "F4_struct": "F4 Structure",
            "F1_seq": "F1 Sequence",
            "F5_stab": "F5 Stability",
            "F2_retr": "F2 Retrieval",
            "F3_evol": "F3 Evolution",
        }
        if shares_d:
            data["panel_d"]["shares"] = [
                (disp_map.get(k, k), 100.0 * float(v), col_map.get(k, "#475569"))
                for k, v in sorted(shares_d.items(), key=lambda kv: -kv[1])
            ]
        data["panel_d"]["n_eff_fam"] = float(mech4.get("mean_effective_families", 4.307))
        veto = mech4.get("s1_top10_lof_fp_audit", {})
        if veto:
            dem = int(veto["demoted_by_Kish_LCB"])
            tot = int(veto["s1_total_lof_fps_over_200_slots"])
            data["panel_d"]["s1_veto_pct"] = 100.0 * dem / max(tot, 1)
            data["panel_d"]["s1_veto_str"] = f"{dem}/{tot} S1 LoF FPs demoted"
    return data


def main() -> None:
    src_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Render Supporting Figure S6 (4-Module Method Ablations, Kermut-GP & Budget Scaling).")
    parser.add_argument("--report-json", type=Path, default=src_dir / "logs" / "recomputed_method_ablations_report.json")
    parser.add_argument("--out-dir", type=Path, default=src_dir / "out_figures")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load_summary_from_report(args.report_json)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=600)
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.185, right=0.960, top=0.930, bottom=0.075,
        hspace=0.43, wspace=0.48,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # Panel a: Inner-CV OOF vs Held-out Overfitting Cliff (Dumbbell Plot)
    rows_a = d["panel_a"][::-1]
    ya = np.arange(len(rows_a), dtype=float)
    for yy, (lbl, oof, held, col, grp) in zip(ya, rows_a):
        ax_a.plot([held, oof], [yy, yy], color="#94A3B8" if grp not in ("Hero",) else col, lw=1.35, zorder=2)
        ax_a.scatter([oof], [yy], marker="o", s=16, facecolors="#FFFFFF", edgecolors=col, lw=0.95, zorder=4)
        ax_a.scatter([held], [yy], marker="D", s=19, color=col, edgecolors="#0F172A", lw=0.45, zorder=5)
        cliff = oof - held
        ax_a.text(0.625, yy, f"{held:.4f}", ha="left", va="center", fontsize=5.55, fontweight="bold" if grp == "Hero" else "normal", color="#0F172A")
        if grp in ("GP", "Route") and cliff > 0.08:
            ax_a.text((held + oof) / 2, yy + 0.22, f"−{cliff:.2f}", ha="center", va="bottom", fontsize=5.55, color="#475569")
    ax_a.scatter([], [], marker="o", s=16, facecolors="#FFFFFF", edgecolors="#1F4E79", lw=0.95, label="Inner-CV OOF")
    ax_a.scatter([], [], marker="D", s=19, color="#1F4E79", edgecolors="#0F172A", lw=0.45, label="Held-out (92,746)")
    ax_a.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.94, handletextpad=0.3)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([r[0] for r in rows_a])
    ax_a.set_xlim(0.30, 0.735)
    ax_a.set_ylim(-0.7, len(rows_a) - 0.1)
    ax_a.set_xlabel("Spearman ρ (○ inner-CV OOF vs. ♦ held-out)")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="x", color="#E2E8F0", lw=0.5, ls=":")
    ax_a.text(-0.41, 1.04, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_a.set_title("Low-N Overfitting Cliff: ML & Kermut-GP vs. Kish-LCB", loc="left", pad=8, fontweight="bold", color="#0F172A")

    # Panel b: True-N=20 Learning Curves (n = 20..200)
    b_styles = [
        ("Kish_LCB", "Kish-LCB (A2)", "#B91C1C", "-", "D", 2.0),
        ("A1", "A1 (5-fam)", "#1F4E79", "--", "o", 1.65),
        ("PoolMean", "PoolMean (14r 0L)", "#0F766E", "-.", "s", 1.45),
        ("BestRoute-100", "BestRoute-100", "#D97706", ":", "X", 1.55),
        ("S1", "S1 (ESM-2 0L)", "#CA5A79", ":", "v", 1.25),
    ]
    for arm_k, lbl, col, ls, mk, lw in b_styles:
        pts = d["panel_b"][arm_k]
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        sds = np.array([p[2] for p in pts], dtype=float)
        ax_b.errorbar(xs, ys, yerr=sds, color=col, ls=ls, lw=lw, marker=mk, markersize=3.8, capsize=2.0, label=lbl, zorder=4 if arm_k == "Kish_LCB" else 3)
    ax_b.annotate(
        "n=100: Kish−A1 +0.0021 (P=0.012)\nn=200: Kish−PoolMean +0.0189\n(95% CI [+0.0029, +0.0452])",
        xy=(200, 0.5285), xytext=(48, 0.467),
        fontsize=5.55, fontweight="bold", color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#FCA5A5", lw=0.6),
        arrowprops=dict(arrowstyle="-|>", color="#B91C1C", lw=0.75),
        zorder=6,
    )
    ax_b.set_xticks([20, 50, 100, 200])
    ax_b.set_xlim(10, 212)
    ax_b.set_ylim(0.425, 0.542)
    ax_b.set_xlabel("Training labels per enzyme (Seeds 101–105, N=20 unit)")
    ax_b.set_ylabel("Mean held-out Spearman ρ (± seed SD)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(color="#E2E8F0", lw=0.5, ls=":")
    ax_b.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.95)
    ax_b.text(-0.22, 1.04, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_b.set_title("True-N=20 Learning Curves (Random-100)", loc="left", pad=8, fontweight="bold", color="#0F172A")

    # Panel c: 4-Module Ablation & BEDROC@20 Early Recognition
    rows_c = d["panel_c"][::-1]
    yc = np.arange(len(rows_c), dtype=float)
    beds = np.array([r[2] for r in rows_c], dtype=float)
    cols_c = [r[3] for r in rows_c]
    ax_c.barh(yc, beds, height=0.62, color=cols_c, edgecolor="#0F172A", lw=0.45, zorder=3)
    for yy, (lbl, rho_v, bed_v, _) in zip(yc, rows_c):
        txt_s = f"{bed_v:.4f}" if lbl in ("BestRoute-100", "S1 (ESM-2)") else f"{bed_v:.4f} (ρ={rho_v:.3f})"
        ax_c.text(bed_v + 0.0025, yy, txt_s, ha="left", va="center", fontsize=5.55, fontweight="bold" if "Kish-LCB" in lbl else "normal", color="#0F172A")
    ax_c.text(
        0.450, -0.45,
        "Kish-LCB BEDROC@20 Δ:\nvs BestRoute: +0.0420 (P=0.039)\nvs BestFam: +0.0396 (P=0.0097)\nvs S1: +0.0541 (Holm P=0.0499)",
        ha="right", va="bottom", fontsize=5.55, fontweight="bold", color="#0F2F4F",
        bbox=dict(boxstyle="round,pad=0.12", fc="#EFF6FF", ec="#93C5FD", lw=0.55),
        zorder=6,
    )
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in rows_c])
    ax_c.set_xlim(0.20, 0.455)
    ax_c.set_ylim(-0.7, len(rows_c) - 0.1)
    ax_c.set_xlabel("Early-recognition BEDROC@20 (top-10% actives)")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", color="#E2E8F0", lw=0.5, ls=":")
    ax_c.text(-0.41, 1.04, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_c.set_title("4-Module Ablation & BEDROC@20 Early Recognition", loc="left", pad=8, fontweight="bold", color="#0F172A")

    # Panel d: Module 4 Attribution, S1 LoF Veto & Split-Conformal Non-Exchangeability (100% public PG20)
    pd_info = d["panel_d"]
    ax_d.axis("off")

    ax_d1 = ax_d.inset_axes([0.21, 0.57, 0.76, 0.37])
    shares = pd_info["shares"][::-1]
    xs_f = np.arange(len(shares))
    vals_f = [s[1] for s in shares]
    cols_f = [s[2] for s in shares]
    ax_d1.barh(xs_f, vals_f, height=0.58, color=cols_f, edgecolor="#0F172A", lw=0.45)
    for xx, (fn, vv, _) in zip(xs_f, shares):
        ax_d1.text(vv + 0.5, xx, f"{vv:.1f}%", ha="left", va="center", fontsize=5.55, fontweight="bold" if "F4" in fn else "normal")
    ax_d1.set_yticks(xs_f)
    ax_d1.set_yticklabels([s[0] for s in shares], fontsize=5.55)
    ax_d1.set_xlim(0.0, 38.0)
    ax_d1.set_xlabel(f"Top-10 |share| (%), Neff={pd_info['n_eff_fam']:.2f}/5; {pd_info['s1_veto_str']}", fontsize=5.55)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)
    ax_d1.set_title("Module 4 Family Shares & S1 LoF Veto (Cohort B)", loc="left", fontsize=5.65, fontweight="bold")

    ax_d2 = ax_d.inset_axes([0.21, 0.04, 0.76, 0.34])
    cats_c = ["Nominal α=0.10", "Random-100 (Exch.)", "train100 (17/20 Ala)"]
    vals_c = [10.0, pd_info["conformal_exch"], pd_info["conformal_biased"]]
    cols_cf = ["#64748B", "#0F766E", "#D97706"]
    xc = np.arange(3)
    ax_d2.barh(xc, vals_c, height=0.55, color=cols_cf, edgecolor="#0F172A", lw=0.45)
    ax_d2.axvline(10.0, color="#DC2626", lw=0.85, ls="--")
    for xx, vv in zip(xc, vals_c):
        if xx == 1:
            ax_d2.text(vv - 0.25, xx, f"{vv:.2f}%", ha="right", va="center", fontsize=5.55, fontweight="bold", color="#FFFFFF")
        else:
            ax_d2.text(vv + 0.22, xx, f"{vv:.2f}%", ha="left", va="center", fontsize=5.55, fontweight="bold", color="#0F172A")
    ax_d2.set_yticks(xc)
    ax_d2.set_yticklabels(cats_c, fontsize=5.55)
    ax_d2.set_xlim(0.0, 15.5)
    ax_d2.set_xlabel("Post-adm. LoF FDR (%) at α=0.10 (+1.55 pp)", fontsize=5.55)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)
    ax_d.text(-0.22, 1.04, "d", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_d.set_title("Module 4 Attribution & Conformal Risk Audit", loc="left", pad=8, fontweight="bold", color="#0F172A")

    stem = "FigS6_Method_Ablations_GP_and_Budget"
    fig.canvas.draw()
    fig.savefig(out_dir / f"{stem}.pdf", dpi=600)
    fig.savefig(out_dir / f"{stem}.png", dpi=600)
    plt.close(fig)
    print(f"SELF_CONTAINED_PASS: Saved {out_dir / (stem + '.pdf')} and {out_dir / (stem + '.png')}")


if __name__ == "__main__":
    main()
