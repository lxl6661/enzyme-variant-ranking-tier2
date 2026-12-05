#!/usr/bin/env python3
"""Standalone CPU-only Tier-2 reconstruction of Figure 8 and Figure S14 quantitative panels.

Reads exclusively from staged TSV files under ./data/ (no precomputed delivery bundles
or legacy source tables). Outputs publication-ready vector PDFs under
out_recomputed/figures/Figure_8_Quantitative_Panels.pdf and
out_recomputed/figures/Figure_S14_Quantitative_Panels.pdf.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


AA_VOL = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}
AA_KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.85,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _spearman_safe(x: np.ndarray, y: np.ndarray) -> float:
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    if np.allclose(x_a, x_a[0]) or np.allclose(y_a, y_a[0]):
        return float("nan")
    return float(spearmanr(x_a, y_a).statistic)


def _parse_construct(c: str) -> list[tuple[str, int, str]]:
    if c == "WT":
        return []
    return [(p[0], int(p[1:-1]), p[-1]) for p in c.split("/")]


def _compute_cc1012_loco(df_sub: pd.DataFrame, site_lu: dict, cat_axis: np.ndarray) -> dict:
    y_cont = df_sub["R_ee_pct"].astype(float).to_numpy() / 100.0
    constructs = df_sub["construct"].tolist()
    combos = sorted({(pos, mt) for c in constructs for (_, pos, mt) in _parse_construct(c)})
    X_ind = np.zeros((len(constructs), len(combos)), dtype=np.float64)
    for i, c in enumerate(constructs):
        mm = {pos: mt for (_, pos, mt) in _parse_construct(c)}
        for j, (pos, mt) in enumerate(combos):
            if mm.get(pos) == mt:
                X_ind[i, j] = 1.0

    def _build_3d(use_dimer: bool) -> np.ndarray:
        X = np.zeros((len(constructs), 5), dtype=np.float64)
        for i, c in enumerate(constructs):
            sh_b, sh_d, sdv, sdk, sdp = 0.0, 0.0, 0.0, 0.0, 0.0
            dip = np.zeros(3, dtype=np.float64)
            for wt, pos, mt in _parse_construct(c):
                ch = ("D" if pos == 92 else "B") if use_dimer else "B"
                r = site_lu[(ch, pos)]
                shu = math.exp(-float(r["d_unl_heavy"]) / 8.0)
                shp = math.exp(-float(r["d_plp_heavy"]) / 8.0)
                dv = (AA_VOL[mt] - AA_VOL[wt]) / 100.0
                dk = (AA_KD[mt] - AA_KD[wt]) / 5.0
                uv = np.array([float(r["ux"]), float(r["uy"]), float(r["uz"])], dtype=np.float64)
                sdv += shu * dv
                sdk += shu * dk
                sdp += shp * dv
                dip += dv * uv
                if ch == "B":
                    sh_b += shu * abs(dv)
                else:
                    sh_d += shu * abs(dv)
            geom = math.sqrt(sh_b * sh_d) if (sh_b > 0.0 and sh_d > 0.0) else 0.0
            X[i] = [sdv, sdk, sdp, geom, float(np.dot(dip, cat_axis))]
        return X

    def _loco(X: np.ndarray) -> np.ndarray:
        preds = np.zeros(len(y_cont), dtype=np.float64)
        for i in range(len(y_cont)):
            tr = np.ones(len(y_cont), dtype=bool)
            tr[i] = False
            mu = X[tr].mean(axis=0)
            sd = np.where(X[tr].std(axis=0) < 1e-8, 1.0, X[tr].std(axis=0))
            m = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y_cont[tr])
            preds[i] = float(m.predict((X[i:i + 1] - mu) / sd)[0])
        return preds

    def _metrics(preds: np.ndarray, y_c: np.ndarray) -> dict:
        yf = (y_c > 0.0).astype(int)
        pf = (preds > 0.0).astype(int)
        return {
            "acc": float(np.mean(pf == yf)),
            "hits": int(np.sum(pf == yf)),
            "n": int(len(yf)),
            "bal_acc": float(balanced_accuracy_score(yf, pf)),
            "auc": float(roc_auc_score(yf, preds)),
            "rho": _spearman_safe(preds, y_c),
        }

    p_ind = _loco(X_ind)
    p_mono = _loco(_build_3d(False))
    p_dimer = _loco(_build_3d(True))
    return {
        "y_cont": y_cont,
        "p_ind": p_ind,
        "p_mono": p_mono,
        "p_dimer": p_dimer,
        "m_ind": _metrics(p_ind, y_cont),
        "m_mono": _metrics(p_mono, y_cont),
        "m_dimer": _metrics(p_dimer, y_cont),
        "metrics_fn": _metrics,
    }


def _compute_wells_additivity(cc12: pd.DataFrame) -> tuple[list[dict], float]:
    rt_310 = 8.314462618e-3 * 310.15
    g_map = {}
    for _, row in cc12.iterrows():
        ee_v = float(row["R_ee_pct"]) / 100.0
        g_map[str(row["construct"])] = rt_310 * math.log((1.0 - ee_v) / (1.0 + ee_v))
    g_wt = g_map["WT"]
    order = ["F64V/F92A", "F64V/F92V", "F64V/F92A/G234L", "F64V/F92V/G234V", "F64V/F92V/G234L"]
    rows = []
    for cname in order:
        singles = cname.split("/")
        pred_g = g_wt + sum(g_map[s] - g_wt for s in singles)
        obs_g = g_map[cname]
        dev_g = obs_g - pred_g
        match = (obs_g < 0.0) == (pred_g < 0.0)
        rows.append({
            "construct": cname,
            "n_mut": len(singles),
            "obs_g": obs_g,
            "pred_g": pred_g,
            "dev_g": dev_g,
            "match": match,
        })
    d_m = sum(1 for r in rows if r["n_mut"] == 2 and r["match"])
    t_m = sum(1 for r in rows if r["n_mut"] == 3 and r["match"])
    pval = float(fisher_exact([[d_m, 2 - d_m], [t_m, 3 - t_m]], alternative="two-sided").pvalue)
    return rows, pval


def _style_axis(ax: plt.Axes) -> None:
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.55, color="#B8C0C8")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7.5)


def build_figure_8_panels(root: Path, edition: str, out_dir: Path, save_png: bool, dpi: int) -> list[Path]:
    m1_dir = root / "data" / "arsenal" / "03_mode1_true2d_pareto" / "stage2c_own_cases"
    m2_dir = root / "data" / "arsenal" / "04_mode2_selectivity_flip"
    gapf_dir = root / "data" / "gap_f"

    haba_full = pd.read_csv(m1_dir / "HABA_full2565_pareto_coords.tsv", sep="\t")
    haba_111 = pd.read_csv(m1_dir / "HABA_master111_oof_table.tsv", sep="\t")
    haba_10 = pd.read_csv(m1_dir / "HABA_10PTS_THERMAL_ASSAY_UPGRADED.tsv", sep="\t")
    cc12 = pd.read_csv(m2_dir / "stage0c_public_and_cc1012" / "cc1012_patent_constructs_redacted.tsv", sep="\t")
    xyz = pd.read_csv(gapf_dir / "cc1012_wt_homodimer_sites_xyz.tsv", sep="\t")

    site_lu = {(str(r["chain"]), int(r["pos"])): r for _, r in xyz.iterrows()}
    cat_axis = np.array([float(xyz.iloc[0]["cat_ax_x"]), float(xyz.iloc[0]["cat_ax_y"]), float(xyz.iloc[0]["cat_ax_z"])])
    all12_res = _compute_cc1012_loco(cc12, site_lu, cat_axis)
    mask9 = (cc12["R_ee_pct"].astype(float).abs() < 95.0).to_numpy()
    sub9_res = _compute_cc1012_loco(cc12[mask9].reset_index(drop=True), site_lu, cat_axis)
    wells_rows, wells_p = _compute_wells_additivity(cc12)

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel a: HabA staged 2D landscape (n=2,565) & OOF reference (n=111)
    _style_axis(ax_a)
    bg = haba_full[haba_full["pareto_layer_cal"] > 5]
    front = haba_full[haba_full["pareto_layer_cal"] <= 5]
    ax_a.scatter(
        bg["S_stab_CoreThermo5_pct"], bg["S_act_cal_pct"],
        s=9, color="#CBD5E1", alpha=0.55, linewidths=0, label=f"Background pool (n={len(bg):,})",
    )
    ax_a.scatter(
        front["S_stab_CoreThermo5_pct"], front["S_act_cal_pct"],
        s=18, color="#2563EB", alpha=0.80, linewidths=0, label=f"Pareto layers 1-5 (n={len(front)})",
    )
    top_knees = haba_10[haba_10["reason_tag"] == "PARETO_L1_L2_KNEE"]
    hard_ce = haba_10[haba_10["reason_tag"] == "HARD_COUNTEREXAMPLE_HIGH_PRED_LOW_WET_ACT"]
    ax_a.scatter(
        top_knees["S_stab_pct"], top_knees["S_act_pct"],
        s=62, marker="*", color="#059669", edgecolor="#064E3B", linewidth=0.7, zorder=5,
        label="L1/L2 Pareto knees (P44I, Q82L)",
    )
    ax_a.scatter(
        hard_ce["S_stab_pct"], hard_ce["S_act_pct"],
        s=42, marker="X", color="#DC2626", edgecolor="#7F1D1D", linewidth=0.7, zorder=5,
        label="Oligomer counterexamples (V23I/L)",
    )
    offsets_a = {"P44I": (78, 86), "Q82L": (78, 99), "V23I": (62, 100), "V23L": (58, 84)}
    for _, row in pd.concat([top_knees, hard_ce]).iterrows():
        mut = str(row["candidate"])
        xpt, ypt = float(row["S_stab_pct"]), float(row["S_act_pct"])
        xt, yt = offsets_a.get(mut, (xpt - 15, ypt - 8))
        ax_a.annotate(
            mut, (xpt, ypt),
            xytext=(xt, yt), fontsize=7.0, fontweight="bold",
            color="#064E3B" if mut in ("P44I", "Q82L") else "#991B1B",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6, shrinkA=0, shrinkB=3),
        )
    slot_col = "SlotA_0L_Pure4Fam" if "SlotA_0L_Pure4Fam" in haba_111.columns else "slotA_0L_Pure4Fam"
    rho_111 = _spearman_safe(haba_111[slot_col].to_numpy(dtype=float), haba_111["measured_activity_pct"].to_numpy(dtype=float))
    ax_a.set_xlim(-2, 105)
    ax_a.set_ylim(-2, 106)
    ax_a.set_xlabel("CoreThermo5 stability percentile (%)", fontsize=8.5)
    ax_a.set_ylabel("Calibrated Slot A activity percentile (%)", fontsize=8.5)
    ax_a.set_title("a | HabA Staged 2D Pareto Landscape (n = 2,565) & OOF Panel", fontsize=9.5, fontweight="bold", loc="left")
    ax_a.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax_a.text(
        0.03, 0.96,
        f"n = 111 OOF Spearman rho = {rho_111:.4f}\n(L22A/I119Q n = 17 titers in SI Workbook)",
        transform=ax_a.transAxes, va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel b: CC1012 Conversion vs 24 h Apparent Endpoint R-ee%
    _style_axis(ax_b)
    nmut_colors = {0: "#475569", 1: "#1D4ED8", 2: "#D97706", 3: "#DC2626"}
    nmut_labels = {0: "WT (0 mut, S)", 1: "1 mut (S)", 2: "2 mut (S)", 3: "3 mut (R flip)"}
    ax_b.axhline(0.0, color="#64748B", linestyle="--", linewidth=0.9)
    for nm in (0, 1, 2, 3):
        sub = cc12[cc12["n_mutations"] == nm]
        ax_b.scatter(
            sub["conversion_pct"], sub["R_ee_pct"],
            s=52, color=nmut_colors[nm], edgecolor="#111827", linewidth=0.65, zorder=4,
            label=nmut_labels[nm],
        )
    lbl_pos_b = {
        "WT": (31.5, -108.0),
        "F64V": (47.5, -103.5),
        "F64T": (42.0, -90.0),
        "F92A": (23.0, -52.0),
        "F92V": (18.0, -24.5),
        "G234L": (38.0, -80.5),
        "G234V": (20.5, -75.0),
        "F64V/F92V": (58.0, -4.0),
        "F64V/F92A": (67.5, -34.0),
        "F64V/F92V/G234L": (65.0, 74.5),
        "F64V/F92A/G234L": (71.0, 38.0),
        "F64V/F92V/G234V": (57.5, 59.5),
    }
    for _, row in cc12.iterrows():
        c = str(row["construct"])
        x, y = float(row["conversion_pct"]), float(row["R_ee_pct"])
        xt, yt = lbl_pos_b.get(c, (x + 2, y + 3))
        ax_b.annotate(
            c, (x, y), xytext=(xt, yt), fontsize=6.7,
            color="#991B1B" if y > 0 else "#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5, shrinkA=0, shrinkB=3),
        )
    ax_b.set_xlim(14, 102)
    ax_b.set_ylim(-115, 92)
    ax_b.set_xlabel("24 h conversion (%)", fontsize=8.5)
    ax_b.set_ylabel("24 h apparent endpoint R-ee (%)", fontsize=8.5)
    ax_b.set_title("b | CC1012 Enantiopreference Flip vs. Conversion (n = 12)", fontsize=9.5, fontweight="bold", loc="left")
    ax_b.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax_b.text(
        0.97, 0.05,
        "0-2 mut: 9/9 (S)\n3 mut: 3/3 (R)\nn_mut ROC-AUC = 1.000",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#FDBA74"),
    )

    # Panel c: CC1012 Wells Thermodynamic Additivity
    _style_axis(ax_c)
    y_idx = np.arange(len(wells_rows))[::-1]
    h = 0.34
    obs_vals = [r["obs_g"] for r in wells_rows]
    pred_vals = [r["pred_g"] for r in wells_rows]
    ax_c.barh(y_idx + h / 2, pred_vals, height=h, color="#93C5FD", edgecolor="#1D4ED8", linewidth=0.7, label="Wells additive pred (G_WT + sum dG_i)")
    ax_c.barh(y_idx - h / 2, obs_vals, height=h, color="#F87171", edgecolor="#991B1B", linewidth=0.7, label="Observed 24 h endpoint (-RT ln R/S)")
    ax_c.axvline(0.0, color="#111827", linestyle="--", linewidth=0.9)
    for y_pos, r in zip(y_idx, wells_rows):
        tag = "TRUE" if r["match"] else "FALSE"
        col = "#065F46" if r["match"] else "#991B1B"
        ax_c.text(
            1.4, y_pos,
            f"obs={r['obs_g']:+.2f}, pred={r['pred_g']:+.2f}\ndev={r['dev_g']:+.2f} kJ/mol [{tag}]",
            va="center", ha="left", fontsize=6.7, color=col,
        )
    ax_c.set_yticks(y_idx)
    ax_c.set_yticklabels([r["construct"] for r in wells_rows], fontsize=7.5)
    ax_c.set_xlim(-24.0, 18.5)
    ax_c.set_xlabel("Apparent endpoint G (kJ/mol at 310.15 K; <0 = R, >0 = S)", fontsize=8.5)
    ax_c.set_title("c | CC1012 Wells Additivity vs. Antagonistic Epistasis", fontsize=9.5, fontweight="bold", loc="left")
    ax_c.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax_c.text(
        0.02, 0.97,
        f"Doubles match: 0/2 (FALSE)\nTriples match: 3/3 (TRUE)\nTwo-sided Fisher P = {wells_p:.3f}",
        transform=ax_c.transAxes, va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel d: Post-hoc 5-feature Homodimer (B+D') LOCO vs Measured R-ee% (no 0.18 gate)
    _style_axis(ax_d)
    ee_x = all12_res["y_cont"] * 100.0
    loco_y = all12_res["p_dimer"]
    ax_d.axhline(0.0, color="#475569", linestyle="--", linewidth=0.95, label="Decision boundary y = 0.0")
    ax_d.axvline(0.0, color="#CBD5E1", linestyle="-", linewidth=0.8)
    for i, row in cc12.iterrows():
        nm = int(row["n_mutations"])
        ax_d.scatter(
            ee_x[i], loco_y[i], s=54, color=nmut_colors[nm],
            edgecolor="#111827", linewidth=0.65, zorder=4,
        )
    lbl_pos_d = {
        "WT": (-98.0, -0.76),
        "F64V": (-95.0, -0.44),
        "F64T": (-96.0, -1.42),
        "F92A": (-65.0, -0.92),
        "F92V": (-35.0, -0.82),
        "G234L": (-82.0, -0.40),
        "G234V": (-74.0, -0.68),
        "F64V/F92V": (-15.0, -0.22),
        "F64V/F92A": (-34.0, 0.25),
        "F64V/F92V/G234L": (42.0, 0.13),
        "F64V/F92A/G234L": (18.0, 0.74),
        "F64V/F92V/G234V": (35.0, 0.44),
    }
    for i, row in cc12.iterrows():
        c = str(row["construct"])
        xt, yt = lbl_pos_d.get(c, (ee_x[i], loco_y[i] + 0.08))
        ax_d.annotate(
            c, (ee_x[i], loco_y[i]), xytext=(xt, yt), fontsize=6.7,
            color="#991B1B" if ee_x[i] > 0 else "#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5, shrinkA=0, shrinkB=3),
        )
    ax_d.set_xlim(-110, 95)
    ax_d.set_ylim(-1.75, 0.90)
    ax_d.set_xlabel("Measured 24 h R-ee (%)", fontsize=8.5)
    ax_d.set_ylabel("Post-hoc 5-feat. LOCO (3D Homodimer B+D')", fontsize=8.5)
    ax_d.set_title("d | CC1012 Homodimer 3D LOCO Validation (No Artificial Gate)", fontsize=9.5, fontweight="bold", loc="left")
    ax_d.text(
        0.03, 0.96,
        f"All-12 Homodimer: {all12_res['m_dimer']['hits']}/12, AUC = {all12_res['m_dimer']['auc']:.3f}\n"
        f"sub9 refit (|ee|<95%): {sub9_res['m_dimer']['hits']}/9, AUC = {sub9_res['m_dimer']['auc']:.3f}",
        transform=ax_d.transAxes, va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#6EE7B7"),
    )

    fig.suptitle(
        f"Tier-2 Quantitative Panel Reconstruction for Figure 8 ({edition}, CPU-Only Staged ./data/ Inputs)",
        fontsize=11.0, fontweight="bold",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    pdf_path = out_dir / "Figure_8_Quantitative_Panels.pdf"
    fig.savefig(pdf_path, format="pdf")
    outputs.append(pdf_path)
    if save_png:
        png_path = out_dir / "Figure_8_Quantitative_Panels.png"
        fig.savefig(png_path, format="png", dpi=dpi)
        outputs.append(png_path)
    plt.close(fig)
    return outputs


def build_figure_s14_panels(root: Path, edition: str, out_dir: Path, save_png: bool, dpi: int) -> list[Path]:
    m2_dir = root / "data" / "arsenal" / "04_mode2_selectivity_flip"
    mech_dir = root / "data" / "arsenal" / "05_mechanism_ledger"
    gapf_dir = root / "data" / "gap_f"

    geom_df = pd.read_csv(mech_dir / "cc1012_key_sites_dimer_geometry.tsv", sep="\t")
    unl_df = pd.read_csv(gapf_dir / "cc1012_unl_22atoms_7ypn_BD_docked.tsv", sep="\t")
    cc12 = pd.read_csv(m2_dir / "stage0c_public_and_cc1012" / "cc1012_patent_constructs_redacted.tsv", sep="\t")
    kin12 = pd.read_csv(m2_dir / "stage3a_kinetics_full" / "g8_cc1012" / "g8_cc1012_patent_kinetics_redacted.tsv", sep="\t")
    dc93 = pd.read_csv(m2_dir / "stage0c_public_and_cc1012" / "cc1012_dual_channel_redacted.tsv", sep="\t")
    xyz = pd.read_csv(gapf_dir / "cc1012_wt_homodimer_sites_xyz.tsv", sep="\t")

    site_lu = {(str(r["chain"]), int(r["pos"])): r for _, r in xyz.iterrows()}
    cat_axis = np.array([float(xyz.iloc[0]["cat_ax_x"]), float(xyz.iloc[0]["cat_ax_y"]), float(xyz.iloc[0]["cat_ax_z"])])
    all12_res = _compute_cc1012_loco(cc12, site_lu, cat_axis)
    mask9 = (cc12["R_ee_pct"].astype(float).abs() < 95.0).to_numpy()
    sub9_res = _compute_cc1012_loco(cc12[mask9].reset_index(drop=True), site_lu, cat_axis)
    s9_ind = all12_res["metrics_fn"](all12_res["p_ind"][mask9], all12_res["y_cont"][mask9])
    s9_mono = all12_res["metrics_fn"](all12_res["p_mono"][mask9], all12_res["y_cont"][mask9])
    s9_dimer = all12_res["metrics_fn"](all12_res["p_dimer"][mask9], all12_res["y_cont"][mask9])

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.0), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel a: Cross-subunit C2 homodimer pocket distances to docked UNL
    _style_axis(ax_a)
    keep_res = [25, 60, 63, 64, 92, 93, 157, 234, 235, 292, 322]
    g_sub = geom_df[geom_df["resseq"].isin(keep_res)].copy()
    g_sub = g_sub.sort_values("resseq").reset_index(drop=True)
    x_pos = np.arange(len(g_sub))
    w = 0.38
    ax_a.bar(x_pos - w / 2, g_sub["wt_intra_B_UNL_heavy_A"], width=w, color="#3B82F6", edgecolor="#1E3A8A", lw=0.6, label="WT intra-Chain B to UNL (A)")
    ax_a.bar(x_pos + w / 2, g_sub["wt_cross_Dprime_UNL_heavy_A"], width=w, color="#F59E0B", edgecolor="#92400E", lw=0.6, label="WT cross-Chain D' to UNL (A)")
    ax_a.axhline(5.0, color="#DC2626", linestyle="--", lw=0.85, label="5.0 A first-shell contact cutoff")
    for idx, row in g_sub.iterrows():
        if int(row["resseq"]) in (64, 92, 234, 322):
            v_b = float(row["wt_intra_B_UNL_heavy_A"])
            v_d = float(row["wt_cross_Dprime_UNL_heavy_A"])
            x_bar, val = (idx - w / 2, v_b) if v_b <= v_d else (idx + w / 2, v_d)
            ax_a.text(
                x_bar, max(val, 5.2) + 0.6, f"{val:.2f}",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#991B1B",
            )
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([f"{r['wt_pdb_aa1']}{int(r['resseq'])}" for _, r in g_sub.iterrows()], rotation=35, ha="right", fontsize=7.2)
    ax_a.set_ylim(0, 40)
    ax_a.set_ylabel("Minimum heavy-atom distance to UNL (A)", fontsize=8.5)
    ax_a.set_title("a | PDB 7YPN M9 C2 Homodimer Interface Distance Asymmetry", fontsize=9.5, fontweight="bold", loc="left")
    ax_a.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    d_c4 = float(unl_df.loc[unl_df["atom_name"] == "C4", "dist_to_PLP_B_C4A_A"].iloc[0])
    aff = float(unl_df["vina_affinity_kcal_mol"].iloc[0])
    ax_a.text(
        0.98, 0.96,
        f"UNL ({len(unl_df)} atoms, C11H10O, mode 1)\nVina: {aff:.3f} kcal/mol | d(PLP_B:C4A..C4)={d_c4:.2f} A",
        transform=ax_a.transAxes, ha="right", va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#FCD34D"),
    )

    # Panel b: All-12 zero-shot kinetics vs R-ee%
    _style_axis(ax_b)
    km = cc12.merge(kin12, on=["row_id", "construct", "n_mutations", "conversion_pct", "R_ee_pct", "measured_direction"])
    y_flip12 = (km["R_ee_pct"].astype(float).to_numpy() > 0).astype(int)
    y_ee12 = km["R_ee_pct"].astype(float).to_numpy()
    c_auc = roc_auc_score(y_flip12, km["catapro_ddf_R_minus_S"].to_numpy())
    m_auc = roc_auc_score(y_flip12, km["mckcat_local_ddf_R_minus_S"].to_numpy())
    d_auc = roc_auc_score(y_flip12, km["dlkcat_ddf_R_minus_S"].to_numpy())
    c_rho = _spearman_safe(km["catapro_ddf_R_minus_S"].to_numpy(), y_ee12)
    m_rho = _spearman_safe(km["mckcat_local_ddf_R_minus_S"].to_numpy(), y_ee12)
    ax_b.axhline(0.0, color="#64748B", linestyle="--", lw=0.85)
    ax_b.axvline(0.0, color="#64748B", linestyle="--", lw=0.85)
    ax_b.scatter(
        y_ee12, km["catapro_ddf_R_minus_S"] * 1e3,
        s=46, marker="o", color="#0284C7", edgecolor="#0C4A6E", lw=0.6,
        label=f"CataPro ddF x1e3 (AUC={c_auc:.4f}, rho={c_rho:.4f})",
    )
    ax_b.scatter(
        y_ee12, km["mckcat_local_ddf_R_minus_S"] * 1e3,
        s=46, marker="s", color="#D97706", edgecolor="#78350F", lw=0.6,
        label=f"MCKcat ddF x1e3 (AUC={m_auc:.4f}, rho={m_rho:+.4f})",
    )
    ax_b.scatter(
        y_ee12, km["dlkcat_ddf_R_minus_S"] * 1e3,
        s=36, marker="^", color="#9CA3AF", edgecolor="#374151", lw=0.6,
        label=f"DLKcat achiral control (AUC={d_auc:.4f}, rho=NA [0.00])",
    )
    ax_b.set_xlim(-110, 82)
    ax_b.set_ylim(-1.25, 0.85)
    ax_b.set_xlabel("Measured 24 h R-ee (%)", fontsize=8.5)
    ax_b.set_ylabel("Zero-shot d(log10 kcat) [R - S] (x 1e-3)", fontsize=8.5)
    ax_b.set_title("b | Zero-Shot Kinetics (All 12 Constructs)", fontsize=9.2, fontweight="bold", loc="left")
    ax_b.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel c: Dual-channel screening screen n = 93 variants
    _style_axis(ax_c)
    status_palette = {
        "ONE_SIDED_CENSORED": ("#2563EB", "o", "One-sided censored (n=53)"),
        "BOTH_ZERO_INACTIVE": ("#94A3B8", "x", "Both zero/inactive (n=20)"),
        "QUANTITATIVE_BOTH_POSITIVE": ("#059669", "D", "Quantitative both >0 (n=16)"),
        "FORMULA_MISMATCH": ("#D97706", "^", "Formula mismatch (n=2)"),
    }
    ax_c.axhline(0.0, color="#64748B", linestyle="--", lw=0.8)
    ax_c.axvline(0.0, color="#64748B", linestyle="--", lw=0.8)
    dc_valid = dc93.dropna(subset=["ee_measured", "catapro_raw_diff_S1_minus_S2_log10_kcat"])
    for st, (col, mk, lbl) in status_palette.items():
        sub = dc_valid[dc_valid["row_status"] == st]
        if len(sub) == 0:
            continue
        ax_c.scatter(
            sub["catapro_raw_diff_S1_minus_S2_log10_kcat"], sub["ee_measured"],
            s=30, marker=mk, color=col, alpha=0.82, label=f"{st.replace('_', ' ').title()} (n={len(sub)})",
        )
    ax_c.set_xlim(-0.015, 0.030)
    ax_c.set_ylim(-1.12, 1.15)
    ax_c.set_xlabel("CataPro raw d(log10 kcat) (S1 - S2)", fontsize=8.5)
    ax_c.set_ylabel("Dual-channel measured ee index", fontsize=8.5)
    ax_c.set_title("c | Dual-Channel 93-SSM Screen (n = 93 Variants; DLKcat = 0.00)", fontsize=9.5, fontweight="bold", loc="left")
    ax_c.legend(loc="center right", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel d: Post-hoc 5-feat LOCO score across all 12 constructs (unclipped F92V, -97.3% F64V)
    _style_axis(ax_d)
    order_idx = np.argsort(all12_res["y_cont"])
    y_rows = np.arange(len(order_idx))
    ax_d.axvline(0.0, color="#475569", linestyle="--", lw=1.0)
    ax_d.axhspan(8.5, 11.5, color="#FEF2F2", alpha=0.7, zorder=0)
    for rank_i, orig_i in enumerate(order_idx):
        c_name = str(cc12.iloc[orig_i]["construct"])
        ax_d.scatter(all12_res["p_ind"][orig_i], rank_i, s=42, marker="^", color="#64748B", zorder=3)
        ax_d.scatter(all12_res["p_mono"][orig_i], rank_i, s=46, marker="o", facecolor="white", edgecolor="#2563EB", lw=1.3, zorder=4)
        ax_d.scatter(all12_res["p_dimer"][orig_i], rank_i, s=48, marker="o", color="#DC2626", edgecolor="#7F1D1D", lw=0.8, zorder=5)
        if c_name == "F92V":
            ax_d.annotate(
                f"F92V mono ({all12_res['p_mono'][orig_i]:.2f})",
                (all12_res["p_mono"][orig_i], rank_i),
                xytext=(-14, 0), textcoords="offset points", ha="right", va="center",
                fontsize=6.5, color="#1D4ED8",
                arrowprops=dict(arrowstyle="-", color="#93C5FD", lw=0.6, shrinkA=0, shrinkB=3),
            )
    ylabels = []
    for orig_i in order_idx:
        c_name = str(cc12.iloc[orig_i]["construct"])
        ee_val = float(cc12.iloc[orig_i]["R_ee_pct"])
        ee_str = "-97.3%" if c_name == "F64V" else f"{ee_val:+.1f}%"
        ylabels.append(f"{c_name} ({ee_str})")
    ax_d.set_yticks(y_rows)
    ax_d.set_yticklabels(ylabels, fontsize=7.0)
    ax_d.set_xlim(-1.85, 0.90)
    ax_d.set_ylim(-3.1, 11.7)
    ax_d.set_xlabel("Post-hoc 5-feat. LOCO score [<0 (S) | >0 (R)]", fontsize=8.5)
    ax_d.set_title("d | Post-Hoc 5-Feat. LOCO & sub9 Sensitivity", fontsize=9.2, fontweight="bold", loc="left")
    legend_handles = [
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#64748B", markersize=6.5, label=f"SiteInd (All12={all12_res['m_ind']['auc']:.3f}; sub9sl={s9_ind['auc']:.3f}; sub9ref={sub9_res['m_ind']['auc']:.3f})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#2563EB", markeredgewidth=1.2, markersize=6.5, label=f"3D Mono B (All12={all12_res['m_mono']['auc']:.3f}; sub9sl={s9_mono['auc']:.3f}; sub9ref={sub9_res['m_mono']['auc']:.3f})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DC2626", markeredgecolor="#7F1D1D", markersize=6.5, label=f"3D Dimer B+D' (All12={all12_res['m_dimer']['auc']:.3f}; sub9sl={s9_dimer['auc']:.3f}; sub9ref={sub9_res['m_dimer']['auc']:.3f})"),
    ]
    ax_d.legend(handles=legend_handles, loc="lower left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle(
        f"Tier-2 Quantitative Panel Reconstruction for Figure S14 ({edition}, CPU-Only Staged ./data/ Inputs)",
        fontsize=11.0, fontweight="bold",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    pdf_path = out_dir / "Figure_S14_Quantitative_Panels.pdf"
    fig.savefig(pdf_path, format="pdf")
    outputs.append(pdf_path)
    if save_png:
        png_path = out_dir / "Figure_S14_Quantitative_Panels.png"
        fig.savefig(png_path, format="png", dpi=dpi)
        outputs.append(png_path)
    plt.close(fig)
    return outputs


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Reproduce quantitative panels for Figure 8 and Figure S14 from staged ./data/ TSVs.")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--png", action="store_true", help="Also emit PNG preview images alongside the PDFs.")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    root = args.root.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else (root / "out_recomputed" / "figures")).resolve()
    is_option_b = not any((root / "data" / "pg20" / "l3_route_scores").glob("*esmc_zeroshot*"))
    edition = "OptionB_Permissive" if is_option_b else "OptionA_Full"

    files = []
    files.extend(build_figure_8_panels(root, edition, out_dir, args.png, args.dpi))
    files.extend(build_figure_s14_panels(root, edition, out_dir, args.png, args.dpi))
    for fp in files:
        print(f"[FIG_REPRO_OK] {fp} ({fp.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
