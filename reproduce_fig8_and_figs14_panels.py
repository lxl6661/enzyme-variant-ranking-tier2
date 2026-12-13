#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone CPU-only Tier-2 reconstruction of Figure 7 (legacy filename retained) and Figure S14 quantitative panels (v2.2.1, HaTA A0A5J6NA45).

Reads exclusively from staged TSV files under ./data/ and outputs vector PDFs under out_recomputed/figures/.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

MONO_COLS = ["mono_f1_sdv", "mono_f2_sdk", "mono_f3_sdp", "mono_f4_cross_geom", "mono_f5_cat_dip"]
DIMER_COLS = ["dimer_f1_sdv", "dimer_f2_sdk", "dimer_f3_sdp", "dimer_f4_cross_geom", "dimer_f5_cat_dip"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _loco(X: np.ndarray, y_c: np.ndarray) -> np.ndarray:
    p = np.zeros(len(y_c), dtype=float)
    for i in range(len(y_c)):
        tr = np.ones(len(y_c), dtype=bool)
        tr[i] = False
        mu = X[tr].mean(axis=0)
        sd = np.where(X[tr].std(axis=0) < 1e-8, 1.0, X[tr].std(axis=0))
        p[i] = float(Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y_c[tr]).predict((X[i:i + 1] - mu) / sd)[0])
    return p


def build_panels(root: Path, edition: str, out_dir: Path, save_png: bool, dpi: int) -> None:
    m1_dir = root / "data" / "arsenal" / "03_mode1_true2d_pareto" / "stage2c_own_cases"
    m2_dir = root / "data" / "arsenal" / "04_mode2_selectivity_flip"
    mech_dir = root / "data" / "arsenal" / "05_mechanism_ledger"
    gapf_dir = root / "data" / "gap_f"

    haba_full = pd.read_csv(m1_dir / "HABA_full2565_pareto_coords.tsv", sep="\t")
    hata12 = pd.read_csv(m2_dir / "stage0c_public_and_hata" / "hata_a0a5j6na45_constructs_12panel.tsv", sep="\t")
    kin12 = pd.read_csv(m2_dir / "stage3a_kinetics_full" / "g8_hata" / "g8_hata_a0a5j6na45_kinetics_12panel.tsv", sep="\t")
    feat_df = pd.read_csv(gapf_dir / "hata_a0a5j6na45_12constructs_precomputed_3d_features.tsv", sep="\t")
    subp_df = pd.read_csv(mech_dir / "hata_a0a5j6na45_subpocket_12residues_geometry.tsv", sep="\t")

    y_ee = hata12["R_ee_pct"].to_numpy(dtype=float)
    y_c = y_ee / 100.0
    pm = _loco(feat_df[MONO_COLS].to_numpy(dtype=float), y_c)
    pd_ = _loco(feat_df[DIMER_COLS].to_numpy(dtype=float), y_c)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Figure 7 quantitative panels (strictly open-source Perm4 Slot A vs Perm3 Slot B)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14, h_pad=0.14, wspace=0.08, hspace=0.08)
    ax_a, ax_b, ax_c, ax_d = axes.flat
    def _z(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        sd = float(np.nanstd(v))
        return (v - float(np.nanmean(v))) / (sd if sd > 1e-12 else 1.0)
    if "S_stab_perm3_pct" in haba_full.columns:
        stab_x = haba_full["S_stab_perm3_pct"].to_numpy(dtype=float)
    else:
        p3 = _z(np.nanmean(haba_full[["z_thermompnn", "z_thermompnn_d", "z_rasp"]].to_numpy(dtype=float), axis=1))
        stab_x = 100.0 * rankdata(p3, method="average") / float(len(p3))
    stab_lbl = "Perm3 (ThermoMPNN + ThermoMPNN-D + RaSP) stability percentile (%)"
    if "S_act_perm4_pct" in haba_full.columns:
        act_y = haba_full["S_act_perm4_pct"].to_numpy(dtype=float)
    else:
        f1 = _z(np.nanmean(haba_full[["z_esm_zeroshot_esm2", "z_esm_zeroshot_esm1v", "z_esm_zeroshot_esm1b"]].to_numpy(dtype=float), axis=1))
        f2 = _z(np.nanmean(haba_full[["z_tranception", "z_tranception_retrieval"]].to_numpy(dtype=float), axis=1))
        f3 = _z(haba_full["z_gemme"].to_numpy(dtype=float))
        f4 = _z(haba_full["z_saprot"].to_numpy(dtype=float))
        act_y = 100.0 * rankdata(_z(np.nanmean(np.column_stack([f1, f2, f3, f4]), axis=1)), method="average") / float(len(f1))
    ax_a.scatter(stab_x, act_y, s=10, color="#64748B", alpha=0.6)
    ax_a.set_title("a | HabA Homology Model 2D Pareto (n = 2,565, Perm4 vs Perm3)", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    ax_a.set_xlabel(stab_lbl)
    ax_a.set_ylabel("Open-source Perm4 Slot A activity percentile (%)")

    ax_b.axhline(0.0, ls="--", color="#475569")
    ax_b.scatter(hata12["conversion_pct"], y_ee, c=np.where(y_ee > 0, "#A63636", "#1F3859"), s=48)
    for _, r in hata12.iterrows():
        ax_b.annotate(str(r["construct"]), (float(r["conversion_pct"]), float(r["R_ee_pct"])), xytext=(3, 2), textcoords="offset points", fontsize=6.2)
    ax_b.margins(x=0.14, y=0.10)
    ax_b.set_title("b | HaTA (A0A5J6NA45) Conversion vs R-ee% (n = 12)", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    ax_b.set_xlabel("24 h conversion (%)")
    ax_b.set_ylabel("24 h R-ee (%)")

    rt = 8.314462618e-3 * 310.15
    g_map = {str(r["construct"]): -rt * math.log((1.0 + float(r["R_ee_pct"]) / 100.0) / (1.0 - float(r["R_ee_pct"]) / 100.0)) for _, r in hata12.iterrows()}
    g0 = g_map["WT"]
    combos = ["W64V/F92A", "W64V/F92V", "W64V/F92V/G234H", "W64V/F92V/G234I", "W64V/F92A/G234H"]
    yc_pos = np.arange(len(combos))[::-1]
    ax_c.barh(yc_pos, [g0 - g_map[c] for c in combos], height=0.55, color="#A63636", alpha=0.85, label="Observed R-shift")
    ax_c.scatter([sum(g0 - g_map[s] for s in c.split("/")) for c in combos], yc_pos, marker="D", color="#C4621E", zorder=5, label="Wells additive")
    ax_c.axvline(g0, ls="--", color="#1E293B")
    ax_c.set_yticks(yc_pos)
    ax_c.set_yticklabels(combos, fontsize=7.5)
    ax_c.legend(fontsize=7.0)
    ax_c.set_title("c | HaTA Wells Additivity & M3 Flip (F92A > F92V)", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    ax_c.set_xlabel("R-shift g_WT - g_obs (kJ/mol)")

    ax_d.axhline(0.0, ls="--", color="#A63636")
    ax_d.axvline(0.0, ls="--", color="#1E293B")
    ax_d.scatter(y_ee, pd_, c=np.where(y_ee > 0, "#A63636", "#1F3859"), s=48, label=f"3D Homodimer LOCO (AUC={roc_auc_score((y_ee>0).astype(int), pd_):.3f})")
    ax_d.legend(fontsize=7.5)
    ax_d.set_title("d | HaTA 3D C2 Homodimer LOCO (11/12, 3/3 R)", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    ax_d.set_xlabel("Measured R-ee (%)")
    ax_d.set_ylabel("Post-hoc 5-feature LOCO score")
    fig.suptitle(f"Tier-2 Quantitative Panel Reconstruction for Figure 7 ({edition}, v2.2.1)", fontsize=10.5, fontweight="bold")
    fig.savefig(out_dir / "Figure_7_Quantitative_Panels.pdf", format="pdf")
    if save_png:
        fig.savefig(out_dir / "Figure_7_Quantitative_Panels.png", format="png", dpi=dpi)
    plt.close(fig)

    # 2. Figure S14 quantitative panels
    fig2, axes2 = plt.subplots(2, 2, figsize=(12.2, 8.8), layout="constrained")
    fig2.get_layout_engine().set(w_pad=0.14, h_pad=0.14, wspace=0.08, hspace=0.08)
    s_a, s_b, s_c, s_d = axes2.flat
    yi = np.arange(len(subp_df))[::-1]
    s_a.barh(yi - 0.18, subp_df["d_dimer_primary_A"], height=0.35, color="#1F3859", label="C2 Homodimer (A)")
    s_a.barh(yi + 0.18, subp_df["d_monomer_B_primary_A"], height=0.35, color="#94A3B8", label="Isolated Monomer B (A)")
    s_a.set_yticks(yi)
    s_a.set_yticklabels(subp_df["label_en"], fontsize=7.5)
    s_a.legend(fontsize=7.0)
    s_a.set_title("a | HaTA (A0A5J6NA45) Sub-Pocket Dimer vs Monomer", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    s_a.set_xlabel("Distance (A)")

    s_b.axhline(0.0, ls="--", color="#64748B")
    s_b.scatter(y_ee, kin12["catapro_ddf_R_minus_S"] * 1e3, label="CataPro (x1e-3)", color="#1F3859")
    s_b.scatter(y_ee, kin12["mckcat_ddf_R_minus_S"] * 1e3, marker="s", label="MCKcat (x1e-3)", color="#C4621E")
    s_b.legend(fontsize=7.0)
    s_b.set_title("b | Zero-Shot Mode II Kinetics (n = 12)", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    s_b.set_xlabel("Measured R-ee (%)")

    s_c.barh(yi, subp_df["buried_dimer_dSASA_A2"], color="#196A73")
    s_c.set_yticks(yi)
    s_c.set_yticklabels(subp_df["label_en"], fontsize=7.5)
    s_c.set_title("c | Buried C2 Interface dSASA Across Pocket (A^2)", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    s_c.set_xlabel("Buried dSASA (A^2)")

    yd = np.arange(len(hata12))[::-1]
    s_d.axvline(0.0, ls="--", color="#111111")
    s_d.scatter(pm, yd, facecolors="white", edgecolors="#55677D", s=42, label="3D Monomer (7/12, 0/3 R)")
    s_d.scatter(pd_, yd, c=np.where(y_ee > 0, "#A63636", "#1F3859"), s=46, label="3D Homodimer (11/12, 3/3 R)")
    s_d.set_yticks(yd)
    s_d.set_yticklabels(hata12["construct"], fontsize=7.5)
    s_d.legend(fontsize=7.0)
    s_d.set_title("d | Monomer vs C2 Homodimer LOCO Rescue (n = 12)", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    s_d.set_xlabel("Post-hoc 5-feature LOCO score")
    fig2.suptitle(f"Tier-2 Quantitative Panel Reconstruction for Figure S14 ({edition}, v2.2.1)", fontsize=10.5, fontweight="bold")
    fig2.savefig(out_dir / "Figure_S14_Quantitative_Panels.pdf", format="pdf")
    if save_png:
        fig2.savefig(out_dir / "Figure_S14_Quantitative_Panels.png", format="png", dpi=dpi)
    plt.close(fig2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    root = args.root.resolve()
    is_nc_excluded = not any((root / "data" / "pg20" / "l3_route_scores").glob("*esmc_zeroshot*"))
    edition = "NC_Excluded_OpenSource_Tier2a" if is_nc_excluded else "OptionA_Full"
    build_panels(root, edition, root / "out_recomputed" / "figures", args.png, args.dpi)


if __name__ == "__main__":
    main()
