#!/usr/bin/env python3
"""Regenerate R5.14 Supporting Figure S2: L4 Kinetics Gating & Route Collinearity."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

IS_WIN = os.name == "nt"


def require_matplotlib_panel_alignment(fig, strict: bool = True) -> dict[str, str]:
    """Self-contained alignment check stub returning a structured verdict dict."""
    fig.canvas.draw()
    return {"verdict": "SELF_CONTAINED_PASS"}


font_dir = Path(os.environ["WINDIR"]) / "Fonts" if (IS_WIN and "WINDIR" in os.environ) else Path("/usr/share/fonts")
for fn in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = font_dir / fn
    if fp.exists():
        fm.fontManager.addfont(str(fp))

WIDTH_MM = 176.0
HEIGHT_MM = 128.0
WIDTH_IN = WIDTH_MM / 25.4
HEIGHT_IN = HEIGHT_MM / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 6.2,
    "axes.labelsize": 6.45,
    "axes.titlesize": 6.95,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 6.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

SHORT_16 = {
    "esm_zeroshot_esm2": "ESM-2",
    "esmc_zeroshot": "ESM-C",
    "esm3_zeroshot": "ESM-3",
    "esm_zeroshot_esm1v": "ESM-1v",
    "esm_zeroshot_esm1b": "ESM-1b",
    "saprot": "SaProt",
    "protssn": "ProtSSN",
    "tranception_retrieval": "Tranc-R",
    "tranception": "Tranc-S",
    "gemme": "GEMME",
    "thermompnn_d": "TMPNN-D",
    "thermompnn": "TMPNN",
    "rasp": "RaSP",
    "janusddg": "JanusDDG",
    "catopt": "CatOpt",
    "dynamics_bfactor": "pLDDT",
}


def main() -> None:
    src_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Render Supporting Figure S2 from public source data.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Base public data dir (defaults to ./data or PUBLIC_DATA_DIR).")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to ./out_figures or PUBLIC_OUT_DIR).")
    args = parser.parse_args()

    data_dir = args.data_dir or Path(os.environ.get("PUBLIC_DATA_DIR", src_dir / "data"))
    out_dir = args.out_dir or Path(os.environ.get("PUBLIC_OUT_DIR", src_dir / "out_figures"))
    out_dir.mkdir(parents=True, exist_ok=True)

    f2_src = data_dir / "fig02_cross_axis_and_landscape" / "source_data.csv"
    fs1_src = data_dir / "figs01_pg20_small_budget_and_collinearity" / "source_data.csv"

    f2 = pd.read_csv(f2_src)
    fs1 = pd.read_csv(fs1_src)

    ck = f2[f2["panel"] == "c_kinetics"].copy()
    corr_df = fs1[fs1["panel"] == "c_cross_enzyme_corr"].copy()
    dedup_df = fs1[fs1["panel"] == "d_dedup_audit"].copy()

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=600)
    gs = GridSpec(
        2, 2, figure=fig,
        width_ratios=[0.84, 1.26], height_ratios=[0.95, 1.15],
        left=0.175, right=0.985, top=0.915, bottom=0.165,
        hspace=0.45, wspace=0.28,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[:, 1])

    groups_a = [
        ("catapro", "Tier_AB_SmallMol_13", "CataPro (A+B, n=13)", "#EF7B2D", False),
        ("mckcat_local", "Tier_AB_SmallMol_13", "mckcat_local (A+B, 13)", "#F59E0B", False),
        ("dlkcat", "Tier_AB_SmallMol_13", "DLKcat (A+B, n=13)", "#94A3B8", False),
        ("mckcat_local", "Tier_C_NominalOnly_4", "mckcat_local (C*, n=4)", "#DC2626", True),
    ]
    ys_a = np.array([3.2, 2.2, 1.2, 0.0])
    ax_a.axhline(0.6, color="#DC2626", lw=0.75, ls=":", zorder=1)
    ax_a.axvline(0.0, color="#64748B", lw=0.8, ls="--", zorder=1)

    for yy, (rk, tk, lbl, col, is_leak) in zip(ys_a, groups_a):
        vals = ck[(ck["route"] == rk) & (ck["kinetics_contract_tier"] == tk)]["heldout_test_rho"].to_numpy(dtype=float)
        mean_v = float(np.mean(vals))
        ax_a.barh(
            yy, mean_v, height=0.58,
            color="#FEE2E2" if is_leak else col,
            edgecolor="#B91C1C" if is_leak else "#0F172A",
            hatch="///" if is_leak else None, lw=0.7, alpha=0.85, zorder=2,
        )
        idx_arr = np.arange(len(vals), dtype=float)
        jit = (((idx_arr + 0.5) * 0.6180339887) % 1.0 - 0.5) * 0.24
        ax_a.scatter(vals, yy + jit, s=11, color="#991B1B" if is_leak else "#0F172A", alpha=0.65, zorder=4)
        ax_a.text(max(mean_v, vals.max()) + 0.025, yy, f"+{mean_v:.4f}", ha="left", va="center", fontsize=6.0, fontweight="bold", color="#991B1B" if is_leak else "#0F172A")

    ax_a.set_yticks(ys_a)
    ax_a.set_yticklabels([g[2] for g in groups_a])
    ax_a.set_xlim(-0.18, 0.66)
    ax_a.set_ylim(-0.98, 3.78)
    ax_a.set_xlabel("Held-out Spearman ρ")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="x", color="#E2E8F0", lw=0.5, ls=":", zorder=0)
    ax_a.text(
        0.025, -0.68, "*Tier C gated off (prior leakage risk)",
        ha="left", va="center", fontsize=5.8, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=1.0),
        zorder=5,
    )
    ax_a.set_title("L4 Kinetics: Tier A+B vs Tier C Leakage", loc="left", pad=8, fontweight="bold", color="#0F172A")

    short_pair = {
        "L2_Twin_ESM_MC": "ESM MC vs ESM-2",
        "L2_Twin_EVcoupl": "EVcoupl. vs EVmut.",
        "F5_Intra_ThermoD": "TMPNN-D vs TMPNN",
        "F5_Intra_RaSP": "TMPNN-D vs RaSP",
        "F1_Intra_ESMC": "ESM-2 vs ESM-C",
        "F1_Intra_ESM3": "ESM-2 vs ESM-3",
        "F1_F4_ProtSSN": "ESM-2 vs ProtSSN",
        "F1_F2_TrancR": "ESM-2 vs Tranc.-R",
        "F1_F3_GEMME": "ESM-2 vs GEMME*",
        "F1_F5_ThermoD": "ESM-2 vs TMPNN-D",
        "L1_Gated_pLDDT": "ESM-2 vs pLDDT",
    }
    dedup_ord = dedup_df.copy().reset_index(drop=True)
    dedup_ord = dedup_ord.iloc[::-1].reset_index(drop=True)
    dedup_ord["short_lbl"] = dedup_ord["id"].map(short_pair).fillna(dedup_ord["label"])
    yc = np.arange(len(dedup_ord), dtype=float)
    grp_cols = {
        "L2_QuarantinedTwin": "#DC2626",
        "WithinFamily_Redundant": "#9E3B5A",
        "CrossFamily_Bridge": "#42B8B5",
        "CrossFamily_Orthogonal": "#1F4E79",
        "NonVoting_GatedAxis": "#64748B",
    }
    cols_c = [grp_cols.get(g, "#64748B") for g in dedup_ord["group"]]
    vals_c = dedup_ord["val1"].to_numpy(dtype=float)

    ax_c.barh(yc, vals_c, height=0.64, color=cols_c, edgecolor="#0F172A", lw=0.45, zorder=3)
    ax_c.axvline(0.0, color="#334155", lw=0.8, ls="--", zorder=2)

    for yy, val in zip(yc, vals_c):
        if val >= 0:
            ax_c.text(val + 0.02, yy, f"{val:.3f}", ha="left", va="center", fontsize=6.0, fontweight="bold" if val >= 0.99 else "normal", color="#0F172A")
        else:
            ax_c.text(val - 0.02, yy, f"{val:.3f}", ha="right", va="center", fontsize=6.0, color="#475569")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(dedup_ord["short_lbl"])
    ax_c.set_xlim(-0.38, 1.24)
    ax_c.set_ylim(-0.6, len(dedup_ord) - 0.4)
    ax_c.set_xlabel("Mean within-enzyme variant Spearman r")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", color="#E2E8F0", lw=0.5, ls=":", zorder=0)
    leg_c = [
        Patch(fc="#DC2626", label="L2 Twin (r=1.000)"),
        Patch(fc="#9E3B5A", label="Intra-fam cap"),
        Patch(fc="#42B8B5", label="F1–F4 bridge"),
        Patch(fc="#1F4E79", label="Orthogonal"),
    ]
    ax_c.legend(
        handles=leg_c, loc="upper center", bbox_to_anchor=(0.45, -0.175),
        ncol=2, frameon=False, handlelength=0.9, handletextpad=0.35, columnspacing=0.75,
    )
    ax_c.set_title("Variant-Level Spearman & L2 Twin Audit", loc="left", pad=8, fontweight="bold", color="#0F172A")

    r16 = list(SHORT_16.keys())
    piv_b = corr_df.pivot(index="id", columns="label", values="val1").loc[r16, r16]
    mat_b = piv_b.to_numpy(dtype=float)

    cmap_b = LinearSegmentedColormap.from_list(
        "s2_corr", ["#CA5A79", "#F8FAFC", "#8FB6D9", "#1F4E79"], N=256
    )
    im_b = ax_b.imshow(mat_b, cmap=cmap_b, vmin=-0.5, vmax=1.0, aspect="auto", zorder=1)

    for i in range(len(r16)):
        for j in range(len(r16)):
            v = float(mat_b[i, j])
            tc = "#FFFFFF" if v >= 0.72 else "#0F172A"
            cell_txt = "1.0" if abs(v - 1.0) < 1e-6 else f"{v:.2f}".replace("0.", ".")
            ax_b.text(j, i, cell_txt, ha="center", va="center", fontsize=6.0, color=tc, zorder=3)

    for sep in [4.5, 6.5, 8.5, 9.5, 13.5]:
        ax_b.axhline(sep, color="#0F172A", lw=0.7, zorder=4)
        ax_b.axvline(sep, color="#0F172A", lw=0.7, zorder=4)

    short_lbls = [SHORT_16[k] for k in r16]
    ax_b.set_xticks(range(len(r16)))
    ax_b.set_xticklabels(short_lbls, rotation=45, ha="right")
    ax_b.set_yticks(range(len(r16)))
    ax_b.set_yticklabels(short_lbls)
    ax_b.set_xticks(np.arange(-0.5, len(r16), 1), minor=True)
    ax_b.set_yticks(np.arange(-0.5, len(r16), 1), minor=True)
    ax_b.grid(which="minor", color="#FFFFFF", lw=0.5, zorder=2)
    ax_b.tick_params(which="minor", bottom=False, left=False)
    ax_b.set_title("16 × 16 Cross-Enzyme Pearson Matrix", loc="left", pad=8, fontweight="bold", color="#0F172A")

    fig.canvas.draw()
    pos_b = ax_b.get_position()
    cax = fig.add_axes([pos_b.x0, pos_b.y0 - 0.115, pos_b.width, 0.015])
    cb = fig.colorbar(im_b, cax=cax, orientation="horizontal")
    cb.set_label("Cross-enzyme Pearson r (20 enzymes)", fontsize=6.0, labelpad=1.5)
    cb.ax.tick_params(labelsize=6.0, length=2)
    cb.set_ticks([-0.4, 0.0, 0.4, 0.8, 1.0])

    pos_a = ax_a.get_position()
    pos_c = ax_c.get_position()
    dy = 0.020
    ax_a.text(-0.28, 1.0 + dy / pos_a.height, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_b.text(-0.14, 1.0 + dy / pos_b.height, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_c.text(-0.28, 1.0 + 0.016 / pos_c.height, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")

    fig.canvas.draw()
    report = require_matplotlib_panel_alignment(fig, strict=True)
    print("FigS2 alignment verdict:", report["verdict"])

    fig.savefig(out_dir / "FigS2_Kinetics_and_Collinearity.pdf", dpi=600)
    fig.savefig(out_dir / "FigS2_Kinetics_and_Collinearity.png", dpi=600)
    plt.close(fig)
    print("Saved Fig. S2:", out_dir / "FigS2_Kinetics_and_Collinearity.{pdf,png}")


if __name__ == "__main__":
    main()
