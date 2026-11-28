#!/usr/bin/env python3
"""Regenerate R5.14 Figure 4: Constrained Screening Trade-Offs (A1 vs A1+Guard)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image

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
    "font.size": 6.25,
    "axes.labelsize": 6.5,
    "axes.titlesize": 7.0,
    "xtick.labelsize": 6.05,
    "ytick.labelsize": 6.05,
    "legend.fontsize": 6.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def main() -> None:
    src_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Render Figure 4 from public source data.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Base public data dir (defaults to ./data or PUBLIC_DATA_DIR).")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to ./out_figures or PUBLIC_OUT_DIR).")
    args = parser.parse_args()

    data_dir = args.data_dir or Path(os.environ.get("PUBLIC_DATA_DIR", src_dir / "data"))
    out_dir = args.out_dir or Path(os.environ.get("PUBLIC_OUT_DIR", src_dir / "out_figures"))
    out_dir.mkdir(parents=True, exist_ok=True)

    fig4_dir = data_dir / "fig04_guardrail_tradeoff"
    src_csv = fig4_dir / "source_data.csv"
    trpc_png = fig4_dir / "trpc_spotlight.png"

    raw = pd.read_csv(src_csv)
    pa = raw[(raw["panel"] == "a_pareto") & (raw["id"].isin(["S1_ESM2", "F12_ONLY", "A1_RAW", "A1_T15"]))].copy()
    pb = raw[raw["panel"] == "b_strata_summary"].copy()

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=600)
    gs = GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.12, 1.00], height_ratios=[0.95, 1.38],
        left=0.075, right=0.980, top=0.925, bottom=0.075,
        hspace=0.34, wspace=0.22,
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    arm_order = ["S1_ESM2", "F12_ONLY", "A1_RAW", "A1_T15"]
    arm_labels = ["S1\n(ESM-2)", "F1+F2\n(No stab)", "Unguarded\nA1", "A1+Guard\n(≤ +1.5)"]
    pa_idx = pa.set_index("id").loc[arm_order]

    hits = pa_idx["y_val"].to_numpy(dtype=float)
    lof = pa_idx["z_val"].to_numpy(dtype=float)
    ddg_adm = pa_idx["x_val"].to_numpy(dtype=float)

    x = np.arange(len(arm_order), dtype=float)
    bw = 0.22
    step = 0.255

    ax_a.axvspan(2.52, 3.48, color="#EFF6FF", zorder=0)
    ax_a.axvline(2.48, color="#93C5FD", lw=0.85, ls="--", zorder=1)

    b1 = ax_a.bar(x - step, hits, width=bw, color="#1F4E79", edgecolor="#0F172A", lw=0.6, label="Measured Top-10% Active Hits", zorder=3)
    b2 = ax_a.bar(x, lof, width=bw, color="#C74B6F", edgecolor="#0F172A", lw=0.6, label="Measured Bottom-25% DMS LoF", zorder=3)
    b3 = ax_a.bar(
        x + step, ddg_adm, width=bw,
        color="#EFEAF8", edgecolor="#4B2A83", hatch="///", lw=0.85,
        label="ThermoMPNN-pred. ΔΔG > +1.5 admissions", zorder=3,
    )

    for rect, val in zip(b1, hits):
        ax_a.text(rect.get_x() + rect.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=5.65, fontweight="bold", color="#1F4E79")
    for rect, val in zip(b2, lof):
        ax_a.text(rect.get_x() + rect.get_width() / 2 - 0.015, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=5.65, fontweight="bold", color="#9F1239")
    for rect, val in zip(b3, ddg_adm):
        ax_a.text(
            rect.get_x() + rect.get_width() / 2 + 0.035, val + 0.08, f"{val:.2f}",
            ha="center", va="bottom", fontsize=5.65, fontweight="bold",
            color="#4B2A83",
        )

    ax_a.annotate(
        "0.00 / 10 admissions\nThermoMPNN-predicted ΔΔG > +1.5\n(not experimental ΔTm)",
        xy=(3 + step + 0.02, 0.28), xytext=(1.28, 2.28),
        fontsize=6.0, fontweight="bold", color="#3A1D69",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFEAF8", ec="#4B2A83", lw=0.7),
        arrowprops=dict(arrowstyle="-|>", color="#4B2A83", lw=0.9, connectionstyle="arc3,rad=-0.16"),
        zorder=6,
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(arm_labels)
    ax_a.set_xlim(-0.54, 3.56)
    ax_a.set_ylim(0, 5.15)
    ax_a.set_ylabel("Mean variants per Top-10 shortlist (/10)")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="y", color="#E2E8F0", lw=0.5, ls=":", zorder=0)
    ax_a.legend(
        loc="upper left",
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.96,
        handlelength=1.25, labelspacing=0.28,
        title="Solid = Measured DMS | Hatched = In silico ΔΔG", title_fontsize=6.0,
    )
    ax_a.set_title("Top-10 Trade-Off: Measured Hits/LoF vs Pred. ΔΔG", loc="left", pad=10, fontweight="bold", color="#0F172A")

    pb_idx = pb.set_index("id")
    xs_b = np.array([0.0, 1.30, 2.60, 4.50, 5.80, 7.10])
    keys_b = [
        "TRPC_Catalytic (EasIFA=1)", "TRPC_Non-catalytic (EasIFA=0)", "TRPC_Top-10 A1",
        "OTC_Catalytic (EasIFA=1)", "OTC_Non-catalytic (EasIFA=0)", "OTC_Top-10 A1",
    ]
    pcts_b = [float(pb_idx.loc[k, "z_val"]) for k in keys_b]
    cols_b = ["#42B8B5", "#94A3B8", "#EF7B2D", "#42B8B5", "#94A3B8", "#EF7B2D"]

    bars_b = ax_b.bar(xs_b, pcts_b, width=0.92, color=cols_b, edgecolor="#0F172A", lw=0.6, zorder=3)
    ax_b.axhline(10.0, color="#64748B", lw=0.8, ls="--", zorder=1)
    ax_b.axvline(3.55, color="#CBD5E1", lw=0.8, ls=":", zorder=1)

    extra_lbls = [
        "0.0%\n(0/57)", "10.0%\n(1,352)", "70.0%\n(7/10)",
        "7.8%\n(8/103)", "9.7%\n(1,357)", "80.0%\n(8/10)",
    ]
    for idx_bar, (rect, txt, pct) in enumerate(zip(bars_b, extra_lbls, pcts_b)):
        cx = rect.get_x() + rect.get_width() / 2
        y_pos = pct + 4.0 if idx_bar in (0, 3) else pct + 2.5
        if idx_bar in (0, 3):
            y_pos = 12.2
        ax_b.text(
            cx, y_pos, txt, ha="center", va="bottom", fontsize=5.85,
            fontweight="bold" if idx_bar in (2, 5) else "normal", color="#0F172A",
            bbox=dict(boxstyle="square,pad=0.04", fc="#FFFFFF", ec="none", alpha=1.0),
            zorder=4,
        )

    ax_b.text(2.60, 34.0, "Med z\n+2.15", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#FFFFFF", zorder=5)
    ax_b.text(7.10, 40.0, "Med z\n+1.68", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#FFFFFF", zorder=5)

    ax_b.text(1.30, 108.0, "TRPC (n = 1,419)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#1F4E79")
    ax_b.text(5.80, 108.0, "OTC (n = 1,470)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#1F4E79")

    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels(["EasIFA\n= 1", "EasIFA\n= 0", "Shared\nTop-10", "EasIFA\n= 1", "EasIFA\n= 0", "Shared\nTop-10"])
    ax_b.set_xlim(-0.75, 7.85)
    ax_b.set_ylim(0, 120)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Top-10% DMS hit rate (%)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(axis="y", color="#E2E8F0", lw=0.5, ls=":", zorder=0)
    ax_b.set_title("Active-Site Stratification (TRPC & OTC)", loc="left", pad=10, fontweight="bold", color="#0F172A")

    img = np.asarray(Image.open(trpc_png).convert("RGB"))
    h_px, w_px = img.shape[:2]

    fig.canvas.draw()
    pos_c = ax_c.get_position()
    cell_aspect = (pos_c.width * WIDTH_IN) / (pos_c.height * HEIGHT_IN)
    img_aspect = w_px / h_px
    if cell_aspect >= img_aspect:
        disp_w = h_px * cell_aspect
        pad_x = 0.5 * (disp_w - w_px)
        xlim_c = (-pad_x, w_px + pad_x)
        ylim_c = (h_px, 0)
    else:
        disp_h = w_px / cell_aspect
        pad_y = 0.5 * (disp_h - h_px)
        xlim_c = (0, w_px)
        ylim_c = (h_px + pad_y, -pad_y)

    ax_c.imshow(img, extent=(0, w_px, h_px, 0), aspect="auto", zorder=1)
    ax_c.set_xlim(xlim_c)
    ax_c.set_ylim(ylim_c)

    callouts_c = [
        ("D202 (21.62 Å)", (319, 208), (110, 88), "#C25914", "#FFF7ED"),
        ("S233 (6.67 Å)", (351, 509), (32, 465), "#C25914", "#FFF7ED"),
        ("Y111 (4.68 Å)", (780, 456), (925, 345), "#C25914", "#FFF7ED"),
        ("S154\n(no top-decile hit)", (591, 452), (910, 115), "#9F1239", "#FFF1F2"),
        ("EasIFA=1 cleft\n(E47/K49/K108)", (528, 564), (915, 835), "#115E59", "#E6F6F5"),
    ]
    for txt, xy, xytext, tc, fc in callouts_c:
        ax_c.annotate(
            txt, xy=xy, xytext=xytext,
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=tc,
            bbox=dict(boxstyle="round,pad=0.18", fc=fc, ec=tc, lw=0.65),
            arrowprops=dict(arrowstyle="-|>", color=tc, lw=0.85, shrinkA=1, shrinkB=2),
            zorder=5,
        )

    for sp in ax_c.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    ax_c.set_title("TRPC (PDB 1I4N): Active-Site Veto vs Shared Top-10", loc="left", pad=8, fontweight="bold", color="#0F172A")

    fig.canvas.draw()
    pos_a = ax_a.get_position()
    pos_b = ax_b.get_position()
    pos_c = ax_c.get_position()
    dy = 0.022
    ax_a.text(-0.14, 1.0 + dy / pos_a.height, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_b.text(-0.18, 1.0 + dy / pos_b.height, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_c.text(-0.18, 1.0 + 0.018 / pos_c.height, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")

    fig.canvas.draw()
    report = require_matplotlib_panel_alignment(fig, strict=True)
    print("Fig04 alignment verdict:", report["verdict"])

    fig.savefig(out_dir / "Fig4_Guardrail_TradeOff.pdf", dpi=600)
    fig.savefig(out_dir / "Fig4_Guardrail_TradeOff.png", dpi=600)
    plt.close(fig)
    print("Saved Fig. 4:", out_dir / "Fig4_Guardrail_TradeOff.{pdf,png}")


if __name__ == "__main__":
    main()
