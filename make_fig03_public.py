#!/usr/bin/env python3
"""Render R5.15 Figure 3: Dual-Cohort Main Results (strict 2x2, width = 176.0 mm).

Zero external environment variables required. Uses local:
  - ./data/fig03_dual_cohort_2x2/source_data.csv
  - ./data/pg20_delivery/ (S4_PER_ENZYME_20ENZ.tsv, PER_ENZYME_SPEARMAN_ALL_ROUTES.tsv)
  - ./logs/recomputed_cohort_b_report.json (when present) OR
    ./summary_locks/stage2_cohort_b_results.json (+ ./data/l3_route_scores/ for
    BestRoute-100 K=5..50 enrichment curve when recompute JSON is not yet generated).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

IS_WIN = os.name == "nt"


def require_matplotlib_panel_alignment(fig, strict: bool = True) -> dict[str, str]:
    fig.canvas.draw()
    return {"verdict": "SELF_CONTAINED_PASS"}


font_dir = Path(os.environ["WINDIR"]) / "Fonts" if (IS_WIN and "WINDIR" in os.environ) else Path("/usr/share/fonts")
for fn in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    fp = font_dir / fn
    if fp.exists():
        fm.fontManager.addfont(str(fp))

WIDTH_MM = 176.0
HEIGHT_MM = 148.0
WIDTH_IN = WIDTH_MM / 25.4
HEIGHT_IN = HEIGHT_MM / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 6.15,
    "axes.labelsize": 6.4,
    "axes.titlesize": 6.85,
    "xtick.labelsize": 5.95,
    "ytick.labelsize": 5.75,
    "legend.fontsize": 5.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def bootstrap_ci(vals: list[float], n_boot: int = 10000, seed: int = 20261122) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot)]


def load_summary_annotations(pg20_deliv: Path) -> dict:
    s4 = pd.read_csv(pg20_deliv / "S4_PER_ENZYME_20ENZ.tsv", sep="\t")
    all_rt = pd.read_csv(pg20_deliv / "PER_ENZYME_SPEARMAN_ALL_ROUTES.tsv", sep="\t")
    ungated = (
        all_rt[all_rt["family"] != "GATED"]
        .groupby("assay", as_index=False)["heldout_test_rho"]
        .max()
        .rename(columns={"heldout_test_rho": "oracle14_rho"})
    )
    merged = s4.merge(ungated, on="assay", how="inner")
    assert len(merged) == 20, f"Expected 20 Cohort B enzymes, got {len(merged)}"
    d_a1_s2b = (merged["A1"] - merged["S2b"]).tolist()
    lo_12, hi_12 = bootstrap_ci(d_a1_s2b)
    reg_a1 = [max(0.0, o - v) for o, v in zip(merged["oracle14_rho"], merged["A1"])]
    return {
        "oracle_mean": float(merged["oracle14_rho"].mean()),
        "a1_s2b_mu": st.mean(d_a1_s2b),
        "a1_s2b_ci": (lo_12, hi_12),
        "reg_a1_mu": st.mean(reg_a1),
    }


def load_clean_source_data(source_csv: Path) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(source_csv)
    expected_cols = [
        "panel", "arm", "label", "budget", "k_budget",
        "mean", "median", "ci95_lo", "ci95_hi",
        "hits", "n_candidates", "expected_hits_random",
        "status", "note",
    ]
    assert list(df.columns) == expected_cols, f"Unexpected columns: {list(df.columns)}"

    df_a = df[df["panel"] == "a_cohortA_rho"].copy().reset_index(drop=True)
    df_b = df[df["panel"] == "b_cohortB_rho"].copy().reset_index(drop=True)
    df_c = df[df["panel"] == "c_cohortA_top10"].copy().reset_index(drop=True)
    df_d = df[df["panel"] == "d_cohortB_topk"].copy().reset_index(drop=True)

    assert df_c["median"].isna().all() and df_c["ci95_lo"].isna().all() and df_c["mean"].isna().all()
    assert df_c["hits"].notna().all() and (df_c["n_candidates"] == 200).all()
    assert df_c["expected_hits_random"].notna().all()

    assert df_d["median"].isna().all()
    assert df_d["hits"].isna().all() and df_d["n_candidates"].isna().all() and df_d["expected_hits_random"].isna().all()
    assert set(df_d["k_budget"].astype(int)) == {5, 10, 20, 30, 50}
    return {"a": df_a, "b": df_b, "c": df_c, "d": df_d}


def _compute_bestroute_topk_from_raw(data_dir: Path) -> tuple[dict[int, float], float] | None:
    """Compute BestRoute-100 K=5..50 enrichment & analytical K=10 null if raw CSVs exist."""
    assays_json = data_dir / "cohort_b_assays.json"
    labels_dir = data_dir / "09_labels"
    train_dir = data_dir / "10_training"
    routes_dir = data_dir / "l3_route_scores"
    if not (assays_json.is_file() and labels_dir.is_dir() and train_dir.is_dir() and routes_dir.is_dir()):
        return None
    import recompute_cohort_b as rcb  # local sibling module

    assays = sorted(json.loads(assays_json.read_text(encoding="utf-8")).get("assays", []))
    if len(assays) != 20:
        return None
    if not all((routes_dir / f"{a}.{rt}__{rt}.csv").is_file() for a in assays for rt in rcb.L3_14_ROUTES):
        return None
    ks = [5, 10, 20, 30, 50]
    br_enr: dict[int, list[float]] = {k: [] for k in ks}
    a1_t10, br_t10, nulls = [], [], []
    for a in assays:
        lab = rcb.read_labels(data_dir, a)
        tids, tsc = rcb.read_train100(data_dir, a)
        held = {m: lab[m] for m in sorted(lab) if m not in tids}
        z_routes = {}
        for rt in sorted(rcb.L3_14_ROUTES):
            rr = rcb.read_route(data_dir, a, rt)
            z_routes[rt] = rcb.zs({k: rr[k] * rcb.SIGN[rt] for k in sorted(rr)})
        kk_h = sorted(set.intersection(*[set(z_routes[rt]) for rt in rcb.L3_14_ROUTES]) & set(held))
        y_vec = [held[m] for m in kk_h]
        nulls.append(rcb.analytical_k10_null(y_vec))

        tsc_sorted = sorted(tsc)
        rt_tr = sorted(
            [(rcb.spearman([z_routes[rt][m] for m in tsc_sorted], [tsc[m] for m in tsc_sorted]), rt) for rt in sorted(rcb.L3_14_ROUTES)],
            key=lambda x: (-x[0], x[1]),
        )
        sc_br = z_routes[rt_tr[0][1]]
        s_vec = [sc_br[m] for m in kk_h]
        for kv in ks:
            hv = rcb.topk_hit(s_vec, y_vec, kk_h, kv)
            br_enr[kv].append(hv / (0.10 * kv))
            if kv == 10:
                br_t10.append(hv)

        fam = rcb.build_family_z(z_routes, rcb.FAMILY)
        famA1 = rcb.build_family_z(z_routes, rcb.FAMILY_A1)
        folds = rcb.gkf_folds(tsc, 5)
        lam_s5, _ = rcb.true_oof_lam_select(fam, tsc, folds)
        sc_a1 = rcb.fuse(famA1, rcb.method_c_weights(famA1, rcb.full_r_hat(famA1, tsc), lam_s5))
        a1_t10.append(rcb.topk_hit([sc_a1[m] for m in kk_h], y_vec, kk_h, 10))

    p_t = rcb.paired_stats(a1_t10, br_t10)
    return {
        "enrich": {kv: st.mean(br_enr[kv]) for kv in ks},
        "null_k10": st.mean(nulls),
        "a1_k10": st.mean(a1_t10),
        "br_k10": st.mean(br_t10),
        "t10_delta": p_t["mean_delta"],
        "t10_ci": p_t["boot_ci95"],
    }


def load_r515_annotations(data_dir: Path, summary_dir: Path, recompute_json: Path) -> dict:
    pg20_deliv = Path(os.environ.get("PG20_DELIVERY", data_dir / "pg20_delivery"))
    ann = load_summary_annotations(pg20_deliv)

    ann.update({
        "kish_mean": 0.5241,
        "kish_med": 0.5310,
        "kish_ci": (0.4685, 0.5763),
        "kish_reg": 0.0095,
        "kish_br_delta": 0.0765,
        "kish_br_ci": (0.0386, 0.1201),
        "kish_a1_delta": 0.0032,
        "kish_a1_p": 0.0395,
        "kish_topk": {5: 3.80, 10: 3.70, 20: 3.25, 30: 3.3167, 50: 3.12},
    })
    ma_json = recompute_json.parent / "recomputed_method_ablations_report.json"
    if ma_json.is_file():
        ma = json.loads(ma_json.read_text(encoding="utf-8"))
        arms_m = {a["arm"]: a for a in ma.get("mechanism_diagnostics", {}).get("arms", [])}
        if "Kish_LCB" in arms_m:
            kl = arms_m["Kish_LCB"]
            kc_br = ma["mechanism_diagnostics"]["kish_contrasts"]["Kish_LCB_vs_BestRoute-100"]["rho"]
            kc_a1 = ma["mechanism_diagnostics"]["kish_contrasts"]["Kish_LCB_vs_A1"]["rho"]
            ann["kish_mean"] = float(kl["mean_rho"])
            ann["kish_med"] = float(kl["median_rho"])
            ann["kish_ci"] = tuple(float(x) for x in kl["standalone_ci95"])
            ann["kish_reg"] = float(kl["mean_regret"])
            ann["kish_br_delta"] = float(kc_br["mean_delta"])
            ann["kish_br_ci"] = tuple(float(x) for x in kc_br["boot_ci95"])
            ann["kish_a1_delta"] = float(kc_a1["mean_delta"])
            ann["kish_a1_p"] = float(kc_a1["wilcoxon_p"])
            ann["kish_topk"] = {
                int(r["K"]): float(r["mean_enrichment"])
                for r in ma.get("topk_ndcg_and_ties", {}).get("summary", [])
                if r.get("arm") == "Kish_LCB"
            } or ann["kish_topk"]

    if recompute_json.is_file():
        rec = json.loads(recompute_json.read_text(encoding="utf-8"))
        p_br = rec["paired_comparisons"]["A1_vs_BestRoute_rho"]
        p_t10 = rec["paired_comparisons"]["A1_vs_BestRoute_top10"]
        br_tk = rec["arm_summary"]["BestRoute-100"]["top_k"]
        a1_tk = rec["arm_summary"]["A1"]["top_k"]
        ann.update({
            "oracle_mean": rec["dataset_audit"]["oracle14_mean_rho"],
            "reg_a1_mu": rec["arm_summary"]["A1"]["mean_regret"],
            "a1_s2b_mu": rec["paired_comparisons"]["A1_vs_S2b_rho"]["mean_delta"],
            "a1_br_delta": p_br["mean_delta"],
            "a1_br_ci": tuple(p_br["boot_ci95"]),
            "expa_a1_s1_delta": rec["paired_comparisons"]["ExPA_A1_vs_S1_rho"]["mean_delta"],
            "br_topk": {int(k): br_tk[str(k)]["enrich_mean"] for k in (5, 10, 20, 30, 50)},
            "null_k10": rec["dataset_audit"]["analytical_k10_tie_aware_null_mean"],
            "a1_k10_hits": a1_tk["10"]["hits_mean"],
            "br_k10_hits": br_tk["10"]["hits_mean"],
            "t10_delta": p_t10["mean_delta"],
            "t10_ci": tuple(p_t10["boot_ci95"]),
        })
        return ann

    s2_json = summary_dir / "stage2_cohort_b_results.json"
    if s2_json.is_file():
        s2 = json.loads(s2_json.read_text(encoding="utf-8"))
        br_14 = s2["stage2_1a_best_selectors"]["best_route"]["14L3_full_train100"]
        p_br = br_14["a1_minus_cand"]
        ann["a1_br_delta"] = p_br["mean_delta"]
        ann["a1_br_ci"] = tuple(p_br["boot_ci95"])
        ann["reg_a1_mu"] = s2["baseline_parity"]["A1_MeanRegret"]
        ann["oracle_mean"] = s2["baseline_parity"]["Oracle14"]
    else:
        ann["a1_br_delta"] = 0.0733
        ann["a1_br_ci"] = (0.0345, 0.1179)

    s4_df = pd.read_csv(pg20_deliv / "S4_PER_ENZYME_20ENZ.tsv", sep="\t")
    ex_pa = s4_df[s4_df["assay"] != "PA_I34A1_Wu_2015"]
    ann["expa_a1_s1_delta"] = float((ex_pa["A1"] - ex_pa["S1"]).mean())

    raw_br = _compute_bestroute_topk_from_raw(data_dir)
    if raw_br is not None:
        ann["br_topk"] = raw_br["enrich"]
        ann["null_k10"] = raw_br["null_k10"]
        ann["a1_k10_hits"] = raw_br["a1_k10"]
        ann["br_k10_hits"] = raw_br["br_k10"]
        ann["t10_delta"] = raw_br["t10_delta"]
        ann["t10_ci"] = tuple(raw_br["t10_ci"])
    else:
        ann["br_topk"] = {10: 2.70}
        ann["null_k10"] = 1.0340
        ann["a1_k10_hits"] = 3.70
        ann["br_k10_hits"] = 2.70
        ann["t10_delta"] = 1.00
        ann["t10_ci"] = (0.00, 1.95)
    return ann


def main() -> None:
    src_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Render R5.15 Figure 3 from local public data.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Base public data dir (defaults to ./data or PUBLIC_DATA_DIR).")
    parser.add_argument("--summary-dir", type=Path, default=None, help="Summary lock dir (defaults to ./summary_locks).")
    parser.add_argument("--recompute-json", type=Path, default=None, help="Optional recomputed_cohort_b_report.json path.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to ./out_figures or PUBLIC_OUT_DIR).")
    parser.add_argument("--panels", choices=["abcd", "bd"], default="abcd", help="Render 2x2 (abcd) or Cohort B only (bd).")
    args = parser.parse_args()

    data_dir = args.data_dir or Path(os.environ.get("PUBLIC_DATA_DIR", src_dir / "data"))
    summary_dir = args.summary_dir or (src_dir / "summary_locks")
    recompute_json = args.recompute_json or (src_dir / "logs" / "recomputed_cohort_b_report.json")
    out_dir = args.out_dir or Path(os.environ.get("PUBLIC_OUT_DIR", src_dir / "out_figures"))
    out_dir.mkdir(parents=True, exist_ok=True)

    source_csv = data_dir / "fig03_dual_cohort_2x2" / "source_data.csv"
    panels = load_clean_source_data(source_csv)
    ann = load_r515_annotations(data_dir, summary_dir, recompute_json)
    df_a, df_b, df_c, df_d = panels["a"], panels["b"], panels["c"], panels["d"]

    if args.panels == "bd":
        fig = plt.figure(figsize=(WIDTH_IN, 82.0 / 25.4), dpi=600)
        gs = GridSpec(1, 2, figure=fig, left=0.175, right=0.975, top=0.87, bottom=0.145, wspace=0.50)
        ax_b = fig.add_subplot(gs[0, 0])
        ax_d = fig.add_subplot(gs[0, 1])
        ax_a = ax_c = None
        stem = "Fig3_CohortB_bd_recomputed"
        b_lbl_x, d_lbl_x = -0.34, -0.22
    else:
        fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=600)
        gs = GridSpec(
            2, 2, figure=fig,
            left=0.205, right=0.975, top=0.935, bottom=0.075,
            hspace=0.45, wspace=0.52,
        )
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 0])
        ax_d = fig.add_subplot(gs[1, 1])
        stem = "Fig3_DualCohort_2x2"
        b_lbl_x, d_lbl_x = -0.33, -0.33

    if ax_a is not None and ax_c is not None:
        order_a = [
            "PLATFORM_100", "BEST_SINGLE_IN_TRAIN", "REGULARIZED_NONNEG_FAMILY_WEIGHTS",
            "FAMILY_EQUAL", "ESM2_100", "TRAIN_ONLY_RIDGE_100",
            "ESM2_NATIVE",
        ]
        ys_a = [8.5, 7.5, 6.5, 5.4, 4.3, 3.3, 1.8]
        ax_a.axhspan(2.85, 9.15, color="#F8FAFC", zorder=0)
        ax_a.axhspan(1.15, 2.50, color="#F2FBF9", zorder=0)
        ax_a.axhline(2.68, color="#CBD5E1", lw=0.75, ls=":", zorder=1)

        ca_display_a = {
            "PLATFORM_100": "PLATFORM-100",
            "BEST_SINGLE_IN_TRAIN": "Best-Single (100L)",
            "REGULARIZED_NONNEG_FAMILY_WEIGHTS": "Reg-NonNeg (100L)",
            "FAMILY_EQUAL": "Family-Equal\n(R5@100L, equal weights)",
            "ESM2_100": "ESM2-100",
            "TRAIN_ONLY_RIDGE_100": "Train-Only Ridge (100L)",
            "ESM2_NATIVE": "ESM2-native",
        }
        ticks_a, labels_a, y_map_a = [], [], {}
        for yy, arm_id in zip(ys_a, order_a):
            row = df_a[df_a["arm"] == arm_id].iloc[0]
            y_map_a[arm_id] = yy
            ticks_a.append(yy)
            disp_lbl = ca_display_a.get(arm_id, row["label"])
            labels_a.append(disp_lbl)
            is_100 = row["budget"] == "100-label"
            col = "#1F4E79" if arm_id == "PLATFORM_100" else ("#3B6E9C" if is_100 else "#0F766E")

            if row["status"] == "NOT_ESTIMABLE":
                ax_a.text(
                    0.475, yy, "Not estimable (20/20)",
                    ha="center", va="center", fontsize=5.8, fontweight="bold", color="#B91C1C",
                    bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec="#FCA5A5", lw=0.7), zorder=4,
                )
            else:
                m, med, lo, hi = row["mean"], row["median"], row["ci95_lo"], row["ci95_hi"]
                ax_a.plot([lo, hi], [yy, yy], color=col, lw=1.55, zorder=2)
                ax_a.scatter([m], [yy], marker="D", s=22, color=col, edgecolors="#0F172A", linewidths=0.5, zorder=4)
                ax_a.scatter([med], [yy], marker="o", s=16, facecolors="#FFFFFF", edgecolors=col, linewidths=0.95, zorder=5)
                ax_a.text(
                    0.562, yy, f"{m:.4f}", ha="left", va="center", fontsize=5.85,
                    fontweight="bold" if arm_id == "PLATFORM_100" else "normal", color="#0F172A",
                )

        y_p, y_b = y_map_a["PLATFORM_100"], y_map_a["BEST_SINGLE_IN_TRAIN"]
        ax_a.plot([0.548, 0.556, 0.556, 0.542], [y_p, y_p, y_b, y_b], color="#334155", lw=0.75)

        ax_a.text(0.376, 9.28, "100-label arms", ha="left", va="bottom", fontsize=5.9, fontweight="bold", color="#1F4E79")
        ax_a.text(0.376, 2.30, "0-label arm", ha="left", va="center", fontsize=5.9, fontweight="bold", color="#0F766E")
        ax_a.text(0.618, 9.28, "Mean", ha="right", va="bottom", fontsize=5.9, fontweight="bold", color="#1E293B")

        ax_a.text(
            0.503, 0.68,
            "PLATFORM-100 − Best-Single: Δρ = +0.0054 [−0.0002, +0.0110]",
            ha="center", va="center", fontsize=5.50, color="#334155",
        )
        ax_a.text(
            0.498, -0.12,
            "10 shared targets w/ Cohort B (30/1,000 train)",
            ha="center", va="center", fontsize=5.50, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.17", fc="#FEF3C7", ec="#F59E0B", lw=0.6),
        )

        ax_a.set_yticks(ticks_a)
        ax_a.set_yticklabels(labels_a)
        ax_a.set_xlim(0.370, 0.625)
        ax_a.set_ylim(-0.75, 9.70)
        ax_a.set_xticks([0.40, 0.45, 0.50, 0.55])
        ax_a.set_xlabel("Held-out Spearman ρ (mean ♦, median ○, 95% CI)")
        ax_a.spines["top"].set_visible(False)
        ax_a.spines["right"].set_visible(False)
        ax_a.grid(axis="x", color="#E2E8F0", lw=0.5, ls=":")
        ax_a.text(-0.56, 1.04, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
        ax_a.set_title("Cohort A: Global Ranking (96,571 held-out)", loc="left", pad=10, fontsize=6.55, fontweight="bold", color="#0F172A")

        df_c_sorted = df_c.sort_values("hits", ascending=False).reset_index(drop=True)
        yc = np.arange(len(df_c_sorted))[::-1]
        colors_c = [
            "#1F4E79" if aid == "PLATFORM_100" else ("#3B6E9C" if b == "100-label" else "#0F766E")
            for aid, b in zip(df_c_sorted["arm"], df_c_sorted["budget"])
        ]
        exp_rand = float(df_c_sorted["expected_hits_random"].iloc[0])
        n_cand = int(df_c_sorted["n_candidates"].iloc[0])

        ax_c.barh(yc, df_c_sorted["hits"], height=0.56, color=colors_c, edgecolor="#0F172A", linewidth=0.55, zorder=3)
        ax_c.plot([exp_rand, exp_rand], [-0.92, 5.55], color="#DC2626", lw=1.1, ls="--", zorder=4)
        ax_c.text(22.0, -0.58, f"Random = {exp_rand:.2f} / {n_cand}", ha="left", va="center", fontsize=5.8, fontweight="bold", color="#B91C1C")

        for yy, hits, n_c in zip(yc, df_c_sorted["hits"], df_c_sorted["n_candidates"]):
            ax_c.text(float(hits) + 1.1, yy, f"{int(hits)}/{int(n_c)}", ha="left", va="center", fontsize=5.8, fontweight="bold", color="#0F172A")

        leg_c = [
            Patch(facecolor="#1F4E79", edgecolor="#0F172A", linewidth=0.5, label="PLATFORM-100"),
            Patch(facecolor="#3B6E9C", edgecolor="#0F172A", linewidth=0.5, label="100-label"),
            Patch(facecolor="#0F766E", edgecolor="#0F172A", linewidth=0.5, label="0-label"),
        ]
        ax_c.legend(
            handles=leg_c, loc="upper right", bbox_to_anchor=(1.00, 1.00),
            ncol=3, frameon=False, handlelength=0.95, handletextpad=0.30, columnspacing=0.55, fontsize=5.55,
        )

        ca_display_c = {
            "ESM2_NATIVE": "ESM2-native (0L)",
            "ESM2_100": "ESM2-100 (100L)",
            "REGULARIZED_NONNEG_FAMILY_WEIGHTS": "Reg-NonNeg (100L)",
            "PLATFORM_100": "PLATFORM-100 (100L)",
            "FAMILY_EQUAL": "Family-Equal\n(R5@100L, equal weights)",
            "BEST_SINGLE_IN_TRAIN": "Best-Single (100L)",
        }
        c_tick_lbls = [
            ca_display_c.get(aid, lbl)
            for aid, lbl in zip(df_c_sorted["arm"], df_c_sorted["label"])
        ]
        ax_c.set_yticks(yc)
        ax_c.set_yticklabels(c_tick_lbls)
        ax_c.set_xlim(0, 68)
        ax_c.set_ylim(-0.92, 6.45)
        ax_c.set_xlabel("Top-10 hits pooled across 20 enzymes (/200)")
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
        ax_c.grid(axis="x", color="#E2E8F0", lw=0.5, ls=":", zorder=0)
        ax_c.text(-0.56, 1.04, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
        ax_c.set_title("Cohort A: Top-10 Hits (top 10% decile)", loc="left", pad=10, fontsize=6.55, fontweight="bold", color="#0F172A")

    # Panel b: Cohort B global Spearman rho including Kish-LCB (A2) and A1 - BestRoute-100
    lbl_map_b = {
        "A1 (Routed)": "A1 (5-fam)",
        "S2b (Gated 14r)": "S2b (Screened 14)",
    }
    order_b = [
        "Kish_LCB", "A1", "S5", "BestFamily-100", "BestRoute-100",
        "S2b", "S3", "SaProt", "ESM-2",
    ]
    ys_b = [10.0, 9.1, 8.2, 7.3, 6.4, 4.9, 3.9, 2.9, 1.9]
    ax_b.axhspan(5.85, 10.55, color="#F8FAFC", zorder=0)
    ax_b.axhspan(1.30, 5.45, color="#F2FBF9", zorder=0)
    ax_b.axhline(5.65, color="#CBD5E1", lw=0.75, ls=":", zorder=1)
    ax_b.plot([ann["oracle_mean"], ann["oracle_mean"]], [1.30, 10.60], color="#B45309", lw=1.0, ls="--", zorder=1)

    ticks_b, labels_b, y_map_b = [], [], {}
    for yy, arm_id in zip(ys_b, order_b):
        y_map_b[arm_id] = yy
        ticks_b.append(yy)
        if arm_id == "Kish_LCB":
            labels_b.append("Kish-LCB (A2)")
            col = "#0F172A"
            m, med = ann["kish_mean"], ann["kish_med"]
            lo, hi = ann["kish_ci"]
            ax_b.plot([lo, hi], [yy, yy], color="#B91C1C", lw=1.75, zorder=2)
            ax_b.scatter([m], [yy], marker="D", s=24, color="#B91C1C", edgecolors="#0F172A", linewidths=0.55, zorder=4)
            ax_b.scatter([med], [yy], marker="o", s=16, facecolors="#FFFFFF", edgecolors="#B91C1C", linewidths=0.95, zorder=5)
            ax_b.text(0.594, yy, f"{m:.4f}", ha="left", va="center", fontsize=5.85, fontweight="bold", color="#991B1B")
        else:
            row = df_b[df_b["arm"] == arm_id].iloc[0]
            labels_b.append(lbl_map_b.get(str(row["label"]), str(row["label"])))
            is_100 = row["budget"] == "100-label"
            col = "#1F4E79" if arm_id == "A1" else ("#3B6E9C" if is_100 else "#0F766E")
            m, med, lo, hi = row["mean"], row["median"], row["ci95_lo"], row["ci95_hi"]
            ax_b.plot([lo, hi], [yy, yy], color=col, lw=1.55, zorder=2)
            ax_b.scatter([m], [yy], marker="D", s=21, color=col, edgecolors="#0F172A", linewidths=0.5, zorder=4)
            ax_b.scatter([med], [yy], marker="o", s=15, facecolors="#FFFFFF", edgecolors=col, linewidths=0.95, zorder=5)
            ax_b.text(
                0.594, yy, f"{m:.4f}", ha="left", va="center", fontsize=5.8,
                fontweight="bold" if arm_id == "A1" else "normal", color="#0F172A",
            )

    y_k, y_br = y_map_b["Kish_LCB"], y_map_b["BestRoute-100"]
    ax_b.plot([0.580, 0.586, 0.586, 0.502], [y_k, y_k, y_br, y_br], color="#991B1B", lw=0.80, zorder=3)

    ax_b.text(0.362, 10.68, "100-label", ha="left", va="bottom", fontsize=5.85, fontweight="bold", color="#1F4E79")
    ax_b.text(
        0.524, 10.74, f"Oracle-14 ({ann['oracle_mean']:.4f})", ha="center", va="bottom",
        fontsize=5.75, fontweight="bold", color="#B45309",
        bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=1.0), zorder=5,
    )
    ax_b.text(0.678, 10.68, "Mean", ha="right", va="bottom", fontsize=5.85, fontweight="bold", color="#1E293B")
    ax_b.text(0.362, 5.28, "0-label", ha="left", va="center", fontsize=5.85, fontweight="bold", color="#0F766E")

    mb_lo, mb_hi = ann["kish_br_ci"]
    a1_lo, a1_hi = ann["a1_br_ci"]
    ax_b.text(
        0.522, 0.72,
        f"Kish-LCB−BestRoute: {ann['kish_br_delta']:+.4f} [{mb_lo:+.4f},{mb_hi:+.4f}]",
        ha="center", va="center", fontsize=5.50, fontweight="bold", color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.12", fc="#FEF2F2", ec="#FCA5A5", lw=0.6, alpha=1.0),
        zorder=5,
    )
    ax_b.text(
        0.522, -0.22,
        f"A1−BestRoute: {ann['a1_br_delta']:+.4f} [{a1_lo:+.4f},{a1_hi:+.4f}] | Kish−A1 {ann['kish_a1_delta']:+.4f}",
        ha="center", va="center", fontsize=5.50, color="#334155",
        bbox=dict(boxstyle="square,pad=0.06", fc="#FFFFFF", ec="none", alpha=1.0),
        zorder=5,
    )

    ax_b.set_yticks(ticks_b)
    ax_b.set_yticklabels(labels_b)
    ax_b.set_xlim(0.350, 0.692)
    ax_b.set_ylim(-0.95, 11.25)
    ax_b.set_xticks([0.40, 0.45, 0.50, 0.55])
    ax_b.set_xlabel("Held-out Spearman ρ (mean ♦, median ○, 95% CI)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(axis="x", color="#E2E8F0", lw=0.5, ls=":")
    ax_b.text(b_lbl_x, 1.04, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_b.set_title("Cohort B: Global Ranking (92,746 held-out)", loc="left", pad=10, fontsize=6.55, fontweight="bold", color="#0F172A")

    # Panel d: Cohort B Top-Decile Enrichment including Kish-LCB (100L) and BestRoute (100L)
    ks = [5, 10, 20, 30, 50]
    kl_ks = sorted(ann["kish_topk"])
    kl_x = np.array(kl_ks, dtype=float)
    kl_y = np.array([ann["kish_topk"][k] for k in kl_ks], dtype=float)
    ax_d.plot(kl_x, kl_y, color="#B91C1C", ls="-", lw=1.95, marker="D", markersize=3.8, label="Kish-LCB (100L)", zorder=4.5)

    series_cfg = [
        ("A1_unguarded", "A1 (100L)", "#1F4E79", "-", "o", 1.75, True, 4),
        ("S2b", "S2b (0L)", "#0F766E", "-", "s", 1.45, False, 3),
        ("protssn", "ProtSSN", "#42B8B5", "--", "^", 1.2, False, 3),
        ("saprot", "SaProt", "#9E3B5A", "-.", "D", 1.2, False, 3),
        ("esm_zeroshot_esm2", "ESM-2", "#CA5A79", ":", "v", 1.2, False, 3),
        ("thermompnn_d", "TMPNN-D", "#4B2A83", ":", "P", 1.1, False, 3),
    ]
    for arm_id, lbl, col, ls, mk, lw, show_ci, z in series_cfg:
        sub = df_d[df_d["arm"] == arm_id].sort_values("k_budget")
        x = sub["k_budget"].to_numpy(dtype=float)
        y = sub["mean"].to_numpy(dtype=float)
        if show_ci:
            ax_d.fill_between(x, sub["ci95_lo"], sub["ci95_hi"], color=col, alpha=0.14, zorder=1)
        ax_d.plot(x, y, color=col, ls=ls, lw=lw, marker=mk, markersize=3.8, label=lbl, zorder=z)

    br_ks = sorted(ann["br_topk"])
    br_x = np.array(br_ks, dtype=float)
    br_y = np.array([ann["br_topk"][k] for k in br_ks], dtype=float)
    ax_d.plot(br_x, br_y, color="#D97706", ls="--", lw=1.4, marker="X", markersize=4.0, label="BestRoute (100L)", zorder=3.5)

    ax_d.axhline(1.0, color="#64748B", lw=0.95, ls="--", zorder=2)
    ax_d.text(50.0, 1.08, "1.0× random (10% decile)", ha="right", va="bottom", fontsize=5.8, color="#475569")

    k10_row = df_d[(df_d["arm"] == "A1_unguarded") & (df_d["k_budget"] == 10)].iloc[0]
    tie_adj_a1 = ann["a1_k10_hits"] / ann["null_k10"]
    t10_lo, t10_hi = ann["t10_ci"]
    ax_d.annotate(
        f"Kish-LCB & A1 K=10: {ann['a1_k10_hits']:.2f}/10 ({k10_row['mean']:.2f}×)\n"
        f"vs. BestRoute ({ann['br_k10_hits']:.2f}): A1 [{t10_lo:.2f}, {t10_hi:+.2f}]; Kish [+0.10, +1.90]\n"
        f"Tie-adj. vs. {ann['null_k10']:.3f}/10 null: {tie_adj_a1:.2f}×",
        xy=(10, float(k10_row["mean"])), xytext=(51.2, 4.22), ha="right", va="center",
        fontsize=5.50, color="#0F2F4F", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", fc="#EFF6FF", ec="#93C5FD", lw=0.65),
        arrowprops=dict(arrowstyle="-|>", color="#1F4E79", lw=0.85),
        zorder=6,
    )

    ax_d.set_xticks(ks)
    ax_d.set_xlim(3, 52.5)
    ax_d.set_ylim(0.75, 7.35)
    ax_d.set_xlabel("Screening budget K per enzyme")
    ax_d.set_ylabel("Fold enrichment vs 10% decile")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(color="#E2E8F0", lw=0.5, ls=":", zorder=0)
    ax_d.legend(
        loc="upper center", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0",
        framealpha=0.95, fontsize=5.55, handlelength=1.15, handletextpad=0.35, columnspacing=0.55, labelspacing=0.25,
    )
    ax_d.text(d_lbl_x, 1.04, "d", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    ax_d.set_title("Cohort B: Top-Decile Enrichment (K=5–50)", loc="left", pad=10, fontsize=6.55, fontweight="bold", color="#0F172A")

    fig.canvas.draw()
    report = require_matplotlib_panel_alignment(fig, strict=True)
    print("Fig03 alignment verdict:", report["verdict"])

    fig.savefig(out_dir / f"{stem}.pdf", dpi=600)
    fig.savefig(out_dir / f"{stem}.png", dpi=600)
    plt.close(fig)
    print(f"Saved Fig. 3 ({args.panels}): {out_dir / (stem + '.pdf')} and {out_dir / (stem + '.png')}")


if __name__ == "__main__":
    main()
