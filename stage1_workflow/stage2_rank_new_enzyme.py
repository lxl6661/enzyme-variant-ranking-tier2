#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2 User-Facing Enzyme Variant Ranking, 2D Activity-Stability Pareto, and Empirical Prediction-Set Filtering.

End-to-end user entrypoint consuming:
  - Standardized Stage 1 predictor CSV outputs (directory containing <adapter_id>.csv with candidate + score columns)
  - stage1_model_registry.tsv (canonical family membership & biophysical signs)
  - Optional calibration_labels.csv (columns: candidate, y) for Low-N calibration (N=0 uses frozen S2b/S3;
    N>=10 uses regularized 5-family simplex A1 + Kish-LCB with inner 5-fold position-grouped CV)

Produces:
  - ranked_candidates.tsv (all candidates with family z-scores, S2b, S3_Uniform5Fam, A1, Stability score,
    Pareto front rank, and empirical prediction-set assignment {0}=safe / {1}=LoF / {0,1}=abstain)
  - ranking_summary.json (learned family weights, lambda*, calibration stats, abstention rate, Pareto counts)

Zero hardcoded workstation paths; runs in <2 seconds on CPU.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

LAM_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MUT_RE = re.compile(r"^[A-Z](\d+)[A-Z]$")


def zscore(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    m = np.isfinite(a)
    out = np.full_like(a, np.nan)
    if m.sum() < 2:
        out[m] = 0.0
        return out
    sd = float(np.std(a[m]))
    out[m] = (a[m] - float(np.mean(a[m]))) / (sd if sd > 1e-15 else 1.0)
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    ra, rb = rankdata(a[m]), rankdata(b[m])
    ra -= ra.mean(); rb -= rb.mean()
    da, db = math.sqrt(float(np.dot(ra, ra))), math.sqrt(float(np.dot(rb, rb)))
    return float(np.dot(ra, rb) / (da * db)) if da > 1e-15 and db > 1e-15 else float("nan")


def method_c_vec(rh: np.ndarray, lam: float) -> np.ndarray:
    k = rh.size
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    pos_r2 = np.maximum(np.nan_to_num(rh, nan=0.0), 0.0) ** 2
    s = float(pos_r2.sum())
    if s <= 1e-15 or lam <= 0.0:
        return w0
    return (1.0 - lam) * w0 + lam * (pos_r2 / s)


def parse_pos(cand: str) -> int:
    toks = re.split(r"[:/]", cand)
    for t in toks:
        m = MUT_RE.match(t.strip())
        if m:
            return int(m.group(1))
    return -1


def make_pos_folds(positions: np.ndarray, k: int = 5) -> list[np.ndarray]:
    uniq = sorted(set(int(p) for p in positions if p >= 0))
    if len(uniq) < 2:
        return []
    k = min(k, len(uniq))
    fmap = {p: i % k for i, p in enumerate(uniq)}
    folds = [[] for _ in range(k)]
    for i, p in enumerate(positions):
        if int(p) >= 0:
            folds[fmap[int(p)]].append(i)
    return [np.array(f, dtype=np.int64) for f in folds if f]


def pareto_front_ranks(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-dominated sorting ranks (1 = Pareto front maximizing both x and y)."""
    n = len(x)
    ranks = np.zeros(n, dtype=np.int64)
    remaining = set(range(n))
    cur = 1
    while remaining:
        rem = sorted(remaining)
        front = []
        for i in rem:
            dom = False
            for j in rem:
                if i != j and x[j] >= x[i] and y[j] >= y[i] and (x[j] > x[i] or y[j] > y[i]):
                    dom = True
                    break
            if not dom:
                front.append(i)
        for i in front:
            ranks[i] = cur
            remaining.remove(i)
        cur += 1
    return ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", required=True, type=Path, help="Directory of standardized Stage 1 CSVs (<adapter_id>.csv)")
    ap.add_argument("--registry", type=Path, default=Path(__file__).resolve().parent / "stage1_model_registry.tsv")
    ap.add_argument("--calibration-csv", type=Path, default=None, help="Optional CSV with columns candidate,y")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--alpha", type=float, default=0.10, help="Target empirical miscoverage for LoF prediction sets")
    ap.add_argument("--allow-noncommercial", action="store_true", help="Allow Non-Commercial routes (ESM-C, ESM-3, ProtSSN, ThermoFusion, Proust)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reg = {}
    with args.registry.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            reg[r["adapter_id"]] = r

    # Load Stage 1 route CSVs enforcing L1/L2/L4 & license governance
    VOTING_FAMILIES = ("F1_seq", "F2_retr", "F3_evol", "F4_struct", "F5_stab")
    NC_ADAPTERS = {"esmc_zeroshot", "esm3_zeroshot", "protssn", "thermofusion", "proust"}
    L1_L2_EXCLUDED = {"evcouplings", "tmprot", "ephod", "catopt", "easifa", "esm_mc_dropout", "dynamics_bfactor"}
    route_scores = {}
    routes_excluded_governance = {}
    all_cands = set()
    for p in sorted(args.scores_dir.glob("*.csv")):
        aid = p.stem
        if aid not in reg:
            routes_excluded_governance[aid] = "unregistered_adapter"
            continue
        row_reg = reg[aid]
        fam = row_reg.get("family", "")
        if fam not in VOTING_FAMILIES:
            routes_excluded_governance[aid] = f"non_voting_family:{fam}"
            continue
        if aid in L1_L2_EXCLUDED or row_reg.get("active_pg14", "").lower().startswith(("pruned", "site ")) or "absolute tm" in row_reg.get("active_stab14", "").lower():
            routes_excluded_governance[aid] = "excluded_L1_or_L2_governance"
            continue
        is_nc = (aid in NC_ADAPTERS) or ("non-commercial" in row_reg.get("license_tier", "").lower())
        if is_nc and not args.allow_noncommercial:
            routes_excluded_governance[aid] = "excluded_noncommercial_license"
            continue
        if row_reg.get("active_default_voting", "yes").strip().lower() == "no" and not (is_nc and args.allow_noncommercial):
            routes_excluded_governance[aid] = "registry_active_default_voting_no"
            continue
        sign_str = row_reg["biophysical_sign"].split()[0]
        try:
            sign = float(sign_str)
        except ValueError:
            routes_excluded_governance[aid] = "invalid_sign"
            continue
        if sign == 0.0:
            routes_excluded_governance[aid] = "zero_weight_annotation"
            continue
        sc_col = reg[aid]["score_column"]
        d = {}
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            rd = csv.DictReader(fh)
            use = sc_col if (rd.fieldnames and sc_col in rd.fieldnames) else None
            if use is None and rd.fieldnames:
                cands_c = [c for c in rd.fieldnames if c not in ("candidate", "n_mut", "note", "detail", "score_direction", "unit")]
                use = cands_c[0] if cands_c else None
            if use is None:
                continue
            for r in rd:
                c = (r.get("candidate") or "").strip()
                if not c or c == "WT":
                    continue
                try:
                    v = float(r[use])
                    if math.isfinite(v):
                        d[c] = sign * v
                except Exception:
                    pass
        if d:
            route_scores[aid] = d
            all_cands.update(d.keys())

    assert route_scores, f"No valid Stage 1 score CSVs found in {args.scores_dir}"
    cands = sorted(all_cands)
    n = len(cands)
    z_routes = {}
    for aid, d in route_scores.items():
        arr = np.array([d.get(c, np.nan) for c in cands], dtype=np.float64)
        z_routes[aid] = zscore(arr)

    # Aggregate into available families (F1..F5)
    fam_members = {}
    for aid in sorted(z_routes):
        fam = reg[aid]["family"]
        if fam in ("F1_seq", "F2_retr", "F3_evol", "F4_struct", "F5_stab"):
            fam_members.setdefault(fam, []).append(aid)
    fam_names = sorted(fam_members.keys())
    X_fam = np.column_stack([
        zscore(np.nanmean(np.vstack([z_routes[a] for a in fam_members[f]]), axis=0))
        for f in fam_names
    ])

    voting_routes = sorted(a for f in fam_names for a in fam_members[f])
    s2b = np.nanmean(np.vstack([z_routes[a] for a in voting_routes]), axis=0)
    s3_uniform = np.nanmean(X_fam, axis=1)
    stab_score = X_fam[:, fam_names.index("F5_stab")] if "F5_stab" in fam_names else np.zeros(n)

    # Optional Low-N calibration
    cal_map = {}
    if args.calibration_csv is not None and args.calibration_csv.is_file():
        with args.calibration_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                c = (r.get("candidate") or r.get("mutant") or "").strip()
                yv = r.get("y") if "y" in r else r.get("DMS_score")
                if c and yv is not None:
                    cal_map[c] = float(yv)

    tr_idx = np.array([i for i, c in enumerate(cands) if c in cal_map and np.all(np.isfinite(X_fam[i]))], dtype=np.int64)
    weights = np.full(len(fam_names), 1.0 / len(fam_names), dtype=np.float64)
    best_lam = 0.0
    mode_used = "zero_label_S3_Uniform5Fam"

    if tr_idx.size >= 10:
        y_tr = np.array([cal_map[cands[i]] for i in tr_idx], dtype=np.float64)
        pos_tr = np.array([parse_pos(cands[i]) for i in tr_idx], dtype=np.int64)
        folds = make_pos_folds(pos_tr, 5)
        best_l, best_r = 0.5, -9.0
        if len(folds) >= 2:
            preds, ys = {l: [] for l in LAM_GRID}, {l: [] for l in LAM_GRID}
            for fl in folds:
                m = np.ones(tr_idx.size, dtype=bool); m[fl] = False
                rh = np.array([spearman(X_fam[tr_idx[m], j], y_tr[m]) for j in range(len(fam_names))])
                for l in LAM_GRID:
                    w = method_c_vec(rh, l)
                    preds[l].extend((X_fam[tr_idx[fl]] @ w).tolist())
                    ys[l].extend(y_tr[fl].tolist())
            for l in LAM_GRID:
                if len(preds[l]) >= 5:
                    r = spearman(np.array(preds[l]), np.array(ys[l]))
                    if math.isfinite(r) and r > best_r + 1e-12:
                        best_r, best_l = r, l
        rh_all = np.array([spearman(X_fam[tr_idx, j], y_tr) for j in range(len(fam_names))])
        weights = method_c_vec(rh_all, best_l)
        best_lam = best_l
        mode_used = "calibrated_A1_simplex"

    sc_a1 = X_fam @ weights
    pareto_rk = pareto_front_ranks(sc_a1, stab_score)

    # Empirical prediction sets if >=20 calibration labels (fit-only Q25 + textbook inverted_cdf + unlabeled-only counts)
    pred_sets = ["NA"] * n
    conf_meta = {"computed": False}
    tr_set = set(tr_idx.tolist())
    if tr_idx.size >= 20:
        y_tr = np.array([cal_map[cands[i]] for i in tr_idx], dtype=np.float64)
        pos_tr = np.array([parse_pos(cands[i]) for i in tr_idx], dtype=np.int64)
        ord_tr = np.argsort(pos_tr, kind="mergesort")
        half = tr_idx.size // 2
        thr_fit = float(np.percentile(y_tr[ord_tr[:half]], 25))
        y_fit = (y_tr[ord_tr[:half]] <= thr_fit).astype(int)
        y_cal = (y_tr[ord_tr[half:]] <= thr_fit).astype(int)
        if len(np.unique(y_fit)) == 2 and len(np.unique(y_cal)) == 2:
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
            clf.fit((-sc_a1[tr_idx[ord_tr[:half]]]).reshape(-1, 1), y_fit)
            p_cal = clf.predict_proba((-sc_a1[tr_idx[ord_tr[half:]]]).reshape(-1, 1))[:, 1]
            p_true = np.where(y_cal == 1, p_cal, 1.0 - p_cal)
            n_cal = len(y_cal)
            qlvl = min(1.0, math.ceil((n_cal + 1) * (1.0 - args.alpha)) / float(n_cal))
            qhat = float(np.quantile(1.0 - p_true, qlvl, method="inverted_cdf"))
            p_all = clf.predict_proba((-sc_a1).reshape(-1, 1))[:, 1]
            in_0 = p_all <= qhat + 1e-12
            in_1 = (1.0 - p_all) <= qhat + 1e-12
            for i in range(n):
                if i in tr_set:
                    pred_sets[i] = "LABELED_CALIBRATION"
                elif in_0[i] and not in_1[i]:
                    pred_sets[i] = "{0}_safe"
                elif in_1[i] and not in_0[i]:
                    pred_sets[i] = "{1}_LoF"
                elif in_0[i] and in_1[i]:
                    pred_sets[i] = "{0,1}_abstain"
                else:
                    pred_sets[i] = "{}_empty"
            unlab_sets = [pred_sets[i] for i in range(n) if i not in tr_set]
            conf_meta = {
                "computed": True,
                "alpha": args.alpha,
                "quantile_method": "inverted_cdf",
                "q25_threshold_fit_only": round(thr_fit, 6),
                "qhat": round(qhat, 6),
                "n_labeled_excluded_from_counts": int(len(tr_set)),
                "n_unlabeled_evaluated": len(unlab_sets),
                "n_safe_singleton_unlabeled": unlab_sets.count("{0}_safe"),
                "n_lof_singleton_unlabeled": unlab_sets.count("{1}_LoF"),
                "n_abstain_unlabeled": unlab_sets.count("{0,1}_abstain"),
                "n_empty_unlabeled": unlab_sets.count("{}_empty"),
                "note": "Empirical prediction sets evaluated strictly on unlabeled candidates (fit-only Q25, textbook inverted_cdf order statistic; not a formal finite-sample split-conformal guarantee when A1 weights are fitted on calibration labels).",
            }

    out_df = pd.DataFrame({
        "candidate": cands,
        "S2b_route_equal_z": np.round(s2b, 6),
        "S3_uniform_family_z": np.round(s3_uniform, 6),
        "A1_calibrated_score": np.round(sc_a1, 6),
        "StabChip_F5_z": np.round(stab_score, 6),
        "Pareto_front_rank": pareto_rk,
        "Empirical_LoF_pred_set": pred_sets,
        "is_calibration_label": [c in cal_map for c in cands],
    })
    for j, f in enumerate(fam_names):
        out_df[f"fam_{f}"] = np.round(X_fam[:, j], 6)
    out_df = out_df.sort_values(["Pareto_front_rank", "A1_calibrated_score"], ascending=[True, False])
    out_df.to_csv(args.out_dir / "ranked_candidates.tsv", sep="\t", index=False)

    summary = {
        "mode_used": mode_used,
        "n_candidates": n,
        "n_calibration_labels": int(tr_idx.size),
        "routes_loaded": voting_routes,
        "routes_excluded_governance": routes_excluded_governance,
        "families": fam_names,
        "best_lambda": best_lam,
        "family_weights": {f: round(float(w), 6) for f, w in zip(fam_names, weights)},
        "n_pareto_front1": int((pareto_rk == 1).sum()),
        "empirical_prediction_sets": conf_meta,
    }
    (args.out_dir / "ranking_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
