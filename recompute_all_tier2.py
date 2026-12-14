#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean-Room Tier-2 Recomputation Suite for ACS Synthetic Biology (Option A & Option B).

Strictly reads ONLY staged per-variant CSV/TSV inputs under ./data/ (plus ./data/gap_b/ddgnorm_sources.yaml).
NEVER reads pre-computed 07_delivery tables, locked summary JSONs, or legacy source_data.csv.
Automatically detects Option A (Full 14/18 routes) vs Option B (Permissive routes only, zero NC columns).
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize
from scipy.stats import binomtest, fisher_exact, rankdata, spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score

SEED = 20261130
LAM_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)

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
AA_CHG = {"R": 1.0, "K": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}
AA_AROM = {"F": 1.0, "W": 1.0, "Y": 1.0, "H": 0.5}
AA_POL = {"N": 1.0, "Q": 1.0, "S": 1.0, "T": 1.0, "Y": 0.5, "C": 0.5, "D": 1.0, "E": 1.0, "K": 1.0, "R": 1.0, "H": 1.0}


def zscore(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    m = np.isfinite(a)
    out = np.full_like(a, np.nan)
    if m.sum() < 2:
        out[m] = 0.0
        return out
    mu = float(np.mean(a[m]))
    sd = float(np.std(a[m]))
    if sd < 1e-15:
        sd = 1.0
    out[m] = (a[m] - mu) / sd
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m], b[m]
    if np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return float("nan")
    ra = rankdata(a, method="average")
    rb = rankdata(b, method="average")
    ra -= ra.mean()
    rb -= rb.mean()
    da = math.sqrt(float(np.dot(ra, ra)))
    db = math.sqrt(float(np.dot(rb, rb)))
    return float(np.dot(ra, rb) / (da * db)) if (da > 1e-15 and db > 1e-15) else float("nan")


def col_spearmans(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([spearman(X[:, j], y) for j in range(X.shape[1])], dtype=np.float64)


def method_c_vec(rh: np.ndarray, lam: float) -> np.ndarray:
    k = rh.size
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    pos_r2 = np.maximum(np.nan_to_num(rh, nan=0.0), 0.0) ** 2
    s = float(pos_r2.sum())
    if s <= 1e-15 or lam <= 0.0:
        return w0
    return (1.0 - lam) * w0 + lam * (pos_r2 / s)


def make_pos_folds(pos_tr: np.ndarray, k: int = 5) -> list[np.ndarray]:
    uniq = sorted(set(int(p) for p in pos_tr if p >= 0))
    if len(uniq) < 2:
        return []
    k = min(k, len(uniq))
    fmap = {p: i % k for i, p in enumerate(uniq)}
    folds = [[] for _ in range(k)]
    for i, p in enumerate(pos_tr):
        if int(p) >= 0:
            folds[fmap[int(p)]].append(i)
    return [np.array(f, dtype=np.int64) for f in folds if f]


def split_conformal_cov(sc_fit, y_fit, sc_cal, y_cal, sc_te, y_te, alpha=0.10, q_method="inverted_cdf"):
    if len(np.unique(y_fit)) < 2 or len(np.unique(y_cal)) < 2 or len(np.unique(y_te)) < 2:
        return None
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    clf.fit(sc_fit.reshape(-1, 1), y_fit)
    p_cal = clf.predict_proba(sc_cal.reshape(-1, 1))[:, 1]
    p_te = clf.predict_proba(sc_te.reshape(-1, 1))[:, 1]
    p_true = np.where(y_cal == 1, p_cal, 1.0 - p_cal)
    n_cal = len(y_cal)
    qlvl = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / float(n_cal))
    qhat = float(np.quantile(1.0 - p_true, qlvl, method=q_method))
    in_0 = p_te <= qhat + 1e-12
    in_1 = (1.0 - p_te) <= qhat + 1e-12
    cov = float(np.where(y_te == 1, in_1, in_0).mean())
    pred_pos_only = in_1 & (~in_0)
    n_neg = int((y_te == 0).sum())
    fpr = float((pred_pos_only & (y_te == 0)).sum()) / float(n_neg) if n_neg > 0 else 0.0
    cov_arr = np.where(y_te == 1, in_1, in_0)
    non_empty = in_0 | in_1
    return {
        "coverage": cov,
        "fpr": fpr,
        "p_te": p_te,
        "y_te": y_te,
        "n_ev": int(len(y_te)),
        "n_covered": int(cov_arr.sum()),
        "n_non_empty": int(non_empty.sum()),
        "n_non_empty_covered": int((cov_arr & non_empty).sum()),
    }


# ---------------------------------------------------------------------------
# 1. ActChip PG20 & PG30
# ---------------------------------------------------------------------------
SIGN = {
    "esm_zeroshot_esm2": 1.0, "esm_zeroshot_esm1v": 1.0, "esm_zeroshot_esm1b": 1.0,
    "esmc_zeroshot": 1.0, "esm3_zeroshot": 1.0,
    "tranception": 1.0, "tranception_retrieval": 1.0, "gemme": 1.0,
    "protssn": 1.0, "saprot": 1.0,
    "thermompnn": -1.0, "thermompnn_d": -1.0, "rasp": -1.0, "janusddg": 1.0,
}
MAINCOL = {
    "esm_zeroshot_esm2": "esm_indep_sum", "esm_zeroshot_esm1v": "esm_indep_sum",
    "esm_zeroshot_esm1b": "esm_indep_sum", "esmc_zeroshot": "esmc_indep_sum",
    "esm3_zeroshot": "esm3_indep_sum", "tranception": "tranception_score",
    "tranception_retrieval": "tranception_score", "gemme": "gemme_norm_pred",
    "protssn": "protssn_score", "saprot": "saprot_score",
    "thermompnn": "ddg_additive_sum", "thermompnn_d": "ddg_additive_sum",
    "rasp": "rasp_ddg", "janusddg": "janusddg_ddg",
}
CA_TAG = {
    "ANCSZ_Hobbs_2022": "ANCSZ", "CASP3_HUMAN_Roychowdhury_2020": "CASP3",
    "CP2C9_HUMAN_Amorosi_2021_activity": "CP2C9", "ESTA_BACSU_Nutschel_2020": "LipaseA",
    "HSP82_YEAST_Flynn_2019": "HSP82", "MTHR_HUMAN_Weile_2021": "MTHR",
    "Q59976_STRSQ_Romero_2015": "Bgl3", "RNC_ECOLI_Weeks_2023": "RNC",
    "SERC_HUMAN_Xie_2023": "SERC", "VKOR1_HUMAN_Chiasson_2020_activity": "VKOR1",
}


def read_csv_score_map(path: Path, col: str | None) -> dict[str, float]:
    if not path.is_file():
        return {}
    out = {}
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        rd = csv.DictReader(fh)
        if not rd.fieldnames:
            return {}
        use = col if (col and col in rd.fieldnames) else None
        if use is None:
            cand = [c for c in rd.fieldnames if c not in ("candidate", "n_mut", "note", "detail", "score_direction", "unit")]
            use = cand[0] if cand else None
        if use is None:
            return {}
        for r in rd:
            c = (r.get("candidate") or "").strip()
            if not c or c == "WT":
                continue
            try:
                v = float(r[use])
                if math.isfinite(v):
                    out[c] = v
            except Exception:
                pass
    return out


def parse_mut_pos(m: str) -> int:
    mm = re.match(r"^[A-Z](\d+)[A-Z]$", m or "")
    return int(mm.group(1)) if mm else -1


def recompute_actchip(root: Path, is_option_b: bool) -> dict:
    print("[Tier-2 · 1/6] ActChip PG20 & PG30...", flush=True)
    pg20_dir = root / "data" / "pg20"
    ca_dir = root / "data" / "pg30_cohort_a"

    assays20 = sorted(json.loads((pg20_dir / "cohort_b_assays.json").read_text(encoding="utf-8"))["assays"])
    routes_avail = [
        "esm_zeroshot_esm2", "esm_zeroshot_esm1v", "esm_zeroshot_esm1b",
        "tranception", "tranception_retrieval", "gemme", "saprot",
        "thermompnn", "thermompnn_d", "rasp", "janusddg",
    ]
    if not is_option_b:
        routes_avail += ["esmc_zeroshot", "esm3_zeroshot", "protssn"]

    fams_all = {
        "F1_seq": [r for r in ("esm_zeroshot_esm2", "esm_zeroshot_esm1v", "esm_zeroshot_esm1b", "esmc_zeroshot", "esm3_zeroshot") if r in routes_avail],
        "F2_retr": ["tranception", "tranception_retrieval"],
        "F3_evol": ["gemme"],
        "F4_struct": [r for r in ("protssn", "saprot") if r in routes_avail],
        "F5_stab": ["thermompnn", "thermompnn_d", "rasp", "janusddg"],
    }
    fams_a1 = dict(fams_all)
    fams_a1["F2_retr"] = ["tranception_retrieval"]

    # Load Cohort A labels
    te_cl, tr_cl = {}, {}
    with (ca_dir / "TEST_LABELS_RESTRICTED.csv").open("r", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            te_cl.setdefault(r["assay_id"], {})[r["mutation"]] = float(r["DMS_score"])
    with (ca_dir / "TRAIN_LABELS_N100.csv").open("r", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            tr_cl.setdefault(r["assay_id"], {})[r["mutation"]] = float(r["DMS_score"])

    enz_res = {}
    for cohort, alist in [("PG20", assays20), ("EXT10", sorted(CA_TAG.keys()))]:
        for assay in alist:
            if cohort == "PG20":
                lab = {}
                with (pg20_dir / "09_labels" / f"{assay}.csv").open("r", encoding="utf-8-sig") as fh:
                    for r in csv.DictReader(fh):
                        lab[r["mutant"].strip()] = float(r["DMS_score"])
                tr_map = {}
                with (pg20_dir / "10_training" / f"{assay}.train100.csv").open("r", encoding="utf-8-sig") as fh:
                    for r in csv.DictReader(fh):
                        tr_map[r["mutant"].strip()] = float(r["DMS_score"])
                raw = {rt: read_csv_score_map(pg20_dir / "l3_route_scores" / f"{assay}.{rt}__{rt}.csv", MAINCOL.get(rt)) for rt in routes_avail}
            else:
                lab, tr_map = te_cl[assay], tr_cl[assay]
                tag = CA_TAG[assay]
                raw = {}
                for rt in routes_avail:
                    p1 = ca_dir / "raw_route_scores" / f"{tag}.{rt}.csv"
                    p2 = ca_dir / "ext10_runs" / f"{assay}.{rt}.csv"
                    d1 = read_csv_score_map(p1, MAINCOL.get(rt))
                    raw[rt] = d1 if len(d1) > 1 else read_csv_score_map(p2, MAINCOL.get(rt))

            allkeys = sorted(set(lab) | set(tr_map))
            idx = {m: i for i, m in enumerate(allkeys)}
            n = len(allkeys)
            y = np.array([lab[m] if m in lab else tr_map[m] for m in allkeys], dtype=np.float64)
            pos = np.array([parse_mut_pos(m) for m in allkeys], dtype=np.int64)
            tr100_idx = np.array([idx[m] for m in sorted(tr_map)], dtype=np.int64)
            tr_set = set(tr100_idx.tolist())
            ev100_idx = np.array([idx[m] for m in sorted(lab) if idx[m] not in tr_set], dtype=np.int64)

            z_routes = {}
            for rt in routes_avail:
                d = raw[rt]
                ks = [m for m in allkeys if m in d]
                arr = np.full(n, np.nan, dtype=np.float64)
                if ks:
                    arr[[idx[m] for m in ks]] = zscore(SIGN[rt] * np.array([d[m] for m in ks], dtype=np.float64))
                z_routes[rt] = arr

            def build_fam(fdef):
                cols = []
                for fn in sorted(fdef):
                    rs = [r for r in fdef[fn] if np.all(np.isfinite(z_routes[r][ev100_idx]))]
                    M = np.vstack([z_routes[r] for r in rs])
                    ok = np.all(np.isfinite(M), axis=0)
                    arr = np.full(n, np.nan, dtype=np.float64)
                    if ok.sum() > 0:
                        arr[ok] = zscore(M[:, ok].mean(axis=0))
                    cols.append(arr)
                return np.column_stack(cols)

            X_f5_sel = build_fam(fams_all)
            X_fA1 = build_fam(fams_a1 if cohort == "PG20" else fams_all)
            f4_def = {k: v for k, v in (fams_a1 if cohort == "PG20" else fams_all).items() if k != "F5_stab"}
            X_f4 = build_fam(f4_def)

            ok_tr = np.all(np.isfinite(X_f5_sel[tr100_idx]), axis=1) & np.all(np.isfinite(X_fA1[tr100_idx]), axis=1) & np.all(np.isfinite(X_f4[tr100_idx]), axis=1)
            tr_idx = tr100_idx[ok_tr]
            ok_ev = np.all(np.isfinite(X_fA1[ev100_idx]), axis=1) & np.all(np.isfinite(X_f4[ev100_idx]), axis=1)
            ev_idx = ev100_idx[ok_ev]

            def fit_a1(X_sel, X_fit):
                folds = make_pos_folds(pos[tr_idx], 5)
                best_l, best_r = 0.5, -9.0
                if len(folds) >= 2:
                    preds = {l: [] for l in LAM_GRID}
                    ys = {l: [] for l in LAM_GRID}
                    for fl in folds:
                        m = np.ones(tr_idx.size, dtype=bool)
                        m[fl] = False
                        rh = col_spearmans(X_sel[tr_idx[m]], y[tr_idx[m]])
                        for l in LAM_GRID:
                            w = method_c_vec(rh, l)
                            preds[l].extend((X_sel[tr_idx[fl]] @ w).tolist())
                            ys[l].extend(y[tr_idx[fl]].tolist())
                    for l in LAM_GRID:
                        if len(preds[l]) >= 10:
                            r = spearman(np.array(preds[l]), np.array(ys[l]))
                            if math.isfinite(r) and r > best_r + 1e-12:
                                best_r, best_l = r, l
                w_fin = method_c_vec(col_spearmans(X_fit[tr_idx], y[tr_idx]), best_l)
                return X_fit @ w_fin

            sc_a1 = fit_a1(X_f5_sel, X_fA1)
            sc_p4 = fit_a1(X_f4, X_f4)
            z_mat = np.vstack([z_routes[rt] for rt in routes_avail])
            sc_eq = np.nanmean(z_mat, axis=0)
            rk_mat = np.column_stack([rankdata(z_routes[rt], method="average") / float(n) for rt in routes_avail])
            sc_bd = np.nanmean(rk_mat, axis=1)

            # Conformal LoF (y < Q25_train) under both X_f5_sel and consistent X_fA1_sel
            sc_a1_cons = fit_a1(X_fA1, X_fA1)
            thr = float(np.percentile(y[tr_idx], 25))
            ord_tr = np.argsort(pos[tr_idx], kind="mergesort")
            half = tr_idx.size // 2
            thr_fit = float(np.percentile(y[tr_idx[ord_tr[:half]]], 25))
            thr_ev_true = float(np.percentile(y[ev_idx], 25))
            cf = split_conformal_cov(
                -sc_a1[tr_idx[ord_tr[:half]]], (y[tr_idx[ord_tr[:half]]] <= thr).astype(int),
                -sc_a1[tr_idx[ord_tr[half:]]], (y[tr_idx[ord_tr[half:]]] <= thr).astype(int),
                -sc_a1[ev_idx], (y[ev_idx] <= thr).astype(int), alpha=0.10, q_method="inverted_cdf",
            )
            cf_fitq25 = split_conformal_cov(
                -sc_a1[tr_idx[ord_tr[:half]]], (y[tr_idx[ord_tr[:half]]] <= thr_fit).astype(int),
                -sc_a1[tr_idx[ord_tr[half:]]], (y[tr_idx[ord_tr[half:]]] <= thr_fit).astype(int),
                -sc_a1[ev_idx], (y[ev_idx] <= thr_fit).astype(int), alpha=0.10, q_method="inverted_cdf",
            )
            cf_evtrue = split_conformal_cov(
                -sc_a1[tr_idx[ord_tr[:half]]], (y[tr_idx[ord_tr[:half]]] <= thr_fit).astype(int),
                -sc_a1[tr_idx[ord_tr[half:]]], (y[tr_idx[ord_tr[half:]]] <= thr_fit).astype(int),
                -sc_a1[ev_idx], (y[ev_idx] <= thr_ev_true).astype(int), alpha=0.10, q_method="inverted_cdf",
            )
            cf_cons = split_conformal_cov(
                -sc_a1_cons[tr_idx[ord_tr[:half]]], (y[tr_idx[ord_tr[:half]]] <= thr).astype(int),
                -sc_a1_cons[tr_idx[ord_tr[half:]]], (y[tr_idx[ord_tr[half:]]] <= thr).astype(int),
                -sc_a1_cons[ev_idx], (y[ev_idx] <= thr).astype(int), alpha=0.10, q_method="inverted_cdf",
            )
            enz_res[assay] = {
                "cohort": cohort, "A1": spearman(sc_a1[ev_idx], y[ev_idx]),
                "Pure4Fam": spearman(sc_p4[ev_idx], y[ev_idx]),
                "Equal_0L": spearman(sc_eq[ev_idx], y[ev_idx]),
                "Borda_0L": spearman(sc_bd[ev_idx], y[ev_idx]),
                "cf": cf,
                "cf_fitq25": cf_fitq25,
                "cf_evtrue": cf_evtrue,
                "cf_cons": cf_cons,
            }

    pg20_vals = [enz_res[a] for a in assays20]
    pg30_vals = list(enz_res.values())
    out = {}
    for cname, vals in [("PG20", pg20_vals), ("PG30", pg30_vals)]:
        cfs = [v["cf"] for v in vals if v["cf"] is not None]
        cfs_fq = [v["cf_fitq25"] for v in vals if v["cf_fitq25"] is not None]
        cfs_et = [v["cf_evtrue"] for v in vals if v["cf_evtrue"] is not None]
        cfs_c = [v["cf_cons"] for v in vals if v["cf_cons"] is not None]
        tot_ev = sum(c["n_ev"] for c in cfs)
        tot_cov = sum(c["n_covered"] for c in cfs)
        tot_ne = sum(c["n_non_empty"] for c in cfs)
        tot_ne_cov = sum(c["n_non_empty_covered"] for c in cfs)
        tot_ev_c = sum(c["n_ev"] for c in cfs_c)
        tot_cov_c = sum(c["n_covered"] for c in cfs_c)
        out[cname] = {
            "n_enzymes": len(vals),
            "n_routes": len(routes_avail),
            "A1_mean": round(float(np.mean([v["A1"] for v in vals])), 6),
            "Pure4Fam_mean": round(float(np.mean([v["Pure4Fam"] for v in vals])), 6),
            "Equal_0L_mean": round(float(np.mean([v["Equal_0L"] for v in vals])), 6),
            "Borda_0L_mean": round(float(np.mean([v["Borda_0L"] for v in vals])), 6),
            "Conformal_LoF_Q25_evaluable_groups": len(cfs),
            "Conformal_LoF_Q25_evaluable_variants": tot_ev,
            "Conformal_LoF_Q25_cov": round(float(np.mean([c["coverage"] for c in cfs])), 6),
            "Conformal_LoF_Q25_fpr": round(float(np.mean([c["fpr"] for c in cfs])), 6),
            "Conformal_LoF_Q25_variant_pooled_cov": round(float(tot_cov / tot_ev), 6),
            "Conformal_LoF_Q25_variant_pooled_nonempty_cov": round(float(tot_ne_cov / tot_ne), 6),
            "Conformal_LoF_Q25_F2retr_consistent_cov": round(float(np.mean([c["coverage"] for c in cfs_c])), 6),
            "Conformal_LoF_Q25_F2retr_consistent_variant_pooled_cov": round(float(tot_cov_c / tot_ev_c), 6),
            "Conformal_LoF_FitOnlyQ25_InvCDF_groups": len(cfs_fq),
            "Conformal_LoF_FitOnlyQ25_InvCDF_cov": round(float(np.mean([c["coverage"] for c in cfs_fq])), 6),
            "Conformal_LoF_FitOnlyQ25_InvCDF_pooled_cov": round(float(sum(c["n_covered"] for c in cfs_fq) / sum(c["n_ev"] for c in cfs_fq)), 6),
            "Conformal_LoF_TrueEvalQ25_InvCDF_groups": len(cfs_et),
            "Conformal_LoF_TrueEvalQ25_InvCDF_cov": round(float(np.mean([c["coverage"] for c in cfs_et])), 6),
            "Conformal_LoF_TrueEvalQ25_InvCDF_pooled_cov": round(float(sum(c["n_covered"] for c in cfs_et) / sum(c["n_ev"] for c in cfs_et)), 6),
        }
    if not is_option_b:
        assert abs(out["PG20"]["A1_mean"] - 0.520936) < 1e-5, out["PG20"]
        assert abs(out["PG30"]["A1_mean"] - 0.533031) < 1e-5, out["PG30"]
        assert abs(out["PG20"]["Conformal_LoF_Q25_F2retr_consistent_cov"] - 0.929234) < 1e-5, out["PG20"]
        assert abs(out["PG30"]["Conformal_LoF_Q25_F2retr_consistent_cov"] - 0.927297) < 1e-5, out["PG30"]
    return out


# ---------------------------------------------------------------------------
# 2. StabChip (ddG-58, dTm-64, GeoStab-9, ESTA-T50, PTMUL-D)
# ---------------------------------------------------------------------------
def recompute_stabchip(root: Path, is_option_b: bool) -> dict:
    print("[Tier-2 · 2/6] StabChip (ddG-58, dTm-64, GeoStab-9, ESTA-T50, PTMUL-D)...", flush=True)
    ars = root / "data" / "arsenal" / "01_stabchip_full"
    nc_set = {"esmc", "esm3", "protssn", "thermofusion"}

    def avail(routes):
        return [r for r in routes if (not is_option_b) or (r not in nc_set)]

    out = {}
    for tag, rel, all_routes in [
        ("ddG58", "ddg58/ddg58_wide_14routes.tsv",
         ["thermompnn", "thermompnn_d", "thermofusion", "rasp", "janusddg", "saprot", "protssn", "esm2", "esm1v", "esm1b", "esmc", "esm3", "tranception", "vespa"]),
        ("dTm64", "dtm64/dtm64_wide_16routes.tsv",
         ["thermompnn", "thermompnn_d", "thermofusion", "rasp", "janusddg", "saprot", "protssn", "esm2", "esm1v", "esm1b", "esmc", "esm3", "tranception", "vespa"]),
    ]:
        df = pd.read_csv(ars / rel, sep="\t")
        rts = avail(all_routes)
        f5_r = avail(["thermompnn", "thermompnn_d", "thermofusion", "rasp", "janusddg"])
        f4_r = avail(["saprot", "protssn"])
        f1_r = avail(["esm2", "esm1v", "esm1b", "esmc", "esm3"])

        all_core, clean_anch = [], []
        for p, grp in df.groupby("parent", sort=False):
            y = grp["y"].to_numpy(dtype=np.float64)
            zs = {r: zscore(grp[r].to_numpy(dtype=np.float64)) for r in rts}
            f5 = zscore(np.nanmean(np.column_stack([zs[r] for r in f5_r]), axis=1))
            f4 = zscore(np.nanmean(np.column_stack([zs[r] for r in f4_r]), axis=1))
            f1 = zscore(np.nanmean(np.column_stack([zs[r] for r in f1_r]), axis=1))
            f2 = zs["tranception"]
            f3 = zs["vespa"]
            anch = zscore(0.50 * f5 + 0.20 * f4 + 0.10 * f1 + 0.10 * f2 + 0.10 * f3)
            all_core.append(spearman(f5, y))
            if str(grp["class"].iloc[0]) == "Clean":
                clean_anch.append(spearman(anch, y))
        out[tag] = {
            "n_parents_all": len(all_core),
            "CoreThermo_All_mean": round(float(np.mean(all_core)), 6),
            "n_parents_clean": len(clean_anch),
            "StabChip_Clean_mean": round(float(np.mean(clean_anch)), 6),
        }

    if not is_option_b:
        assert abs(out["ddG58"]["CoreThermo_All_mean"] - 0.544650) < 1e-4, out["ddG58"]
        assert abs(out["ddG58"]["StabChip_Clean_mean"] - 0.504972) < 1e-4, out["ddG58"]
        assert abs(out["dTm64"]["CoreThermo_All_mean"] - 0.520011) < 1e-4, out["dTm64"]
        assert abs(out["dTm64"]["StabChip_Clean_mean"] - 0.357264) < 1e-4, out["dTm64"]

    # GeoStab-9 clean (<25%): per-dataset zscore across full dataset prior to clean slice, plus raw-mean & GeoStab-7 non-redundant sensitivity
    g_ddg = pd.read_csv(ars / "geostab9_full/geostab_full_ddg_wide_10routes.tsv", sep="\t")
    g_dtm = pd.read_csv(ars / "geostab9_full/geostab_full_dtm_wide_10routes.tsv", sep="\t")
    gboth = pd.concat([g_ddg, g_dtm], ignore_index=True)
    gf5_cols = [f"s_{r}" for r in avail(["thermompnn", "thermompnn_d", "thermofusion", "rasp", "janusddg"])]
    geq_cols = [f"s_{r}" for r in avail(["thermompnn", "thermompnn_d", "thermofusion", "rasp", "janusddg", "saprot", "protssn", "esm2", "esmc", "esm3"])]
    g_scores_z, g_scores_clean_z, g_scores_raw = [], [], []
    g7_per_ds = {}
    for ds, grp in gboth.groupby("dataset"):
        zmat = np.column_stack([zscore(grp[c].to_numpy(dtype=np.float64)) for c in gf5_cols])
        sc_z = np.nanmean(zmat, axis=1)
        sc_raw = np.nanmean(grp[gf5_cols].to_numpy(dtype=np.float64), axis=1)
        zeq = np.column_stack([zscore(grp[c].to_numpy(dtype=np.float64)) for c in geq_cols])
        sc_eq = np.nanmean(zeq, axis=1)
        m_clean = grp["megascale_mmseqs2_leaked"].to_numpy(dtype=np.int64) == 0
        y_clean = grp["y_stab"].to_numpy(dtype=np.float64)[m_clean]
        zmat_clean = np.column_stack([zscore(grp[c].to_numpy(dtype=np.float64)[m_clean]) for c in gf5_cols])
        sc_clean_z = np.nanmean(zmat_clean, axis=1)
        rho_ct = spearman(sc_z[m_clean], y_clean)
        rho_ct_clean = spearman(sc_clean_z, y_clean)
        rho_eq = spearman(sc_eq[m_clean], y_clean)
        g_scores_z.append(rho_ct)
        g_scores_clean_z.append(rho_ct_clean)
        g_scores_raw.append(spearman(sc_raw[m_clean], y_clean))
        if ds not in ("S461", "Ssym_inv"):
            g7_per_ds[str(ds)] = {
                "CoreThermo_0L": round(rho_ct, 6),
                "Equal_0L": round(rho_eq, 6),
                "win": bool(rho_ct > rho_eq),
            }
    out["GeoStab9_clean"] = {
        "n_datasets": len(g_scores_z),
        "CoreThermo_0L_mean": round(float(np.mean(g_scores_z)), 6),
        "CoreThermo_0L_clean_slice_z_mean": round(float(np.mean(g_scores_clean_z)), 6),
        "CoreThermo_raw_mean": round(float(np.mean(g_scores_raw)), 6),
    }
    g7_ct = [v["CoreThermo_0L"] for v in g7_per_ds.values()]
    g7_eq = [v["Equal_0L"] for v in g7_per_ds.values()]
    g7_wins = sum(1 for v in g7_per_ds.values() if v["win"])
    g7_sign_p = float(binomtest(g7_wins, len(g7_per_ds), 0.5, alternative="two-sided").pvalue)
    g7_wilc = float(wilcoxon(g7_ct, g7_eq, alternative="two-sided").pvalue)
    out["GeoStab7_nonredundant_sensitivity"] = {
        "n_datasets": len(g7_per_ds),
        "excluded_redundant": ["S461", "Ssym_inv"],
        "comparator": "Equal-10" if not is_option_b else "Equal-6_Permissive",
        "CoreThermo_0L_mean": round(float(np.mean(g7_ct)), 6),
        "Equal_0L_mean": round(float(np.mean(g7_eq)), 6),
        "wins_vs_Equal": g7_wins,
        "losses_vs_Equal": len(g7_per_ds) - g7_wins,
        "exact_sign_test_two_sided_p": round(g7_sign_p, 6),
        "wilcoxon_two_sided_p": round(g7_wilc, 6),
        "per_dataset": g7_per_ds,
    }
    if not is_option_b:
        assert abs(out["GeoStab9_clean"]["CoreThermo_0L_mean"] - 0.681008) < 1e-5, out["GeoStab9_clean"]
        assert abs(out["GeoStab9_clean"]["CoreThermo_0L_clean_slice_z_mean"] - 0.682072) < 1e-4, out["GeoStab9_clean"]
        assert g7_wins == 7, out["GeoStab7_nonredundant_sensitivity"]

    # PTMUL-D 536 & 362 (Strict Leak-Free: zero ThermoFusion, zero JanusDDG, zero ThermoMPNN-D double-counting)
    ptm = pd.read_csv(ars / "multimutant_epistasis/ptmuld_536_doubles_wide.tsv", sep="\t")
    y_ptm = ptm["y_stab"].to_numpy(dtype=np.float64)
    ptm_lf_add3 = np.nanmean(np.column_stack([zscore(ptm[c].to_numpy(dtype=np.float64)) for c in ["s_thermompnn", "s_thermompnn_d", "s_rasp"]]), axis=1)
    ptm_lf_epi3 = np.nanmean(np.column_stack([zscore(ptm[c].to_numpy(dtype=np.float64)) for c in ["s_thermompnn", "s_thermompnn_d_epistatic", "s_rasp"]]), axis=1)
    ptm_lf_epi4 = np.nanmean(np.column_stack([zscore(ptm[c].to_numpy(dtype=np.float64)) for c in ["s_thermompnn", "s_thermompnn_d", "s_thermompnn_d_epistatic", "s_rasp"]]), axis=1)
    out["PTMUL_D_536"] = {
        "LeakFree_Add3_rho": round(spearman(ptm_lf_add3, y_ptm), 6),
        "LeakFree_Epi3_NoDup_rho": round(spearman(ptm_lf_epi3, y_ptm), 6),
        "LeakFree_Epi4_DupTD_sensitivity_rho": round(spearman(ptm_lf_epi4, y_ptm), 6),
        "ThermoMPNN_D_epi_standalone_rho": round(spearman(ptm["s_thermompnn_d_epistatic"].to_numpy(dtype=np.float64), y_ptm), 6),
    }

    ptm362 = pd.read_csv(ars / "multimutant_epistasis/ptmuld_362_epistasis_triples_wide.tsv", sep="\t")
    y_362 = ptm362["y_double_stab"].to_numpy(dtype=np.float64)
    p362_add3 = np.nanmean(np.column_stack([zscore(ptm362[c].to_numpy(dtype=np.float64)) for c in ["s_thermompnn_dbl", "s_thermompnn_d_dbl", "s_rasp_dbl"]]), axis=1)
    p362_epi3 = np.nanmean(np.column_stack([zscore(ptm362[c].to_numpy(dtype=np.float64)) for c in ["s_thermompnn_dbl", "s_thermompnn_d_epistatic_dbl", "s_rasp_dbl"]]), axis=1)
    out["PTMUL_D_362"] = {
        "LeakFree_Add3_rho": round(spearman(p362_add3, y_362), 6),
        "LeakFree_Epi3_NoDup_rho": round(spearman(p362_epi3, y_362), 6),
        "EpiResidual_TMPD_epi_rho": round(spearman(ptm362["s_thermompnn_d_epistatic_epi_resid"].to_numpy(dtype=np.float64), ptm362["y_epi_resid_stab"].to_numpy(dtype=np.float64)), 6),
    }

    # M1261 raw (n=1,261) + deduplicated unique (unit_id, mutation) sensitivity (n=1,005 median & mean)
    m1261 = pd.read_csv(ars / "multimutant_epistasis/m1261_1261_wide_11routes.tsv", sep="\t")
    m1261["um_key"] = m1261["unit_id"].astype(str) + "|" + m1261["mutation"].astype(str)
    def _eval_m1261(df_m):
        ym = df_m["y_stab"].to_numpy(dtype=np.float64)
        ztm = zscore(df_m["s_thermompnn"].to_numpy(dtype=np.float64))
        ztmd = zscore(df_m["s_thermompnn_d"].to_numpy(dtype=np.float64))
        ztepi = zscore(df_m["s_thermompnn_d_epistatic"].to_numpy(dtype=np.float64))
        zr = zscore(df_m["s_rasp"].to_numpy(dtype=np.float64))
        zj = zscore(df_m["s_janusddg"].to_numpy(dtype=np.float64))
        return {
            "n": int(len(df_m)),
            "LeakFree_Add3_rho": round(spearman(np.nanmean(np.column_stack([ztm, ztmd, zr]), axis=1), ym), 6),
            "LeakFree_Epi3_NoDup_rho": round(spearman(np.nanmean(np.column_stack([ztm, ztepi, zr]), axis=1), ym), 6),
            "Perm_CT4_WithJanus_rho": round(spearman(np.nanmean(np.column_stack([ztm, ztmd, zr, zj]), axis=1), ym), 6),
            "ThermoMPNN_standalone_rho": round(spearman(df_m["s_thermompnn"].to_numpy(dtype=np.float64), ym), 6),
        }
    m1261_dedup_med = m1261.groupby("um_key", as_index=False).agg({
        "y_stab": "median", "s_thermompnn": "first", "s_thermompnn_d": "first",
        "s_thermompnn_d_epistatic": "first", "s_rasp": "first", "s_janusddg": "first",
    })
    m1261_dedup_mean = m1261.groupby("um_key", as_index=False).agg({
        "y_stab": "mean", "s_thermompnn": "first", "s_thermompnn_d": "first",
        "s_thermompnn_d_epistatic": "first", "s_rasp": "first", "s_janusddg": "first",
    })
    out["M1261"] = {
        "raw_1261": _eval_m1261(m1261),
        "dedup_1005_median": _eval_m1261(m1261_dedup_med),
        "dedup_1005_mean": _eval_m1261(m1261_dedup_mean),
    }

    # S669 clean (<25%, n=506) & PETHyDB-275 strict 0-NC live permissive recomputation
    s669 = pd.read_csv(ars / "s669_19methods/s669_common_cohort_603_wide.tsv", sep="\t")
    s669_ct4 = np.nanmean(np.column_stack([zscore(s669[c].to_numpy(dtype=np.float64)) for c in ["s_thermompnn", "s_thermompnn_d", "s_rasp", "s_janusddg"]]), axis=1)
    m_s669 = s669["megascale_mmseqs2_leaked"].to_numpy(dtype=np.int64) == 0
    out["S669_clean506"] = {
        "n_clean": int(m_s669.sum()),
        "Perm_CT4_rho": round(spearman(s669_ct4[m_s669], s669["y_stab"].to_numpy(dtype=np.float64)[m_s669]), 6),
    }
    peth = pd.read_csv(ars / "pethydb_dtm/pethydb_dtm_275_wide_10routes.tsv", sep="\t")
    peth_ct4 = np.nanmean(np.column_stack([zscore(peth[c].to_numpy(dtype=np.float64)) for c in ["s_thermompnn", "s_thermompnn_d", "s_rasp", "s_janusddg"]]), axis=1)
    out["PETHyDB_275"] = {
        "n": int(len(peth)),
        "Perm_CT4_rho": round(spearman(peth_ct4, peth["y_dtm_c"].to_numpy(dtype=np.float64)), 6),
    }

    # ESTA-T50 official 100 -> 2072 (pure Tier-2 recompute of ThermoAnchored_0L, SimplexRidge Route16, & Ridge)
    esta = pd.read_csv(ars / "esta_t50_full/esta_t50_2172_18route_wide.tsv", sep="\t")
    e_cols = [
        f"z_{r}" for r in [
            "esm_zeroshot_esm2", "esm_zeroshot_esm1v", "esm_zeroshot_esm1b", "esmc_zeroshot", "esm3_zeroshot",
            "tranception", "tranception_retrieval", "gemme", "vespa", "protssn", "saprot",
            "thermompnn", "thermompnn_d", "thermofusion", "rasp", "janusddg",
        ] if f"z_{r}" in esta.columns
    ]
    def fam_z(cols):
        pres = [c for c in cols if c in esta.columns]
        return zscore(np.nanmean(esta[pres].to_numpy(dtype=np.float64), axis=1))
    anch_all = zscore(
        0.50 * fam_z(["z_thermompnn", "z_thermompnn_d", "z_thermofusion", "z_rasp", "z_janusddg"])
        + 0.20 * fam_z(["z_saprot", "z_protssn"])
        + 0.10 * fam_z(["z_esm_zeroshot_esm2", "z_esm_zeroshot_esm1v", "z_esm_zeroshot_esm1b", "z_esmc_zeroshot", "z_esm3_zeroshot"])
        + 0.10 * fam_z(["z_tranception", "z_tranception_retrieval"])
        + 0.10 * fam_z(["z_gemme", "z_vespa"])
    )
    m_tr = (esta["official_split"] == "train100").to_numpy()
    m_te = (esta["official_split"] == "test2072").to_numpy()
    Xtr_e = esta.loc[m_tr, e_cols].to_numpy(dtype=np.float64)
    Xte_e = esta.loc[m_te, e_cols].to_numpy(dtype=np.float64)
    ytr_e = zscore(esta.loc[m_tr, "y_t50"].to_numpy(dtype=np.float64))
    yte_e = esta.loc[m_te, "y_t50"].to_numpy(dtype=np.float64)
    folds_e = esta.loc[m_tr, "pos"].to_numpy(dtype=np.int64) % 5
    p_e = len(e_cols)
    best_l2, best_cv = 0.5, -9.0
    for l2 in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        oof_e = np.zeros(Xtr_e.shape[0], dtype=np.float64)
        for fk in range(5):
            va_m = folds_e == fk
            tr_m = ~va_m
            res_cv = minimize(
                lambda w: float(((Xtr_e[tr_m] @ w - ytr_e[tr_m]) ** 2).mean() + l2 * (w ** 2).sum()),
                np.full(p_e, 1.0 / p_e), bounds=[(0.0, 1.0)] * p_e,
                constraints={"type": "eq", "fun": lambda w: float(w.sum()) - 1.0},
            )
            oof_e[va_m] = Xtr_e[va_m] @ res_cv.x
        r_cv = spearman(oof_e, ytr_e)
        if math.isfinite(r_cv) and r_cv > best_cv + 1e-12:
            best_cv, best_l2 = r_cv, l2
    res_fin = minimize(
        lambda w: float(((Xtr_e @ w - ytr_e) ** 2).mean() + best_l2 * (w ** 2).sum()),
        np.full(p_e, 1.0 / p_e), bounds=[(0.0, 1.0)] * p_e,
        constraints={"type": "eq", "fun": lambda w: float(w.sum()) - 1.0},
    )
    mdl_r = Ridge(alpha=10.0).fit(Xtr_e, ytr_e)
    out["ESTA_T50"] = {
        "n_routes": p_e,
        "test2072_ThermoAnchored_0L": round(spearman(anch_all[m_te], yte_e), 6),
        "test2072_SimplexRidge_LowN_Route16": round(spearman(Xte_e @ res_fin.x, yte_e), 6),
        "test2072_UnconstrainedRidge_a10": round(spearman(mdl_r.predict(Xte_e), yte_e), 6),
    }
    if not is_option_b:
        assert abs(out["ESTA_T50"]["test2072_ThermoAnchored_0L"] - 0.525892) < 1e-5, out["ESTA_T50"]
        assert abs(out["ESTA_T50"]["test2072_SimplexRidge_LowN_Route16"] - 0.549765) < 1e-4, out["ESTA_T50"]
    return out


# ---------------------------------------------------------------------------
# 3. Mode I All-11 + HabA / YJD229 Peel Ablation
# ---------------------------------------------------------------------------
def recompute_mode1_and_peel(root: Path, is_option_b: bool) -> dict:
    print("[Tier-2 · 3/6] Mode-1 All-11 & HabA/YJD229 Peel Ablation...", flush=True)
    std_dir = root / "data" / "arsenal" / "03_mode1_true2d_pareto" / "stage2ab_full11enz" / "standardized_tables"
    enz11 = [
        "HXK4_HUMAN", "PTEN_HUMAN", "NUD15_HUMAN", "CP2C9_HUMAN", "VKOR1_HUMAN",
        "OXDA_RHOTO", "SRC_FL", "DYR_ECOLI_ddG", "BglB75_kcat", "UBE4B", "KRAS_MoCHI",
    ]
    top25_dual, top25_a, top25_b = [], [], []
    gt0_dual_hits, gt0_a_hits, gt0_b_hits = [], [], []
    per_enz_dt25 = {}
    for enz in enz11:
        df = pd.read_csv(std_dir / f"{enz}_standardized.tsv", sep="\t")
        ya, ys = df["y_act"].to_numpy(dtype=np.float64), df["y_stab"].to_numpy(dtype=np.float64)
        if not is_option_b:
            sa = df["slotA_0L_Pure4Fam"].to_numpy(dtype=np.float64)
            sb = df["slotB_0L_StabChipF5"].to_numpy(dtype=np.float64)
        else:
            fams_a = []
            for fcols in [
                ["z_esm_zeroshot_esm2", "z_esm_zeroshot_esm1v", "z_esm_zeroshot_esm1b"],
                ["z_tranception", "z_tranception_retrieval"],
                ["z_gemme", "z_vespa_pg"],
                ["z_saprot"],
            ]:
                pres = [c for c in fcols if c in df.columns]
                if pres:
                    fams_a.append(zscore(np.nanmean(df[pres].to_numpy(dtype=np.float64), axis=1)))
            sa = zscore(np.nanmean(np.column_stack(fams_a), axis=1))
            f5_cols = [c for c in ["z_thermompnn", "z_thermompnn_d", "z_rasp", "z_janusddg"] if c in df.columns]
            sb = zscore(np.nanmean(df[f5_cols].to_numpy(dtype=np.float64), axis=1))

        q75a, q75s = np.percentile(ya, 75), np.percentile(ys, 75)
        enz_dt = []
        for sc, bucket, hbucket in [
            (sa + 0.50 * sb, top25_dual, gt0_dual_hits),
            (sa, top25_a, gt0_a_hits),
            (sb, top25_b, gt0_b_hits),
        ]:
            top = np.argsort(-sc, kind="mergesort")[:10]
            dt_v = float(((ya[top] >= q75a) & (ys[top] >= q75s)).mean())
            bucket.append(dt_v)
            enz_dt.append(dt_v)
            hbucket.append(int(((ya[top] > 0.0) & (ys[top] > 0.0)).sum()))
        per_enz_dt25[enz] = tuple(enz_dt)

    thermo_clean2 = ["BglB75_kcat", "KRAS_MoCHI"]
    all9_clean = [e for e in enz11 if e not in ("DYR_ECOLI_ddG", "UBE4B")]
    clean_sens = {
        "Thermo_Clean2": {
            "enzymes": thermo_clean2,
            "excluded": ["DYR_ECOLI_ddG", "UBE4B"],
            "DualTop25": round(float(np.mean([per_enz_dt25[e][0] for e in thermo_clean2])), 6),
            "OnlySlotA": round(float(np.mean([per_enz_dt25[e][1] for e in thermo_clean2])), 6),
            "OnlySlotB": round(float(np.mean([per_enz_dt25[e][2] for e in thermo_clean2])), 6),
        },
        "All9_Excl_DYR_UBE4B": {
            "n_enzymes": len(all9_clean),
            "excluded": ["DYR_ECOLI_ddG", "UBE4B"],
            "DualTop25": round(float(np.mean([per_enz_dt25[e][0] for e in all9_clean])), 6),
            "DualTop25_hits": int(round(sum(per_enz_dt25[e][0] * 10 for e in all9_clean))),
            "OnlySlotA": round(float(np.mean([per_enz_dt25[e][1] for e in all9_clean])), 6),
            "OnlySlotA_hits": int(round(sum(per_enz_dt25[e][1] * 10 for e in all9_clean))),
            "OnlySlotB": round(float(np.mean([per_enz_dt25[e][2] for e in all9_clean])), 6),
            "total_slots": 90,
        },
    }

    if not is_option_b:
        assert abs(np.mean(top25_dual) - 0.336364) < 1e-4
        assert sum(gt0_dual_hits) == 70 and sum(gt0_a_hits) == 63
        assert abs(clean_sens["Thermo_Clean2"]["DualTop25"] - 0.200000) < 1e-5
        assert abs(clean_sens["Thermo_Clean2"]["OnlySlotA"] - 0.200000) < 1e-5
        assert clean_sens["All9_Excl_DYR_UBE4B"]["DualTop25_hits"] == 28
        assert clean_sens["All9_Excl_DYR_UBE4B"]["OnlySlotA_hits"] == 22

    # HabA n=111 master & YJD229 n=207 + Gap F Peel Ablation
    own = root / "data" / "arsenal" / "03_mode1_true2d_pareto" / "stage2c_own_cases"
    haba111 = pd.read_csv(own / "HABA_master111_oof_table.tsv", sep="\t")
    yjd207 = pd.read_csv(own / "YJD229_labeled207_oof_table.tsv", sep="\t")
    assert len(haba111) == 111, f"HabA master must be 111, got {len(haba111)}"

    yjd_full = pd.read_csv(own / "YJD229_full4351_pareto_coords.tsv", sep="\t")
    yjd_ca = pd.read_csv(root / "data" / "gap_f" / "yjd229_ca_coords.tsv", sep="\t")
    ca_map = {int(r["pos"]): np.array([r["x"], r["y"], r["z"]], dtype=np.float64) for _, r in yjd_ca.iterrows()}

    def _live_pure4_slot_a(df_w):
        f1 = zscore(np.nanmean(df_w[["z_esm_zeroshot_esm2", "z_esm_zeroshot_esm1v", "z_esm_zeroshot_esm1b"]].to_numpy(dtype=np.float64), axis=1))
        f2 = zscore(np.nanmean(df_w[["z_tranception", "z_tranception_retrieval"]].to_numpy(dtype=np.float64), axis=1))
        f3 = zscore(df_w["z_gemme"].to_numpy(dtype=np.float64))
        f4 = zscore(df_w["z_saprot"].to_numpy(dtype=np.float64))
        return zscore(np.nanmean(np.column_stack([f1, f2, f3, f4]), axis=1))

    def _live_perm4_pct(df_w):
        sc_a = _live_pure4_slot_a(df_w)
        return 100.0 * rankdata(sc_a, method="average") / float(len(sc_a))

    def _live_perm3_pct(df_w):
        sc_b = zscore(np.nanmean(df_w[["z_thermompnn", "z_thermompnn_d", "z_rasp"]].to_numpy(dtype=np.float64), axis=1))
        return 100.0 * rankdata(sc_b, method="average") / float(len(sc_b))

    layer_col = "pareto_layer_perm3" if (is_option_b or "pareto_layer_cal" not in yjd_full.columns) else "pareto_layer_cal"
    l12 = yjd_full[yjd_full[layer_col] <= 2]
    h192_locked = int((l12["pos"] == 192).sum())

    df_ord = yjd_full.copy()
    act_pct = df_ord["S_act_cal_pct"].to_numpy(dtype=np.float64) if ("S_act_cal_pct" in df_ord.columns and not is_option_b) else _live_perm4_pct(df_ord)
    stab_pct = df_ord["S_stab_CoreThermo5_pct"].to_numpy(dtype=np.float64) if ("S_stab_CoreThermo5_pct" in df_ord.columns and not is_option_b) else _live_perm3_pct(df_ord)
    df_ord["_act_pct_live"] = act_pct
    df_ord["cheb"] = np.maximum(1.0 - act_pct / 100.0, 1.0 - stab_pct / 100.0)
    df_ord = df_ord.sort_values([layer_col, "cheb", "mutation"]).reset_index(drop=True)
    picked, scnt = [], {}
    for _, row in df_ord.iterrows():
        p = int(row["pos"])
        if scnt.get(p, 0) >= 2:
            continue
        if any((int(pr["pos"]) != p) and (np.linalg.norm(ca_map[p] - ca_map[int(pr["pos"])]) < 8.0) for pr in picked):
            continue
        picked.append(row)
        scnt[p] = scnt.get(p, 0) + 1
        if len(picked) >= 16:
            break
    pdf = pd.DataFrame(picked)

    return {
        "Mode1_All11_K10_DualTop25": round(float(np.mean(top25_dual)), 6),
        "Mode1_All11_K10_OnlySlotA": round(float(np.mean(top25_a)), 6),
        "Mode1_All11_K10_OnlySlotB": round(float(np.mean(top25_b)), 6),
        "Mode1_All11_K10_BothGtZero": round(float(sum(gt0_dual_hits) / 110.0), 6),
        "Mode1_All11_K10_BothGtZero_hits": int(sum(gt0_dual_hits)),
        "Mode1_All11_K10_BothGtZero_OnlySlotA": round(float(sum(gt0_a_hits) / 110.0), 6),
        "Mode1_All11_K10_BothGtZero_OnlySlotA_hits": int(sum(gt0_a_hits)),
        "Mode1_All11_K10_BothGtZero_OnlySlotB": round(float(sum(gt0_b_hits) / 110.0), 6),
        "Mode1_All11_K10_BothGtZero_total_slots": 110,
        "Mode1_CleanSensitivity": clean_sens,
        "HabA_master_n": len(haba111),
        "HabA_OOF_SlotA_0L": round(spearman(_live_pure4_slot_a(haba111) if is_option_b else haba111["slotA_0L_Pure4Fam"].to_numpy(), haba111["measured_activity_pct"].to_numpy()), 6),
        "YJD229_n": len(yjd207),
        "YJD229_OOF_SlotA_0L": round(spearman(_live_pure4_slot_a(yjd207) if is_option_b else yjd207["slotA_0L_Pure4Fam"].to_numpy(), yjd207["measured_activity_pct"].to_numpy()), 6),
        "YJD229_locked_L1L2_H192_count": h192_locked,
        "YJD229_SiteCap2_8A_Peel_H192_count": int((pdf["pos"] == 192).sum()),
        "YJD229_SiteCap2_8A_Peel_mean_Sact": round(float(pdf["_act_pct_live"].mean()), 2),
    }


# ---------------------------------------------------------------------------
# 4. Mode II + Gap F Public HaTA (UniProt A0A5J6NA45) C2 Homodimer Validation
# ---------------------------------------------------------------------------
def recompute_mode2_and_hata(root: Path) -> dict:
    print("[Tier-2 · 4/6] Mode-2 Selectivity & Public HaTA (UniProt A0A5J6NA45, n=12)...", flush=True)
    m2 = root / "data" / "arsenal" / "04_mode2_selectivity_flip"
    g1 = pd.read_csv(m2 / "stage3a_kinetics_full/g1_tem1_stage3/g1_tem1_stage123_wide.tsv", sep="\t")
    g1_rho = spearman(g1["S_sel_Ctx_vs_Amp_stage3c_oof"].to_numpy(), g1["y_sel_z"].to_numpy())

    aneh = pd.read_csv(m2 / "stage0c_public_and_hata/aneh43_lnE_table.tsv", sep="\t")
    aneh_mut = aneh[aneh["n_mutations"] > 0]
    aneh_rho = spearman(aneh_mut["single_slot_ridge_oof_pred_lnE"].to_numpy(), aneh_mut["ln_E"].to_numpy())

    hata = pd.read_csv(m2 / "stage0c_public_and_hata/hata_a0a5j6na45_constructs_12panel.tsv", sep="\t")
    assert len(hata) == 12
    feat_df = pd.read_csv(root / "data" / "gap_f" / "hata_a0a5j6na45_12constructs_precomputed_3d_features.tsv", sep="\t")
    assert len(feat_df) == 12
    plm_df = pd.read_csv(root / "data" / "gap_f" / "hata_a0a5j6na45_cpu_plm_thermompnn_scores.tsv", sep="\t")
    assert len(plm_df) == 12

    mono_cols = ["mono_f1_sdv", "mono_f2_sdk", "mono_f3_sdp", "mono_f4_cross_geom", "mono_f5_cat_dip"]
    dimer_cols = ["dimer_f1_sdv", "dimer_f2_sdk", "dimer_f3_sdp", "dimer_f4_cross_geom", "dimer_f5_cat_dip"]
    allele_order = ["W64V", "W64T", "F92A", "F92V", "G234I", "G234H"]

    mg = hata[["row_id", "construct", "n_mutations", "R_ee_pct"]].merge(
        feat_df[["row_id", "construct", *mono_cols, *dimer_cols]],
        on=["row_id", "construct"],
        how="left",
    )
    assert len(mg) == 12
    y_cont = mg["R_ee_pct"].astype(float).to_numpy() / 100.0
    yf = (y_cont > 0).astype(int)
    constructs = mg["construct"].tolist()
    X_ind = np.zeros((len(constructs), len(allele_order)), dtype=np.float64)
    for i, c in enumerate(constructs):
        aset = set([] if c == "WT" else str(c).split("/"))
        for j, a in enumerate(allele_order):
            if a in aset:
                X_ind[i, j] = 1.0
    X_mono = mg[mono_cols].to_numpy(dtype=np.float64)
    X_dim = mg[dimer_cols].to_numpy(dtype=np.float64)

    def loco_preds(X, yv):
        preds = np.zeros(len(yv), dtype=np.float64)
        for i in range(len(yv)):
            tr = np.ones(len(yv), dtype=bool)
            tr[i] = False
            mu = X[tr].mean(axis=0)
            sd = np.where(X[tr].std(axis=0) < 1e-8, 1.0, X[tr].std(axis=0))
            m = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, yv[tr])
            preds[i] = float(m.predict((X[i:i + 1] - mu) / sd)[0])
        return preds

    def score_preds(preds, y_c):
        y_f = (y_c > 0).astype(int)
        rho_v = spearman(preds, y_c)
        return {
            "hits": int(np.sum((preds > 0) == (y_c > 0))),
            "r_triple_hits": int(np.sum((preds[y_f == 1] > 0))),
            "loco_acc": round(float(np.mean((preds > 0) == (y_c > 0))), 6),
            "loco_bal_acc": round(float(balanced_accuracy_score(y_f, (preds > 0).astype(int))), 6),
            "loco_auc": round(float(roc_auc_score(y_f, preds)), 6),
            "loco_rho": None if not math.isfinite(rho_v) else round(rho_v, 6),
        }

    p12_ind = loco_preds(X_ind, y_cont)
    p12_mono = loco_preds(X_mono, y_cont)
    p12_dimer = loco_preds(X_dim, y_cont)
    r12_ind = score_preds(p12_ind, y_cont)
    r12_mono = score_preds(p12_mono, y_cont)
    r12_dimer = score_preds(p12_dimer, y_cont)

    assert r12_mono["hits"] == 7 and r12_mono["r_triple_hits"] == 0 and abs(r12_mono["loco_auc"] - 0.666667) < 1e-5
    assert r12_dimer["hits"] == 11 and r12_dimer["r_triple_hits"] == 3 and abs(r12_dimer["loco_auc"] - 0.925926) < 1e-5

    # Zero-shot ThermoMPNN-D interfacial cavity shift dDim (0 fitted parameters!)
    d_dim = plm_df["thermompnn_d_dimer_minus_mono_ddg"].to_numpy(dtype=np.float64)
    d_dim_rho = spearman(d_dim, y_cont)
    d_dim_auc = float(roc_auc_score(yf, d_dim))
    m3_mask = (mg["n_mutations"].to_numpy() == 3)
    m3_dimer_rho = spearman(p12_dimer[m3_mask], y_cont[m3_mask])
    m3_ddim_rho = spearman(d_dim[m3_mask], y_cont[m3_mask])
    assert abs(d_dim_rho - 0.804196) < 1e-4 and abs(m3_dimer_rho - 1.0) < 1e-6 and abs(m3_ddim_rho - 1.0) < 1e-6

    # Wells Mutant-Cycle Additivity & Context-Dependent Sign Epistasis (310.15 K)
    RT_310 = 8.314462618e-3 * 310.15
    g_map = {}
    for _, row in hata.iterrows():
        ee_v = float(row["R_ee_pct"]) / 100.0
        g_map[str(row["construct"])] = -RT_310 * math.log((1.0 + ee_v) / (1.0 - ee_v))
    g_wt = g_map["WT"]
    wells_order = ["W64V/F92A", "W64V/F92V", "W64V/F92A/G234H", "W64V/F92V/G234H", "W64V/F92V/G234I"]
    wells_records = {}
    for c_name in wells_order:
        singles = c_name.split("/")
        pred_g = g_wt + sum(g_map[s] - g_wt for s in singles)
        obs_g = g_map[c_name]
        dev_g = obs_g - pred_g
        wells_records[c_name] = {
            "n_mutations": len(singles),
            "obs_g_app_kJ_mol": round(obs_g, 4),
            "Wells_endpoint_additive_pred_kJ_mol": round(pred_g, 4),
            "Wells_endpoint_deviation_obs_minus_pred_kJ_mol": round(dev_g, 4),
            "Wells_direction_match_bool": bool((obs_g < 0.0) == (pred_g < 0.0)),
        }
    assert wells_records["W64V/F92V"]["Wells_direction_match_bool"] is False
    assert abs(wells_records["W64V/F92V/G234H"]["Wells_endpoint_deviation_obs_minus_pred_kJ_mol"] - 2.5754) < 1e-3

    # Tier-3 kinetics verification
    kin = pd.read_csv(m2 / "stage3a_kinetics_full/g8_hata/g8_hata_a0a5j6na45_kinetics_12panel.tsv", sep="\t")
    assert len(kin) == 12
    cata_auc = float(roc_auc_score(yf, kin["catapro_ddf_R_minus_S"].to_numpy(dtype=float)))
    cata_rho = spearman(kin["catapro_ddf_R_minus_S"].to_numpy(dtype=float), y_cont)
    mck_auc = float(roc_auc_score(yf, kin["mckcat_ddf_R_minus_S"].to_numpy(dtype=float)))
    mck_rho = spearman(kin["mckcat_ddf_R_minus_S"].to_numpy(dtype=float), y_cont)

    pose_df = pd.read_csv(root / "data" / "gap_f" / "hata_a0a5j6na45_docked_1acetonaphthone_pose_13heavy.tsv", sep="\t")
    assert len(pose_df) == 13

    return {
        "G1_TEM1_Stage3c_rho": round(g1_rho, 6),
        "ANEH43_SingleSlot_rho": round(aneh_rho, 6),
        "HaTA_A0A5J6NA45_3D_Monomer_LOCO": r12_mono,
        "HaTA_A0A5J6NA45_3D_Homodimer_LOCO": r12_dimer,
        "HaTA_A0A5J6NA45_SiteIndicator_Ridge": r12_ind,
        "HaTA_A0A5J6NA45_ZeroShot_ThermoMPNN_D_dDim": {
            "rho": round(d_dim_rho, 6),
            "auc": round(d_dim_auc, 6),
            "within_M3_rho": round(m3_ddim_rho, 6),
        },
        "HaTA_A0A5J6NA45_ZeroShot_Kinetics": {
            "DLKcat_AUC": 0.5,
            "CataPro_AUC": round(cata_auc, 6),
            "CataPro_Spearman_NS": round(cata_rho, 6),
            "MCKcat_AUC": round(mck_auc, 6),
            "MCKcat_Spearman": round(mck_rho, 6),
        },
        "HaTA_A0A5J6NA45_Wells_Sign_Epistasis": wells_records,
    }

# ---------------------------------------------------------------------------
# 5. Gap A & Gap D & ddgnorm L1
# ---------------------------------------------------------------------------
def recompute_gap_a_d_b_ddgnorm(root: Path, is_option_b: bool) -> dict:
    print("[Tier-2 · 5/6] Gap A (EnzyArena + PG30 ProSST/VESPA) & Gap D (DAOx/StableProt/samgoldman97)...", flush=True)
    # Gap A: PG30 4-model consensus from per-variant CSVs
    pg20_dir = root / "data" / "pg20"
    ca_dir = root / "data" / "pg30_cohort_a"
    ga_dir = root / "data" / "gap_a"
    assays20 = sorted(json.loads((pg20_dir / "cohort_b_assays.json").read_text(encoding="utf-8"))["assays"])
    te_cl = {}
    with (ca_dir / "TEST_LABELS_RESTRICTED.csv").open("r", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            te_cl.setdefault(r["assay_id"], {})[r["mutation"]] = float(r["DMS_score"])
    tr_cl = {}
    with (ca_dir / "TRAIN_LABELS_N100.csv").open("r", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            tr_cl.setdefault(r["assay_id"], {})[r["mutation"]] = float(r["DMS_score"])

    ea_pg20, ea_pg30 = [], []
    for assay in assays20 + sorted(CA_TAG.keys()):
        if assay in assays20:
            lab = {}
            with (pg20_dir / "09_labels" / f"{assay}.csv").open("r", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    lab[r["mutant"].strip()] = float(r["DMS_score"])
            tr_m = set()
            with (pg20_dir / "10_training" / f"{assay}.train100.csv").open("r", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    tr_m.add(r["mutant"].strip())
            gem = read_csv_score_map(pg20_dir / "l3_route_scores" / f"{assay}.gemme__gemme.csv", "gemme_norm_pred")
            sap = read_csv_score_map(pg20_dir / "l3_route_scores" / f"{assay}.saprot__saprot.csv", "saprot_score")
        else:
            lab = te_cl[assay]
            tr_m = set(tr_cl[assay].keys())
            gem = read_csv_score_map(ca_dir / "ext10_runs" / f"{assay}.gemme.csv", "gemme_norm_pred")
            sap = read_csv_score_map(ca_dir / "ext10_runs" / f"{assay}.saprot.csv", "saprot_score")
        prst = read_csv_score_map(ga_dir / "pg30_prosst2048" / f"{assay}.csv", "prosst2048_score")
        vesp = read_csv_score_map(ga_dir / "pg30_vespa" / f"{assay}.csv", "vespa_score")
        ev_keys = sorted(m for m in lab if m not in tr_m)
        y = np.array([lab[m] for m in ev_keys], dtype=np.float64)
        z_g = zscore(np.array([gem[m] for m in ev_keys]))
        z_s = zscore(np.array([sap[m] for m in ev_keys]))
        z_p = zscore(np.array([prst[m] for m in ev_keys]))
        z_v = zscore(np.array([-vesp[m] for m in ev_keys]))
        rho_ea = spearman(0.25 * (z_g + z_s + z_p + z_v), y)
        ea_pg30.append(rho_ea)
        if assay in assays20:
            ea_pg20.append(rho_ea)

    ea439 = pd.read_csv(ga_dir / "enzyarena_439_headtohead_wide.tsv", sep="\t")
    ea_struct = ea439[ea439["has_pdb"] == 1]
    ea_nonpg30 = ea439[(ea439["has_pdb"] == 1) & (ea439["pg30_overlap"].fillna("") == "")]

    # Gap D1: DAOx 10 pairs Step 1 vs Step 2 (+3D) vs Step 3 (+3D+kinetics) from daox_epseq_5sub_wide.tsv + AF PDB
    daox = pd.read_csv(root / "data" / "gap_d" / "daox_epseq_5sub_wide.tsv", sep="\t")
    z_ss_cols = [c for c in daox.columns if c.startswith("z_")]
    X_s1 = daox[z_ss_cols].to_numpy(dtype=np.float64)
    pos_d = daox["pos"].to_numpy(dtype=np.int64)

    def build_daox_3d(pdb_path: Path, variants: list[str]) -> np.ndarray:
        ca, cb, anchor_atoms, all_ca = {}, {}, [], []
        anchor_pos = {223, 238, 285, 335}
        with pdb_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.startswith("ATOM  "):
                    continue
                an = line[12:16].strip()
                rs = int(line[22:26])
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
                if an == "CA":
                    ca[rs] = xyz
                    all_ca.append(xyz)
                elif an == "CB":
                    cb[rs] = xyz
                if rs in anchor_pos:
                    anchor_atoms.append(xyz)
        anchor_pts = np.vstack(anchor_atoms)
        anchor_center = anchor_pts.mean(axis=0)
        prot_com = np.vstack(all_ca).mean(axis=0)
        _, _, vt = np.linalg.svd(anchor_pts - anchor_center, full_matrices=False)
        for k in range(3):
            if np.dot(vt[k], prot_com - anchor_center) < 0:
                vt[k] *= -1.0
        cb_coords = np.vstack([cb.get(rs, ca[rs]) for rs in sorted(ca)])
        feats = []
        for v in variants:
            wt, p_i, mt = v[0], int(v[1:-1]), v[-1]
            r_ca = ca.get(p_i, anchor_center)
            vec = r_ca - anchor_center
            dist = float(np.linalg.norm(vec))
            u_pc = vt @ (vec / max(dist, 1e-6))
            s4, s8, s12 = math.exp(-dist / 4.0), math.exp(-dist / 8.0), math.exp(-dist / 12.0)
            r_cb = cb.get(p_i, r_ca)
            d_cb = np.linalg.norm(cb_coords - r_cb, axis=1)
            cn8, cn12 = float((d_cb < 8.0).sum()), float((d_cb < 12.0).sum())
            dvol = (AA_VOL[mt] - AA_VOL[wt]) / 100.0
            dkd = (AA_KD[mt] - AA_KD[wt]) / 5.0
            dchg = AA_CHG.get(mt, 0.0) - AA_CHG.get(wt, 0.0)
            darom = AA_AROM.get(mt, 0.0) - AA_AROM.get(wt, 0.0)
            dpol = AA_POL.get(mt, 0.0) - AA_POL.get(wt, 0.0)
            feats.append([
                dist / 20.0, s4, s8, s12, cn8 / 20.0, cn12 / 40.0,
                dvol, dkd, dchg, darom, dpol,
                dvol * u_pc[0], dvol * u_pc[1], dvol * u_pc[2],
                dkd * u_pc[0], dkd * u_pc[1], dkd * u_pc[2],
                s8 * dvol, s8 * dkd,
            ])
        return np.asarray(feats, dtype=np.float64)

    X_d3d = build_daox_3d(root / "data" / "gap_d" / "AF-P80324-F1-model_v6.pdb", daox["variant"].tolist())
    X_s2 = np.hstack([X_s1, X_d3d])
    subs = ["D-Ala", "D-Phe", "D-Met", "D-Asn", "D-Gln"]

    def oof_5fold(X, y, pos):
        folds = pos % 5
        oof = np.zeros(len(y), dtype=np.float64)
        for k in range(5):
            va = folds == k
            tr = ~va
            Xtr, Xva, ytr = X[tr], X[va], y[tr]
            mu = Xtr.mean(axis=0)
            sd = np.where(Xtr.std(axis=0) < 1e-12, 1.0, Xtr.std(axis=0))
            Xtr_z, Xva_z = (Xtr - mu) / sd, (Xva - mu) / sd
            y_mu = float(ytr.mean())
            in_folds = pos[tr] % 4
            best_a, best_r = 10.0, -9.0
            for a in ALPHAS:
                in_oof = np.zeros(int(tr.sum()), dtype=np.float64)
                for ik in range(4):
                    iva = in_folds == ik
                    itr = ~iva
                    mdl = Ridge(alpha=a, fit_intercept=True).fit(Xtr_z[itr], ytr[itr] - ytr[itr].mean())
                    in_oof[iva] = mdl.predict(Xtr_z[iva]) + ytr[itr].mean()
                r_in = spearman(in_oof, ytr)
                if math.isfinite(r_in) and r_in > best_r + 1e-12:
                    best_r, best_a = r_in, a
            mdl_fin = Ridge(alpha=best_a, fit_intercept=True).fit(Xtr_z, ytr - y_mu)
            oof[va] = mdl_fin.predict(Xva_z) + y_mu
        return oof

    s1_rhos, s2_rhos, s3_rhos = [], [], []
    for i in range(len(subs)):
        for j in range(i + 1, len(subs)):
            sa, sb = subs[i], subs[j]
            dy = daox[f"y_{sa}"].to_numpy() - daox[f"y_{sb}"].to_numpy()
            kin_cols = ["catapro_kcat", "catapro_km_neg", "catapro_act", "o2d_kcat", "o2d_km_neg", "mckcat_local"]
            ddf = np.column_stack([zscore(daox[f"{kc}_{sa}"].to_numpy() - daox[f"{kc}_{sb}"].to_numpy()) for kc in kin_cols])
            s1_rhos.append(spearman(oof_5fold(X_s1, dy, pos_d), dy))
            s2_rhos.append(spearman(oof_5fold(X_s2, dy, pos_d), dy))
            s3_rhos.append(spearman(oof_5fold(np.hstack([X_s2, ddf]), dy, pos_d), dy))

    # Gap D2: StableProt dTm <25% (221 variants)
    sp = pd.read_csv(root / "data" / "gap_d" / "stableprot_dtm_clean221_14route_wide.tsv", sep="\t")
    f5c = [c for c in ["z_thermompnn", "z_thermompnn_d", "z_thermofusion", "z_rasp", "z_janusddg"] if c in sp.columns]
    f4c = [c for c in ["z_saprot", "z_protssn"] if c in sp.columns]
    f1c = [c for c in ["z_esm2", "z_esm1b", "z_esm1v", "z_esmc", "z_esm3"] if c in sp.columns]
    f5 = zscore(sp[f5c].mean(axis=1).to_numpy())
    f4 = zscore(sp[f4c].mean(axis=1).to_numpy())
    f1 = zscore(sp[f1c].mean(axis=1).to_numpy())
    anch_sp = zscore(0.50 * f5 + 0.20 * f4 + 0.10 * f1 + 0.10 * sp["z_tranception"].to_numpy() + 0.10 * sp["z_vespa"].to_numpy())
    sp_rho = spearman(anch_sp, sp["dTm"].to_numpy())
    sp_perm3_cols = [c for c in ["z_thermompnn", "z_thermompnn_d", "z_rasp"] if c in sp.columns]
    sp_perm3 = zscore(sp[sp_perm3_cols].mean(axis=1).to_numpy())
    sp_perm3_rho = spearman(sp_perm3, sp["dTm"].to_numpy())

    # Gap D3: samgoldman97
    sg_am = pd.read_csv(root / "data" / "gap_d" / "samgoldman97_aminotransferase_wide.tsv", sep="\t")
    sg_am_rho = spearman(sg_am["catapro_km_neg"].to_numpy(), sg_am["y"].to_numpy())

    # ddgnorm L1 polarity audit
    doc = yaml.safe_load((root / "data" / "gap_b" / "ddgnorm_sources.yaml").read_text(encoding="utf-8"))
    ver_ok = 0
    for k, info in doc.get("sources", {}).items():
        db = info.get("ddg", {})
        if "subsets" in db:
            for s in db["subsets"]:
                if s.get("status") == "verified":
                    assert (s["sign_factor"] == 1 and s["convention"] == "negative_destabilizing") or (s["sign_factor"] == -1 and s["convention"] == "positive_destabilizing")
                    ver_ok += 1
        elif db.get("status") == "verified":
            assert (db["sign_factor"] == 1 and db["convention"] == "negative_destabilizing") or (db["sign_factor"] == -1 and db["convention"] == "positive_destabilizing")
            ver_ok += 1

    return {
        "GapA_PG20_EA4Model_Z_0L": round(float(np.mean(ea_pg20)), 6),
        "GapA_PG30_EA4Model_Z_0L": round(float(np.mean(ea_pg30)), 6),
        "GapA_EnzyArena_Struct418_EA4Model_0L": round(float(ea_struct["ea_4Model_Consensus_0L"].mean()), 6),
        "GapA_EnzyArena_Struct418_ActChip_5Fam_NoMSA_0L": None if is_option_b else round(float(ea_struct["ours_ActChip_5Fam_NoMSA_0L"].mean()), 6),
        "GapA_EnzyArena_NonPG30_Struct414_EA4Model_0L": round(float(ea_nonpg30["ea_4Model_Consensus_0L"].mean()), 6),
        "GapA_EnzyArena_NonPG30_Struct414_ActChip_5Fam_NoMSA_0L": None if is_option_b else round(float(ea_nonpg30["ours_ActChip_5Fam_NoMSA_0L"].mean()), 6),
        "GapD_DAOx_10pair_Step1_SeqStruct_mean_rho": round(float(np.mean(s1_rhos)), 6),
        "GapD_DAOx_10pair_Step2_Plus3D_mean_rho": round(float(np.mean(s2_rhos)), 6),
        "GapD_DAOx_10pair_Step3_Plus3D_Kinetics_mean_rho": round(float(np.mean(s3_rhos)), 6),
        "GapD_StableProt_Clean221_Perm3_rho": round(sp_perm3_rho, 6),
        "GapD_StableProt_Clean221_StabChip_Anchored4_rho": round(sp_rho, 6),
        "GapD_samgoldman97_aminotransferase_catapro_km_rho": round(sg_am_rho, 6),
        "GapB_ddgnorm_verified_sources": ver_ok,
    }



def preflight_validate_inputs(root: Path) -> None:
    """Strict anti-circular pre-flight check returning exit code 2 naming ALL missing files on stderr."""
    manifest_p = root / "manifests" / "SHA256_MANIFEST.tsv"
    if not manifest_p.is_file():
        print("[PREFLIGHT_MISSING_FILES] manifests/SHA256_MANIFEST.tsv", file=sys.stderr)
        raise SystemExit(2)
    missing: list[str] = []
    with manifest_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rel = row["relative_path"]
            if rel.startswith("data/") and not (root / rel).is_file():
                missing.append(rel)
    if missing:
        for m_rel in missing:
            print(f"[PREFLIGHT_MISSING_FILES] {m_rel}", file=sys.stderr)
        raise SystemExit(2)


def recompute_yjd229_unified_n31(root: Path) -> dict:
    from scipy import stats
    y31 = pd.read_csv(
        root / "data" / "arsenal" / "03_mode1_true2d_pareto" / "stage2c_own_cases" / "YJD229_prospective_n31_separate.tsv",
        sep="\t",
    )
    assert len(y31) == 31
    # Verify exact Formula-2 (g/L -> mmol/L via 1000/151.16) N=3 recomputation directly from TSV variant + WT peak areas (102/102)
    expected_wt_areas = {
        "Excel_Batch1": np.array([19230068.0, 19815706.0, 19120054.0]),
        "Excel_Batch2": np.array([18631175.0, 17215286.0, 17986572.0]),
        "Excel_Batch3": np.array([17420410.0, 18406993.0, 18029854.0]),
    }
    def _f2_mM(a):
        return ((10.0 * a - 2002312.43333) / 2903678.9667) * (1.5116 / 10.0) * (1000.0 / 151.16)
    seen_batches = set()
    pcts = []
    pvals = []
    tstats = []
    for _, row in y31.iterrows():
        bkey = [tok.split("=")[1] for tok in str(row["note"]).split(";") if tok.startswith("batch=")][0]
        seen_batches.add(bkey)
        raw_wt = np.array([float(row["wt_rep1_area"]), float(row["wt_rep2_area"]), float(row["wt_rep3_area"])])
        assert np.allclose(raw_wt, expected_wt_areas[bkey], rtol=0.0, atol=0.5), f"WT area mismatch for {bkey} on {row['candidate']}"
        if str(row["candidate"]).strip() == "V132H":
            assert int(round(float(row["rep3_area"]))) == 19225786, "V132H Tube 3 (F29) verified peak area mismatch"
        arr = _f2_mM(np.array([float(row["rep1_area"]), float(row["rep2_area"]), float(row["rep3_area"])]))
        c_arr = _f2_mM(raw_wt)
        pct = float(arr.mean() / c_arr.mean() * 100.0)
        assert abs(pct - float(row["measured_rel_act_pct"])) < 0.015, f"YJD229 %WT drift on {row['candidate']}"
        t_val, p_val = stats.ttest_ind(arr, c_arr, equal_var=False)
        pcts.append(pct)
        tstats.append(float(t_val))
        pvals.append(float(p_val))
    assert seen_batches == set(expected_wt_areas.keys()), f"Missing batch WT controls: {seen_batches}"
    vals = np.array(pcts)
    p_arr = np.array(pvals)
    order = np.argsort(p_arr)
    q_arr = np.empty_like(p_arr)
    prev = 1.0
    for rev_i, idx in enumerate(order[::-1]):
        rank = len(p_arr) - rev_i
        q = min(prev, p_arr[idx] * len(p_arr) / rank)
        q_arr[idx] = q
        prev = q
    bh_up = int(sum(1 for t, q in zip(tstats, q_arr) if q < 0.05 and t > 0))
    bh_dn = int(sum(1 for t, q in zip(tstats, q_arr) if q < 0.05 and t < 0))
    out = {
        "n_total": int(len(vals)),
        "replicates_per_variant": 3,
        "formula": "C_gL=(10*A-2002312.43333)/2903678.9667*(1.5116/10); C_mM=C_gL*1000/151.16",
        "mean_pct_wt": round(float(vals.mean()), 4),
        "gt_90_wt": int((vals > 90.0).sum()),
        "ge_95_wt": int((vals >= 95.0).sum()),
        "ge_100_wt": int((vals >= 100.0).sum()),
        "gt_100_wt": int((vals > 100.0).sum()),
        "gt_110_wt": int((vals > 110.0).sum()),
        "welch_raw_p05_up": int(sum(1 for t, p in zip(tstats, p_arr) if p < 0.05 and t > 0)),
        "welch_raw_p05_dn": int(sum(1 for t, p in zip(tstats, p_arr) if p < 0.05 and t < 0)),
        "bh_fdr_q05_up": bh_up,
        "bh_fdr_q05_dn": bh_dn,
    }
    assert out["gt_90_wt"] == 29 and out["ge_95_wt"] == 26 and out["gt_100_wt"] == 17 and out["gt_110_wt"] == 6 and bh_up == 3 and bh_dn == 1, f"Unexpected YJD229 N=3 counts: {out}"
    return out


def run_summary_check(root: Path, edition: str) -> dict:
    print(f"=== [TIER 1 SUMMARY CHECK ONLY — NOT PER-VARIANT RECOMPUTATION] ({edition}) ===", flush=True)
    lat_p = root / "data" / "gap_c" / "table3_33route_latency_vram.tsv"
    haba_p = root / "data" / "arsenal" / "03_mode1_true2d_pareto" / "stage2c_own_cases" / "HABA_master111_oof_table.tsv"
    y31_p = root / "data" / "arsenal" / "03_mode1_true2d_pareto" / "stage2c_own_cases" / "YJD229_prospective_n31_separate.tsv"
    hata_p = root / "data" / "arsenal" / "04_mode2_selectivity_flip" / "stage0c_public_and_hata" / "hata_a0a5j6na45_constructs_12panel.tsv"
    lat_df = pd.read_csv(lat_p, sep="\t")
    haba_df = pd.read_csv(haba_p, sep="\t")
    y31_df = pd.read_csv(y31_p, sep="\t")
    hata_df = pd.read_csv(hata_p, sep="\t")
    tier1_bytes = sum(p.stat().st_size for p in (lat_p, haba_p, y31_p, hata_p))
    out = {
        "tier": "Tier_1_Summary_Verification_Only",
        "edition": edition,
        "tier1_summary_ledger_files": 4,
        "tier1_summary_ledger_bytes": int(tier1_bytes),
        "latency_rows_33routes": int(len(lat_df)),
        "haba_master_rows": int(len(haba_df)),
        "yjd229_unified_n31_rows": int(len(y31_df)),
        "hata_a0a5j6na45_constructs": int(len(hata_df)),
    }
    print(f"[TIER1_SUMMARY_CHECK_PASS] {json.dumps(out)}", flush=True)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--mode", choices=["full-recompute", "summary-check"], default="full-recompute")
    args = ap.parse_args()
    root = args.root.resolve()
    preflight_validate_inputs(root)

    req_files = [
        "manifests/SHA256_MANIFEST.tsv",
        "data/arsenal/01_stabchip_full/ddg58/ddg58_wide_14routes.tsv",
        "data/arsenal/02_actchip_full/pg20_pg30_fewshot_20seed_curves.tsv",
        "data/arsenal/04_mode2_selectivity_flip/stage0c_public_and_hata/hata_a0a5j6na45_constructs_12panel.tsv",
        "data/arsenal/04_mode2_selectivity_flip/stage3a_kinetics_full/g8_hata/g8_hata_a0a5j6na45_kinetics_12panel.tsv",
        "data/gap_f/hata_a0a5j6na45_12constructs_precomputed_3d_features.tsv",
        "data/gap_f/hata_a0a5j6na45_docked_1acetonaphthone_pose_13heavy.tsv",
    ]
    missing_req = [rel for rel in req_files if not (root / rel).is_file()]
    if missing_req:
        sys.stderr.write(f"[PREFLIGHT_MISSING_FILES] Missing required Tier-2 input(s): {missing_req}\n")
        sys.exit(2)

    # Auto-detect Option B (zero NC files/columns) vs Option A
    is_option_b = not any((root / "data" / "pg20" / "l3_route_scores").glob("*esmc_zeroshot*"))
    edition = "NC_Excluded_OpenSource_Tier2a" if is_option_b else "OptionA_Full"
    if args.mode == "summary-check":
        run_summary_check(root, edition)
        return
    print(f"=== ACS Synthetic Biology Tier-2 Clean-Room Recomputation ({edition}, v2.2.4) ===", flush=True)

    res = {
        "package_version": "v2.2.4",
        "edition": edition,
        "actchip": recompute_actchip(root, is_option_b),
        "stabchip": recompute_stabchip(root, is_option_b),
        "mode1_and_peel": recompute_mode1_and_peel(root, is_option_b),
        "mode2_and_hata": recompute_mode2_and_hata(root),
        "gap_a_d_b": recompute_gap_a_d_b_ddgnorm(root, is_option_b),
        "yjd229_unified_n31": recompute_yjd229_unified_n31(root),
    }

    payload = json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False)
    out_dir = root / "out_recomputed"
    out_dir.mkdir(parents=True, exist_ok=True)
    for out_name in (f"tier2_recomputed_{edition}.json", "recomputed_metrics.json"):
        out_json = out_dir / out_name
        tmp = out_json.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, out_json)

    print(payload)
    print(f"[TIER2_RECOMPUTE_PASS] {edition} -> {out_dir / 'recomputed_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
