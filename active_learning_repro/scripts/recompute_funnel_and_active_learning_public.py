#!/usr/bin/env python3
"""Clean-room Tier-2 recomputation of:
  (1) Multi-round active-learning directed evolution (Round 0 -> Round 4, B=20/round)
      on full-pool Cohort B DMS landscapes (20 enzymes, 94,746 variants), comparing
      Kish_0L -> Kish-LCB / Kish-UCB against A1, BestRoute, EVOLVEpro-style Ridge/RF,
      Kermut-style GP, ESM-2, and Random baselines;
  (2) Within-site multi-AA substitution ranking (rho_site, Site Top-1 accuracy);
  (3) Top-20 amino-acid substitution chemistry bias (F5_stab bulky W/F over-prescription
      and LoF traps vs. ESM-2 conservative-class bias vs. Kish-LCB + 3D/ddG guardrail)
      and statistical orthogonality between EasIFA catalytic geometry and fusion score.

Reads strictly from ./data (never summary_locks/ or delivery directories).
Supports --mode full (14 Layer L3 routes, Option A) and --mode permissive-11
(11 MIT/Apache-2.0 Layer L3 routes, Option B).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import random
import re
import statistics as st
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR))
import recompute_cohort_b as R  # noqa: E402
import recompute_method_ablations_public as M  # noqa: E402

MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")

AA_CLASS = {
    "A": "Hydrophobic", "I": "Hydrophobic", "L": "Hydrophobic", "M": "Hydrophobic", "V": "Hydrophobic",
    "F": "Aromatic", "W": "Aromatic", "Y": "Aromatic",
    "N": "Polar", "Q": "Polar", "S": "Polar", "T": "Polar",
    "D": "Charged", "E": "Charged", "H": "Charged", "K": "Charged", "R": "Charged",
    "C": "Special", "G": "Special", "P": "Special",
}
WF_SET = {"W", "F"}
BULKY_HYD_SET = {"W", "F", "Y", "I", "L"}

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
B62_ROWS = [
    [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
]
B62 = {AA_ORDER[i]: {AA_ORDER[j]: B62_ROWS[i][j] for j in range(20)} for i in range(20)}


def b62_score(mut: str) -> float:
    tot = 0.0
    for part in str(mut).split(":"):
        parsed = parse_mut_parts(part.strip())
        if parsed is None or parsed[0] not in B62 or parsed[2] not in B62:
            return float("nan")
        tot += B62[parsed[0]][parsed[2]]
    return tot


def run_blosum62_and_winners_curse_audit(
    cache: dict, assays: list[str], routes_list: list[str]
) -> tuple[dict, dict]:
    """Recompute Cohort B BestRoute-100 Selection Winner's Curse and BLOSUM62 baseline."""
    rts_sorted = sorted(routes_list)
    wc_tr, wc_ho, wc_drop, per_assay_wc = [], [], [], []
    b62_ho, a1_ho, s2b_ho = [], [], []

    for a in assays:
        c = cache[a]
        tsc, held = M.split_for(c)
        tr_muts = sorted(tsc)
        tr_y = [tsc[m] for m in tr_muts]
        ho_muts = sorted(held)
        ho_y = [held[m] for m in ho_muts]

        rt_tr = sorted(
            [(R.spearman([c["z"][rt][m] for m in tr_muts], tr_y), rt) for rt in rts_sorted],
            key=lambda x: (-x[0], x[1]),
        )
        win_rt = rt_tr[0][1]
        r_tr = R.spearman([c["z"][win_rt][m] for m in tr_muts], tr_y)
        r_ho = R.spearman([c["z"][win_rt][m] for m in ho_muts], ho_y)
        wc_tr.append(r_tr)
        wc_ho.append(r_ho)
        wc_drop.append(r_tr - r_ho)
        per_assay_wc.append({
            "assay": a,
            "best_route_100": win_rt,
            "train100_rho": round(r_tr, 6),
            "heldout_rho": round(r_ho, 6),
            "drop": round(r_tr - r_ho, 6),
        })

        sc_a1_map, _ = M.arm_scores(c, tsc, lam_mode="reselect", fuse_a1=True)
        sc_s2b_map = {m: sum(c["z"][rt][m] for rt in rts_sorted) / len(rts_sorted) for m in ho_muts}
        b62_ho.append(R.spearman([b62_score(m) for m in ho_muts], ho_y))
        a1_ho.append(R.spearman([sc_a1_map[m] for m in ho_muts], ho_y))
        s2b_ho.append(R.spearman([sc_s2b_map[m] for m in ho_muts], ho_y))

    wc_paired = R.paired_stats(wc_tr, wc_ho)
    max_row = max(per_assay_wc, key=lambda x: x["drop"])
    winner_curse = {
        "n_enzymes": len(assays),
        "train100_mean": round(float(np.mean(wc_tr)), 6),
        "train100_median": round(float(np.median(wc_tr)), 6),
        "heldout_mean": round(float(np.mean(wc_ho)), 6),
        "heldout_median": round(float(np.median(wc_ho)), 6),
        "drop_mean": round(float(np.mean(wc_drop)), 6),
        "drop_median": round(float(np.median(wc_drop)), 6),
        "drop_boot_ci95": list(wc_paired["boot_ci95"]),
        "drop_wilcoxon_p": wc_paired["wilcoxon_p"],
        "n_overoptimistic": int(sum(1 for d in wc_drop if d > 0)),
        "max_drop_enzyme": max_row,
        "per_enzyme": per_assay_wc,
    }
    a1_vs_b = R.paired_stats(a1_ho, b62_ho)
    s2b_vs_b = R.paired_stats(s2b_ho, b62_ho)
    blosum_cb = {
        "cohort_b_mean": round(float(np.mean(b62_ho)), 6),
        "cohort_b_median": round(float(np.median(b62_ho)), 6),
        "cohort_b_ci95": M.fast_bootstrap_ci(b62_ho, nboot=M.NBOOT, seed=R.SEED),
        "a1_vs_blosum62": {
            "mean_delta": a1_vs_b["mean_delta"],
            "ci95": list(a1_vs_b["boot_ci95"]),
            "w_t_l": a1_vs_b["w_t_l"],
            "wilcoxon_p": a1_vs_b["wilcoxon_p"],
            "ratio_a1_over_b62": round(float(np.mean(a1_ho) / np.mean(b62_ho)), 4),
        },
        "s2b_vs_blosum62": {
            "mean_delta": s2b_vs_b["mean_delta"],
            "ci95": list(s2b_vs_b["boot_ci95"]),
            "w_t_l": s2b_vs_b["w_t_l"],
            "wilcoxon_p": s2b_vs_b["wilcoxon_p"],
            "ratio_s2b_over_b62": round(float(np.mean(s2b_ho) / np.mean(b62_ho)), 4),
        },
    }
    return winner_curse, blosum_cb


def parse_mut_parts(mut: str) -> tuple[str, int, str] | None:
    m = MUT_RE.match((mut or "").strip())
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3)


def fit_kish_ucb_or_lcb(
    fam_dict: dict[str, dict[str, float]],
    w0: dict[str, float],
    tsc: dict[str, float],
    folds: list[list[str]],
    sd_pool: dict[str, float],
    betas: tuple[float, ...],
) -> tuple[dict[str, float], float, float]:
    """Inner-CV lambda/beta selector allowing positive (LCB) or negative (UCB) beta."""
    fams = sorted(w0)
    fold_cache = []
    for fi in range(len(folds)):
        te = sorted(folds[fi])
        trn = sorted(k for fj, fl in enumerate(folds) if fj != fi for k in fl)
        if len(te) < 3 or len(trn) < 4:
            continue
        y_trn = np.array([tsc[m] for m in trn], dtype=np.float64)
        r_hat = {}
        for f in fams:
            r = M.sp_np([fam_dict[f][m] for m in trn], y_trn)
            r_hat[f] = r if r == r else 0.0
        X_te = np.array([[fam_dict[f][m] for f in fams] for m in te], dtype=np.float64)
        sd_te = np.array([sd_pool[m] for m in te], dtype=np.float64)
        y_te = np.array([tsc[m] for m in te], dtype=np.float64)
        fold_cache.append((r_hat, X_te, sd_te, y_te))

    best_cfg, best_r = (0.0, betas[0]), -9.0
    if fold_cache:
        y_all = np.concatenate([fc[3] for fc in fold_cache])
        sd_all = np.concatenate([fc[2] for fc in fold_cache])
        for lam in R.LAM_GRID:
            base_preds = np.concatenate([
                fc[1] @ np.array([M.shrink_weights_prior(w0, fc[0], lam)[f] for f in fams], dtype=np.float64)
                for fc in fold_cache
            ])
            for beta in betas:
                xs = base_preds - beta * sd_all
                r = M.sp_np(xs, y_all) if len(xs) >= 6 else float("nan")
                if r == r and r > best_r + 1e-12:
                    best_r, best_cfg = r, (lam, beta)
    lam_star, beta_star = best_cfg
    ts = sorted(tsc)
    y_ts = [tsc[m] for m in ts]
    r_full = {f: (lambda rv: rv if rv == rv else 0.0)(M.sp_np([fam_dict[f][m] for m in ts], y_ts)) for f in fams}
    w_full = M.shrink_weights_prior(w0, r_full, lam_star)
    return w_full, lam_star, beta_star


def build_folds_adaptive(tsc: dict[str, float]) -> list[list[str]]:
    """Use 5-fold site-grouped CV when >= 5 sites exist, otherwise deterministic k-fold."""
    sites = {R.mut_pos(m) for m in tsc if R.mut_pos(m) is not None}
    n_k = min(5, max(2, len(sites))) if sites else min(5, max(2, len(tsc) // 4))
    folds = R.gkf_folds(tsc, n_k)
    nonempty = [f for f in folds if f]
    if len(nonempty) >= 2:
        return nonempty
    keys = sorted(tsc)
    n_k = min(4, max(2, len(keys) // 5))
    return [keys[i::n_k] for i in range(n_k)]


def gp_rbf_predict(X_tr: np.ndarray, y_tr_res: np.ndarray, X_te: np.ndarray, ls: float = 3.0, alp: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    aa = np.sum(X_tr * X_tr, axis=1, keepdims=True)
    bb = np.sum(X_tr * X_tr, axis=1, keepdims=True).T
    d2_tr = np.maximum(0.0, aa + bb - 2.0 * (X_tr @ X_tr.T))
    K_tr = np.exp(-0.5 * d2_tr / (ls * ls)) + (alp + 1e-6) * np.eye(len(X_tr))
    L = np.linalg.cholesky(K_tr)
    alpha_v = np.linalg.solve(L.T, np.linalg.solve(L, y_tr_res))

    cc = np.sum(X_te * X_te, axis=1, keepdims=True)
    d2_star = np.maximum(0.0, cc + aa.T - 2.0 * (X_te @ X_tr.T))
    K_star = np.exp(-0.5 * d2_star / (ls * ls))
    mu = K_star @ alpha_v
    V = np.linalg.solve(L, K_star.T)
    var = np.maximum(0.0, 1.0 - np.sum(V * V, axis=0))
    return mu, np.sqrt(var)


def run_multi_round_active_learning(cache: dict, assays: list[str], routes_list: list[str], fam_s5_def: dict, fam_a1_def: dict) -> dict:
    """5-round sequential active-learning simulation (Round 0 -> Round 4, B=20/round, 100 total assayed)."""
    batch_size = 20
    n_rounds = 5
    cum_budgets = [20, 40, 60, 80, 100]
    arms = (
        "Kish_LCB_AL",
        "Kish_UCB_AL",
        "A1_AL",
        "BestRoute_AL",
        "EVOLVEpro_Ridge_ESM2",
        "Ridge_5fam_AL",
        "RF_5fam_AL",
        "Kish_Mean_GP_AL",
        "S1_Greedy",
        "Random_AL",
    )
    fnames = sorted(fam_a1_def)
    rts_sorted = sorted(routes_list)

    # Precompute static priors, family arrays, and ground-truth decile/top1%/LoF thresholds on full DMS pools
    enzyme_meta = {}
    for a in assays:
        c = cache[a]
        pool = c["pool"]
        y_arr = np.array([c["lab"][m] for m in pool], dtype=np.float64)
        n_pool = len(pool)
        # Percentile ranks in [0, 1] for best discovered fitness normalization
        from scipy.stats import rankdata
        pct_arr = (rankdata(y_arr, method="average") - 0.5) / float(n_pool)
        k1 = max(1, int(math.ceil(0.01 * n_pool)))
        k10 = max(1, int(math.ceil(0.10 * n_pool)))
        thr1 = sorted(y_arr.tolist(), reverse=True)[k1 - 1]
        thr10 = sorted(y_arr.tolist(), reverse=True)[k10 - 1]
        q25 = float(np.quantile(y_arr, 0.25))

        w0_kish = M.compute_kish_prior_from_z(c["z"], pool, fam_a1_def)
        X_fam = np.column_stack([[c["famA1"][f][m] for m in pool] for f in fnames])
        sd_arr = np.std(X_fam, axis=0) * 0.0  # shape init
        sd_vec = np.std(X_fam, axis=1)
        sd_pool = {pool[i]: float(sd_vec[i]) for i in range(n_pool)}
        sc_kish0 = {pool[i]: float(sum(w0_kish[f] * c["famA1"][f][pool[i]] for f in fnames)) for i in range(n_pool)}
        sc_s2b = {m: sum(c["z"][rt][m] for rt in rts_sorted) / len(rts_sorted) for m in pool}
        sc_s1 = c["z"]["esm_zeroshot_esm2"]
        X_evolve = np.column_stack([
            np.array([sc_s1[m] for m in pool], dtype=np.float64),
            np.array([M.bio_mut_vec(m) for m in pool], dtype=np.float64),
        ])
        X_gp = np.hstack([X_fam, X_evolve[:, 1:]])

        enzyme_meta[a] = {
            "pool": pool,
            "idx": {m: i for i, m in enumerate(pool)},
            "y": y_arr,
            "pct": pct_arr,
            "is_top1": y_arr >= thr1,
            "is_top10": y_arr >= thr10,
            "is_lof": y_arr <= q25,
            "n_top1_total": int((y_arr >= thr1).sum()),
            "w0_kish": w0_kish,
            "sd_pool": sd_pool,
            "sd_vec": sd_vec,
            "X_fam": X_fam,
            "X_evolve": X_evolve,
            "X_gp": X_gp,
            "sc_kish0": sc_kish0,
            "sc_s2b": sc_s2b,
            "sc_s1": sc_s1,
        }

    # Per-arm per-round per-enzyme metrics (averaged across 5 seeds for stochastic arms)
    per_arm_round = {arm: {b: {"top1_hits": [], "top1_recall": [], "top10_hits": [], "best_pct": [], "lof_hits": []} for b in cum_budgets} for arm in arms}

    for a in assays:
        em = enzyme_meta[a]
        c = cache[a]
        pool = em["pool"]
        n_pool = len(pool)
        idx_map = em["idx"]

        def eval_trajectory(selected_indices: list[int], store_dict: dict) -> None:
            for r_idx, b_cum in enumerate(cum_budgets):
                sub = selected_indices[:b_cum]
                t1 = int(em["is_top1"][sub].sum())
                t10 = int(em["is_top10"][sub].sum())
                lof = int(em["is_lof"][sub].sum())
                bpct = float(em["pct"][sub].max()) * 100.0
                rec1 = 100.0 * t1 / max(em["n_top1_total"], 1)
                store_dict[b_cum]["top1_hits"].append(float(t1))
                store_dict[b_cum]["top1_recall"].append(rec1)
                store_dict[b_cum]["top10_hits"].append(float(t10))
                store_dict[b_cum]["best_pct"].append(bpct)
                store_dict[b_cum]["lof_hits"].append(float(lof))

        def pick_next(scores_dict: dict[str, float], seen_set: set[int]) -> list[int]:
            cands = [i for i in range(n_pool) if i not in seen_set]
            cands.sort(key=lambda i: (-scores_dict[pool[i]], pool[i]))
            return cands[:batch_size]

        def pick_next_arr(score_arr: np.ndarray, seen_set: set[int]) -> list[int]:
            cands = [i for i in range(n_pool) if i not in seen_set]
            cands.sort(key=lambda i: (-float(score_arr[i]), pool[i]))
            return cands[:batch_size]

        # 1. Deterministic cold-start arms
        # Kish_LCB_AL
        seen, traj = set(), []
        b0 = pick_next(em["sc_kish0"], seen)
        seen.update(b0); traj.extend(b0)
        for _ in range(1, n_rounds):
            tsc = {pool[i]: float(em["y"][i]) for i in traj}
            folds = build_folds_adaptive(tsc)
            wk, _, bk = fit_kish_ucb_or_lcb(c["famA1"], em["w0_kish"], tsc, folds, em["sd_pool"], M.KISH_BETAS)
            wvec = np.array([wk[f] for f in fnames], dtype=np.float64)
            s_arr = em["X_fam"] @ wvec - bk * em["sd_vec"]
            bn = pick_next_arr(s_arr, seen)
            seen.update(bn); traj.extend(bn)
        eval_trajectory(traj, per_arm_round["Kish_LCB_AL"])

        # Kish_UCB_AL (ALDE-style optimistic UCB: beta <= 0, i.e., +0.15/+0.30 * SD)
        seen, traj = set(), []
        b0 = pick_next(em["sc_kish0"], seen)
        seen.update(b0); traj.extend(b0)
        for _ in range(1, n_rounds):
            tsc = {pool[i]: float(em["y"][i]) for i in traj}
            folds = build_folds_adaptive(tsc)
            wk, _, bk = fit_kish_ucb_or_lcb(c["famA1"], em["w0_kish"], tsc, folds, em["sd_pool"], (-0.30, -0.15, 0.0))
            wvec = np.array([wk[f] for f in fnames], dtype=np.float64)
            s_arr = em["X_fam"] @ wvec - bk * em["sd_vec"]
            bn = pick_next_arr(s_arr, seen)
            seen.update(bn); traj.extend(bn)
        eval_trajectory(traj, per_arm_round["Kish_UCB_AL"])

        # A1_AL
        seen, traj = set(), []
        b0 = pick_next(em["sc_s2b"], seen)
        seen.update(b0); traj.extend(b0)
        for _ in range(1, n_rounds):
            tsc = {pool[i]: float(em["y"][i]) for i in traj}
            folds = build_folds_adaptive(tsc)
            lam, _ = M.oof_lam_fast(c["fam"], tsc, folds)
            w = R.method_c_weights(c["famA1"], R.full_r_hat(c["famA1"], tsc), lam)
            tot = sum(abs(w[f]) for f in fnames) or 1.0
            wvec = np.array([w[f] / tot for f in fnames], dtype=np.float64)
            bn = pick_next_arr(em["X_fam"] @ wvec, seen)
            seen.update(bn); traj.extend(bn)
        eval_trajectory(traj, per_arm_round["A1_AL"])

        # BestRoute_AL
        seen, traj = set(), []
        b0 = pick_next(em["sc_s2b"], seen)
        seen.update(b0); traj.extend(b0)
        for _ in range(1, n_rounds):
            ts = [pool[i] for i in traj]
            y_ts = [float(em["y"][i]) for i in traj]
            win_rt = sorted([(M.sp_np([c["z"][rt][m] for m in ts], y_ts), rt) for rt in rts_sorted], key=lambda x: (-x[0], x[1]))[0][1]
            bn = pick_next(c["z"][win_rt], seen)
            seen.update(bn); traj.extend(bn)
        eval_trajectory(traj, per_arm_round["BestRoute_AL"])

        # EVOLVEpro_Ridge_ESM2 (ESM-2 + AA descriptors Ridge)
        seen, traj = set(), []
        b0 = pick_next(em["sc_s1"], seen)
        seen.update(b0); traj.extend(b0)
        for _ in range(1, n_rounds):
            tr_idx = np.array(traj, dtype=np.intp)
            X_tr = em["X_evolve"][tr_idx]
            mu_x = X_tr.mean(axis=0)
            sd_x = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
            y_tr = M.rank_gauss(em["y"][tr_idx])
            mdl = Ridge(alpha=3.0)
            mdl.fit((X_tr - mu_x) / sd_x, y_tr)
            s_arr = mdl.predict((em["X_evolve"] - mu_x) / sd_x)
            bn = pick_next_arr(s_arr, seen)
            seen.update(bn); traj.extend(bn)
        eval_trajectory(traj, per_arm_round["EVOLVEpro_Ridge_ESM2"])

        # Ridge_5fam_AL (5-family Ridge, seeded from S2b)
        seen, traj = set(), []
        b0 = pick_next(em["sc_s2b"], seen)
        seen.update(b0); traj.extend(b0)
        for _ in range(1, n_rounds):
            tr_idx = np.array(traj, dtype=np.intp)
            X_tr = em["X_fam"][tr_idx]
            mu_x = X_tr.mean(axis=0)
            sd_x = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
            y_tr = M.rank_gauss(em["y"][tr_idx])
            mdl = Ridge(alpha=3.0)
            mdl.fit((X_tr - mu_x) / sd_x, y_tr)
            s_arr = mdl.predict((em["X_fam"] - mu_x) / sd_x)
            bn = pick_next_arr(s_arr, seen)
            seen.update(bn); traj.extend(bn)
        eval_trajectory(traj, per_arm_round["Ridge_5fam_AL"])

        # Kish_Mean_GP_AL (Kermut-style composite GP with Kish_0L -> Kish posterior + 0.15*sigma exploration)
        seen, traj = set(), []
        b0 = pick_next(em["sc_kish0"], seen)
        seen.update(b0); traj.extend(b0)
        m_kish0 = np.array([em["sc_kish0"][m] for m in pool], dtype=np.float64)
        for _ in range(1, n_rounds):
            tr_idx = np.array(traj, dtype=np.intp)
            X_tr = em["X_gp"][tr_idx]
            mu_x = X_tr.mean(axis=0)
            sd_x = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
            y_rg = M.rank_gauss(em["y"][tr_idx])
            m_tr = m_kish0[tr_idx]
            denom = float(np.dot(m_tr - m_tr.mean(), m_tr - m_tr.mean())) or 1.0
            slope = max(0.0, float(np.dot(m_tr - m_tr.mean(), y_rg - y_rg.mean()) / denom))
            res_tr = y_rg - slope * m_tr
            dmu, dsd = gp_rbf_predict((X_tr - mu_x) / sd_x, res_tr, (em["X_gp"] - mu_x) / sd_x, ls=3.0, alp=0.5)
            s_arr = slope * m_kish0 + dmu + 0.15 * dsd
            bn = pick_next_arr(s_arr, seen)
            seen.update(bn); traj.extend(bn)
        eval_trajectory(traj, per_arm_round["Kish_Mean_GP_AL"])

        # S1_Greedy (non-adaptive ESM-2 Top-100 baseline)
        traj_s1 = sorted(range(n_pool), key=lambda i: (-em["sc_s1"][pool[i]], pool[i]))[:100]
        eval_trajectory(traj_s1, per_arm_round["S1_Greedy"])

        # 2. Stochastic arms averaged across 5 seeds -> 1 true enzyme-level observation
        for arm_s in ("RF_5fam_AL", "Random_AL"):
            seed_tmp = {b: {"top1_hits": [], "top1_recall": [], "top10_hits": [], "best_pct": [], "lof_hits": []} for b in cum_budgets}
            for sd in M.SEEDS:
                if arm_s == "Random_AL":
                    traj = random.Random(sd).sample(range(n_pool), 100)
                else:
                    seen, traj = set(), []
                    b0 = pick_next(em["sc_s2b"], seen)
                    seen.update(b0); traj.extend(b0)
                    for _ in range(1, n_rounds):
                        tr_idx = np.array(traj, dtype=np.intp)
                        mdl = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, max_features="sqrt", n_jobs=1, random_state=sd)
                        mdl.fit(em["X_fam"][tr_idx], M.rank_gauss(em["y"][tr_idx]))
                        bn = pick_next_arr(mdl.predict(em["X_fam"]), seen)
                        seen.update(bn); traj.extend(bn)
                eval_trajectory(traj, seed_tmp)
            for b_cum in cum_budgets:
                for k_m in ("top1_hits", "top1_recall", "top10_hits", "best_pct", "lof_hits"):
                    per_arm_round[arm_s][b_cum][k_m].append(st.mean(seed_tmp[b_cum][k_m]))

    summary = []
    for arm in arms:
        for r_idx, b_cum in enumerate(cum_budgets):
            d = per_arm_round[arm][b_cum]
            summary.append({
                "arm": arm,
                "round": r_idx,
                "cum_budget": b_cum,
                "mean_top1_hits": round(st.mean(d["top1_hits"]), 4),
                "mean_top1_recall_pct": round(st.mean(d["top1_recall"]), 3),
                "mean_top10_hits": round(st.mean(d["top10_hits"]), 4),
                "top10_ci95": M.fast_bootstrap_ci(d["top10_hits"], nboot=M.NBOOT, seed=R.SEED),
                "mean_best_pct": round(st.mean(d["best_pct"]), 3),
                "mean_lof_hits": round(st.mean(d["lof_hits"]), 4),
            })

    # Paired N=20 enzyme contrasts at final Round 4 (cum_budget = 100) and Round 0 (cum_budget = 20)
    contrasts = []
    for b_cum in (20, 60, 100):
        for cx, cy in (
            ("Kish_LCB_AL", "EVOLVEpro_Ridge_ESM2"),
            ("Kish_LCB_AL", "RF_5fam_AL"),
            ("Kish_LCB_AL", "Ridge_5fam_AL"),
            ("Kish_LCB_AL", "Kish_Mean_GP_AL"),
            ("Kish_LCB_AL", "BestRoute_AL"),
            ("Kish_LCB_AL", "S1_Greedy"),
            ("Kish_LCB_AL", "A1_AL"),
            ("Kish_LCB_AL", "Kish_UCB_AL"),
            ("Kish_LCB_AL", "Random_AL"),
        ):
            pt10 = M.fast_paired_stats(per_arm_round[cx][b_cum]["top10_hits"], per_arm_round[cy][b_cum]["top10_hits"])
            pt1 = M.fast_paired_stats(per_arm_round[cx][b_cum]["top1_hits"], per_arm_round[cy][b_cum]["top1_hits"])
            plof = M.fast_paired_stats(per_arm_round[cx][b_cum]["lof_hits"], per_arm_round[cy][b_cum]["lof_hits"])
            contrasts.append({
                "cum_budget": b_cum,
                "contrast": f"{cx} vs {cy}",
                "top10_hits": pt10,
                "top1_hits": pt1,
                "lof_hits": plof,
            })

    return {"summary": summary, "paired_contrasts_n20": contrasts}


def run_within_site_and_bias_audit(data_dir: Path, cache: dict, assays: list[str], routes_list: list[str], fam_a1_def: dict) -> dict:
    """Within-site multi-AA ranking, W/F stability bias vs. ESM-2 conservatism, and EasIFA orthogonality."""
    arms = ("Kish_LCB", "A1", "Kish_0L", "BestRoute-100", "S1", "SaProt", "F5_stab")
    fnames = sorted(fam_a1_def)
    rts_sorted = sorted(routes_list)

    site_rho_all = {arm: [] for arm in arms}
    site_top1_decile = {arm: [] for arm in arms}
    site_top1_gt_med = {arm: [] for arm in arms}
    site_rho_highfit = {arm: [] for arm in arms}
    n_valid_sites_total = 0

    # Top-20 chemistry bias accumulators (across 20*20 = 400 nominated slots per strategy)
    bias_arms = ("F5_stab", "S1", "A1", "Kish_LCB", "Kish_LCB_Guard", "True_Top1pct")
    chem_counts = {
        ba: {"total": 0, "wf": 0, "wf_lof": 0, "bulky": 0, "bulky_lof": 0, "radical": 0, "lof": 0, "top10": 0}
        for ba in bias_arms
    }
    eas_corr_kish, eas_corr_f5, ddg_corr_f5 = [], [], []

    for a in assays:
        c = cache[a]
        tsc, held = M.split_for(c)
        pool = c["pool"]
        kk = sorted(held)
        y_kk = [held[m] for m in kk]
        y_arr = np.array(y_kk, dtype=np.float64)
        k_dec = max(1, int(math.ceil(0.10 * len(kk))))
        k_1p = max(1, int(math.ceil(0.01 * len(kk))))
        thr10 = sorted(y_kk, reverse=True)[k_dec - 1]
        thr1 = sorted(y_kk, reverse=True)[k_1p - 1]
        q25 = float(np.quantile(y_arr, 0.25))

        folds = R.gkf_folds(tsc, 5)
        sc_a1, _ = M.arm_scores(c, tsc)
        w0_k = M.compute_kish_prior_from_z(c["z"], pool, fam_a1_def)
        sd_p = {m: float(np.std([c["famA1"][f][m] for f in fnames])) for m in pool}
        sc_k0 = {m: sum(w0_k[f] * c["famA1"][f][m] for f in fnames) for m in pool}
        wk, _, bk, _ = M.fit_kish_lcb(c["famA1"], w0_k, tsc, folds, sd_p, betas=M.KISH_BETAS)
        sc_kl = {m: sum(wk[f] * c["famA1"][f][m] for f in fnames) - bk * sd_p[m] for m in pool}
        ts = sorted(tsc)
        win_rt = sorted([(M.sp_np([c["z"][rt][m] for m in ts], [tsc[m] for m in ts]), rt) for rt in rts_sorted], key=lambda x: (-x[0], x[1]))[0][1]

        arm_scores_map = {
            "Kish_LCB": sc_kl,
            "A1": sc_a1,
            "Kish_0L": sc_k0,
            "BestRoute-100": c["z"][win_rt],
            "S1": c["z"]["esm_zeroshot_esm2"],
            "SaProt": c["z"]["saprot"],
            "F5_stab": c["famA1"]["F5_stab"],
        }

        # Group held-out single-AA variants by position (>= 10 variants/site)
        by_pos: dict[int, list[str]] = {}
        for m in kk:
            parts = parse_mut_parts(m)
            if parts is not None:
                by_pos.setdefault(parts[1], []).append(m)
        valid_sites = {p: ms for p, ms in by_pos.items() if len(ms) >= 10}
        n_valid_sites_total += len(valid_sites)

        if valid_sites:
            for arm in arms:
                smap = arm_scores_map[arm]
                rhos_s, t1_d, t1_m, rhos_hf = [], [], [], []
                for p, ms in valid_sites.items():
                    sv = [smap[m] for m in ms]
                    yv = [held[m] for m in ms]
                    r = M.sp_np(sv, yv)
                    if r == r:
                        rhos_s.append(r)
                        if any(held[m] >= thr10 for m in ms):
                            rhos_hf.append(r)
                    best_m = sorted(ms, key=lambda m: (-smap[m], m))[0]
                    t1_d.append(1.0 if held[best_m] >= thr10 else 0.0)
                    t1_m.append(1.0 if held[best_m] > float(np.median(yv)) else 0.0)
                site_rho_all[arm].append(st.mean(rhos_s) if rhos_s else float("nan"))
                site_top1_decile[arm].append(100.0 * st.mean(t1_d))
                site_top1_gt_med[arm].append(100.0 * st.mean(t1_m))
                site_rho_highfit[arm].append(st.mean(rhos_hf) if rhos_hf else st.mean(rhos_s))

        # Guardrail & orthogonality
        eas = R.read_gate_route(data_dir, a, "easifa") or {}
        ddg = R.read_raw_ddg(data_dir, a)
        keys_e = [m for m in kk if m in eas]
        if len(keys_e) >= 50:
            ev = [eas[m] for m in keys_e]
            if len(set(ev)) > 1:
                r_ek = M.sp_np([sc_kl[m] for m in keys_e], ev)
                r_ef = M.sp_np([c["famA1"]["F5_stab"][m] for m in keys_e], ev)
                if r_ek == r_ek:
                    eas_corr_kish.append(abs(r_ek))
                if r_ef == r_ef:
                    eas_corr_f5.append(abs(r_ef))
        keys_d = [m for m in kk if m in ddg]
        if len(keys_d) >= 50:
            r_df = M.sp_np([c["famA1"]["F5_stab"][m] for m in keys_d], [-ddg[m] for m in keys_d])
            if r_df == r_df:
                ddg_corr_f5.append(r_df)

        pool_guard = [m for m in kk if eas.get(m, 0.0) < 0.5 and ddg.get(m, 0.0) <= 1.5]
        if len(pool_guard) < 20:
            pool_guard = sorted(kk, key=lambda m: (eas.get(m, 0.0), ddg.get(m, 0.0), -sc_kl[m]))[:20]

        picks_map = {
            "F5_stab": sorted(kk, key=lambda m: (-arm_scores_map["F5_stab"][m], m))[:20],
            "S1": sorted(kk, key=lambda m: (-arm_scores_map["S1"][m], m))[:20],
            "A1": sorted(kk, key=lambda m: (-arm_scores_map["A1"][m], m))[:20],
            "Kish_LCB": sorted(kk, key=lambda m: (-arm_scores_map["Kish_LCB"][m], m))[:20],
            "Kish_LCB_Guard": sorted(pool_guard, key=lambda m: (-sc_kl[m], m))[:20],
            "True_Top1pct": [m for m in kk if held[m] >= thr1],
        }
        for ba, plist in picks_map.items():
            cc = chem_counts[ba]
            for m in plist:
                parts = parse_mut_parts(m)
                if parts is None:
                    continue
                wt_aa, _, mu_aa = parts
                cc["total"] += 1
                is_lof = held[m] <= q25
                is_t10 = held[m] >= thr10
                if is_lof:
                    cc["lof"] += 1
                if is_t10:
                    cc["top10"] += 1
                if mu_aa in WF_SET:
                    cc["wf"] += 1
                    if is_lof:
                        cc["wf_lof"] += 1
                if mu_aa in BULKY_HYD_SET:
                    cc["bulky"] += 1
                    if is_lof:
                        cc["bulky_lof"] += 1
                if AA_CLASS.get(wt_aa) != AA_CLASS.get(mu_aa):
                    cc["radical"] += 1

    within_site_summary = []
    for arm in arms:
        rhos = [v for v in site_rho_all[arm] if v == v]
        within_site_summary.append({
            "arm": arm,
            "mean_site_rho": round(st.mean(rhos), 6),
            "site_rho_ci95": M.fast_bootstrap_ci(rhos, nboot=M.NBOOT, seed=R.SEED),
            "mean_site_rho_active_sites": round(st.mean([v for v in site_rho_highfit[arm] if v == v]), 6),
            "site_top1_decile_hit_pct": round(st.mean(site_top1_decile[arm]), 2),
            "site_top1_gt_median_pct": round(st.mean(site_top1_gt_med[arm]), 2),
        })

    within_site_contrasts = []
    for ref in ("A1", "BestRoute-100", "S1", "SaProt", "F5_stab"):
        within_site_contrasts.append({
            "contrast": f"Kish_LCB vs {ref}",
            "site_rho": M.fast_paired_stats(site_rho_all["Kish_LCB"], site_rho_all[ref]),
            "site_top1_decile_pct": M.fast_paired_stats(site_top1_decile["Kish_LCB"], site_top1_decile[ref]),
        })

    chem_bias_summary = {}
    for ba, cc in chem_counts.items():
        tot = max(cc["total"], 1)
        chem_bias_summary[ba] = {
            "total_variants": cc["total"],
            "wf_count": cc["wf"],
            "wf_pct": round(100.0 * cc["wf"] / tot, 2),
            "wf_lof_count": cc["wf_lof"],
            "wf_lof_fp_rate_within_wf_pct": round(100.0 * cc["wf_lof"] / max(cc["wf"], 1), 2),
            "bulky_wilfy_pct": round(100.0 * cc["bulky"] / tot, 2),
            "bulky_lof_count": cc["bulky_lof"],
            "bulky_lof_pct_of_picks": round(100.0 * cc["bulky_lof"] / tot, 2),
            "radical_class_switch_pct": round(100.0 * cc["radical"] / tot, 2),
            "overall_lof_pct": round(100.0 * cc["lof"] / tot, 2),
            "overall_top10_hit_pct": round(100.0 * cc["top10"] / tot, 2),
        }

    return {
        "n_valid_sites_ge10_total": n_valid_sites_total,
        "within_site_summary": within_site_summary,
        "within_site_contrasts": within_site_contrasts,
        "top20_substitution_bias": chem_bias_summary,
        "axis_orthogonality": {
            "n_enzymes_with_easifa_signal": len(eas_corr_kish),
            "mean_abs_rho_KishLCB_vs_EasIFA": round(st.mean(eas_corr_kish), 4),
            "mean_abs_rho_F5stab_vs_EasIFA": round(st.mean(eas_corr_f5), 4),
            "mean_rho_F5stab_vs_neg_ddG": round(st.mean(ddg_corr_f5), 4),
        },
    }


def main() -> None:
    repo_root = PKG_DIR.parent.parent
    default_data_dir = (PKG_DIR / "data") if (PKG_DIR / "data").is_dir() else (repo_root / "data" / "pg20")
    has_nc = (default_data_dir / "l3_route_scores").is_dir() and any((default_data_dir / "l3_route_scores").glob("*esmc_zeroshot*"))
    default_mode = "full" if has_nc else "permissive-11"
    default_out_json = repo_root / "out_recomputed" / "al_perm11" / "recomputed_funnel_active_learning_report.json"

    p = argparse.ArgumentParser(description="Clean-room Tier-2 Funnel, Within-Site & Active-Learning Audit")
    p.add_argument("--data-dir", type=Path, default=default_data_dir)
    p.add_argument("--mode", choices=["full", "permissive-11"], default=default_mode)
    p.add_argument("--out-dir", type=Path, default=None, help="Directory to write recomputed_funnel_active_learning_report.json")
    p.add_argument("--out-json", type=Path, default=default_out_json)
    args = p.parse_args()
    out_json = (args.out_dir / "recomputed_funnel_active_learning_report.json") if args.out_dir is not None else args.out_json

    t0 = time.time()
    if args.mode == "full":
        routes_list = list(R.L3_14_ROUTES)
        fam_s5_def = dict(R.FAMILY)
        fam_a1_def = dict(R.FAMILY_A1)
    else:
        routes_list = list(M.PERMISSIVE_11_ROUTES)
        fam_s5_def = dict(M.FAMILY_PERMISSIVE_11)
        fam_a1_def = dict(M.FAMILY_A1_PERMISSIVE_11)

    assays, cache = M.build_cache(args.data_dir, routes_list, fam_s5_def, fam_a1_def)
    al_res = run_multi_round_active_learning(cache, assays, routes_list, fam_s5_def, fam_a1_def)
    ws_res = run_within_site_and_bias_audit(args.data_dir, cache, assays, routes_list, fam_a1_def)
    wc_res, b62_res = run_blosum62_and_winners_curse_audit(cache, assays, routes_list)

    report = {
        "recomputation_tier": "TIER_2_CLEAN_ROOM_FUNNEL_ACTIVE_LEARNING_FLOAT64",
        "mode": args.mode,
        "n_routes": len(routes_list),
        "n_enzymes": len(assays),
        "cohort_b_selection_winners_curse": wc_res,
        "cohort_b_blosum62_baseline": b62_res,
        "active_learning_5round": al_res,
        "within_site_and_bias": ws_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== FUNNEL & ACTIVE LEARNING REPORT ({args.mode}, {report['elapsed_sec']}s) ===")
    print(f"  Winner's Curse (BestRoute-100): train100={wc_res['train100_mean']:.4f} -> held-out={wc_res['heldout_mean']:.4f} (median drop={wc_res['drop_median']:.4f}, {wc_res['n_overoptimistic']}/{wc_res['n_enzymes']})")
    print(f"  BLOSUM62 Baseline: rho={b62_res['cohort_b_mean']:.4f} (med {b62_res['cohort_b_median']:.4f}) | A1/B62={b62_res['a1_vs_blosum62']['ratio_a1_over_b62']:.2f}x ({b62_res['a1_vs_blosum62']['w_t_l']})")
    for row in al_res["summary"]:
        if row["cum_budget"] in (20, 100):
            print(f"  AL B={row['cum_budget']:3d} | {row['arm']:22s} | Top10={row['mean_top10_hits']:5.2f} | Top1%_rec={row['mean_top1_recall_pct']:5.2f}% | BestPct={row['mean_best_pct']:6.2f} | LoF={row['mean_lof_hits']:4.2f}")
    print("--- Within-site ranking (sites >= 10 variants) ---")
    for row in ws_res["within_site_summary"]:
        print(f"  Site {row['arm']:14s} | site_rho={row['mean_site_rho']:.4f} | Top1_decile={row['site_top1_decile_hit_pct']:5.2f}% | Top1_gt_med={row['site_top1_gt_median_pct']:5.2f}%")
    print("--- Top-20 AA Substitution Bias ---")
    for ba, v in ws_res["top20_substitution_bias"].items():
        print(f"  {ba:15s} | n={v['total_variants']:3d} | W/F={v['wf_pct']:5.2f}% (WF_LoF={v['wf_lof_fp_rate_within_wf_pct']:5.2f}%) | Bulky={v['bulky_wilfy_pct']:5.2f}% | Radical={v['radical_class_switch_pct']:5.2f}% | LoF={v['overall_lof_pct']:5.2f}% | Top10={v['overall_top10_hit_pct']:5.2f}%")
    print("Orthogonality:", ws_res["axis_orthogonality"])
    print(f"Saved: {out_json}")
    print(f"FUNNEL_ACTIVE_LEARNING_PASS ({args.mode})")


if __name__ == "__main__":
    main()
