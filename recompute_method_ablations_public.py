#!/usr/bin/env python3
"""Clean-room Tier-2 recomputation of supplementary ML baselines, true-N=20
label-budget learning curves, sparse-budget fusion mechanism diagnostics, and
binary top-decile NDCG@K / tie-boundary audits on Cohort B (20 ProteinGym v1.3 assays).

Reads strictly from ./data (never pg20_delivery/ or summary_locks/).
Supports --mode full (all 14 Layer L3 routes in Option A) and
--mode permissive-11 (11 MIT/Apache-2.0 Layer L3 routes in Option B).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import random
import statistics as st
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import norm, rankdata, spearmanr, wilcoxon

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR))
import recompute_cohort_a as RA  # noqa: E402
import recompute_cohort_b as R  # noqa: E402

SEEDS = (101, 102, 103, 104, 105)
BUDGETS = (20, 50, 100, 200)
KS = (5, 10, 20, 30, 50)
NBOOT = 10000
KISH_BETAS = (0.0, 0.05, 0.15, 0.30)
KISH_TOPK_BETAS = (0.0, 0.05, 0.15, 0.30, 0.50)
PCS_LAMS = (20.0, 5.0, 1.0, 0.2, 0.05)

# Standardized Kyte-Doolittle hydrophobicity, MW, charge, volume & BLOSUM-proxy for GP kernel
AA_HYDRO = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
AA_VOL = {
    "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
    "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
    "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
    "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
}
AA_CHG = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}

PERMISSIVE_11_ROUTES = [
    rt for rt in R.L3_14_ROUTES if rt not in ("esmc_zeroshot", "esm3_zeroshot", "protssn")
]
FAMILY_PERMISSIVE_11 = {
    "F1_seq": ["esm_zeroshot_esm2", "esm_zeroshot_esm1v", "esm_zeroshot_esm1b"],
    "F2_retr": ["tranception", "tranception_retrieval"],
    "F3_evol": ["gemme"],
    "F4_struct": ["saprot"],
    "F5_stab": ["thermompnn", "thermompnn_d", "rasp", "janusddg"],
}
FAMILY_A1_PERMISSIVE_11 = dict(FAMILY_PERMISSIVE_11)
FAMILY_A1_PERMISSIVE_11["F2_retr"] = ["tranception_retrieval"]


def sp_np(x, y) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.size < 3:
        return float("nan")
    ra = rankdata(a, method="average")
    rb = rankdata(b, method="average")
    sa, sb = ra.std(), rb.std()
    if sa < 1e-15 or sb < 1e-15:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_metrics(scores: list[float], labels: list[float], muts: list[str], k: int) -> dict:
    n = len(scores)
    order = sorted(range(n), key=lambda i: (-scores[i], muts[i]))
    k_eff = min(k, n)
    k_dec = max(1, int(math.ceil(0.10 * n)))
    thr = sorted(labels, reverse=True)[k_dec - 1]
    rel = [1.0 if labels[i] >= thr else 0.0 for i in range(n)]

    hits = int(sum(rel[i] for i in order[:k_eff]))
    dcg = sum(1.0 / math.log2(r + 2.0) for r, i in enumerate(order[:k_eff]) if rel[i] > 0)
    ideal = sorted(rel, reverse=True)
    idcg = sum(1.0 / math.log2(r + 2.0) for r in range(k_eff) if ideal[r] > 0)
    ndcg = (dcg / idcg) if idcg > 0 else float("nan")

    tie_at_boundary = False
    tie_group_size = 0
    strictly_above = 0
    positives_in_tie_group = 0
    exp_hits = float(hits)
    if k_eff < n:
        b = scores[order[k_eff - 1]]
        above = [i for i in range(n) if scores[i] > b]
        group = [i for i in range(n) if scores[i] == b]
        if len(group) > 1 and len(above) < k_eff:
            hp = float(sum(rel[i] for i in group))
            exp_hits = len(above) + (k_eff - len(above)) * (hp / len(group))
            tie_at_boundary = True
            tie_group_size = len(group)
            strictly_above = len(above)
            positives_in_tie_group = int(hp)

    return {
        "k": k,
        "k_eff": k_eff,
        "hits": float(hits),
        "hit_rate": hits / k_eff,
        "enrichment_vs_decile": float(hits) / (0.10 * k_eff),
        "ndcg": ndcg,
        "tie_at_boundary": tie_at_boundary,
        "tie_group_size": tie_group_size,
        "strictly_above": strictly_above,
        "positives_in_tie_group": positives_in_tie_group,
        "expected_uniform_random_hits": float(exp_hits),
        "deterministic_minus_expected": float(hits - exp_hits),
    }


def bedroc_exact(scores: list[float] | np.ndarray, labels: list[float] | np.ndarray, muts: list[str], alpha: float = 20.0) -> float:
    """Exact Truchon & Bayly (2007) BEDROC for top-decile actives (deterministic tie-order)."""
    n = len(scores)
    if n < 10:
        return float("nan")
    order = sorted(range(n), key=lambda i: (-float(scores[i]), muts[i]))
    k_dec = max(1, int(math.ceil(0.10 * n)))
    thr = sorted((float(v) for v in labels), reverse=True)[k_dec - 1]
    actives = np.array([1 if float(labels[i]) >= thr else 0 for i in order], dtype=np.float64)
    na = int(actives.sum())
    if na == 0 or na == n:
        return float("nan")
    ra = na / float(n)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    exp_all = np.exp(-alpha * ranks / float(n))
    sum_all = float(exp_all.sum())
    sum_act = float(exp_all[actives > 0.5].sum())
    rie = sum_act / (ra * sum_all)
    rie_min = (1.0 - math.exp(alpha * ra)) / (ra * (1.0 - math.exp(alpha)))
    rie_max = (1.0 - math.exp(-alpha * ra)) / (ra * (1.0 - math.exp(-alpha)))
    denom = rie_max - rie_min
    if abs(denom) < 1e-15:
        return float("nan")
    return float(max(0.0, min(1.0, (rie - rie_min) / denom)))


def ef_at_frac(scores: list[float] | np.ndarray, labels: list[float] | np.ndarray, muts: list[str], frac: float) -> float:
    """Top-decile enrichment factor at exact library fraction cutoff (e.g. 0.01 or 0.05)."""
    n = len(scores)
    order = sorted(range(n), key=lambda i: (-float(scores[i]), muts[i]))
    k_dec = max(1, int(math.ceil(0.10 * n)))
    thr = sorted((float(v) for v in labels), reverse=True)[k_dec - 1]
    na = sum(1 for v in labels if float(v) >= thr)
    if na == 0:
        return float("nan")
    k_f = max(1, int(math.floor(frac * n)))
    hits_f = sum(1 for i in order[:k_f] if float(labels[i]) >= thr)
    return float((hits_f / float(k_f)) / (na / float(n)))


_SIGNS_CACHE: dict[int, np.ndarray] = {}
_BOOT_IDX: dict[tuple[int, int, int], np.ndarray] = {}


def _get_boot_idx(n: int, nboot: int, seed: int) -> np.ndarray:
    key = (n, nboot, seed)
    idx = _BOOT_IDX.get(key)
    if idx is None:
        rng = random.Random(seed)
        idx = np.array([[rng.randrange(n) for _ in range(n)] for _ in range(nboot)], dtype=np.intp)
        _BOOT_IDX[key] = idx
    return idx


def fast_bootstrap_ci(vals: list[float], nboot: int = NBOOT, seed: int = R.SEED) -> list[float]:
    idx = _get_boot_idx(len(vals), nboot, seed)
    ms = np.sort(np.asarray(vals, dtype=np.float64)[idx].mean(axis=1))
    return [round(float(ms[int(0.025 * nboot)]), 6), round(float(ms[int(0.975 * nboot)]), 6)]


def fast_paired_stats(xs: list[float], ys: list[float], nboot: int = NBOOT, seed: int = R.SEED) -> dict:
    """Vectorized paired_stats using cached RNG index & sign-flip matrices."""
    n = len(xs)
    diffs = [x - y for x, y in zip(xs, ys)]
    mean_d = sum(diffs) / n
    med_d = st.median(diffs)
    arr = np.asarray(diffs, dtype=np.float64)
    idx = _get_boot_idx(n, nboot, seed)
    boots_arr = np.sort(arr[idx].mean(axis=1))
    b_lo, b_hi = float(boots_arr[int(0.025 * nboot)]), float(boots_arr[int(0.975 * nboot)])
    pct_lo, pct_hi = (float(v) for v in np.percentile(boots_arr, [2.5, 97.5]))
    frac_le0 = float(np.mean(boots_arr <= 0.0))
    frac_lt0 = float(np.mean(boots_arr < 0.0))
    sd = st.stdev(diffs)
    se = sd / math.sqrt(n)
    t_crit = float(R.stats.t.ppf(0.975, df=n - 1))
    t_lo, t_hi = mean_d - t_crit * se, mean_d + t_crit * se
    nz = [d for d in diffs if abs(d) > 1e-12]
    wil_p = float(R.stats.wilcoxon(nz).pvalue) if nz else 1.0
    if n <= 20:
        signs = _SIGNS_CACHE.get(n)
        if signs is None:
            signs = (((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1).astype(np.float64)
            _SIGNS_CACHE[n] = signs
        perm_means = (signs @ arr) / n
        exact_sf_p = float(np.mean(np.abs(perm_means) >= abs(mean_d) - 1e-12))
    else:
        exact_sf_p = float("nan")
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins - losses
    return {
        "n": n,
        "mean_x": round(sum(xs) / n, 6),
        "mean_y": round(sum(ys) / n, 6),
        "mean_delta": round(mean_d, 6),
        "median_delta": round(med_d, 6),
        "boot_ci95": [round(b_lo, 6), round(b_hi, 6)],
        "boot_ci95_percentile": [round(pct_lo, 6), round(pct_hi, 6)],
        "boot_frac_le_0": round(frac_le0, 6),
        "boot_frac_lt_0": round(frac_lt0, 6),
        "t_ci95_ddof1": [round(t_lo, 6), round(t_hi, 6)],
        "wilcoxon_p": wil_p,
        "exact_signflip_p": exact_sf_p,
        "w_t_l": f"{wins}W/{ties}T/{losses}L" if ties else f"{wins}W/{losses}L",
    }


R.paired_stats = fast_paired_stats
R.bootstrap_ci = fast_bootstrap_ci


def cohens_dz(xs: list[float], ys: list[float]) -> float:
    diffs = [x - y for x, y in zip(xs, ys)]
    if len(diffs) < 2:
        return float("nan")
    sd = st.stdev(diffs)
    return (sum(diffs) / len(diffs)) / sd if sd > 1e-15 else 0.0


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank_i, orig_i in enumerate(idx):
        val = (m - rank_i) * pvals[orig_i]
        running = max(running, val)
        adj[orig_i] = min(1.0, running)
    return adj


def bio_mut_vec(mut: str) -> np.ndarray:
    """Minimal physicochemical & position vector for Kermut-style composite GP."""
    import re as _re
    m = _re.match(r"^([A-Z])(\d+)([A-Z])$", mut or "")
    if not m:
        return np.zeros(5, dtype=np.float64)
    wt, pos, mu = m.group(1), int(m.group(2)), m.group(3)
    dh = (AA_HYDRO.get(mu, 0.0) - AA_HYDRO.get(wt, 0.0)) / 9.0
    dv = (AA_VOL.get(mu, 130.0) - AA_VOL.get(wt, 130.0)) / 170.0
    dc = (AA_CHG.get(mu, 0.0) - AA_CHG.get(wt, 0.0)) / 2.0
    is_pro_gly = 1.0 if (mu in ("P", "G") or wt in ("P", "G")) else 0.0
    return np.array([dh, dv, dc, is_pro_gly, pos / 500.0], dtype=np.float64)


def oof_lam_fast(fam, train_sc, folds, lams=R.LAM_GRID) -> tuple[float, float]:
    fams = sorted(fam)
    pred = {lam: ([], []) for lam in lams}
    for fi in range(len(folds)):
        test = sorted(folds[fi])
        train_set = set()
        for fj in range(len(folds)):
            if fj != fi:
                train_set.update(folds[fj])
        train = sorted(train_set)
        r_hat = {}
        for f in fams:
            tr = [(m, train_sc[m]) for m in train if m in train_sc and m in fam[f]]
            if len(tr) < 5:
                r_hat[f] = 0.0
                continue
            r = R.spearman([fam[f][m] for m, _ in tr], [s for _, s in tr])
            r_hat[f] = r if r == r else 0.0
        for lam in lams:
            w = R.method_c_weights(fam, r_hat, lam)
            tot = sum(abs(w[f]) for f in fams) or 1.0
            xs, ys = pred[lam]
            for m in test:
                if m not in train_sc or not all(m in fam[f] for f in fams):
                    continue
                xs.append(sum(w[f] * fam[f][m] for f in fams) / tot)
                ys.append(train_sc[m])
    best_lam, best_r = None, -9.0
    for lam in lams:
        xs, ys = pred[lam]
        if len(xs) < 10:
            continue
        r = R.spearman(xs, ys)
        if r == r and r > best_r:
            best_r, best_lam = r, lam
    return (best_lam if best_lam is not None else 0.5), best_r


def fuse_fast(fam, weights, keys) -> dict[str, float]:
    fams = sorted(fam)
    tot = sum(abs(weights.get(f, 0.0)) for f in fams) or 1.0
    return {k: sum(weights.get(f, 0.0) * fam[f][k] for f in fams) / tot for k in keys}


def build_cache(data_dir: Path, routes_list: list[str], fam_s5_def: dict[str, list[str]], fam_a1_def: dict[str, list[str]]) -> tuple[list[str], dict]:
    assays_json = data_dir / "cohort_b_assays.json"
    assays = sorted(json.loads(assays_json.read_text(encoding="utf-8")).get("assays", []))
    assert len(assays) == 20, f"Expected 20 assays, got {len(assays)}"
    cache = {}
    for a in assays:
        lab = R.read_labels(data_dir, a)
        tids, tsc = R.read_train100(data_dir, a)
        assert len(tids) == 100, f"{a}: expected 100 train labels, got {len(tids)}"
        raw_signed = {}
        z_routes = {}
        for rt in sorted(routes_list):
            rr = R.read_route(data_dir, a, rt)
            assert set(rr) == set(lab), f"{a}.{rt}: variant set mismatch"
            signed = {k: rr[k] * R.SIGN[rt] for k in sorted(rr)}
            raw_signed[rt] = signed
            z_routes[rt] = R.zs(signed)
        cache[a] = {
            "lab": lab,
            "train_ids": tids,
            "train_sc": tsc,
            "raw_signed": raw_signed,
            "z": z_routes,
            "pool": sorted(lab),
            "fam": R.build_family_z(z_routes, fam_s5_def),
            "famA1": R.build_family_z(z_routes, fam_a1_def),
        }
    return assays, cache


def split_for(c: dict, seed: int | None = None, n_train: int | None = None):
    if n_train is None:
        lab, tids = c["lab"], c["train_ids"]
        held = {m: lab[m] for m in c["pool"] if m not in tids}
        return dict(c["train_sc"]), held
    pool = c["pool"]
    tids = set(random.Random(seed).sample(pool, n_train))
    tsc = {m: c["lab"][m] for m in sorted(tids)}
    held = {m: c["lab"][m] for m in pool if m not in tids}
    return tsc, held


def arm_scores(c: dict, tsc: dict[str, float], lam_mode: str = "reselect", fixed_lam: float | None = None, fuse_a1: bool = True):
    fam_sel = c["fam"]
    fam_fuse = c["famA1"] if fuse_a1 else c["fam"]
    folds = R.gkf_folds(tsc, 5)
    lam, oof_r = oof_lam_fast(fam_sel, tsc, folds) if lam_mode == "reselect" else (fixed_lam, float("nan"))
    r_hat = R.full_r_hat(fam_fuse, tsc)
    w = R.method_c_weights(fam_fuse, r_hat, lam)
    return fuse_fast(fam_fuse, w, c["pool"]), {"lam": lam, "oof_r": oof_r, "weights": w}


def tie_degeneracy_factor(vals_list: list[float]) -> float:
    """Unsupervised mode-frequency penalty down-weighting clipping/tie plateaus."""
    n = len(vals_list)
    mx = Counter(vals_list).most_common(1)[0][1]
    frac = mx / n if mx > 2 else 0.0
    return max(0.05, 1.0 - frac)


def compute_kish_prior_from_z(z_routes: dict[str, dict[str, float]], pool: list[str], fam_def: dict[str, list[str]]) -> dict[str, float]:
    """Closed-form unsupervised Kish N_eff * non-degeneracy prior over families."""
    w_kish: dict[str, float] = {}
    for f in sorted(fam_def):
        mems = [rt for rt in fam_def[f] if rt in z_routes]
        if not mems:
            continue
        mf = len(mems)
        if mf == 1:
            neff = 1.0
        else:
            zm = np.array([[z_routes[rt][k] for rt in mems] for k in pool], dtype=np.float64)
            cmat = np.corrcoef(zm, rowvar=False)
            off = (cmat.sum() - mf) / (mf * (mf - 1))
            neff = mf / (1.0 + (mf - 1.0) * max(float(off), 0.0))
        degen = float(np.mean([tie_degeneracy_factor([z_routes[rt][k] for k in pool]) for rt in mems]))
        w_kish[f] = neff * degen
    sk = sum(w_kish.values()) or 1.0
    return {f: w_kish[f] / sk for f in sorted(w_kish)}


def shrink_weights_prior(w0: dict[str, float], r_hat: dict[str, float], lam: float) -> dict[str, float]:
    fams = sorted(w0)
    pos = {f: max(r_hat.get(f, 0.0), 0.0) ** 2 for f in fams}
    sp = sum(pos.values())
    if sp <= 1e-15 or lam <= 0.0:
        return dict(w0)
    return {f: (1.0 - lam) * w0[f] + lam * (pos[f] / sp) for f in fams}


def fit_kish_lcb(
    fam_dict: dict[str, dict[str, float]],
    w0: dict[str, float],
    tsc: dict[str, float],
    folds: list[list[str]],
    sd_pool: dict[str, float],
    lams: tuple[float, ...] = R.LAM_GRID,
    betas: tuple[float, ...] = KISH_BETAS,
):
    fams = sorted(w0)
    # Precompute fold-training Spearman r_hat and validation matrices ONCE outside lam x beta grid
    fold_cache = []
    for fi in range(len(folds)):
        te = sorted(folds[fi])
        trn = sorted(k for fj, fl in enumerate(folds) if fj != fi for k in fl)
        if len(te) < 3 or len(trn) < 5:
            continue
        y_trn = np.array([tsc[m] for m in trn], dtype=np.float64)
        r_hat = {}
        for f in fams:
            r = sp_np([fam_dict[f][m] for m in trn], y_trn)
            r_hat[f] = r if r == r else 0.0
        X_te = np.array([[fam_dict[f][m] for f in fams] for m in te], dtype=np.float64)
        sd_te = np.array([sd_pool[m] for m in te], dtype=np.float64)
        y_te = np.array([tsc[m] for m in te], dtype=np.float64)
        fold_cache.append((r_hat, X_te, sd_te, y_te))

    best_cfg, best_r = (0.0, 0.0), -9.0
    if fold_cache:
        y_all = np.concatenate([fc[3] for fc in fold_cache])
        sd_all = np.concatenate([fc[2] for fc in fold_cache])
        for lam in lams:
            base_preds = np.concatenate([
                fc[1] @ np.array([shrink_weights_prior(w0, fc[0], lam)[f] for f in fams], dtype=np.float64)
                for fc in fold_cache
            ])
            for beta in betas:
                xs = base_preds - beta * sd_all
                r = sp_np(xs, y_all) if len(xs) >= 8 else float("nan")
                if r == r and r > best_r + 1e-12:
                    best_r, best_cfg = r, (lam, beta)
    lam_star, beta_star = best_cfg
    ts = sorted(tsc)
    y_ts = [tsc[m] for m in ts]
    r_full = {}
    for f in fams:
        r = sp_np([fam_dict[f][m] for m in ts], y_ts)
        r_full[f] = r if r == r else 0.0
    w_full = shrink_weights_prior(w0, r_full, lam_star)
    return w_full, lam_star, beta_star, best_r


def fit_kish_topk_lcb(
    fam_dict: dict[str, dict[str, float]],
    w0: dict[str, float],
    tsc: dict[str, float],
    folds: list[list[str]],
    sd_pool: dict[str, float],
    lams: tuple[float, ...] = R.LAM_GRID,
    betas: tuple[float, ...] = KISH_TOPK_BETAS,
):
    """Module 3 decoupled Top-K LCB: keep Kish mean weights, tune (lam, beta) for 0.5*rho + 0.5*BEDROC@20."""
    fams = sorted(w0)
    fold_cache = []
    for fi in range(len(folds)):
        te = sorted(folds[fi])
        trn = sorted(k for fj, fl in enumerate(folds) if fj != fi for k in fl)
        if len(te) < 3 or len(trn) < 5:
            continue
        y_trn = np.array([tsc[m] for m in trn], dtype=np.float64)
        r_hat = {f: (lambda rv: rv if rv == rv else 0.0)(sp_np([fam_dict[f][m] for m in trn], y_trn)) for f in fams}
        X_te = np.array([[fam_dict[f][m] for f in fams] for m in te], dtype=np.float64)
        sd_te = np.array([sd_pool[m] for m in te], dtype=np.float64)
        y_te = np.array([tsc[m] for m in te], dtype=np.float64)
        fold_cache.append((r_hat, X_te, sd_te, y_te, te))

    best_cfg, best_obj = (0.0, 0.0), -9.0
    if fold_cache:
        y_all = np.concatenate([fc[3] for fc in fold_cache])
        sd_all = np.concatenate([fc[2] for fc in fold_cache])
        ms_all = [m for fc in fold_cache for m in fc[4]]
        for lam in lams:
            base_preds = np.concatenate([
                fc[1] @ np.array([shrink_weights_prior(w0, fc[0], lam)[f] for f in fams], dtype=np.float64)
                for fc in fold_cache
            ])
            for beta in betas:
                xs = base_preds - beta * sd_all
                if len(xs) < 10:
                    continue
                r = sp_np(xs, y_all)
                b = bedroc_exact(xs, y_all, ms_all, alpha=20.0)
                if r == r and b == b:
                    obj = 0.5 * r + 0.5 * b
                    if obj > best_obj + 1e-12:
                        best_obj, best_cfg = obj, (lam, beta)
    lam_star, beta_star = best_cfg
    ts = sorted(tsc)
    y_ts = [tsc[m] for m in ts]
    r_full = {f: (lambda rv: rv if rv == rv else 0.0)(sp_np([fam_dict[f][m] for m in ts], y_ts)) for f in fams}
    w_full = shrink_weights_prior(w0, r_full, lam_star)
    return w_full, lam_star, beta_star, best_obj


def bot_quartile_lof(scores: list[float], labels: list[float], muts: list[str], k: int = 10) -> float:
    n = len(scores)
    order = sorted(range(n), key=lambda i: (-scores[i], muts[i]))[: min(k, n)]
    q25 = float(np.quantile(labels, 0.25))
    return float(sum(1 for i in order if labels[i] <= q25))


def rank_gauss(y_arr: np.ndarray) -> np.ndarray:
    n = len(y_arr)
    r = rankdata(y_arr, method="average")
    return norm.ppf(np.clip((r - 0.5) / n, 1e-4, 1.0 - 1e-4))


def solve_pcs(Z_tr: np.ndarray, y_tr: np.ndarray, w0: np.ndarray, lam: float, Sigma_pool: np.ndarray | None = None, alpha_pool: float = 0.0, iters: int = 300) -> np.ndarray:
    n, p = Z_tr.shape
    yrg = rank_gauss(y_tr)
    Zc = Z_tr - Z_tr.mean(axis=0)
    sc = max(float(np.std(Z_tr @ w0)), 0.3)
    c_vec = (Zc.T @ (yrg / sc)) / n
    Sig_tr = (Zc.T @ Zc) / n
    Sig = (1.0 - alpha_pool) * Sig_tr + alpha_pool * Sigma_pool if (Sigma_pool is not None and alpha_pool > 0.0) else Sig_tr
    H = Sig + lam * np.eye(p)
    g0 = -c_vec - lam * w0
    L = float(np.linalg.eigvalsh(H)[-1]) + 1e-9
    w = w0.copy()
    for _ in range(iters):
        w = proj_simplex(w - (H @ w + g0) / L)
    return w


def fit_pcs_cv(Z_tr: np.ndarray, y_tr: np.ndarray, folds_bool: list[tuple[np.ndarray, np.ndarray]], w0: np.ndarray, Sigma_pool: np.ndarray | None = None, alpha_pool: float = 0.0):
    best_lam, best_r = PCS_LAMS[0], -9.0
    for lam in PCS_LAMS:
        oof_p, oof_y = [], []
        for trn, val in folds_bool:
            if int(val.sum()) < 4 or int(trn.sum()) < 8:
                continue
            w = solve_pcs(Z_tr[trn], y_tr[trn], w0, lam, Sigma_pool=Sigma_pool, alpha_pool=alpha_pool)
            oof_p.extend((Z_tr[val] @ w).tolist())
            oof_y.extend(y_tr[val].tolist())
        r = sp_np(oof_p, oof_y) if len(oof_p) >= 8 else float("nan")
        if r == r and r > best_r + 1e-12:
            best_r, best_lam = r, lam
    w_full = solve_pcs(Z_tr, y_tr, w0, best_lam, Sigma_pool=Sigma_pool, alpha_pool=alpha_pool)
    return w_full, best_lam, best_r


def run_ml_baselines(cache: dict, assays: list[str], routes_list: list[str]) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Lasso, Ridge

    feat_key = "famA1_5"
    route_key = f"route{len(routes_list)}"

    def build_matrix_std(c, trn, te, feat):
        if feat == feat_key:
            cols = dict(c["famA1"])
        elif feat == route_key:
            cols = {rt: c["z"][rt] for rt in routes_list}
        else:
            raise ValueError(feat)
        names = sorted(cols)
        Xtr = np.zeros((len(trn), len(names)), dtype=np.float64)
        Xte = np.zeros((len(te), len(names)), dtype=np.float64)
        for j, nm in enumerate(names):
            vtr = np.array([cols[nm][k] for k in trn], dtype=np.float64)
            vte = np.array([cols[nm][k] for k in te], dtype=np.float64)
            m, s = float(vtr.mean()), float(vtr.std())
            if s < 1e-12:
                Xtr[:, j] = 0.0
                Xte[:, j] = 0.0
            else:
                Xtr[:, j] = (vtr - m) / s
                Xte[:, j] = (vte - m) / s
        return Xtr, Xte, names

    grids = {
        "Ridge": (Ridge, [{"alpha": a} for a in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)]),
        "Lasso": (Lasso, [{"alpha": a, "max_iter": 20000} for a in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)]),
        "ElasticNet": (
            ElasticNet,
            [{"alpha": a, "l1_ratio": r, "max_iter": 20000} for a in (0.003, 0.01, 0.03, 0.1, 0.3) for r in (0.2, 0.5, 0.8)],
        ),
        "RandomForest": (
            RandomForestRegressor,
            [
                {"n_estimators": 300, "min_samples_leaf": 1, "max_features": "sqrt", "n_jobs": 2, "random_state": 7},
                {"n_estimators": 300, "min_samples_leaf": 2, "max_features": "sqrt", "n_jobs": 2, "random_state": 7},
                {"n_estimators": 300, "min_samples_leaf": 1, "max_features": 0.5, "n_jobs": 2, "random_state": 7},
                {"n_estimators": 300, "min_samples_leaf": 3, "max_features": 0.5, "n_jobs": 2, "random_state": 7},
            ],
        ),
        "HistGBR": (
            HistGradientBoostingRegressor,
            [
                {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 7, "min_samples_leaf": 10, "random_state": 7},
                {"max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 10, "random_state": 7},
                {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 5, "random_state": 7},
            ],
        ),
    }

    rows = []
    a1_inner_oof = []
    for feat in (feat_key, route_key):
        for a in assays:
            c = cache[a]
            tsc, held = split_for(c)
            kk = sorted(held)
            y = [held[m] for m in kk]
            orc = max(sp_np([c["z"][rt][m] for m in kk], y) for rt in sorted(routes_list))
            tr = sorted(tsc)
            folds = R.gkf_folds(tsc, 5)
            Xall, Xh, _ = build_matrix_std(c, tr, kk, feat)
            ytr = np.array([tsc[m] for m in tr])

            a1_sc, a1_info = arm_scores(c, tsc)
            a1_oof_r = a1_info["oof_r"]
            if feat == feat_key:
                a1_inner_oof.append(a1_oof_r)
            a1_rho = sp_np([a1_sc[m] for m in kk], y)
            a1_t10 = topk_metrics([a1_sc[m] for m in kk], y, kk, 10)["hits"]

            for mname, (cls, params) in grids.items():
                best_p, best_r = params[0], -9.0
                for p in params:
                    oof_p, oof_y = [], []
                    for fi in range(len(folds)):
                        te = sorted(folds[fi])
                        trn = sorted(k for fj, fl in enumerate(folds) if fj != fi for k in fl)
                        Xtr, Xte, _ = build_matrix_std(c, trn, te, feat)
                        mdl = cls(**p)
                        mdl.fit(Xtr, np.array([tsc[m] for m in trn]))
                        oof_p.extend(mdl.predict(Xte).tolist())
                        oof_y.extend([tsc[m] for m in te])
                    r = R.spearman(oof_p, oof_y)
                    r = r if r == r else -9.0
                    if r > best_r:
                        best_r, best_p = r, p
                mdl = cls(**best_p)
                mdl.fit(Xall, ytr)
                pred = mdl.predict(Xh)
                rho = sp_np(pred, y)
                t10 = topk_metrics(pred.tolist(), y, kk, 10)["hits"]
                rows.append({
                    "features": feat,
                    "model": mname,
                    "assay": a,
                    "inner_cv_spearman": round(best_r, 6),
                    "rho": round(rho, 6),
                    "regret": round(max(0.0, orc - rho), 6),
                    "top10_hits": round(t10, 4),
                    "A1_rho": round(a1_rho, 6),
                    "A1_top10_hits": round(a1_t10, 4),
                })

    summary, contrasts = [], []
    for feat in (feat_key, route_key):
        for mname in ("Ridge", "Lasso", "ElasticNet", "RandomForest", "HistGBR"):
            sub = [x for x in rows if x["features"] == feat and x["model"] == mname]
            xs = [x["A1_rho"] for x in sub]
            ys = [x["rho"] for x in sub]
            ps = R.paired_stats(xs, ys, nboot=NBOOT, seed=R.SEED)
            a1_t = [x["A1_top10_hits"] for x in sub]
            m_t = [x["top10_hits"] for x in sub]
            pt = R.paired_stats(a1_t, m_t, nboot=NBOOT, seed=R.SEED)
            summary.append({
                "features": feat,
                "model": mname,
                "mean_rho": round(st.mean(ys), 6),
                "mean_regret": round(st.mean(x["regret"] for x in sub), 6),
                "mean_top10": round(st.mean(m_t), 4),
                "mean_inner_cv_spearman": round(st.mean(x["inner_cv_spearman"] for x in sub), 6),
            })
            contrasts.append({
                "features": feat,
                "contrast": f"A1 vs {mname}",
                "mean_A1_rho": round(st.mean(xs), 6),
                "mean_model_rho": round(st.mean(ys), 6),
                "mean_delta": ps["mean_delta"],
                "boot95": ps["boot_ci95"],
                "wilcoxon_p": ps["wilcoxon_p"],
                "exact_signflip_p": ps["exact_signflip_p"],
                "w_t_l": ps["w_t_l"],
                "mean_A1_top10": round(st.mean(a1_t), 4),
                "mean_model_top10": round(st.mean(m_t), 4),
                "top10_mean_delta": pt["mean_delta"],
                "top10_boot95": pt["boot_ci95"],
                "top10_w_t_l": pt["w_t_l"],
            })
    return {
        "A1_inner_cv_mean_spearman": round(st.mean(a1_inner_oof), 6),
        "summary": summary,
        "contrasts": contrasts,
    }


def run_budget_curve_true_n20(cache: dict, assays: list[str], routes_list: list[str], fam_a1_def: dict[str, list[str]]) -> dict:
    arms = ("Kish_LCB", "A1", "A1_own_lambda", "BestRoute-100", "S1", "PoolMean")
    by_cell = {arm: [] for arm in arms}
    min_sites_n20 = []
    fams_a1 = sorted(fam_a1_def)
    w0_map = {a: compute_kish_prior_from_z(cache[a]["z"], cache[a]["pool"], fam_a1_def) for a in assays}
    sd_map = {a: {k: float(np.std([cache[a]["famA1"][f][k] for f in fams_a1])) for k in cache[a]["pool"]} for a in assays}

    for a in assays:
        c = cache[a]
        w0 = w0_map[a]
        sdp = sd_map[a]
        for nb in BUDGETS:
            for sd in SEEDS:
                tsc, held = split_for(c, seed=sd, n_train=nb)
                if nb == 20:
                    sites_n = len({R.mut_pos(m) for m in tsc if R.mut_pos(m) is not None})
                    min_sites_n20.append(sites_n)
                kk = sorted(held)
                y = [held[m] for m in kk]
                orc = max(sp_np([c["z"][rt][m] for m in kk], y) for rt in sorted(routes_list))
                folds = R.gkf_folds(tsc, 5)
                wk, _, bk, _ = fit_kish_lcb(c["famA1"], w0, tsc, folds, sdp)
                sc_kl = {m: sum(wk[f] * c["famA1"][f][m] for f in fams_a1) - bk * sdp[m] for m in c["pool"]}
                sc_a1, _ = arm_scores(c, tsc)
                lam_own, _ = oof_lam_fast(c["famA1"], tsc, folds)
                sc_a1_own, _ = arm_scores(c, tsc, lam_mode="fixed", fixed_lam=lam_own)
                ts = sorted(tsc)
                best_rt = sorted(
                    [(R.spearman([c["z"][rt][m] for m in ts], [tsc[m] for m in ts]), rt) for rt in sorted(routes_list)],
                    key=lambda x: (-x[0], x[1]),
                )[0][1]
                sc_br = c["z"][best_rt]
                sc_s1 = c["z"]["esm_zeroshot_esm2"]
                sc_pm = {m: sum(c["z"][rt][m] for rt in routes_list) / len(routes_list) for m in c["pool"]}

                for arm, sc in (("Kish_LCB", sc_kl), ("A1", sc_a1), ("A1_own_lambda", sc_a1_own), ("BestRoute-100", sc_br), ("S1", sc_s1), ("PoolMean", sc_pm)):
                    s = [sc[m] for m in kk]
                    rho = sp_np(s, y)
                    t10 = topk_metrics(s, y, kk, 10)
                    reg = max(0.0, orc - rho) if rho == rho else float("nan")
                    by_cell[arm].append({"budget": nb, "seed": sd, "assay": a, "rho": rho, "regret": reg, "top10": t10["hits"]})

    summary, true_n20_contrasts = [], []
    for arm in arms:
        for nb in BUDGETS:
            cell = [x for x in by_cell[arm] if x["budget"] == nb]
            per_seed = []
            for sd in SEEDS:
                ss = [x for x in cell if x["seed"] == sd]
                per_seed.append({
                    "rho": st.mean(x["rho"] for x in ss),
                    "regret": st.mean(x["regret"] for x in ss),
                    "top10": st.mean(x["top10"] for x in ss),
                })
            rho_s = [p["rho"] for p in per_seed]
            reg_s = [p["regret"] for p in per_seed]
            t10_s = [p["top10"] for p in per_seed]
            summary.append({
                "arm": arm,
                "n_train": nb,
                "mean_rho": round(st.mean(rho_s), 6),
                "sd_over_seeds_rho": round(st.stdev(rho_s), 6),
                "mean_regret": round(st.mean(reg_s), 6),
                "mean_top10": round(st.mean(t10_s), 4),
            })

    # True N=20 enzyme statistical unit: average the 5 seeds within each assay first
    for nb in BUDGETS:
        for a_main, b_comps in (("A1", ("BestRoute-100", "S1", "PoolMean", "A1_own_lambda")), ("Kish_LCB", ("BestRoute-100", "S1", "PoolMean", "A1"))):
            xs = [st.mean(x["rho"] for x in by_cell[a_main] if x["budget"] == nb and x["assay"] == a) for a in assays]
            xt = [st.mean(x["top10"] for x in by_cell[a_main] if x["budget"] == nb and x["assay"] == a) for a in assays]
            for b in b_comps:
                ys = [st.mean(x["rho"] for x in by_cell[b] if x["budget"] == nb and x["assay"] == a) for a in assays]
                yt = [st.mean(x["top10"] for x in by_cell[b] if x["budget"] == nb and x["assay"] == a) for a in assays]
                ps = R.paired_stats(xs, ys, nboot=NBOOT, seed=R.SEED)
                pt = R.paired_stats(xt, yt, nboot=NBOOT, seed=R.SEED)
                true_n20_contrasts.append({
                    "n_train": nb,
                    "contrast": f"{a_main} vs {b}",
                    "n_independent_enzymes": len(assays),
                    "mean_x": ps["mean_x"],
                    "mean_y": ps["mean_y"],
                    "mean_delta": ps["mean_delta"],
                    "median_delta": ps["median_delta"],
                    "boot_ci95_enzyme": ps["boot_ci95_percentile"],
                    "wilcoxon_p": ps["wilcoxon_p"],
                    "exact_signflip_p": ps["exact_signflip_p"],
                    "w_t_l": ps["w_t_l"],
                    "top10_mean_x": pt["mean_x"],
                    "top10_mean_y": pt["mean_y"],
                    "top10_mean_delta": pt["mean_delta"],
                    "top10_boot_ci95": pt["boot_ci95"],
                    "top10_wilcoxon_p": pt["wilcoxon_p"],
                })

    return {
        "n20_cells_lt2_sites": sum(1 for s in min_sites_n20 if s < 2),
        "n20_min_unique_sites": min(min_sites_n20),
        "summary": summary,
        "true_n20_contrasts": true_n20_contrasts,
    }


def proj_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho_idx = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho_idx)
    return np.maximum(v - theta, 0.0)


def build_zca_fam(fam_raw: dict[str, dict[str, float]], fit_keys: list[str], shrink: float = 0.1) -> dict[str, dict[str, float]]:
    fams = sorted(fam_raw)
    all_keys = sorted(set.intersection(*[set(fam_raw[f]) for f in fams]))
    X_fit = np.array([[fam_raw[f][k] for f in fams] for k in sorted(fit_keys)], dtype=np.float64)
    mu = X_fit.mean(axis=0)
    Xc = X_fit - mu
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    cov_reg = (1.0 - shrink) * cov + shrink * np.diag(np.diag(cov))
    eigvals, eigvecs = np.linalg.eigh(cov_reg)
    eigvals = np.maximum(eigvals, 1e-6)
    W_zca = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    X_all = np.array([[fam_raw[f][k] for f in fams] for k in all_keys], dtype=np.float64)
    Z = (X_all - mu) @ W_zca.T
    return {f: {all_keys[i]: float(Z[i, j]) for i in range(len(all_keys))} for j, f in enumerate(fams)}


def rank_z_dict(d: dict[str, float]) -> dict[str, float]:
    ks = sorted(d)
    vals = [d[k] for k in ks]
    n = len(vals)
    idx = sorted(range(n), key=lambda i: vals[i])
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        avg = (i + j) / 2.0
        for qk in range(i, j + 1):
            r[idx[qk]] = avg / max(n - 1, 1)
        i = j + 1
    m = sum(r) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in r) / n) or 1.0
    return {ks[i]: (r[i] - m) / sd for i in range(n)}


def run_mechanism_diagnostics_and_topk(data_dir: Path, cache: dict, assays: list[str], routes_list: list[str], fam_s5_def: dict[str, list[str]], fam_a1_def: dict[str, list[str]]) -> tuple[dict, dict]:
    fam_4_merged_def = {
        "F14_seq_struct": fam_a1_def["F1_seq"] + fam_a1_def["F4_struct"],
        "F2_retr": fam_a1_def["F2_retr"],
        "F3_evol": fam_a1_def["F3_evol"],
        "F5_stab": fam_a1_def["F5_stab"],
    }
    fam_4_merged_s5_def = dict(fam_4_merged_def)
    fam_4_merged_s5_def["F2_retr"] = fam_s5_def["F2_retr"]

    diag_names = [
        "A1",
        "Kish_0L",
        "EBF_Kish",
        "Kish_LCB",
        "Kish_TopK_LCB",
        "Kish_LCB_trainZ",
        "S2bAnchor_LCB",
        "PCS14_TrCov",
        "PCS14_HybCov",
        "BestRoute-100",
        "BestFamily-100",
        "S2b",
        "S3",
        "S1",
        "A1_4fam_merged",
        "A1_5fam_ZCA",
        "DynDeRedund_PoolCorrInv",
        "UncertWeight_VarLCB",
        "UncertWeight_BootSNR",
        "TopK_ExpTailRank",
        "TopK_ListNetSoftmax",
        "DoseDesens_RankZ",
        "A1_trainZ",
    ]
    diag_res = {
        k: {
            "rho": [], "regret": [], "top10": [], "ndcg10": [],
            "lof": [], "oof": [], "bedroc20": [], "bedroc80": [], "ef1": [], "ef5": [],
        }
        for k in diag_names
    }
    topk_rows = []
    tie_rows = []
    per_enzyme_rows = []
    cfg_counter: Counter = Counter()
    kish_no_overlap_rhos, a1_no_overlap_rhos = [], []
    guard_stats = {arm: {"hits": [], "esc": [], "lof": []} for arm in ("Kish_LCB_raw", "Kish_LCB_guard", "A1_raw", "A1_guard", "S1_raw", "S1_guard")}
    fp_rescue_deltas = {f: [] for f in sorted(fam_a1_def)}
    fp_sd_deltas = []
    s1_lof_fp_total, s1_lof_fp_demoted_kish, s1_lof_fp_demoted_guard = 0, 0, 0
    top10_share_accum = {f: [] for f in sorted(fam_a1_def)}
    w_eff_list, sd_all_list, sd_top10_list = [], [], []

    rts_sorted = sorted(routes_list)
    w0_pcs = np.zeros(len(rts_sorted), dtype=np.float64)
    n_fams_s5 = len(fam_s5_def)
    for j, rt in enumerate(rts_sorted):
        for f, mems in fam_s5_def.items():
            if rt in mems:
                w0_pcs[j] = 1.0 / (n_fams_s5 * len(mems))
    if w0_pcs.sum() > 0:
        w0_pcs /= w0_pcs.sum()

    for a in assays:
        c = cache[a]
        tsc, held = split_for(c)
        pool = c["pool"]
        kk = sorted(held)
        y = [held[m] for m in kk]
        orc = max(sp_np([c["z"][rt][m] for m in kk], y) for rt in rts_sorted)
        folds = R.gkf_folds(tsc, 5)
        fnames = sorted(c["famA1"])
        tsc_keys = sorted(tsc)
        y_tr = np.array([tsc[m] for m in tsc_keys], dtype=np.float64)
        idx_map = {m: i for i, m in enumerate(tsc_keys)}

        # Baseline A1 + BestRoute-100 + Kish_LCB + multi-K NDCG scan
        sc_a1, info_a1 = arm_scores(c, tsc)
        lam_s5 = info_a1["lam"]
        w_a1 = info_a1["weights"]
        r_a1 = R.full_r_hat(c["famA1"], tsc)

        ts = sorted(tsc)
        win_rt = sorted(
            [(R.spearman([c["z"][rt][m] for m in ts], [tsc[m] for m in ts]), rt) for rt in rts_sorted],
            key=lambda x: (-x[0], x[1]),
        )[0][1]
        sc_br = c["z"][win_rt]
        win_fam = sorted(
            [(R.spearman([c["famA1"][f][m] for m in ts], [tsc[m] for m in ts]), f) for f in fnames],
            key=lambda x: (-x[0], x[1]),
        )[0][1]
        sc_bf = c["famA1"][win_fam]
        sc_s2b = {m: sum(c["z"][rt][m] for rt in rts_sorted) / len(rts_sorted) for m in pool}
        sc_s3 = {m: sum(c["fam"][f][m] for f in fnames) / len(fnames) for m in pool}
        sc_s1 = c["z"]["esm_zeroshot_esm2"]

        w0_kish = compute_kish_prior_from_z(c["z"], pool, fam_a1_def)
        sd_pool = {m: float(np.std([c["famA1"][f][m] for f in fnames])) for m in pool}
        sc_kish0 = {m: sum(w0_kish[f] * c["famA1"][f][m] for f in fnames) for m in pool}
        wk_0, _, _, oof_ek = fit_kish_lcb(c["famA1"], w0_kish, tsc, folds, sd_pool, betas=(0.0,))
        sc_ebf_kish = {m: sum(wk_0[f] * c["famA1"][f][m] for f in fnames) for m in pool}
        wk_lcb, lam_kl, beta_kl, oof_kl = fit_kish_lcb(c["famA1"], w0_kish, tsc, folds, sd_pool, betas=KISH_BETAS)
        sc_kish_lcb = {m: sum(wk_lcb[f] * c["famA1"][f][m] for f in fnames) - beta_kl * sd_pool[m] for m in pool}
        wk_tk, _, beta_tk, oof_tk = fit_kish_topk_lcb(c["famA1"], w0_kish, tsc, folds, sd_pool, betas=KISH_TOPK_BETAS)
        sc_kish_topk = {m: sum(wk_tk[f] * c["famA1"][f][m] for f in fnames) - beta_tk * sd_pool[m] for m in pool}
        cfg_counter[(float(lam_kl), float(beta_kl))] += 1

        # Exact S2b-anchored variant (un-re-standardized family means weighted by |F_f|/M at lambda=0)
        fam_unrez = {f: {m: sum(c["z"][rt][m] for rt in fam_s5_def[f]) / len(fam_s5_def[f]) for m in pool} for f in sorted(fam_s5_def)}
        w0_s2b = {f: len(fam_s5_def[f]) / float(len(rts_sorted)) for f in sorted(fam_s5_def)}
        ws_lcb, _, beta_sl, oof_sl = fit_kish_lcb(fam_unrez, w0_s2b, tsc, folds, sd_pool, betas=KISH_BETAS)
        sc_s2b_lcb = {m: sum(ws_lcb[f] * fam_unrez[f][m] for f in sorted(fam_s5_def)) - beta_sl * sd_pool[m] for m in pool}

        # Route-level rank-Gaussian prior-centered simplex QP (PCS14_TrCov / PCS14_HybCov)
        Z_pool_rt = np.array([[c["z"][rt][m] for rt in rts_sorted] for m in pool], dtype=np.float64)
        Sig_pool_rt = (Z_pool_rt.T @ Z_pool_rt) / len(pool)
        Z_tr_rt = np.array([[c["z"][rt][m] for rt in rts_sorted] for m in tsc_keys], dtype=np.float64)
        Z_kk_rt = np.array([[c["z"][rt][m] for rt in rts_sorted] for m in kk], dtype=np.float64)
        folds_bool = []
        for fi in range(len(folds)):
            vset = set(folds[fi])
            vmask = np.array([m in vset for m in tsc_keys], dtype=bool)
            folds_bool.append((~vmask, vmask))
        w_pcs_tr, _, oof_pcs_tr = fit_pcs_cv(Z_tr_rt, y_tr, folds_bool, w0_pcs, Sigma_pool=Sig_pool_rt, alpha_pool=0.0)
        w_pcs_hyb, _, oof_pcs_hyb = fit_pcs_cv(Z_tr_rt, y_tr, folds_bool, w0_pcs, Sigma_pool=Sig_pool_rt, alpha_pool=0.5)
        sc_pcs_tr = {kk[i]: float((Z_kk_rt @ w_pcs_tr)[i]) for i in range(len(kk))}
        sc_pcs_hyb = {kk[i]: float((Z_kk_rt @ w_pcs_hyb)[i]) for i in range(len(kk))}

        for arm_lbl, sc_map in (("A1", sc_a1), ("Kish_LCB", sc_kish_lcb), ("BestRoute-100", sc_br)):
            svec = [sc_map[m] for m in kk]
            for k in KS:
                m_tk = topk_metrics(svec, y, kk, k)
                topk_rows.append({"arm": arm_lbl, "K": k, "assay": a, **m_tk})
                if m_tk["tie_at_boundary"]:
                    tie_rows.append({"arm": arm_lbl, "K": k, "assay": a, "route": win_rt if arm_lbl == "BestRoute-100" else arm_lbl, **m_tk})

        def record(name: str, sc_map: dict[str, float], oof_val: float = float("nan")) -> None:
            svec = [sc_map[m] for m in kk]
            rho = sp_np(svec, y)
            m10 = topk_metrics(svec, y, kk, 10)
            diag_res[name]["rho"].append(rho)
            diag_res[name]["regret"].append(max(0.0, orc - rho))
            diag_res[name]["top10"].append(m10["hits"])
            diag_res[name]["ndcg10"].append(m10["ndcg"])
            diag_res[name]["lof"].append(bot_quartile_lof(svec, y, kk, 10))
            diag_res[name]["oof"].append(oof_val)
            diag_res[name]["bedroc20"].append(bedroc_exact(svec, y, kk, 20.0))
            diag_res[name]["bedroc80"].append(bedroc_exact(svec, y, kk, 80.5))
            diag_res[name]["ef1"].append(ef_at_frac(svec, y, kk, 0.01))
            diag_res[name]["ef5"].append(ef_at_frac(svec, y, kk, 0.05))

        record("A1", sc_a1, info_a1["oof_r"])
        record("Kish_0L", sc_kish0)
        record("EBF_Kish", sc_ebf_kish, oof_ek)
        record("Kish_LCB", sc_kish_lcb, oof_kl)
        record("Kish_TopK_LCB", sc_kish_topk, oof_tk)
        record("S2bAnchor_LCB", sc_s2b_lcb, oof_sl)
        record("PCS14_TrCov", sc_pcs_tr, oof_pcs_tr)
        record("PCS14_HybCov", sc_pcs_hyb, oof_pcs_hyb)
        record("BestRoute-100", sc_br)
        record("BestFamily-100", sc_bf)
        record("S2b", sc_s2b)
        record("S3", sc_s3)
        record("S1", sc_s1)

        # Symmetric checks: outer position-overlap exclusion (92,746 - 608 = 92,138), Guardrail, Module 4 attribution
        tr_pos_set = {R.mut_pos(m) for m in tsc if R.mut_pos(m) is not None}
        no_ov_idx = [i for i, m in enumerate(kk) if R.mut_pos(m) not in tr_pos_set]
        y_no_ov = [y[i] for i in no_ov_idx]
        kish_no_overlap_rhos.append(sp_np([sc_kish_lcb[kk[i]] for i in no_ov_idx], y_no_ov))
        a1_no_overlap_rhos.append(sp_np([sc_a1[kk[i]] for i in no_ov_idx], y_no_ov))

        eas = R.read_gate_route(data_dir, a, "easifa") or {}
        ddg = R.read_raw_ddg(data_dir, a)
        keys_g = [m for m in kk if m in ddg]
        ys_g = sorted((held[m] for m in keys_g), reverse=True)
        thr_t10 = ys_g[max(0, int(math.ceil(0.10 * len(keys_g))) - 1)]
        thr_b25 = ys_g[min(len(keys_g) - 1, int(0.75 * len(keys_g)))]
        pool_e0 = [m for m in keys_g if eas.get(m, 0.0) < 0.5]
        pool_t15 = [m for m in pool_e0 if ddg[m] <= 1.5]
        for pfx, smap in (("Kish_LCB", sc_kish_lcb), ("A1", sc_a1), ("S1", sc_s1)):
            pt = pool_t15 if len(pool_t15) >= 10 else sorted(pool_e0, key=lambda m: (ddg[m], -smap[m]))[:10]
            hr, er, lr, _, _ = R.topk_guard_metrics(smap, keys_g, held, ddg, thr_t10, thr_b25)
            hg, eg, lg, _, _ = R.topk_guard_metrics(smap, pt, held, ddg, thr_t10, thr_b25)
            guard_stats[f"{pfx}_raw"]["hits"].append(hr)
            guard_stats[f"{pfx}_raw"]["esc"].append(er)
            guard_stats[f"{pfx}_raw"]["lof"].append(lr)
            guard_stats[f"{pfx}_guard"]["hits"].append(hg)
            guard_stats[f"{pfx}_guard"]["esc"].append(eg)
            guard_stats[f"{pfx}_guard"]["lof"].append(lg)

        top10_kl = sorted(kk, key=lambda m: (-sc_kish_lcb[m], m))[:10]
        top10_s1 = sorted(kk, key=lambda m: (-sc_s1[m], m))[:10]
        top10_grd = sorted(pool_t15 if len(pool_t15) >= 10 else sorted(pool_e0, key=lambda m: (ddg[m], -sc_kish_lcb[m]))[:10], key=lambda m: (-sc_kish_lcb[m], m))[:10]
        w_ent = -sum(wk_lcb[f] * math.log(wk_lcb[f]) for f in fnames if wk_lcb[f] > 1e-12)
        w_eff_list.append(math.exp(w_ent))
        sd_all_list.append(float(np.mean([sd_pool[m] for m in kk])))
        sd_top10_list.append(float(np.mean([sd_pool[m] for m in top10_kl])))
        abs_t10 = {f: float(np.mean([abs(wk_lcb[f] * c["famA1"][f][m]) for m in top10_kl])) for f in fnames}
        tot_t10 = sum(abs_t10.values()) or 1.0
        for f in fnames:
            top10_share_accum[f].append(abs_t10[f] / tot_t10)
        q25_kk = float(np.quantile(y, 0.25))
        s1_fps = [m for m in top10_s1 if held[m] <= q25_kk]
        s1_lof_fp_total += len(s1_fps)
        s1_lof_fp_demoted_kish += sum(1 for m in s1_fps if m not in set(top10_kl))
        s1_lof_fp_demoted_guard += sum(1 for m in s1_fps if m not in set(top10_grd))
        kept_tp_kl = [m for m in top10_kl if held[m] >= thr_t10]
        demoted_s1_fp = [m for m in s1_fps if m not in set(top10_kl)]
        if kept_tp_kl and demoted_s1_fp:
            for f in fnames:
                c_tp = float(np.mean([wk_lcb[f] * c["famA1"][f][m] for m in kept_tp_kl]))
                c_fp = float(np.mean([wk_lcb[f] * c["famA1"][f][m] for m in demoted_s1_fp]))
                fp_rescue_deltas[f].append(c_tp - c_fp)
            fp_sd_deltas.append(float(np.mean([sd_pool[m] for m in demoted_s1_fp]) - np.mean([sd_pool[m] for m in kept_tp_kl])))

        per_enzyme_rows.append({
            "assay": a,
            "rho_A1": round(diag_res["A1"]["rho"][-1], 6),
            "rho_Kish_LCB": round(diag_res["Kish_LCB"]["rho"][-1], 6),
            "delta_Kish_A1": round(diag_res["Kish_LCB"]["rho"][-1] - diag_res["A1"]["rho"][-1], 6),
            "lam_Kish": float(lam_kl),
            "beta_Kish": float(beta_kl),
            "w_eff_Kish": round(math.exp(w_ent), 3),
            "bedroc20_A1": round(diag_res["A1"]["bedroc20"][-1], 6),
            "bedroc20_Kish_LCB": round(diag_res["Kish_LCB"]["bedroc20"][-1], 6),
            "top10_A1": int(diag_res["A1"]["top10"][-1]),
            "top10_Kish_LCB": int(diag_res["Kish_LCB"]["top10"][-1]),
        })

        # (1a) 4-family collinearity merge ({F1_seq + F4_struct})
        fam4_s5 = R.build_family_z(c["z"], fam_4_merged_s5_def)
        fam4_a1 = R.build_family_z(c["z"], fam_4_merged_def)
        lam4, _ = oof_lam_fast(fam4_s5, tsc, folds)
        sc_4m = fuse_fast(fam4_a1, R.method_c_weights(fam4_a1, R.full_r_hat(fam4_a1, tsc), lam4), pool)
        record("A1_4fam_merged", sc_4m)

        # (1b) train100 ZCA covariance whitening (shrink=0.1 toward diag(cov), own-lambda matching EXP2)
        fam_zca_a1 = build_zca_fam(c["famA1"], tsc_keys, shrink=0.1)
        lam_zca, _ = oof_lam_fast(fam_zca_a1, tsc, folds)
        sc_zca = fuse_fast(fam_zca_a1, R.method_c_weights(fam_zca_a1, R.full_r_hat(fam_zca_a1, tsc), lam_zca), pool)
        record("A1_5fam_ZCA", sc_zca)

        X_pool = np.column_stack([[c["famA1"][f][m] for m in pool] for f in fnames])
        X_tr = np.column_stack([[c["famA1"][f][m] for m in tsc_keys] for f in fnames])
        X_te = np.column_stack([[c["famA1"][f][m] for m in kk] for f in fnames])

        # (1c) Dynamic De-redundancy: Unlabeled-Pool Correlation Matrix Inverse Simplex
        R_pool = np.corrcoef(X_pool, rowvar=False)
        best_gam, best_oof = 0.5, -999.0
        for gam in (0.05, 0.2, 0.5, 1.0, 2.0):
            oof_pred = np.zeros(len(tsc_keys))
            for fi in range(len(folds)):
                va_set = set(folds[fi])
                tr_idx = [idx_map[m] for m in tsc_keys if m not in va_set]
                va_idx = [idx_map[m] for m in tsc_keys if m in va_set]
                rf_vec = np.array([max(R.spearman(X_tr[tr_idx, j].tolist(), y_tr[tr_idx].tolist()), 0.0) ** 2 for j in range(5)])
                raw_w = np.linalg.solve((1.0 - 1.0 / (1.0 + gam)) * R_pool + (1.0 / (1.0 + gam)) * np.eye(5), rf_vec)
                w = proj_simplex(raw_w) if raw_w.sum() > 0 else np.ones(5) / 5.0
                oof_pred[va_idx] = X_tr[va_idx] @ w
            sc_oof = R.spearman(oof_pred.tolist(), y_tr.tolist())
            if sc_oof > best_oof:
                best_oof, best_gam = sc_oof, gam
        rf_full = np.array([max(r_a1[f], 0.0) ** 2 for f in fnames])
        w_dr = proj_simplex(np.linalg.solve((1.0 - 1.0 / (1.0 + best_gam)) * R_pool + (1.0 / (1.0 + best_gam)) * np.eye(5), rf_full))
        sc_dr_vec = X_te @ w_dr
        record("DynDeRedund_PoolCorrInv", {kk[i]: float(sc_dr_vec[i]) for i in range(len(kk))})

        # (2a) Variant-level Uncertainty LCB: S_A1(v) - beta * SD_5fam(v)
        sd_tr = np.std(X_tr, axis=1)
        sd_te = np.std(X_te, axis=1)
        w_vec_a1 = np.array([w_a1[f] for f in fnames])
        best_beta, best_b_sc = 0.0, -999.0
        for beta in (0.05, 0.15, 0.30, 0.50):
            oof_pred = np.zeros(len(tsc_keys))
            for fi in range(len(folds)):
                va_set = set(folds[fi])
                tr_idx = [idx_map[m] for m in tsc_keys if m not in va_set]
                va_idx = [idx_map[m] for m in tsc_keys if m in va_set]
                rf_f = {fnames[j]: R.spearman(X_tr[tr_idx, j].tolist(), y_tr[tr_idx].tolist()) for j in range(5)}
                wf = R.method_c_weights(c["famA1"], rf_f, lam_s5)
                wv = np.array([wf[f] for f in fnames])
                oof_pred[va_idx] = X_tr[va_idx] @ wv - beta * sd_tr[va_idx]
            sc_b = R.spearman(oof_pred.tolist(), y_tr.tolist())
            if sc_b > best_b_sc + 1e-12:
                best_b_sc, best_beta = sc_b, beta
        sc_lcb_vec = X_te @ w_vec_a1 - best_beta * sd_te
        record("UncertWeight_VarLCB", {kk[i]: float(sc_lcb_vec[i]) for i in range(len(kk))})

        # (2b) Bootstrap Precision-Weighted Family Shrinkage
        rng_b = np.random.default_rng(R.SEED)
        boot_r = np.zeros((200, 5))
        for b in range(200):
            bi = rng_b.integers(0, len(tsc_keys), size=len(tsc_keys))
            for j in range(5):
                st_val = spearmanr(X_tr[bi, j], y_tr[bi]).statistic
                boot_r[b, j] = max(float(st_val) if st_val == st_val else 0.0, 0.0)
        se_f = np.std(boot_r, axis=0) + 0.05
        snr_sq = (np.maximum([r_a1[f] for f in fnames], 0.0) / se_f) ** 2
        w_uw = (1.0 - lam_s5) / 5.0 + lam_s5 * (snr_sq / snr_sq.sum()) if snr_sq.sum() > 0 else np.ones(5) / 5.0
        sc_uw_vec = X_te @ w_uw
        record("UncertWeight_BootSNR", {kk[i]: float(sc_uw_vec[i]) for i in range(len(kk))})

        # (3a) Top-K Exponential Upper-Tail Rank Objective
        def exp_tail_corr(x_arr, y_arr):
            ry = np.argsort(np.argsort(y_arr)) / max(len(y_arr) - 1, 1)
            rx = np.argsort(np.argsort(x_arr)) / max(len(x_arr) - 1, 1)
            wt = np.exp(3.0 * (ry - 1.0))
            wt /= wt.sum()
            mx, my = np.sum(wt * rx), np.sum(wt * ry)
            num = np.sum(wt * (rx - mx) * (ry - my))
            den = math.sqrt(np.sum(wt * (rx - mx) ** 2) * np.sum(wt * (ry - my) ** 2))
            return num / den if den > 0 else 0.0

        best_lam_tk, best_tk_oof = 0.0, -999.0
        for lam in R.LAM_GRID:
            oof_pred = np.zeros(len(tsc_keys))
            for fi in range(len(folds)):
                va_set = set(folds[fi])
                tr_idx = [idx_map[m] for m in tsc_keys if m not in va_set]
                va_idx = [idx_map[m] for m in tsc_keys if m in va_set]
                rtk = np.array([max(exp_tail_corr(X_tr[tr_idx, j], y_tr[tr_idx]), 0.0) ** 2 for j in range(5)])
                w = (1.0 - lam) / 5.0 + (lam * rtk / rtk.sum() if rtk.sum() > 0 else np.ones(5) * lam / 5.0)
                oof_pred[va_idx] = X_tr[va_idx] @ w
            sc_tk = exp_tail_corr(oof_pred, y_tr)
            if sc_tk > best_tk_oof + 1e-12:
                best_tk_oof, best_lam_tk = sc_tk, lam
        rtk_full = np.array([max(exp_tail_corr(X_tr[:, j], y_tr), 0.0) ** 2 for j in range(5)])
        w_tk = (1.0 - best_lam_tk) / 5.0 + (best_lam_tk * rtk_full / rtk_full.sum() if rtk_full.sum() > 0 else np.ones(5) * best_lam_tk / 5.0)
        sc_tk_vec = X_te @ w_tk
        record("TopK_ExpTailRank", {kk[i]: float(sc_tk_vec[i]) for i in range(len(kk))})

        # (3b) ListNet Plackett-Luce Upper-Tail Softmax Cross-Entropy over Simplex
        ry_norm = np.argsort(np.argsort(y_tr)) / max(len(y_tr) - 1, 1)
        p_target = np.exp(5.0 * (ry_norm - 1.0))
        p_target /= p_target.sum()
        w_ln = np.ones(5) / 5.0
        for _ in range(200):
            logits = X_tr @ w_ln
            logits -= logits.max()
            q = np.exp(logits)
            q /= q.sum()
            grad = X_tr.T @ (q - p_target) + 0.5 * (w_ln - 0.2)
            w_ln = proj_simplex(w_ln - 0.5 * grad)
        sc_ln_vec = X_te @ w_ln
        record("TopK_ListNetSoftmax", {kk[i]: float(sc_ln_vec[i]) for i in range(len(kk))})

        # (4a) Scale/Dose-Desensitized Quantile Rank-Z
        rz_routes = {rt: rank_z_dict(c["raw_signed"][rt]) for rt in sorted(routes_list)}
        fam_rz = R.build_family_z(rz_routes, fam_s5_def)
        famA1_rz = R.build_family_z(rz_routes, fam_a1_def)
        lam_rz, _ = oof_lam_fast(fam_rz, tsc, folds)
        sc_rz = fuse_fast(famA1_rz, R.method_c_weights(famA1_rz, R.full_r_hat(famA1_rz, tsc), lam_rz), pool)
        record("DoseDesens_RankZ", sc_rz)

        # (4b) Strict Inductive train100-Only Z-Standardization (train-z)
        def zs_train_only(d: dict[str, float]) -> dict[str, float]:
            tv = [d[m] for m in tsc_keys]
            mu_t = sum(tv) / len(tv)
            sd_t = math.sqrt(sum((x - mu_t) ** 2 for x in tv) / len(tv)) or 1.0
            return {k: (v - mu_t) / sd_t for k, v in d.items()}

        def build_fam_trainz(zr: dict[str, dict[str, float]], fdef: dict[str, list[str]]) -> dict[str, dict[str, float]]:
            out = {}
            for f in sorted(fdef):
                parts = [zr[rt] for rt in fdef[f]]
                rep = {m: sum(p[m] for p in parts) / len(parts) for m in pool}
                out[f] = zs_train_only(rep)
            return out

        z_tr = {rt: zs_train_only(c["raw_signed"][rt]) for rt in sorted(routes_list)}
        fam_trz = build_fam_trainz(z_tr, fam_s5_def)
        famA1_trz = build_fam_trainz(z_tr, fam_a1_def)
        lam_trz, _ = oof_lam_fast(fam_trz, tsc, folds)
        sc_trz = fuse_fast(famA1_trz, R.method_c_weights(famA1_trz, R.full_r_hat(famA1_trz, tsc), lam_trz), pool)
        record("A1_trainZ", sc_trz)

        # Strict inductive Kish_LCB (train100-only standardization AND train100-only Kish prior)
        w0_ktrz = compute_kish_prior_from_z(z_tr, tsc_keys, fam_a1_def)
        sd_ktrz = {m: float(np.std([famA1_trz[f][m] for f in fnames])) for m in pool}
        wk_trz, _, bk_trz, oof_ktrz = fit_kish_lcb(famA1_trz, w0_ktrz, tsc, folds, sd_ktrz, betas=KISH_BETAS)
        sc_kl_trz = {m: sum(wk_trz[f] * famA1_trz[f][m] for f in fnames) - bk_trz * sd_ktrz[m] for m in pool}
        record("Kish_LCB_trainZ", sc_kl_trz, oof_ktrz)

    diag_summary = []
    for nm in diag_names:
        d = diag_res[nm]
        ps = R.paired_stats(d["rho"], diag_res["A1"]["rho"], nboot=NBOOT, seed=R.SEED)
        pt = R.paired_stats(d["top10"], diag_res["A1"]["top10"], nboot=NBOOT, seed=R.SEED)
        oofs = [x for x in d["oof"] if x == x]
        diag_summary.append({
            "arm": nm,
            "mean_rho": round(st.mean(d["rho"]), 6),
            "median_rho": round(st.median(d["rho"]), 6),
            "standalone_ci95": R.bootstrap_ci(d["rho"], nboot=NBOOT, seed=R.SEED),
            "mean_regret": round(st.mean(d["regret"]), 6),
            "regret_ci95": R.bootstrap_ci(d["regret"], nboot=NBOOT, seed=R.SEED),
            "max_regret": round(max(d["regret"]), 6),
            "mean_top10": round(st.mean(d["top10"]), 4),
            "mean_ndcg10": round(st.mean(d["ndcg10"]), 6),
            "mean_bedroc20": round(st.mean(d["bedroc20"]), 6),
            "mean_bedroc80": round(st.mean(d["bedroc80"]), 6),
            "mean_ef1": round(st.mean(d["ef1"]), 4),
            "mean_ef5": round(st.mean(d["ef5"]), 4),
            "mean_lof10": round(st.mean(d["lof"]), 4),
            "mean_inner_oof_rho": round(st.mean(oofs), 6) if oofs else None,
            "delta_vs_A1_rho": ps["mean_delta"],
            "boot95_vs_A1_pct": ps["boot_ci95_percentile"],
            "wilcoxon_p_vs_A1": ps["wilcoxon_p"],
            "w_t_l_vs_A1": ps["w_t_l"],
            "delta_vs_A1_top10": pt["mean_delta"],
            "boot95_vs_A1_top10": pt["boot_ci95"],
        })

    kish_contrasts = {}
    for cand in ("Kish_LCB", "Kish_TopK_LCB", "Kish_LCB_trainZ", "Kish_0L", "EBF_Kish", "S2bAnchor_LCB"):
        for ref in ("BestRoute-100", "BestFamily-100", "S2b", "S3", "S1", "A1"):
            if cand == ref:
                continue
            pr = R.paired_stats(diag_res[cand]["rho"], diag_res[ref]["rho"], nboot=NBOOT, seed=R.SEED)
            pt = R.paired_stats(diag_res[cand]["top10"], diag_res[ref]["top10"], nboot=NBOOT, seed=R.SEED)
            pl = R.paired_stats(diag_res[cand]["lof"], diag_res[ref]["lof"], nboot=NBOOT, seed=R.SEED)
            pb = R.paired_stats(diag_res[cand]["bedroc20"], diag_res[ref]["bedroc20"], nboot=NBOOT, seed=R.SEED)
            kish_contrasts[f"{cand}_vs_{ref}"] = {
                "rho": pr,
                "top10": pt,
                "lof10": pl,
                "bedroc20": pb,
            }

    # Ash et al. (JCIM 2025) Early Recognition + Holm-Bonferroni Family Audit
    er_arms = ("Kish_LCB", "Kish_TopK_LCB", "A1", "UncertWeight_VarLCB", "Kish_0L", "S2b", "S3", "BestFamily-100", "BestRoute-100", "S1")
    er_summary = {}
    for nm in er_arms:
        d = diag_res[nm]
        er_summary[nm] = {
            "bedroc20": round(st.mean(d["bedroc20"]), 6),
            "bedroc20_ci95": R.bootstrap_ci(d["bedroc20"], nboot=NBOOT, seed=R.SEED),
            "bedroc80_5": round(st.mean(d["bedroc80"]), 6),
            "ef1_pct": round(st.mean(d["ef1"]), 4),
            "ef5_pct": round(st.mean(d["ef5"]), 4),
            "top10_hits": round(st.mean(d["top10"]), 4),
            "ndcg10": round(st.mean(d["ndcg10"]), 6),
        }
    er_pairs = [
        ("Kish_LCB", "BestRoute-100"),
        ("Kish_LCB", "BestFamily-100"),
        ("Kish_LCB", "S1"),
        ("Kish_LCB", "S2b"),
        ("Kish_LCB", "S3"),
        ("Kish_LCB", "A1"),
        ("Kish_TopK_LCB", "BestRoute-100"),
        ("Kish_TopK_LCB", "A1"),
    ]
    raw_wil_p = []
    er_contrasts = []
    for cx, cy in er_pairs:
        pb20 = R.paired_stats(diag_res[cx]["bedroc20"], diag_res[cy]["bedroc20"], nboot=NBOOT, seed=R.SEED)
        pef5 = R.paired_stats(diag_res[cx]["ef5"], diag_res[cy]["ef5"], nboot=NBOOT, seed=R.SEED)
        dz20 = cohens_dz(diag_res[cx]["bedroc20"], diag_res[cy]["bedroc20"])
        raw_wil_p.append(pb20["wilcoxon_p"])
        er_contrasts.append({
            "contrast": f"{cx} vs {cy}",
            "bedroc20_delta": pb20["mean_delta"],
            "bedroc20_ci95": pb20["boot_ci95_percentile"],
            "bedroc20_cohens_dz": round(dz20, 4),
            "bedroc20_wilcoxon_p": pb20["wilcoxon_p"],
            "bedroc20_exact_sf_p": pb20["exact_signflip_p"],
            "bedroc20_w_t_l": pb20["w_t_l"],
            "ef5_delta": pef5["mean_delta"],
            "ef5_ci95": pef5["boot_ci95_percentile"],
        })
    holm_p = holm_bonferroni(raw_wil_p)
    for row_ec, hp in zip(er_contrasts, holm_p):
        row_ec["bedroc20_holm_p"] = hp

    # Symmetric Reviewer Audit Summary (Train-Z, Subset Leverage, 608-Overlap, Guardrail, Configs)
    ex_pa_idx = [i for i, a in enumerate(assays) if a != "PA_I34A1_Wu_2015"]
    nv18_idx = [i for i, a in enumerate(assays) if a not in ("PA_I34A1_Wu_2015", "RDRP_I33A0_Li_2023")]
    v2_idx = [i for i, a in enumerate(assays) if a in ("PA_I34A1_Wu_2015", "RDRP_I33A0_Li_2023")]
    deltas_kl_a1 = [x - y for x, y in zip(diag_res["Kish_LCB"]["rho"], diag_res["A1"]["rho"])]
    kl_mean = st.mean(diag_res["Kish_LCB"]["rho"])
    max_loo_dev = max(abs(st.mean([deltas_kl_a1[j] for j in range(len(assays)) if j != i]) - st.mean(deltas_kl_a1)) for i in range(len(assays)))
    max_loo_idx = max(range(len(assays)), key=lambda i: abs(st.mean([deltas_kl_a1[j] for j in range(len(assays)) if j != i]) - st.mean(deltas_kl_a1)))

    kish_sym_audit = {
        "per_enzyme_20": per_enzyme_rows,
        "selected_config_hist": {f"lam={k[0]},beta={k[1]}": int(v) for k, v in sorted(cfg_counter.items())},
        "max_single_enzyme_leverage_on_delta_Kish_minus_A1": {
            "assay": assays[max_loo_idx],
            "enzyme_delta": round(deltas_kl_a1[max_loo_idx], 6),
            "full_delta": round(st.mean(deltas_kl_a1), 6),
            "leave_one_out_shift": round(max_loo_dev, 6),
        },
        "subsets": {
            "Leave_PA_I34A1_out_19": {
                "Kish_LCB": round(st.mean([diag_res["Kish_LCB"]["rho"][i] for i in ex_pa_idx]), 6),
                "A1": round(st.mean([diag_res["A1"]["rho"][i] for i in ex_pa_idx]), 6),
                "BestRoute100": round(st.mean([diag_res["BestRoute-100"]["rho"][i] for i in ex_pa_idx]), 6),
                "S1": round(st.mean([diag_res["S1"]["rho"][i] for i in ex_pa_idx]), 6),
                "Kish_LCB_vs_BestRoute100": R.paired_stats([diag_res["Kish_LCB"]["rho"][i] for i in ex_pa_idx], [diag_res["BestRoute-100"]["rho"][i] for i in ex_pa_idx], nboot=NBOOT, seed=R.SEED),
                "Kish_LCB_vs_S1": R.paired_stats([diag_res["Kish_LCB"]["rho"][i] for i in ex_pa_idx], [diag_res["S1"]["rho"][i] for i in ex_pa_idx], nboot=NBOOT, seed=R.SEED),
            },
            "NonViral18": {
                "Kish_LCB": round(st.mean([diag_res["Kish_LCB"]["rho"][i] for i in nv18_idx]), 6),
                "A1": round(st.mean([diag_res["A1"]["rho"][i] for i in nv18_idx]), 6),
                "BestRoute100": round(st.mean([diag_res["BestRoute-100"]["rho"][i] for i in nv18_idx]), 6),
                "S1": round(st.mean([diag_res["S1"]["rho"][i] for i in nv18_idx]), 6),
                "Kish_LCB_vs_BestRoute100": R.paired_stats([diag_res["Kish_LCB"]["rho"][i] for i in nv18_idx], [diag_res["BestRoute-100"]["rho"][i] for i in nv18_idx], nboot=NBOOT, seed=R.SEED),
            },
            "Viral2": {
                "Kish_LCB": round(st.mean([diag_res["Kish_LCB"]["rho"][i] for i in v2_idx]), 6),
                "A1": round(st.mean([diag_res["A1"]["rho"][i] for i in v2_idx]), 6),
                "S1": round(st.mean([diag_res["S1"]["rho"][i] for i in v2_idx]), 6),
            },
            "Outer_Position_Overlap_608_Excluded": {
                "Kish_LCB_mean": round(st.mean(kish_no_overlap_rhos), 6),
                "Kish_LCB_delta_vs_full": round(st.mean(kish_no_overlap_rhos) - kl_mean, 6),
                "A1_mean": round(st.mean(a1_no_overlap_rhos), 6),
            },
        },
        "guardrail": {
            arm: {
                "hits_mean": round(st.mean(v["hits"]), 4),
                "esc_mean": round(st.mean(v["esc"]), 4),
                "lof_mean": round(st.mean(v["lof"]), 4),
            }
            for arm, v in guard_stats.items()
        },
    }

    mech4_out = {
        "mean_effective_families": round(st.mean(w_eff_list), 3),
        "mean_sd_pool": round(st.mean(sd_all_list), 4),
        "mean_sd_top10": round(st.mean(sd_top10_list), 4),
        "top10_family_abs_share_mean": {f: round(st.mean(top10_share_accum[f]), 4) for f in sorted(top10_share_accum)},
        "s1_top10_lof_fp_audit": {
            "s1_total_lof_fps_over_200_slots": int(s1_lof_fp_total),
            "demoted_by_Kish_LCB": int(s1_lof_fp_demoted_kish),
            "demoted_by_Kish_LCB_plus_Guard": int(s1_lof_fp_demoted_guard),
            "rescue_rate_Kish_LCB": round(s1_lof_fp_demoted_kish / max(s1_lof_fp_total, 1), 4),
            "rescue_rate_Kish_LCB_plus_Guard": round(s1_lof_fp_demoted_guard / max(s1_lof_fp_total, 1), 4),
            "mean_tp_minus_fp_family_contrib_on_rescued_enzymes": {
                f: round(st.mean(vals), 4) if vals else None for f, vals in fp_rescue_deltas.items()
            },
            "mean_fp_minus_tp_disagreement_sd": round(st.mean(fp_sd_deltas), 4) if fp_sd_deltas else None,
        },
    }

    topk_agg = []
    for arm_lbl in ("A1", "Kish_LCB", "BestRoute-100"):
        for k in KS:
            sub = [x for x in topk_rows if x["arm"] == arm_lbl and x["K"] == k]
            ts = [x for x in tie_rows if x["arm"] == arm_lbl and x["K"] == k]
            topk_agg.append({
                "arm": arm_lbl,
                "K": k,
                "n_enzymes": len(sub),
                "mean_hits": round(st.mean(x["hits"] for x in sub), 4),
                "mean_hit_rate": round(st.mean(x["hit_rate"] for x in sub), 6),
                "mean_enrichment": round(st.mean(x["enrichment_vs_decile"] for x in sub), 4),
                "mean_ndcg": round(st.mean(x["ndcg"] for x in sub), 6),
                "n_enzymes_with_boundary_tie": len(ts),
                "mean_deterministic_minus_expected": round(st.mean(x["deterministic_minus_expected"] for x in ts), 4) if ts else 0.0,
                "tied_enzymes": sorted({x["assay"] for x in ts}),
            })

    return {
        "arms": diag_summary,
        "kish_contrasts": kish_contrasts,
        "early_recognition_jcim2025": {"arms": er_summary, "contrasts": er_contrasts},
        "kish_symmetric_audit": kish_sym_audit,
        "mechanistic_interpretability": mech4_out,
    }, {"summary": topk_agg, "tie_cases": tie_rows}


def run_kermut_gp_baselines(cache: dict, assays: list[str], routes_list: list[str], fam_a1_def: dict[str, list[str]]) -> dict:
    """Groth et al. (NeurIPS 2024) Kermut-style composite RBF+Bio GP with zero-shot prior mean."""
    arms_gp = ("GP_ZeroMean", "ESM2_Mean_GP", "S3_Mean_GP", "Kish_Mean_GP", "Kish_Mean_GP_LCB")
    res_gp = {k: {"rho": [], "regret": [], "top10": [], "bedroc20": [], "lof": [], "oof": []} for k in arms_gp}
    fnames = sorted(fam_a1_def)
    gammas = (0.0, 0.15, 0.30, 0.50)
    hp_grid = [(ls, alp) for ls in (1.5, 3.0, 6.0) for alp in (0.15, 0.5, 1.5)]

    def rbf_mat(A: np.ndarray, B: np.ndarray, ls: float) -> np.ndarray:
        aa = np.sum(A * A, axis=1, keepdims=True)
        bb = np.sum(B * B, axis=1, keepdims=True).T
        d2 = np.maximum(0.0, aa + bb - 2.0 * (A @ B.T))
        return np.exp(-0.5 * d2 / (ls * ls))

    def gp_pred(X_tr: np.ndarray, res_tr: np.ndarray, X_te: np.ndarray, ls: float, alp: float):
        K_tr = rbf_mat(X_tr, X_tr, ls) + (alp + 1e-6) * np.eye(len(X_tr))
        L = np.linalg.cholesky(K_tr)
        alpha_v = np.linalg.solve(L.T, np.linalg.solve(L, res_tr))
        K_star = rbf_mat(X_te, X_tr, ls)
        mu = K_star @ alpha_v
        V = np.linalg.solve(L, K_star.T)
        var = np.maximum(0.0, 1.0 - np.sum(V * V, axis=0))
        return mu, np.sqrt(var)

    for a in assays:
        c = cache[a]
        tsc, held = split_for(c)
        pool = c["pool"]
        kk = sorted(held)
        y = [held[m] for m in kk]
        orc = max(sp_np([c["z"][rt][m] for m in kk], y) for rt in sorted(routes_list))
        folds = R.gkf_folds(tsc, 5)
        tr_keys = sorted(tsc)
        y_tr = np.array([tsc[m] for m in tr_keys], dtype=np.float64)
        idx_m = {m: i for i, m in enumerate(tr_keys)}
        fold_idx = [([idx_m[m] for m in tr_keys if m not in set(fl)], [idx_m[m] for m in tr_keys if m in set(fl)]) for fl in folds]

        X_tr_f = np.column_stack([[c["famA1"][f][m] for m in tr_keys] for f in fnames])
        X_kk_f = np.column_stack([[c["famA1"][f][m] for m in kk] for f in fnames])
        B_tr = np.array([bio_mut_vec(m) for m in tr_keys], dtype=np.float64)
        B_kk = np.array([bio_mut_vec(m) for m in kk], dtype=np.float64)
        X_tr_all = np.hstack([X_tr_f, B_tr])
        X_kk_all = np.hstack([X_kk_f, B_kk])

        w0_kish = compute_kish_prior_from_z(c["z"], pool, fam_a1_def)
        sd_pool = {m: float(np.std([c["famA1"][f][m] for f in fnames])) for m in pool}
        wk, _, _, _ = fit_kish_lcb(c["famA1"], w0_kish, tsc, folds, sd_pool, betas=(0.0,))
        w_kl_vec = np.array([wk[f] for f in fnames])
        w_s3_vec = np.full(len(fnames), 1.0 / len(fnames))

        # Rank-Gaussian target calibrated strictly inside training labels
        y_rg = rank_gauss(y_tr)
        m_zero_tr = np.zeros(len(tr_keys))
        m_zero_kk = np.zeros(len(kk))
        m_esm_tr = np.array([c["z"]["esm_zeroshot_esm2"][m] for m in tr_keys])
        m_esm_kk = np.array([c["z"]["esm_zeroshot_esm2"][m] for m in kk])
        m_s3_tr = X_tr_f @ w_s3_vec
        m_s3_kk = X_kk_f @ w_s3_vec
        m_kl_tr = X_tr_f @ w_kl_vec
        m_kl_kk = X_kk_f @ w_kl_vec

        def eval_prior_gp(nm: str, m_tr: np.ndarray, m_kk: np.ndarray, tune_lcb: bool = False):
            best_hp, best_oof_r = hp_grid[0], -9.0
            best_mu_oof = np.zeros(len(tr_keys))
            best_sd_oof = np.zeros(len(tr_keys))
            for ls, alp in hp_grid:
                oof_mu = np.zeros(len(tr_keys))
                oof_sd = np.zeros(len(tr_keys))
                for ti, vi in fold_idx:
                    # Inner-fold only scaling on X and linear mean-prior calibration
                    Xti, Xvi = X_tr_all[ti], X_tr_all[vi]
                    mu_f = Xti.mean(axis=0)
                    sd_f = np.where(Xti.std(axis=0) < 1e-8, 1.0, Xti.std(axis=0))
                    Xti_s, Xvi_s = (Xti - mu_f) / sd_f, (Xvi - mu_f) / sd_f
                    yt_f = rank_gauss(y_tr[ti])
                    mti, mvi = m_tr[ti], m_tr[vi]
                    denom = float(np.dot(mti - mti.mean(), mti - mti.mean())) or 1.0
                    slope = max(0.0, float(np.dot(mti - mti.mean(), yt_f - yt_f.mean()) / denom)) if np.any(mti) else 0.0
                    res_ti = yt_f - slope * mti
                    dmu, dsd = gp_pred(Xti_s, res_ti, Xvi_s, ls, alp)
                    oof_mu[vi] = slope * mvi + dmu
                    oof_sd[vi] = dsd
                r_c = sp_np(oof_mu, y_tr)
                if r_c == r_c and r_c > best_oof_r + 1e-12:
                    best_oof_r, best_hp, best_mu_oof, best_sd_oof = r_c, (ls, alp), oof_mu, oof_sd
            ls, alp = best_hp
            best_gam, best_r_lcb = 0.0, best_oof_r
            if tune_lcb:
                for g in gammas:
                    rc = sp_np(best_mu_oof - g * best_sd_oof, y_tr)
                    if rc == rc and rc > best_r_lcb + 1e-12:
                        best_r_lcb, best_gam = rc, g
            # Refit on all 100 train labels
            mu_full = X_tr_all.mean(axis=0)
            sd_full = np.where(X_tr_all.std(axis=0) < 1e-8, 1.0, X_tr_all.std(axis=0))
            X_tr_s, X_kk_s = (X_tr_all - mu_full) / sd_full, (X_kk_all - mu_full) / sd_full
            denom = float(np.dot(m_tr - m_tr.mean(), m_tr - m_tr.mean())) or 1.0
            slope = max(0.0, float(np.dot(m_tr - m_tr.mean(), y_rg - y_rg.mean()) / denom)) if np.any(m_tr) else 0.0
            res_full = y_rg - slope * m_tr
            dmu_kk, dsd_kk = gp_pred(X_tr_s, res_full, X_kk_s, ls, alp)
            pred_kk = slope * m_kk + dmu_kk - (best_gam * dsd_kk if tune_lcb else 0.0)
            svec = pred_kk.tolist()
            rho = sp_np(svec, y)
            res_gp[nm]["rho"].append(rho)
            res_gp[nm]["regret"].append(max(0.0, orc - rho))
            res_gp[nm]["top10"].append(topk_metrics(svec, y, kk, 10)["hits"])
            res_gp[nm]["bedroc20"].append(bedroc_exact(svec, y, kk, 20.0))
            res_gp[nm]["lof"].append(bot_quartile_lof(svec, y, kk, 10))
            res_gp[nm]["oof"].append(best_r_lcb if tune_lcb else best_oof_r)
            return svec

        eval_prior_gp("GP_ZeroMean", m_zero_tr, m_zero_kk, False)
        eval_prior_gp("ESM2_Mean_GP", m_esm_tr, m_esm_kk, False)
        eval_prior_gp("S3_Mean_GP", m_s3_tr, m_s3_kk, False)
        eval_prior_gp("Kish_Mean_GP", m_kl_tr, m_kl_kk, False)
        eval_prior_gp("Kish_Mean_GP_LCB", m_kl_tr, m_kl_kk, True)

    summary_gp = []
    for nm in arms_gp:
        d = res_gp[nm]
        summary_gp.append({
            "arm": nm,
            "mean_rho": round(st.mean(d["rho"]), 6),
            "median_rho": round(st.median(d["rho"]), 6),
            "standalone_ci95": R.bootstrap_ci(d["rho"], nboot=NBOOT, seed=R.SEED),
            "mean_regret": round(st.mean(d["regret"]), 6),
            "mean_top10": round(st.mean(d["top10"]), 4),
            "mean_bedroc20": round(st.mean(d["bedroc20"]), 6),
            "mean_lof10": round(st.mean(d["lof"]), 4),
            "mean_inner_oof_rho": round(st.mean(d["oof"]), 6),
        })
    return {"summary": summary_gp, "per_assay": res_gp}


def run_conformal_lof_and_random100_kish(cache: dict, assays: list[str], routes_list: list[str], fam_s5_def: dict[str, list[str]], fam_a1_def: dict[str, list[str]]) -> dict:
    """Module 2 Split-Conformal LoF Calibration + Symmetric Random-100 Kish-LCB/trainZ vs BestFamily-100."""
    fnames = sorted(fam_a1_def)
    rts_sorted = sorted(routes_list)

    def eval_split_conformal(tsc: dict[str, float], held: dict[str, float], folds: list[list[str]], w0_k: dict, sd_p: dict, famA1_dict: dict, wk: dict, lam_k: float, beta_k: float) -> dict:
        tr_keys = sorted(tsc)
        y_tr_arr = np.array([tsc[m] for m in tr_keys])
        q25_tr = float(np.quantile(y_tr_arr, 0.25))
        oof_scores_lof = []
        for fi in range(len(folds)):
            te = sorted(folds[fi])
            trn = sorted(k for fj, fl in enumerate(folds) if fj != fi for k in fl)
            if len(te) < 3 or len(trn) < 5:
                continue
            rf = {f: (lambda rv: rv if rv == rv else 0.0)(R.spearman([famA1_dict[f][m] for m in trn], [tsc[m] for m in trn])) for f in fnames}
            wf = shrink_weights_prior(w0_k, rf, lam_k)
            for m in te:
                if tsc[m] <= q25_tr:
                    oof_scores_lof.append(sum(wf[f] * famA1_dict[f][m] for f in fnames) - beta_k * sd_p[m])
        # (1 - alpha) upper quantile of inner-OOF LoF scores (alpha = 0.10)
        alpha = 0.10
        tau_conf = float(np.quantile(oof_scores_lof, 1.0 - alpha)) if len(oof_scores_lof) >= 4 else float("inf")
        kk = sorted(held)
        y_te = [held[m] for m in kk]
        q25_te = float(np.quantile(y_te, 0.25))
        sc_kl = {m: sum(wk[f] * famA1_dict[f][m] for f in fnames) - beta_k * sd_p[m] for m in kk}
        admitted = [m for m in kk if sc_kl[m] >= tau_conf]
        if len(admitted) < 10:
            admitted = sorted(kk, key=lambda m: (-sc_kl[m], m))[:10]
        emp_lof_rate = sum(1 for m in admitted if held[m] <= q25_te) / float(len(admitted))
        lof_held_list = [m for m in kk if held[m] <= q25_te]
        true_conformal_fpr = (
            sum(1 for m in lof_held_list if sc_kl[m] >= tau_conf) / float(len(lof_held_list))
            if lof_held_list else 0.0
        )
        return {
            "emp_lof_rate": emp_lof_rate,
            "true_conformal_lof_fpr": true_conformal_fpr,
            "admitted_frac": len(admitted) / float(len(kk)),
        }

    # Default biased train100 conformal vs 5-seed exchangeable Random-100
    bias_rates, bias_fprs, bias_fracs = [], [], []
    rand_rates_by_seed, rand_fprs_by_seed = [], []
    seed_rows = []
    w0_cache = {a: compute_kish_prior_from_z(cache[a]["z"], cache[a]["pool"], fam_a1_def) for a in assays}
    sd_cache = {a: {m: float(np.std([cache[a]["famA1"][f][m] for f in fnames])) for m in cache[a]["pool"]} for a in assays}

    for a in assays:
        c = cache[a]
        tsc, held = split_for(c)
        folds_a = R.gkf_folds(tsc, 5)
        wk_a, lam_a, beta_a, _ = fit_kish_lcb(c["famA1"], w0_cache[a], tsc, folds_a, sd_cache[a], betas=KISH_BETAS)
        res_c = eval_split_conformal(tsc, held, folds_a, w0_cache[a], sd_cache[a], c["famA1"], wk_a, lam_a, beta_a)
        bias_rates.append(res_c["emp_lof_rate"])
        bias_fprs.append(res_c["true_conformal_lof_fpr"])
        bias_fracs.append(res_c["admitted_frac"])

    def zs_tr(d: dict[str, float], tkeys: list[str]) -> dict[str, float]:
        tv = [d[m] for m in tkeys]
        mu_t = sum(tv) / len(tv)
        sd_t = math.sqrt(sum((x - mu_t) ** 2 for x in tv) / len(tv)) or 1.0
        return {k: (v - mu_t) / sd_t for k, v in d.items()}

    per_assay_seeds = {arm: {a: [] for a in assays} for arm in ("Kish_LCB", "Kish_LCB_trainZ", "A1", "BestRoute-100", "BestFamily-100")}
    for sd in SEEDS:
        r_kl, r_ktz, r_a1, r_br, r_bf = [], [], [], [], []
        t_kl, t_ktz, t_a1, t_br, t_bf = [], [], [], [], []
        sd_conf, sd_fpr = [], []
        for a in assays:
            c = cache[a]
            tsc, held = split_for(c, seed=sd, n_train=100)
            folds = R.gkf_folds(tsc, 5)
            kk = sorted(held)
            y = [held[m] for m in kk]
            tkeys = sorted(tsc)
            sc_a1, _ = arm_scores(c, tsc)
            wk, lam_kl_s, bk, _ = fit_kish_lcb(c["famA1"], w0_cache[a], tsc, folds, sd_cache[a], betas=KISH_BETAS)
            sc_kl = {m: sum(wk[f] * c["famA1"][f][m] for f in fnames) - bk * sd_cache[a][m] for m in c["pool"]}

            z_tr = {rt: zs_tr(c["raw_signed"][rt], tkeys) for rt in rts_sorted}
            fam_trz = {f: zs_tr({m: sum(z_tr[rt][m] for rt in fam_a1_def[f]) / len(fam_a1_def[f]) for m in c["pool"]}, tkeys) for f in fnames}
            w0_trz = compute_kish_prior_from_z(z_tr, tkeys, fam_a1_def)
            sd_trz = {m: float(np.std([fam_trz[f][m] for f in fnames])) for m in c["pool"]}
            wk_t, _, bk_t, _ = fit_kish_lcb(fam_trz, w0_trz, tsc, folds, sd_trz, betas=KISH_BETAS)
            sc_ktz = {m: sum(wk_t[f] * fam_trz[f][m] for f in fnames) - bk_t * sd_trz[m] for m in c["pool"]}

            win_rt = sorted([(R.spearman([c["z"][rt][m] for m in tkeys], [tsc[m] for m in tkeys]), rt) for rt in rts_sorted], key=lambda x: (-x[0], x[1]))[0][1]
            sc_br = c["z"][win_rt]
            win_fm = sorted([(R.spearman([c["famA1"][f][m] for m in tkeys], [tsc[m] for m in tkeys]), f) for f in fnames], key=lambda x: (-x[0], x[1]))[0][1]
            sc_bf = c["famA1"][win_fm]

            for arm_n, smap, rl, tl in (
                ("Kish_LCB", sc_kl, r_kl, t_kl),
                ("Kish_LCB_trainZ", sc_ktz, r_ktz, t_ktz),
                ("A1", sc_a1, r_a1, t_a1),
                ("BestRoute-100", sc_br, r_br, t_br),
                ("BestFamily-100", sc_bf, r_bf, t_bf),
            ):
                svec = [smap[m] for m in kk]
                rv = sp_np(svec, y)
                tv = topk_metrics(svec, y, kk, 10)["hits"]
                rl.append(rv)
                tl.append(tv)
                per_assay_seeds[arm_n][a].append(rv)

            rc_sd = eval_split_conformal(tsc, held, folds, w0_cache[a], sd_cache[a], c["famA1"], wk, lam_kl_s, bk)
            sd_conf.append(rc_sd["emp_lof_rate"])
            sd_fpr.append(rc_sd["true_conformal_lof_fpr"])

        rand_rates_by_seed.append(st.mean(sd_conf))
        rand_fprs_by_seed.append(st.mean(sd_fpr))
        seed_rows.append({
            "seed": sd,
            "Kish_LCB_rho": round(st.mean(r_kl), 6),
            "Kish_LCB_trainZ_rho": round(st.mean(r_ktz), 6),
            "A1_rho": round(st.mean(r_a1), 6),
            "BestRoute100_rho": round(st.mean(r_br), 6),
            "BestFamily100_rho": round(st.mean(r_bf), 6),
            "Kish_LCB_minus_BestRoute": R.paired_stats(r_kl, r_br, nboot=NBOOT, seed=R.SEED),
            "Kish_LCB_minus_BestFamily": R.paired_stats(r_kl, r_bf, nboot=NBOOT, seed=R.SEED),
            "Kish_LCB_top10": round(st.mean(t_kl), 4),
            "BestFamily100_top10": round(st.mean(t_bf), 4),
            "conformal_emp_lof_rate": round(st.mean(sd_conf), 4),
            "conformal_true_fpr": round(st.mean(sd_fpr), 4),
        })

    # True N=20 enzyme unit across Random-100 seeds 101-105
    n20_kl = [st.mean(per_assay_seeds["Kish_LCB"][a]) for a in assays]
    n20_ktz = [st.mean(per_assay_seeds["Kish_LCB_trainZ"][a]) for a in assays]
    n20_a1 = [st.mean(per_assay_seeds["A1"][a]) for a in assays]
    n20_br = [st.mean(per_assay_seeds["BestRoute-100"][a]) for a in assays]
    n20_bf = [st.mean(per_assay_seeds["BestFamily-100"][a]) for a in assays]
    return {
        "split_conformal_lof_alpha010": {
            "nominal_alpha": 0.10,
            "biased_train100_empirical_lof_rate": round(st.mean(bias_rates), 4),
            "biased_train100_admitted_frac": round(st.mean(bias_fracs), 4),
            "exchangeable_random100_empirical_lof_rate": round(st.mean(rand_rates_by_seed), 4),
            "non_exchangeability_gap_pp": round((st.mean(bias_rates) - st.mean(rand_rates_by_seed)) * 100.0, 2),
            "biased_train100_true_conformal_fpr": round(st.mean(bias_fprs), 4),
            "exchangeable_random100_true_conformal_fpr": round(st.mean(rand_fprs_by_seed), 4),
            "true_conformal_non_exchangeability_gap_pp": round((st.mean(bias_fprs) - st.mean(rand_fprs_by_seed)) * 100.0, 2),
        },
        "random100_kish_seeds": seed_rows,
        "random100_true_n20_summary": {
            "Kish_LCB_mean_sd": [round(st.mean(r["Kish_LCB_rho"] for r in seed_rows), 6), round(st.stdev(r["Kish_LCB_rho"] for r in seed_rows), 6)],
            "Kish_LCB_trainZ_mean_sd": [round(st.mean(r["Kish_LCB_trainZ_rho"] for r in seed_rows), 6), round(st.stdev(r["Kish_LCB_trainZ_rho"] for r in seed_rows), 6)],
            "Kish_LCB_vs_BestRoute_n20": R.paired_stats(n20_kl, n20_br, nboot=NBOOT, seed=R.SEED),
            "Kish_LCB_vs_BestFamily_n20": R.paired_stats(n20_kl, n20_bf, nboot=NBOOT, seed=R.SEED),
            "Kish_LCB_vs_A1_n20": R.paired_stats(n20_kl, n20_a1, nboot=NBOOT, seed=R.SEED),
            "Kish_LCB_trainZ_vs_BestRoute_n20": R.paired_stats(n20_ktz, n20_br, nboot=NBOOT, seed=R.SEED),
        },
    }


def run_cohort_a_kish_lcb_bridge(data_dir: Path) -> dict | None:
    ca_dir = data_dir / "cohort_a"
    if not ca_dir.is_dir():
        return None
    meta_idx = json.loads((ca_dir / "cohort_a_assays.json").read_text(encoding="utf-8"))
    tag_to_assay = meta_idx["tag_to_assay"]
    raw_dir = ca_dir / "raw_route_scores"
    pred_dir = ca_dir / "predictions"
    with (ca_dir / "TRAIN_LABELS_N100.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        tr_all = list(csv.DictReader(fh))
    with (ca_dir / "TEST_CANDIDATES_UNLABELED.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        ca_all = list(csv.DictReader(fh))
    with (ca_dir / "TEST_LABELS_RESTRICTED.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        te_all = list(csv.DictReader(fh))
    tr_by, ca_by, te_by = {}, {}, {}
    for r in tr_all:
        tr_by.setdefault(r["assay_id"], []).append(r)
    for r in ca_all:
        ca_by.setdefault(r["assay_id"], []).append(r)
    for r in te_all:
        te_by.setdefault(r["assay_id"], {})[r["record_id"]] = float(r["DMS_score"])

    fam_ca_full = {
        "F1_SEQUENCE": ["esm_zeroshot_esm2", "esm_zeroshot_esm1v"],
        "F2_TRANCEPTION": ["tranception"],
        "F4_STRUCTURE": ["protssn"],
    }
    ca_kl_r, ca_0l_r, ca_p100_r, ca_bs_r, ca_e2_r = [], [], [], [], []
    ca_kl_t, ca_0l_t, ca_p100_t, ca_bs_t, ca_e2_t = [], [], [], [], []
    protssn_count = 0

    for tag in sorted(tag_to_assay):
        assay = tag_to_assay[tag]
        tr = tr_by[assay]
        cand = ca_by[assay]
        pred_file = pred_dir / f"{tag}_TEST_PREDICTIONS.csv"
        if (raw_dir / f"{tag}.protssn.csv").is_file():
            protssn_count += 1
        with pred_file.open("r", encoding="utf-8-sig", newline="") as fh:
            pred_rows = list(csv.DictReader(fh))
        ids = [r["record_id"] for r in pred_rows]
        ca_muts = [r["mutation"] for r in pred_rows]
        y = np.array([te_by[assay][i] for i in ids], dtype=float)
        n = len(y)
        k_dec = max(1, int(math.ceil(0.10 * n)))
        thr = float(np.sort(y)[::-1][k_dec - 1])
        pos = y >= thr

        for arm, rl, tl in (
            ("PLATFORM_100", ca_p100_r, ca_p100_t),
            ("BEST_SINGLE_IN_TRAIN", ca_bs_r, ca_bs_t),
            ("ESM2_NATIVE", ca_e2_r, ca_e2_t),
        ):
            s = np.array([float(r[arm]) for r in pred_rows], dtype=float)
            rl.append(RA.spearman_avg(s, y)[0])
            idx_sha = sorted(range(n), key=lambda k: (-s[k], hashlib.sha256(ids[k].encode("utf-8")).hexdigest()))[:10]
            tl.append(float(sum(1 for k in idx_sha if pos[k])))

        raw = {
            ad: RA.load_raw_route(raw_dir / f"{tag}.{ad}.csv", RA.ROUTE_SPEC[ad][1])
            for ad in sorted(RA.ROUTE_SPEC)
            if (raw_dir / f"{tag}.{ad}.csv").is_file()
        }
        tr_ids = [r["mutation"] for r in tr]
        all_ids = sorted(set(tr_ids) | set(ca_muts))
        z_routes = {}
        for ad, d in raw.items():
            mult = RA.ROUTE_SPEC[ad][2]
            vals_finite = [d[k] * mult for k in all_ids if k in d and math.isfinite(d[k])]
            mu = st.mean(vals_finite)
            sd = st.pstdev(vals_finite) or 1.0
            z_routes[ad] = {k: ((d[k] * mult - mu) / sd if (k in d and math.isfinite(d[k])) else 0.0) for k in all_ids}

        fam_def_here = {f: [rt for rt in rts if rt in z_routes] for f, rts in fam_ca_full.items()}
        fam_def_here = {f: rts for f, rts in fam_def_here.items() if rts}
        fam_ca = R.build_family_z(z_routes, fam_def_here)
        w0 = compute_kish_prior_from_z(z_routes, all_ids, fam_def_here)
        fams_here = sorted(w0)
        sdp = {k: float(np.std([fam_ca[f][k] for f in fams_here])) for k in all_ids}

        tsc = {r["mutation"]: float(r["DMS_score"]) for r in tr}
        pos_tr = np.array([int(r["position"]) for r in tr])
        upos = np.unique(pos_tr)
        rng = np.random.RandomState(RA.SEED_CA)
        rng.shuffle(upos)
        parts = np.array_split(upos, min(5, len(upos)))
        folds_ca = [[tr_ids[i] for i in range(len(tr_ids)) if pos_tr[i] in p] for p in parts]

        wk, _, bk, _ = fit_kish_lcb(fam_ca, w0, tsc, folds_ca, sdp)
        s_0l = np.array([sum(w0[f] * fam_ca[f][m] for f in fams_here) for m in ca_muts], dtype=float)
        s_kl = np.array([sum(wk[f] * fam_ca[f][m] for f in fams_here) - bk * sdp[m] for m in ca_muts], dtype=float)
        for s_arr, rl, tl in ((s_0l, ca_0l_r, ca_0l_t), (s_kl, ca_kl_r, ca_kl_t)):
            rl.append(RA.spearman_avg(s_arr, y)[0])
            idx_sha = sorted(range(n), key=lambda k: (-s_arr[k], hashlib.sha256(ids[k].encode("utf-8")).hexdigest()))[:10]
            tl.append(float(sum(1 for k in idx_sha if pos[k])))

    return {
        "n_enzymes": len(tag_to_assay),
        "has_full_protssn": protssn_count == len(tag_to_assay),
        "POOLZ_0L": {
            "mean_rho": round(st.mean(ca_0l_r), 6),
            "median_rho": round(st.median(ca_0l_r), 6),
            "top10_total": int(sum(ca_0l_t)),
            "top10_mean": round(st.mean(ca_0l_t), 4),
        },
        "Kish_LCB_poolz": {
            "mean_rho": round(st.mean(ca_kl_r), 6),
            "median_rho": round(st.median(ca_kl_r), 6),
            "top10_total": int(sum(ca_kl_t)),
            "top10_mean": round(st.mean(ca_kl_t), 4),
        },
        "contrasts_seed20261118": {
            "Kish_LCB_vs_BEST_SINGLE_rho": RA.paired_stats(ca_kl_r, ca_bs_r, nboot=NBOOT, seed=RA.SEED_CA),
            "Kish_LCB_vs_PLATFORM_100_rho": RA.paired_stats(ca_kl_r, ca_p100_r, nboot=NBOOT, seed=RA.SEED_CA),
            "Kish_LCB_vs_ESM2_NATIVE_rho": RA.paired_stats(ca_kl_r, ca_e2_r, nboot=NBOOT, seed=RA.SEED_CA),
            "Kish_LCB_vs_BEST_SINGLE_top10": RA.paired_stats(ca_kl_t, ca_bs_t, nboot=NBOOT, seed=RA.SEED_CA),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-2 supplementary ML, budget, mechanism, Kish-LCB, and NDCG@K recomputation.")
    ap.add_argument("--data-dir", type=Path, default=PKG_DIR / "data")
    ap.add_argument("--out-dir", type=Path, default=PKG_DIR / "logs")
    ap.add_argument("--mode", choices=["full", "permissive-11"], default="full")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "full":
        routes_list = sorted(R.L3_14_ROUTES)
        fam_s5_def, fam_a1_def = R.FAMILY, R.FAMILY_A1
    else:
        routes_list = sorted(PERMISSIVE_11_ROUTES)
        fam_s5_def, fam_a1_def = FAMILY_PERMISSIVE_11, FAMILY_A1_PERMISSIVE_11

    assays, cache = build_cache(data_dir, routes_list, fam_s5_def, fam_a1_def)
    ml_out = run_ml_baselines(cache, assays, routes_list)
    bud_out = run_budget_curve_true_n20(cache, assays, routes_list, fam_a1_def)
    mech_out, topk_out = run_mechanism_diagnostics_and_topk(data_dir, cache, assays, routes_list, fam_s5_def, fam_a1_def)
    gp_out = run_kermut_gp_baselines(cache, assays, routes_list, fam_a1_def)
    conf_rand_out = run_conformal_lof_and_random100_kish(cache, assays, routes_list, fam_s5_def, fam_a1_def)
    ca_bridge = run_cohort_a_kish_lcb_bridge(data_dir)

    arm_by_name = {r["arm"]: r for r in mech_out["arms"]}
    gp_by_name = {r["arm"]: r for r in gp_out["summary"]}
    four_modules = {
        "M1_dynamic_deredundancy": {
            "S2b_14route_0L": arm_by_name["S2b"],
            "S3_5fam_0L": arm_by_name["S3"],
            "Kish_0L_effective_prior": arm_by_name["Kish_0L"],
            "A1_4fam_merged": arm_by_name["A1_4fam_merged"],
            "A1_5fam_ZCA": arm_by_name["A1_5fam_ZCA"],
            "DynDeRedund_PoolCorrInv": arm_by_name["DynDeRedund_PoolCorrInv"],
            "EBF_Kish_100L": arm_by_name["EBF_Kish"],
        },
        "M2_uncertainty_and_conformal": {
            "UncertWeight_BootSNR": arm_by_name["UncertWeight_BootSNR"],
            "UncertWeight_VarLCB": arm_by_name["UncertWeight_VarLCB"],
            "Kish_LCB": arm_by_name["Kish_LCB"],
            "S2bAnchor_LCB": arm_by_name["S2bAnchor_LCB"],
            "Kish_Mean_GP_LCB": gp_by_name["Kish_Mean_GP_LCB"],
            "split_conformal_lof_alpha010": conf_rand_out["split_conformal_lof_alpha010"],
        },
        "M3_topk_and_early_recognition": {
            "TopK_ListNetSoftmax": arm_by_name["TopK_ListNetSoftmax"],
            "TopK_ExpTailRank": arm_by_name["TopK_ExpTailRank"],
            "Kish_TopK_LCB_decoupled_1D": arm_by_name["Kish_TopK_LCB"],
            "Kish_LCB": arm_by_name["Kish_LCB"],
            "early_recognition_jcim2025": mech_out["early_recognition_jcim2025"],
        },
        "M4_mechanistic_attribution_and_veto": mech_out["mechanistic_interpretability"],
    }

    report = {
        "recomputation_tier": f"TIER_2_METHOD_ABLATIONS_{args.mode.upper()}_FLOAT64",
        "mode": args.mode,
        "n_enzymes": len(assays),
        "n_routes": len(routes_list),
        "ml_baselines": ml_out,
        "kermut_gp_baselines": gp_out,
        "budget_curve_true_n20": bud_out,
        "mechanism_diagnostics": mech_out,
        "conformal_and_random100_kish": conf_rand_out,
        "four_module_ablation_matrix": four_modules,
        "topk_ndcg_and_ties": topk_out,
        "cohort_a_kish_lcb_bridge": ca_bridge,
    }
    blob = json.dumps(report, indent=2, sort_keys=True) + "\n"
    out_path = out_dir / "recomputed_method_ablations_report.json"
    out_path.write_text(blob, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    print(f"METHOD_ABLATIONS_PASS ({args.mode}): {out_path} ({len(blob)} B, sha256={sha}, elapsed={time.perf_counter()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
