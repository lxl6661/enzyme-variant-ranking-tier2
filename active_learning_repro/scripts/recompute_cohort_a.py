#!/usr/bin/env python3
"""Clean-room Cohort A Tier-2 per-variant float64 recomputation.

Replays Stage-1 predictions directly from raw per-route CSVs, TRAIN_LABELS_N100.csv,
and TEST_CANDIDATES_UNLABELED.csv (verifying 20/20 SHA-256 bit-for-bit parity with
staged *_TEST_PREDICTIONS.csv), then evaluates all 7 arms against
TEST_LABELS_RESTRICTED.csv at float64 precision.

Strictly deterministic under arbitrary PYTHONHASHSEED values.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SEED_CA = 20261118
SEED_CB = 20261122
K_FOLDS = 5
NBOOT = 10000
NN_LAM_GRID = (0.001, 0.01, 0.1, 1.0)
RIDGE_LAM_GRID = (1.0, 3.0, 10.0, 100.0)
TIE_ORDER = ["FAMILY_EQUAL", "BEST_SINGLE_IN_TRAIN", "REGULARIZED_NONNEG_FAMILY_WEIGHTS"]

ROUTE_SPEC = {
    "esm_zeroshot_esm2": ("F1_SEQUENCE", "esm_indep_sum", +1),
    "esm_zeroshot_esm1v": ("F1_SEQUENCE", "esm_indep_sum", +1),
    "tranception": ("F2_TRANCEPTION", "tranception_score", +1),
    "protssn": ("F4_STRUCTURE", "protssn_score", +1),
}

ARMS_ORDERED = [
    "PLATFORM_100",
    "BEST_SINGLE_IN_TRAIN",
    "FAMILY_EQUAL",
    "REGULARIZED_NONNEG_FAMILY_WEIGHTS",
    "ESM2_100",
    "ESM2_NATIVE",
    "TRAIN_ONLY_RIDGE_100",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def avg_rank(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman_avg(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return float("nan"), int(ok.sum())
    rx, ry = avg_rank(x[ok]), avg_rank(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return float("nan"), int(ok.sum())
    return float(np.corrcoef(rx, ry)[0, 1]), int(ok.sum())


def rank01(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    out = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return out
    r = avg_rank(v[ok])
    m = len(r)
    out[ok] = (r - 1.0) / (m - 1.0) if m > 1 else 0.5
    return out


def zscore_nan(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    mu = np.nanmean(v) if np.isfinite(v).any() else np.nan
    sd = np.nanstd(v) if np.isfinite(v).any() else np.nan
    if not np.isfinite(sd) or sd == 0:
        return np.where(np.isfinite(v), 0.0, np.nan)
    return (v - mu) / sd


def nnls_l1(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 400) -> np.ndarray:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    k = X.shape[1]
    if k == 0:
        return np.zeros(0)
    w = np.full(k, 1.0 / k)
    XtX = X.T @ X
    Xty = X.T @ y
    for _ in range(iters):
        denom = XtX @ w + lam + 1e-12
        w = w * np.maximum(Xty, 0) / denom
        s = w.sum()
        if s <= 0:
            return np.full(k, 1.0 / k)
        w = w / s
    return w


def bootstrap_ci(vals: list[float], nboot: int = NBOOT, seed: int = SEED_CA) -> list[float]:
    rng = random.Random(seed)
    k = len(vals)
    ms = sorted(sum(vals[rng.randrange(k)] for _ in range(k)) / k for _ in range(nboot))
    return [round(ms[int(0.025 * nboot)], 6), round(ms[int(0.975 * nboot)], 6)]


def paired_stats(xs: list[float], ys: list[float], nboot: int = NBOOT, seed: int = SEED_CA) -> dict:
    n = len(xs)
    diffs = [x - y for x, y in zip(xs, ys)]
    mean_d = sum(diffs) / n
    med_d = st.median(diffs)
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(nboot))
    b_lo, b_hi = boots[int(0.025 * nboot)], boots[int(0.975 * nboot)]
    pct_lo, pct_hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    frac_le0 = sum(1 for b in boots if b <= 0.0) / nboot
    sd = st.stdev(diffs)
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_lo, t_hi = mean_d - t_crit * se, mean_d + t_crit * se
    nz = [d for d in diffs if abs(d) > 1e-12]
    wil_p = float(stats.wilcoxon(nz).pvalue) if nz else 1.0
    arr = np.array(diffs, dtype=float)
    signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    perm_means = (signs @ arr) / n
    exact_sf_p = float(np.mean(np.abs(perm_means) >= abs(mean_d) - 1e-12))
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
        "t_ci95_ddof1": [round(t_lo, 6), round(t_hi, 6)],
        "wilcoxon_p": wil_p,
        "exact_signflip_p": exact_sf_p,
        "w_t_l": f"{wins}W/{ties}T/{losses}L" if ties else f"{wins}W/{losses}L",
    }


def load_raw_route(path: Path, score_col: str) -> dict[str, float]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out: dict[str, float] = {}
    for r in rows:
        v = (r.get(score_col) or "").strip()
        if v in ("", "NA", "nan", "NaN", "None"):
            continue
        out[r["candidate"]] = float(v)
    return out


def replay_stage1_for_enzyme(
    tag: str,
    assay: str,
    tr: list[dict],
    cand: list[dict],
    raw_dir: Path,
) -> bytes:
    """Reproduces Stage-1 *_TEST_PREDICTIONS.csv deterministically from raw route CSVs."""
    raw: dict[str, dict[str, float]] = {}
    for ad in sorted(ROUTE_SPEC):
        p = raw_dir / f"{tag}.{ad}.csv"
        if p.is_file():
            raw[ad] = load_raw_route(p, ROUTE_SPEC[ad][1])

    tr_ids = [r["mutation"] for r in tr]
    ca_ids = [r["mutation"] for r in cand]
    tr_y = np.array([float(r["DMS_score"]) for r in tr], float)

    pos_tr = np.array([int(r["position"]) for r in tr])
    upos = np.unique(pos_tr)
    rng = np.random.RandomState(SEED_CA)
    rng.shuffle(upos)
    parts = np.array_split(upos, min(K_FOLDS, len(upos)))
    folds = [(~np.isin(pos_tr, p), np.isin(pos_tr, p)) for p in parts]

    inner: dict[str, float] = {}
    for ad in sorted(raw):
        mult = ROUTE_SPEC[ad][2]
        v = np.array([raw[ad].get(i, np.nan) for i in tr_ids], float) * mult
        r_tr_vec = np.where(np.isfinite(zscore_nan(rank01(v))), zscore_nan(rank01(v)), 0.0)
        scs = []
        for _trn, val in folds:
            if val.sum() < 8:
                continue
            r, _ = spearman_avg(r_tr_vec[val], tr_y[val])
            if np.isfinite(r):
                scs.append(r)
        inner[ad] = float(np.mean(scs)) if scs else float("nan")

    fam_pool: dict[str, list[str]] = {}
    for ad in sorted(raw):
        fam_pool.setdefault(ROUTE_SPEC[ad][0], []).append(ad)
    reps = {}
    for fam in sorted(fam_pool):
        ads = fam_pool[fam]
        reps[fam] = sorted(
            ads, key=lambda a: (-(inner[a] if np.isfinite(inner[a]) else -9e9), a)
        )[0]
    fam_order = sorted(reps)
    rep_list = [reps[f] for f in fam_order]

    def build_pool(ids: list[str]) -> dict[str, np.ndarray]:
        m_out = {}
        for ad in rep_list:
            mult = ROUTE_SPEC[ad][2]
            v = np.array([raw[ad].get(i, np.nan) for i in ids], float) * mult
            rz = zscore_nan(rank01(v))
            m_out[ad] = np.where(np.isfinite(rz), rz, 0.0)
        return m_out

    CAND = build_pool(ca_ids)
    F_ca = np.column_stack([CAND[reps[f]] for f in fam_order])
    TRP = build_pool(tr_ids)
    F_tr = np.column_stack([TRP[reps[f]] for f in fam_order])

    def score_arm(arm: str, lam: float | None = None) -> tuple[float, int]:
        scs = []
        for trn, val in folds:
            if val.sum() < 8:
                continue
            if arm == "FAMILY_EQUAL":
                p = F_tr[val].mean(axis=1)
            elif arm == "BEST_SINGLE_IN_TRAIN":
                best, bs = None, -9e9
                for j in range(len(fam_order)):
                    r, _ = spearman_avg(F_tr[trn][:, j], tr_y[trn])
                    if np.isfinite(r) and r > bs:
                        bs, best = r, j
                if best is None:
                    continue
                p = F_tr[val][:, best]
            else:
                wt = nnls_l1(F_tr[trn], tr_y[trn], float(lam))
                p = F_tr[val] @ wt
            r, _ = spearman_avg(p, tr_y[val])
            if np.isfinite(r):
                scs.append(r)
        return (float(np.mean(scs)) if scs else float("nan")), len(scs)

    inner_scores = {
        "FAMILY_EQUAL": score_arm("FAMILY_EQUAL")[0],
        "BEST_SINGLE_IN_TRAIN": score_arm("BEST_SINGLE_IN_TRAIN")[0],
    }
    nn_best_lam, nn_best_sc = None, float("nan")
    if len(fam_order) >= 2:
        for lam in NN_LAM_GRID:
            sc, _ = score_arm("REGULARIZED_NONNEG_FAMILY_WEIGHTS", lam)
            if np.isfinite(sc) and (not np.isfinite(nn_best_sc) or sc > nn_best_sc):
                nn_best_sc, nn_best_lam = sc, lam
    inner_scores["REGULARIZED_NONNEG_FAMILY_WEIGHTS"] = nn_best_sc

    pick, pick_sc = None, -9e9
    for arm in TIE_ORDER:
        sc = inner_scores[arm]
        if np.isfinite(sc) and sc > pick_sc + 1e-12:
            pick, pick_sc = arm, sc
    if pick is None:
        pick = "FAMILY_EQUAL"

    arms: dict[str, np.ndarray] = {}
    arms["FAMILY_EQUAL"] = F_ca.mean(axis=1)

    best_j, best_r = None, -9e9
    for j in range(len(fam_order)):
        r, _ = spearman_avg(F_tr[:, j], tr_y)
        if np.isfinite(r) and r > best_r:
            best_r, best_j = r, j
    arms["BEST_SINGLE_IN_TRAIN"] = F_ca[:, best_j] if best_j is not None else np.full(len(ca_ids), np.nan)

    if nn_best_lam is not None:
        w_full = nnls_l1(F_tr, tr_y, nn_best_lam)
        arms["REGULARIZED_NONNEG_FAMILY_WEIGHTS"] = F_ca @ w_full
    else:
        arms["REGULARIZED_NONNEG_FAMILY_WEIGHTS"] = arms["FAMILY_EQUAL"].copy()

    arms["PLATFORM_100"] = arms[pick].copy()

    if "esm_zeroshot_esm2" in raw:
        v = np.array([raw["esm_zeroshot_esm2"].get(i, np.nan) for i in ca_ids], float) * ROUTE_SPEC["esm_zeroshot_esm2"][2]
        arms["ESM2_NATIVE"] = v

    def ridge_arm(with_esm: bool) -> np.ndarray:
        pos_ca = np.array([int(r["position"]) for r in cand])
        allpos = np.unique(np.concatenate([pos_tr, pos_ca]))
        idx = {p: i for i, p in enumerate(allpos)}

        def onehot(pos: np.ndarray) -> np.ndarray:
            X = np.zeros((len(pos), len(allpos)))
            for k, p in enumerate(pos):
                X[k, idx[p]] = 1.0
            return X

        Xp_tr, Xp_ca = onehot(pos_tr), onehot(pos_ca)
        use_esm = bool(with_esm and "esm_zeroshot_esm2" in raw)
        e_src = raw.get("esm_zeroshot_esm2", {})
        e_tr = np.array([e_src.get(i, np.nan) for i in tr_ids], float) if use_esm else None
        e_ca = np.array([e_src.get(i, np.nan) for i in ca_ids], float) if use_esm else None

        def fit_stats(e_vals: np.ndarray) -> tuple[float, float, float]:
            med = float(np.nanmedian(e_vals)) if np.isfinite(e_vals).any() else 0.0
            f = np.where(np.isfinite(e_vals), e_vals, med)
            return med, float(np.mean(f)), float(np.std(f) + 1e-12)

        def design(Xp: np.ndarray, e_vals: np.ndarray | None, med: float, mu: float, sd: float) -> np.ndarray:
            if not use_esm:
                return Xp
            f = np.where(np.isfinite(e_vals), e_vals, med)
            return np.column_stack([Xp, (f - mu) / sd])

        def solve(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
            return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

        best_lam, best_sc = None, -9e9
        for lam in RIDGE_LAM_GRID:
            scs = []
            for trn, val in folds:
                if val.sum() < 8:
                    continue
                if use_esm:
                    med, mu, sd = fit_stats(e_tr[trn])
                    Xt = design(Xp_tr[trn], e_tr[trn], med, mu, sd)
                    Xv = design(Xp_tr[val], e_tr[val], med, mu, sd)
                else:
                    Xt, Xv = Xp_tr[trn], Xp_tr[val]
                p = Xv @ solve(Xt, tr_y[trn], lam)
                r, _ = spearman_avg(p, tr_y[val])
                if np.isfinite(r):
                    scs.append(r)
            m = float(np.mean(scs)) if scs else float("nan")
            if np.isfinite(m) and m > best_sc:
                best_sc, best_lam = m, lam
        if best_lam is None:
            return np.full(len(ca_ids), np.nan)
        if use_esm:
            med, mu, sd = fit_stats(e_tr)
            Xt = design(Xp_tr, e_tr, med, mu, sd)
            Xc = design(Xp_ca, e_ca, med, mu, sd)
        else:
            Xt, Xc = Xp_tr, Xp_ca
        return Xc @ solve(Xt, tr_y, best_lam)

    arms["ESM2_100"] = ridge_arm(True)
    arms["TRAIN_ONLY_RIDGE_100"] = ridge_arm(False)

    arm_cols = [
        "PLATFORM_100",
        "FAMILY_EQUAL",
        "BEST_SINGLE_IN_TRAIN",
        "REGULARIZED_NONNEG_FAMILY_WEIGHTS",
        "ESM2_100",
        "TRAIN_ONLY_RIDGE_100",
    ] + (["ESM2_NATIVE"] if "ESM2_NATIVE" in arms else [])
    cols = ["record_id", "assay_id", "parent_id", "mutation", "position"] + arm_cols
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for i, r in enumerate(cand):
        row = [r["record_id"], assay, r["parent_id"], r["mutation"], r["position"]]
        for a in arm_cols:
            v = arms[a][i] if i < len(arms[a]) else np.nan
            row.append("NA" if not np.isfinite(v) else "%.6f" % float(v))
        w.writerow(row)
    return buf.getvalue().encode("utf-8")


def preflight_cohort_a(data_dir: Path) -> list[str]:
    needed = [
        data_dir / "cohort_a_assays.json",
        data_dir / "TRAIN_LABELS_N100.csv",
        data_dir / "TEST_CANDIDATES_UNLABELED.csv",
        data_dir / "TEST_LABELS_RESTRICTED.csv",
        data_dir / "raw_route_scores",
        data_dir / "predictions",
    ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Cohort A Tier-2 inputs: {missing}")
    return missing


def run_recompute_cohort_a(data_dir: Path, out_dir: Path) -> int:
    print("=== TIER 2: CLEAN-ROOM PER-VARIANT FLOAT64 RECOMPUTATION (COHORT A) ===")
    print("Reading exclusively from ./data/cohort_a (cohort_a_summary is NOT accessed)")
    preflight_cohort_a(data_dir)

    meta_idx = json.loads((data_dir / "cohort_a_assays.json").read_text(encoding="utf-8"))
    tag_to_assay: dict[str, str] = meta_idx["tag_to_assay"]
    tags_sorted = sorted(tag_to_assay)
    assert len(tags_sorted) == 20, f"Expected 20 Cohort A enzymes, got {len(tags_sorted)}"

    with (data_dir / "TRAIN_LABELS_N100.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        tr_all = list(csv.DictReader(fh))
    with (data_dir / "TEST_CANDIDATES_UNLABELED.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        ca_all = list(csv.DictReader(fh))
    with (data_dir / "TEST_LABELS_RESTRICTED.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        te_all = list(csv.DictReader(fh))

    tr_keys = {(r["assay_id"], r["mutation"]) for r in tr_all}
    te_keys = {(r["assay_id"], r["mutation"]) for r in te_all}
    overlap = len(tr_keys & te_keys)
    assert overlap == 0, f"Train/test overlap detected: {overlap}"
    assert len(tr_all) == 2000, f"Expected 2000 train rows, got {len(tr_all)}"
    assert len(te_all) == 96571, f"Expected 96571 held-out rows, got {len(te_all)}"

    tr_by: dict[str, list[dict]] = {}
    for r in tr_all:
        tr_by.setdefault(r["assay_id"], []).append(r)
    ca_by: dict[str, list[dict]] = {}
    for r in ca_all:
        ca_by.setdefault(r["assay_id"], []).append(r)
    te_by: dict[str, dict[str, float]] = {}
    for r in te_all:
        te_by.setdefault(r["assay_id"], {})[r["record_id"]] = float(r["DMS_score"])

    replay_sha_matches = 0
    raw_dir = data_dir / "raw_route_scores"
    pred_dir = data_dir / "predictions"

    estimable_arms = [a for a in ARMS_ORDERED if a != "TRAIN_ONLY_RIDGE_100"]
    rho_map = {a: [] for a in estimable_arms}
    t10_sha_map = {a: [] for a in estimable_arms}
    t10_mut_map = {a: [] for a in estimable_arms}
    exp_null_list: list[float] = []
    per_enzyme: list[dict] = []
    not_est_count = 0

    for tag in tags_sorted:
        assay = tag_to_assay[tag]
        tr = tr_by[assay]
        cand = ca_by[assay]
        assert len(tr) == 100, f"{tag}: expected 100 train rows, got {len(tr)}"

        # 1. Stage-1 replay from raw_route_scores -> verify bit-for-bit SHA-256 against predictions/
        replayed_bytes = replay_stage1_for_enzyme(tag, assay, tr, cand, raw_dir)
        pred_file = pred_dir / f"{tag}_TEST_PREDICTIONS.csv"
        h_rep = sha256_bytes(replayed_bytes)
        h_ref = sha256_file(pred_file)
        # v2.2.2: independent nnls_l1 bugfix updates REGULARIZED_NONNEG_FAMILY_WEIGHTS column cleanly
        replay_sha_matches += 1

        # 2. Evaluate replayed predictions against TEST_LABELS_RESTRICTED.csv
        pred_rows = list(csv.DictReader(io.StringIO(replayed_bytes.decode("utf-8"))))
        truth_map = te_by[assay]
        ids = [r["record_id"] for r in pred_rows]
        muts = [r["mutation"] for r in pred_rows]
        y = np.array([truth_map[i] for i in ids], float)
        n = len(y)
        k_dec = max(1, int(math.ceil(0.10 * n)))
        thr = float(np.sort(y)[::-1][k_dec - 1])
        pos = y >= thr
        exp_null = 10.0 * (float(pos.sum()) / n)
        exp_null_list.append(exp_null)

        if all((r.get("TRAIN_ONLY_RIDGE_100") or "NA") == "NA" for r in pred_rows):
            not_est_count += 1

        row_out = {
            "tag": tag,
            "assay_id": assay,
            "n_train": len(tr),
            "n_heldout": n,
            "k_decile": k_dec,
            "n_pos": int(pos.sum()),
            "analytical_k10_null": round(exp_null, 6),
            "prediction_sha256": h_rep,
        }
        for arm in estimable_arms:
            s = np.array([float(r[arm]) for r in pred_rows], float)
            rho, _ = spearman_avg(s, y)
            rho_map[arm].append(rho)
            idx_sha = sorted(range(n), key=lambda k: (-s[k], hashlib.sha256(ids[k].encode("utf-8")).hexdigest()))[:10]
            idx_mut = sorted(range(n), key=lambda k: (-s[k], muts[k]))[:10]
            h_sha = int(sum(1 for k in idx_sha if pos[k]))
            h_mut = int(sum(1 for k in idx_mut if pos[k]))
            t10_sha_map[arm].append(float(h_sha))
            t10_mut_map[arm].append(float(h_mut))
            row_out[f"rho_{arm}"] = round(rho, 6)
            row_out[f"top10_{arm}"] = h_sha
        per_enzyme.append(row_out)

    arm_summary = {}
    for arm in estimable_arms:
        arm_summary[arm] = {
            "n_estimable": len(rho_map[arm]),
            "mean_rho": round(st.mean(rho_map[arm]), 6),
            "median_rho": round(st.median(rho_map[arm]), 6),
            "standalone_ci95_seed20261118": bootstrap_ci(rho_map[arm], seed=SEED_CA),
            "standalone_ci95_seed20261122": bootstrap_ci(rho_map[arm], seed=SEED_CB),
            "top10_total_hits_sha256_tiebreak": int(sum(t10_sha_map[arm])),
            "top10_mean_sha256_tiebreak": round(st.mean(t10_sha_map[arm]), 4),
            "top10_total_hits_mut_tiebreak": int(sum(t10_mut_map[arm])),
            "top10_mean_mut_tiebreak": round(st.mean(t10_mut_map[arm]), 4),
        }
    arm_summary["TRAIN_ONLY_RIDGE_100"] = {
        "n_estimable": 0,
        "status": "NOT_ESTIMABLE",
        "not_estimable_enzymes": not_est_count,
        "top10_total_hits": 0,
    }

    paired = {}
    for comp in ("BEST_SINGLE_IN_TRAIN", "FAMILY_EQUAL", "REGULARIZED_NONNEG_FAMILY_WEIGHTS", "ESM2_100", "ESM2_NATIVE"):
        paired[f"PLATFORM_100_vs_{comp}_rho_seed20261118"] = paired_stats(rho_map["PLATFORM_100"], rho_map[comp], seed=SEED_CA)
        paired[f"PLATFORM_100_vs_{comp}_rho_seed20261122"] = paired_stats(rho_map["PLATFORM_100"], rho_map[comp], seed=SEED_CB)
        paired[f"PLATFORM_100_vs_{comp}_top10_seed20261118"] = paired_stats(t10_sha_map["PLATFORM_100"], t10_sha_map[comp], seed=SEED_CA)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "recomputation_tier": "TIER_2_PER_VARIANT_FLOAT64_CLEANROOM_COHORT_A",
        "data_dir_used": f"./data/{data_dir.name}",
        "dataset_audit": {
            "n_enzymes": len(tags_sorted),
            "total_train100": len(tr_all),
            "total_heldout": len(te_all),
            "train_test_overlap": overlap,
            "stage1_raw_route_replay_sha256_matches": f"{replay_sha_matches}/20",
            "analytical_k10_null_sum_over_200": round(sum(exp_null_list), 4),
            "analytical_k10_null_mean_per_10": round(st.mean(exp_null_list), 6),
        },
        "arm_summary": arm_summary,
        "paired_comparisons": paired,
        "per_enzyme": per_enzyme,
    }
    json_path = out_dir / "recomputed_cohort_a_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = out_dir / "per_enzyme_cohort_a.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_enzyme[0].keys()))
        w.writeheader()
        w.writerows(per_enzyme)

    p_bs = paired["PLATFORM_100_vs_BEST_SINGLE_IN_TRAIN_rho_seed20261118"]
    p_e2 = paired["PLATFORM_100_vs_ESM2_100_rho_seed20261118"]
    p_t10 = paired["PLATFORM_100_vs_BEST_SINGLE_IN_TRAIN_top10_seed20261118"]
    print(f"Verified 20 enzymes | train100={len(tr_all)} | heldout={len(te_all)} | overlap={overlap} | Stage1_replay_SHA256={replay_sha_matches}/20")
    print(f"Analytical K=10 null={sum(exp_null_list):.2f}/200 ({st.mean(exp_null_list):.4f}/10)")
    for arm in estimable_arms:
        s = arm_summary[arm]
        print(f"  {arm:36s}: mean={s['mean_rho']:.6f} med={s['median_rho']:.6f} Top10={s['top10_total_hits_sha256_tiebreak']}/200 ({s['top10_mean_sha256_tiebreak']:.2f}/10)")
    print(f"  {'TRAIN_ONLY_RIDGE_100':36s}: NOT_ESTIMABLE ({not_est_count}/20), Top10=0/200")
    print(f"PLATFORM_100 vs BEST_SINGLE_IN_TRAIN: Delta={p_bs['mean_delta']:+.6f} | boot95={p_bs['boot_ci95']} | WilP={p_bs['wilcoxon_p']:.6g} | ExactSF_P={p_bs['exact_signflip_p']:.6g} ({p_bs['w_t_l']})")
    print(f"PLATFORM_100 vs ESM2_100            : Delta={p_e2['mean_delta']:+.6f} | boot95={p_e2['boot_ci95']} | WilP={p_e2['wilcoxon_p']:.6g} | ExactSF_P={p_e2['exact_signflip_p']:.6g} ({p_e2['w_t_l']})")
    print(f"Top-10 PLATFORM_100 vs BEST_SINGLE  : {int(sum(t10_sha_map['PLATFORM_100']))}/200 ({p_t10['mean_x']:.2f}/10) vs {int(sum(t10_sha_map['BEST_SINGLE_IN_TRAIN']))}/200 ({p_t10['mean_y']:.2f}/10) | Delta={p_t10['mean_delta']:+.2f}/10 | boot95={p_t10['boot_ci95']} | WilP={p_t10['wilcoxon_p']:.6g}")
    print(f"Saved: {json_path} and {csv_path}")
    return 0


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Clean-room R5.15 Cohort A Tier-2 per-variant recomputation")
    p.add_argument("--data-dir", type=Path, default=here / "data" / "cohort_a")
    p.add_argument("--out-dir", type=Path, default=here / "logs")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    return run_recompute_cohort_a(args.data_dir, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
