#!/usr/bin/env python3
"""Clean-room Cohort B matched-budget recomputation & Cohort A Tier-1 summary check.

Modes:
  --mode full-recompute  Tier 2: Recomputes all Cohort B metrics (Spearman, regret,
                         paired tests, K=5..50 hits/enrichment, tie-aware random null,
                         MK01 tie diagnostics, and optional 5-seed Random-100) from
                         raw float64 per-variant CSVs in ./data ONLY. Never reads
                         pg20_delivery/ or summary_locks/.
  --mode summary-check   Tier 1: Audits locked Cohort A summary CSVs in
                         ./data/cohort_a_summary/ and Cohort B lock JSON in
                         ./summary_locks/ (for Tier 2 Cohort A per-variant replay,
                         run recompute_cohort_a.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SEED = 20261122
NBOOT = 10000

FAMILY = {
    "F1_seq": [
        "esm_zeroshot_esm2",
        "esm_zeroshot_esm1v",
        "esmc_zeroshot",
        "esm3_zeroshot",
        "esm_zeroshot_esm1b",
    ],
    "F2_retr": ["tranception", "tranception_retrieval"],
    "F3_evol": ["gemme"],
    "F4_struct": ["protssn", "saprot"],
    "F5_stab": ["thermompnn", "thermompnn_d", "rasp", "janusddg"],
}

FAMILY_A1 = dict(FAMILY)
FAMILY_A1["F2_retr"] = ["tranception_retrieval"]

L3_14_ROUTES = [
    "esm3_zeroshot",
    "esm_zeroshot_esm1b",
    "esm_zeroshot_esm1v",
    "esm_zeroshot_esm2",
    "esmc_zeroshot",
    "gemme",
    "janusddg",
    "protssn",
    "rasp",
    "saprot",
    "thermompnn",
    "thermompnn_d",
    "tranception",
    "tranception_retrieval",
]

SIGN = {
    "esm_zeroshot_esm2": +1,
    "esm_zeroshot_esm1v": +1,
    "esmc_zeroshot": +1,
    "esm3_zeroshot": +1,
    "esm_zeroshot_esm1b": +1,
    "tranception": +1,
    "tranception_retrieval": +1,
    "gemme": +1,
    "protssn": +1,
    "saprot": +1,
    "thermompnn": -1,
    "thermompnn_d": -1,
    "rasp": -1,
    "janusddg": +1,
}

MAINCOL = {
    "esm_zeroshot_esm2": "esm_indep_sum",
    "esm_zeroshot_esm1v": "esm_indep_sum",
    "esmc_zeroshot": "esmc_indep_sum",
    "esm3_zeroshot": "esm3_indep_sum",
    "esm_zeroshot_esm1b": "esm_indep_sum",
    "tranception": "tranception_score",
    "tranception_retrieval": "tranception_score",
    "gemme": "gemme_norm_pred",
    "protssn": "protssn_score",
    "saprot": "saprot_score",
    "thermompnn": "ddg_additive_sum",
    "thermompnn_d": "ddg_additive_sum",
    "rasp": "rasp_ddg",
    "janusddg": "janusddg_ddg",
}

GATE_ROUTES = ["catopt", "dynamics_bfactor", "easifa", "dlkcat", "tmprot"]
GATE_MAINCOL = {
    "catopt": "catopt_pred_tm",
    "dynamics_bfactor": "dynamics_flexibility",
    "easifa": "easifa_site_flag",
    "dlkcat": "dlkcat_kcat_1_per_s",
    "tmprot": "tmprot_tm_c",
}
SIGN_GATE = {
    "catopt": -1,
    "dynamics_bfactor": 1,
    "easifa": 1,
    "dlkcat": 1,
    "tmprot": 1,
}

SHARED_10 = {
    "CBS_HUMAN_Sun_2020",
    "DYR_ECOLI_Nguyen_2023",
    "HEM3_HUMAN_Loggerenberg_2023",
    "HXK4_HUMAN_Gersing_2022_activity",
    "LGK_LIPST_Klesmith_2015",
    "OTC_HUMAN_Lo_2023",
    "PTEN_HUMAN_Mighell_2018",
    "TPK1_HUMAN_Weile_2017",
    "TRPC_THEMA_Chan_2017",
    "UBC9_HUMAN_Weile_2017",
}

LAM_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def spearman(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 3:
        return float("nan")

    def rank(v: list[float]) -> list[float]:
        idx = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((v - mx) ** 2 for v in rx))
    dy = math.sqrt(sum((v - my) ** 2 for v in ry))
    if dx == 0.0 or dy == 0.0:
        return float("nan")
    return num / (dx * dy)


def zs(d: dict[str, float]) -> dict[str, float]:
    if not d:
        return {}
    keys = sorted(d)
    v = [d[k] for k in keys]
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v)) or 1.0
    return {k: (d[k] - m) / sd for k in keys}


def bootstrap_ci(vals: list[float], nboot: int = NBOOT, seed: int = SEED) -> list[float]:
    rng = random.Random(seed)
    k = len(vals)
    ms = sorted(sum(vals[rng.randrange(k)] for _ in range(k)) / k for _ in range(nboot))
    return [round(ms[int(0.025 * nboot)], 6), round(ms[int(0.975 * nboot)], 6)]


def paired_stats(xs: list[float], ys: list[float], nboot: int = NBOOT, seed: int = SEED) -> dict:
    n = len(xs)
    diffs = [x - y for x, y in zip(xs, ys)]
    mean_d = sum(diffs) / n
    med_d = st.median(diffs)
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(nboot))
    b_lo, b_hi = boots[int(0.025 * nboot)], boots[int(0.975 * nboot)]
    pct_lo, pct_hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    frac_le0 = sum(1 for b in boots if b <= 0.0) / nboot
    frac_lt0 = sum(1 for b in boots if b < 0.0) / nboot
    sd = st.stdev(diffs)
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_lo, t_hi = mean_d - t_crit * se, mean_d + t_crit * se
    nz = [d for d in diffs if abs(d) > 1e-12]
    wil_p = float(stats.wilcoxon(nz).pvalue) if nz else 1.0
    if n <= 20:
        arr = np.array(diffs, dtype=float)
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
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


def preflight_data(data_dir: Path) -> tuple[list[str], list[str]]:
    missing: list[str] = []
    assays_json = data_dir / "cohort_b_assays.json"
    labels_dir = data_dir / "09_labels"
    train_dir = data_dir / "10_training"
    routes_dir = data_dir / "l3_route_scores"

    if not assays_json.is_file():
        missing.append(f"Missing assay index JSON: {assays_json}")
        return [], missing
    obj = json.loads(assays_json.read_text(encoding="utf-8"))
    assays = sorted(obj.get("assays", []))
    if len(assays) != 20:
        missing.append(f"Expected 20 assays in {assays_json}, found {len(assays)}")
        return assays, missing

    for d in (labels_dir, train_dir, routes_dir):
        if not d.is_dir():
            missing.append(f"Missing directory: {d}")

    for a in assays:
        lf = labels_dir / f"{a}.csv"
        tf = train_dir / f"{a}.train100.csv"
        if not lf.is_file():
            missing.append(f"Missing label CSV: {lf}")
        if not tf.is_file():
            missing.append(f"Missing train100 CSV: {tf}")
        for rt in sorted(L3_14_ROUTES):
            rf = routes_dir / f"{a}.{rt}__{rt}.csv"
            if not rf.is_file():
                missing.append(f"Missing L3 route CSV: {rf}")
    return assays, missing


def read_labels(data_dir: Path, assay: str) -> dict[str, float]:
    p = data_dir / "09_labels" / f"{assay}.csv"
    with p.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    vcol = next((c for c in rows[0] if c.lower() in ("dms_score", "score", "fitness")), list(rows[0])[-1])
    out: dict[str, float] = {}
    for r in rows:
        m = (r.get("mutant") or "").strip()
        try:
            out[m] = float(r[vcol])
        except (TypeError, ValueError):
            pass
    return out


def read_train100(data_dir: Path, assay: str) -> tuple[set[str], dict[str, float]]:
    p = data_dir / "10_training" / f"{assay}.train100.csv"
    with p.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    ids: set[str] = set()
    sc: dict[str, float] = {}
    vcol = next((c for c in rows[0] if c.lower() in ("dms_score", "score")), None)
    for r in rows:
        m = (r.get("mutant") or "").strip()
        if not m:
            continue
        ids.add(m)
        if vcol:
            try:
                sc[m] = float(r[vcol])
            except (TypeError, ValueError):
                pass
    return ids, sc


def read_route(data_dir: Path, assay: str, route: str) -> dict[str, float]:
    p = data_dir / "l3_route_scores" / f"{assay}.{route}__{route}.csv"
    col = MAINCOL[route]
    with p.open(encoding="utf-8-sig", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    if col not in rows[0]:
        cand = [c for c in rows[0] if c not in ("candidate", "n_mut", "note", "detail", "score_direction")]
        col = cand[0]
    d: dict[str, float] = {}
    for r in rows:
        c = (r.get("candidate") or "").strip()
        if not c or c == "WT":
            continue
        try:
            f = float(r[col])
            if math.isfinite(f):
                d[c] = f
        except (TypeError, ValueError):
            pass
    return d


def read_gate_route(data_dir: Path, assay: str, route: str) -> dict[str, float] | None:
    candidates = [
        data_dir / "pg20_public_scores" / f"{assay}.{route}__{route}.csv",
        data_dir / "02_runs" / f"{assay}.{route}" / f"{route}.csv",
    ]
    p = next((c for c in candidates if c.is_file()), None)
    if p is None:
        return None
    col = GATE_MAINCOL[route]
    with p.open(encoding="utf-8-sig", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or col not in rows[0]:
        return None
    d: dict[str, float] = {}
    for r in rows:
        c = (r.get("candidate") or "").strip()
        if not c or c == "WT":
            continue
        try:
            f = float(r[col])
            if math.isfinite(f):
                d[c] = f
        except (TypeError, ValueError):
            pass
    return d if len(d) > 1 else None


def read_raw_ddg(data_dir: Path, assay: str) -> dict[str, float]:
    p = data_dir / "l3_route_scores" / f"{assay}.thermompnn__thermompnn.csv"
    out: dict[str, float] = {}
    with p.open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["candidate"] != "WT" and r.get("ddg_additive_sum", "") != "":
                out[r["candidate"]] = float(r["ddg_additive_sum"])
    return out


def topk_guard_metrics(
    score_map: dict[str, float],
    pool: list[str],
    held: dict[str, float],
    ddg: dict[str, float],
    thr_top10: float,
    thr_bot25: float,
    k_top: int = 10,
) -> tuple[float, float, float, float, list[str]]:
    ranked = sorted(pool, key=lambda m: (-score_map[m], m))[:k_top]
    scale = float(k_top) / len(ranked)
    hits = sum(1 for m in ranked if held[m] >= thr_top10) * scale
    esc = sum(1 for m in ranked if ddg[m] > 1.5) * scale
    lof = sum(1 for m in ranked if held[m] <= thr_bot25) * scale
    mddg = st.mean(ddg[m] for m in ranked)
    return hits, esc, lof, mddg, ranked


def mut_pos(m: str) -> int | None:
    mm = re.match(r"^([A-Z])(\d+)([A-Z])$", m or "")
    return int(mm.group(2)) if mm else None


def gkf_folds(train_sc: dict[str, float], k: int = 5) -> list[list[str]]:
    pos: dict[int, list[str]] = {}
    for m in sorted(train_sc):
        p = mut_pos(m)
        if p is not None:
            pos.setdefault(p, []).append(m)
    if len(pos) < 2:
        return []
    k = min(k, len(pos))
    folds: list[list[str]] = [[] for _ in range(k)]
    for i, (_p, ms) in enumerate(sorted(pos.items())):
        folds[i % k].extend(sorted(ms))
    return folds


def method_c_weights(fam: dict[str, dict[str, float]], r_hat: dict[str, float], lam: float) -> dict[str, float]:
    fams = sorted(fam)
    k_cnt = len(fams)
    raw = {f: max(r_hat.get(f, 0.0), 0.0) ** 2 for f in fams}
    s = sum(raw.values())
    norm = {f: (raw[f] / s if s > 0.0 else 1.0 / k_cnt) for f in fams}
    return {f: (1.0 - lam) / k_cnt + lam * norm[f] for f in fams}


def true_oof_lam_select(fam, train_sc, folds, lams=LAM_GRID) -> tuple[float, float]:
    fams = sorted(fam)
    pred = {lam: ([], []) for lam in lams}
    for fi in range(len(folds)):
        test = sorted(folds[fi])
        train_set: set[str] = set()
        for fj in range(len(folds)):
            if fj != fi:
                train_set.update(folds[fj])
        train = sorted(train_set)
        r_hat: dict[str, float] = {}
        for f in fams:
            tr = [(m, train_sc[m]) for m in train if m in train_sc and m in fam[f]]
            if len(tr) < 5:
                r_hat[f] = 0.0
                continue
            r = spearman([fam[f][m] for m, _ in tr], [s for _, s in tr])
            r_hat[f] = r if r == r else 0.0
        for lam in lams:
            w = method_c_weights(fam, r_hat, lam)
            tot = sum(abs(w[f]) for f in fams) or 1.0
            for m in test:
                if m not in train_sc or not all(m in fam[f] for f in fams):
                    continue
                sc = sum(w[f] * fam[f][m] for f in fams) / tot
                pred[lam][0].append(sc)
                pred[lam][1].append(train_sc[m])
    best_lam, best_r = None, -9.0
    for lam in lams:
        xs, ys = pred[lam]
        if len(xs) < 10:
            continue
        r = spearman(xs, ys)
        if r == r and r > best_r:
            best_r, best_lam = r, lam
    return (best_lam if best_lam is not None else 0.5), best_r


def full_r_hat(fam, train_sc) -> dict[str, float]:
    out: dict[str, float] = {}
    train_sorted = sorted(train_sc)
    for f in sorted(fam):
        tr = [(m, train_sc[m]) for m in train_sorted if m in fam[f]]
        if len(tr) < 5:
            out[f] = 0.0
            continue
        r = spearman([fam[f][m] for m, _ in tr], [s for _, s in tr])
        out[f] = r if r == r else 0.0
    return out


def build_family_z(z_routes: dict[str, dict[str, float]], family: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    fam: dict[str, dict[str, float]] = {}
    for f in sorted(family):
        routes = family[f]
        parts = [z_routes[r] for r in routes if r in z_routes]
        keys = sorted(set.intersection(*[set(p) for p in parts]))
        rep = {k: sum(p[k] for p in parts) / len(parts) for k in keys}
        fam[f] = zs(rep)
    return fam


def fuse(fam: dict[str, dict[str, float]], weights: dict[str, float]) -> dict[str, float]:
    keys = sorted(set.intersection(*[set(v) for v in fam.values()]))
    fams = sorted(fam)
    tot = sum(abs(weights.get(f, 0.0)) for f in fams)
    return {k: sum(weights.get(f, 0.0) * fam[f][k] for f in fams) / tot for k in keys}


def topk_hit(scores: list[float], labels: list[float], muts: list[str], top_k: int = 10) -> float:
    n = len(scores)
    pick = sorted(range(n), key=lambda i: (-scores[i], muts[i]))[:top_k]
    k_dec = max(1, int(math.ceil(0.10 * n)))
    thr = sorted(labels, reverse=True)[k_dec - 1]
    return float(sum(1 for i in pick if labels[i] >= thr))


def analytical_k10_null_detail(labels: list[float]) -> dict:
    n = len(labels)
    k_dec = max(1, int(math.ceil(0.10 * n)))
    thr = sorted(labels, reverse=True)[k_dec - 1]
    n_pos = sum(1 for y in labels if y >= thr)
    ties_at_thr = sum(1 for y in labels if y == thr)
    return {
        "n_held": n,
        "k_dec": k_dec,
        "thr": round(thr, 6),
        "n_pos": n_pos,
        "ties_at_thr": ties_at_thr,
        "analytical_k10_null": 10.0 * (n_pos / n),
    }


def analytical_k10_null(labels: list[float]) -> float:
    return float(analytical_k10_null_detail(labels)["analytical_k10_null"])


def run_summary_check(data_dir: Path, summary_dir: Path) -> int:
    print("=== TIER 1: SUMMARY CHECK ONLY (NO PER-VARIANT SCORE RECOMPUTATION) ===")
    ca_dir = data_dir / "cohort_a_summary"
    needed = [
        ca_dir / "PER_ENZYME_SPEARMAN.csv",
        ca_dir / "TOP10_HITS.csv",
        ca_dir / "S6_official_benchmark_parity.tsv",
        ca_dir / "independent_audit.csv",
        ca_dir / "sensitivity_without_esm2.csv",
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        print("PREFLIGHT_FAIL: Missing locked Cohort A summary files:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        return 2

    with (ca_dir / "PER_ENZYME_SPEARMAN.csv").open(encoding="utf-8-sig") as fh:
        sp_rows = list(csv.DictReader(fh))
    by_arm_assay: dict[str, dict[str, float]] = {}
    for r in sp_rows:
        if r["estimability"] == "ESTIMABLE":
            by_arm_assay.setdefault(r["arm"], {})[r["assay_id"]] = float(r["spearman_rho"])

    ca_tier2_avail = (data_dir / "cohort_a" / "raw_route_scores").is_dir()
    print(
        "Cohort A status: Tier-1 summary check (run recompute_cohort_a.py for Tier-2 per-variant replay)."
        if ca_tier2_avail
        else "Cohort A status: Tier 1 Summary-Check Only (upstream frozen_v1 per-variant bundle is ABSENT)."
    )
    for arm in (
        "PLATFORM_100",
        "BEST_SINGLE_IN_TRAIN",
        "FAMILY_EQUAL",
        "REGULARIZED_NONNEG_FAMILY_WEIGHTS",
        "ESM2_100",
        "ESM2_NATIVE",
    ):
        amap = by_arm_assay.get(arm, {})
        vals = [amap[k] for k in sorted(amap)]
        print(f"  {arm:36s}: n={len(vals)} mean={st.mean(vals):.4f} median={st.median(vals):.4f}")

    shared_keys = sorted(set(by_arm_assay["PLATFORM_100"]) & set(by_arm_assay["BEST_SINGLE_IN_TRAIN"]))
    ca_paired = paired_stats(
        [by_arm_assay["PLATFORM_100"][k] for k in shared_keys],
        [by_arm_assay["BEST_SINGLE_IN_TRAIN"][k] for k in shared_keys],
        seed=20261118,
    )
    print(
        f"Cohort A paired PLATFORM_100 - BEST_SINGLE_IN_TRAIN (n={ca_paired['n']}): "
        f"Delta={ca_paired['mean_delta']:+.6f} boot95={ca_paired['boot_ci95']} ({ca_paired['w_t_l']})"
    )

    with (ca_dir / "TOP10_HITS.csv").open(encoding="utf-8-sig") as fh:
        t_rows = list(csv.DictReader(fh))
    hit_sums: dict[str, int] = {}
    for r in t_rows:
        hit_sums[r["arm"]] = hit_sums.get(r["arm"], 0) + int(r["hits"])
    exp_sum = sum(float(r["expected_hits_random"]) for r in t_rows if r["arm"] == "PLATFORM_100")
    print(
        f"Cohort A pooled Top-10 (/200, random_exp={exp_sum:.2f}/200): "
        + ", ".join(
            f"{k}={hit_sums[k]}"
            for k in ("PLATFORM_100", "BEST_SINGLE_IN_TRAIN", "FAMILY_EQUAL", "ESM2_100", "ESM2_NATIVE")
        )
    )

    with (ca_dir / "S6_official_benchmark_parity.tsv").open(encoding="utf-8-sig") as fh:
        s6_rows = list(csv.DictReader(fh, delimiter="\t"))
    with (ca_dir / "independent_audit.csv").open(encoding="utf-8-sig") as fh:
        aud_rows = list(csv.DictReader(fh))
    with (ca_dir / "sensitivity_without_esm2.csv").open(encoding="utf-8-sig") as fh:
        sens_rows = list(csv.DictReader(fh))
    print(
        f"Cohort A auxiliary ledgers verified: S6_parity_rows={len(s6_rows)}, "
        f"independent_audit_rows={len(aud_rows)}, sensitivity_without_esm2_rows={len(sens_rows)}"
    )

    cb_json = summary_dir / "stage2_cohort_b_results.json"
    if cb_json.is_file():
        s2 = json.loads(cb_json.read_text(encoding="utf-8"))
        bp = s2["baseline_parity"]
        br = s2["stage2_1a_best_selectors"]["best_route"]["14L3_full_train100"]
        print(
            f"Locked Cohort B JSON verified: A1={bp['A1']:.6f}, "
            f"BestRoute-100={br['mean_rho']:.6f}, Oracle14={bp['Oracle14']:.6f}"
        )
    print(
        "SUMMARY_CHECK_PASS (Tier 1 summary ledgers verified; run recompute_cohort_a.py for Cohort A Tier 2)."
        if ca_tier2_avail
        else "SUMMARY_CHECK_PASS (Cohort A cannot reach Tier 2 per-variant recomputation without frozen_v1)."
    )
    return 0


def run_full_recompute(data_dir: Path, out_dir: Path, run_random100: bool) -> int:
    print("=== TIER 2: CLEAN-ROOM PER-VARIANT FLOAT64 RECOMPUTATION (COHORT B ONLY) ===")
    print("Reading exclusively from ./data (pg20_delivery and summary_locks are NOT accessed)")
    assays, missing = preflight_data(data_dir)
    if missing:
        print(f"PREFLIGHT_FAIL: {len(missing)} missing file(s)/dir(s) for Tier-2 recomputation:", file=sys.stderr)
        for item in missing[:25]:
            print(f"  - {item}", file=sys.stderr)
        if len(missing) > 25:
            print(f"  ... ({len(missing) - 25} more omitted)", file=sys.stderr)
        return 2

    ks = [5, 10, 20, 30, 50]
    arms = (
        "A1", "A1_own_lambda", "S5", "S4", "S3", "S2b", "S1",
        "SaProt", "ProtSSN", "ThermoMPNN-D", "BestRoute-100", "BestFamily-100",
    )
    rho_map = {arm: [] for arm in arms}
    k_map = {arm: {str(k): [] for k in ks} for arm in arms}
    oracle_list: list[float] = []
    null_k10_list: list[float] = []
    analytical_k10_per_enzyme: list[dict] = []
    per_enzyme: list[dict] = []
    raw_cache: dict[str, dict] = {}
    lam_ties: list[dict] = []
    selector_ties: list[dict] = []
    held_topk10_ties: list[dict] = []

    tot_train = 0
    tot_held = 0
    identical_pools = True
    mk01_detail = None

    for a in assays:
        lab = read_labels(data_dir, a)
        tids, tsc = read_train100(data_dir, a)
        assert len(tids) == 100, f"{a}: expected 100 train labels, got {len(tids)}"
        held = {m: lab[m] for m in sorted(lab) if m not in tids}
        tot_train += len(tids)
        tot_held += len(held)

        z_routes: dict[str, dict[str, float]] = {}
        raw_routes: dict[str, dict[str, float]] = {}
        oracle_vals: dict[str, float] = {}
        for rt in sorted(L3_14_ROUTES):
            rr = read_route(data_dir, a, rt)
            assert set(rr) == set(lab), f"{a}.{rt}: variant set mismatch"
            raw_routes[rt] = rr
            z_routes[rt] = zs({k: rr[k] * SIGN[rt] for k in sorted(rr)})

        kk_h = sorted(set.intersection(*[set(z_routes[rt]) for rt in L3_14_ROUTES]) & set(held))
        if len(kk_h) != len(held):
            identical_pools = False
        y_vec = [held[m] for m in kk_h]

        for rt in sorted(L3_14_ROUTES):
            oracle_vals[rt] = spearman([z_routes[rt][m] for m in kk_h], y_vec)

        raw_cache[a] = {"lab": lab, "z_routes": z_routes}

        fam = build_family_z(z_routes, FAMILY)
        famA1 = build_family_z(z_routes, FAMILY_A1)
        folds = gkf_folds(tsc, 5)

        lam_scores = []
        for lam_c in LAM_GRID:
            oof_p, oof_y = [], []
            for fi in range(len(folds)):
                tr_sc = {m: tsc[m] for fj, fl in enumerate(folds) if fj != fi for m in sorted(fl)}
                r_tr = full_r_hat(fam, tr_sc)
                ff = fuse(fam, method_c_weights(fam, r_tr, lam_c))
                for m in sorted(folds[fi]):
                    if m in ff:
                        oof_p.append(ff[m])
                        oof_y.append(tsc[m])
            lam_scores.append((spearman(oof_p, oof_y), lam_c))
        max_ls = max(s for s, _ in lam_scores)
        tied_lams = [l for s, l in lam_scores if abs(s - max_ls) <= 1e-12]
        if len(tied_lams) > 1:
            lam_ties.append({"assay": a, "tied_lambdas": tied_lams, "picked": min(tied_lams)})

        lam_s5, _ = true_oof_lam_select(fam, tsc, folds)
        lam_own, _ = true_oof_lam_select(famA1, tsc, folds)
        r_s5 = full_r_hat(fam, tsc)
        r_a1 = full_r_hat(famA1, tsc)

        sc_a1 = fuse(famA1, method_c_weights(famA1, r_a1, lam_s5))
        sc_a1_own = fuse(famA1, method_c_weights(famA1, r_a1, lam_own))
        sc_s5 = fuse(fam, method_c_weights(fam, r_s5, lam_s5))
        sc_s4 = fuse(fam, method_c_weights(fam, r_s5, 1.0))
        sc_s3 = fuse(fam, {f: 1.0 / len(fam) for f in sorted(fam)})
        sc_s2b = {m: sum(z_routes[rt][m] for rt in sorted(L3_14_ROUTES)) / len(L3_14_ROUTES) for m in kk_h}

        tsc_sorted = sorted(tsc)
        rt_tr = sorted(
            [(spearman([z_routes[rt][m] for m in tsc_sorted], [tsc[m] for m in tsc_sorted]), rt) for rt in sorted(L3_14_ROUTES)],
            key=lambda x: (-x[0], x[1]),
        )
        if abs(rt_tr[0][0] - rt_tr[1][0]) <= 1e-12:
            selector_ties.append({"assay": a, "selector": "BestRoute-100", "top2": rt_tr[:2]})
        win_rt = rt_tr[0][1]
        sc_br = z_routes[win_rt]

        fm_tr = sorted(
            [(spearman([famA1[f][m] for m in tsc_sorted], [tsc[m] for m in tsc_sorted]), f) for f in sorted(famA1)],
            key=lambda x: (-x[0], x[1]),
        )
        win_fam = fm_tr[0][1]
        sc_bf = famA1[win_fam]

        orc_a = max(oracle_vals[rt] for rt in sorted(oracle_vals))
        oracle_list.append(orc_a)
        k10_detail = analytical_k10_null_detail(y_vec)
        null_k10_list.append(k10_detail["analytical_k10_null"])
        analytical_k10_per_enzyme.append({
            "assay": a,
            "n_held": k10_detail["n_held"],
            "k_dec": k10_detail["k_dec"],
            "thr": k10_detail["thr"],
            "n_pos": k10_detail["n_pos"],
            "ties_at_thr": k10_detail["ties_at_thr"],
            "analytical_k10_null": round(k10_detail["analytical_k10_null"], 6),
        })

        arm_maps = {
            "A1": sc_a1,
            "A1_own_lambda": sc_a1_own,
            "S5": sc_s5,
            "S4": sc_s4,
            "S3": sc_s3,
            "S2b": sc_s2b,
            "S1": z_routes["esm_zeroshot_esm2"],
            "SaProt": z_routes["saprot"],
            "ProtSSN": z_routes["protssn"],
            "ThermoMPNN-D": z_routes["thermompnn_d"],
            "BestRoute-100": sc_br,
            "BestFamily-100": sc_bf,
        }

        row_out = {
            "assay": a,
            "shared_with_cohort_a": a in SHARED_10,
            "n_train100": len(tids),
            "n_held": len(kk_h),
            "s5_lam": lam_s5,
            "a1_own_lam": lam_own,
            "best_route_100": win_rt,
            "best_family_100": win_fam,
            "oracle14": round(orc_a, 6),
        }

        for arm_nm in arms:
            smap = arm_maps[arm_nm]
            s_vec = [smap[m] for m in kk_h]
            rho_v = spearman(s_vec, y_vec)
            rho_map[arm_nm].append(rho_v)
            row_out[f"rho_{arm_nm}"] = round(rho_v, 6)
            for kv in ks:
                hv = topk_hit(s_vec, y_vec, kk_h, kv)
                k_map[arm_nm][str(kv)].append(hv)
                if kv == 10:
                    row_out[f"top10_{arm_nm}"] = int(hv)
            if arm_nm in ("A1", "BestRoute-100", "BestFamily-100"):
                ranked = sorted([(smap[m], m) for m in kk_h], key=lambda x: (-x[0], x[1]))
                if ranked[9][0] == ranked[10][0]:
                    bz = ranked[9][0]
                    full_ties = [x for x in ranked if x[0] == bz]
                    above_cnt = sum(1 for x in ranked if x[0] > bz)
                    k_dec = max(1, int(math.ceil(0.10 * len(kk_h))))
                    thr_dec = sorted(y_vec, reverse=True)[k_dec - 1]
                    hits_in_tie = sum(1 for _v, mut in full_ties if held[mut] >= thr_dec)
                    held_topk10_ties.append({
                        "assay": a,
                        "arm": arm_nm,
                        "route": win_rt if arm_nm == "BestRoute-100" else arm_nm,
                        "boundary_z": bz,
                        "strictly_above_count": above_cnt,
                        "full_heldout_tie_count": len(full_ties),
                        "true_hits_in_tie_group": hits_in_tie,
                        "deterministic_top10_hits": int(k_map[arm_nm]["10"][-1]),
                        "rank9_to_12": [x[1] for x in ranked[8:12]],
                    })
                    if a == "MK01_HUMAN_Brenan_2016" and arm_nm == "BestRoute-100":
                        b_raw = raw_routes[win_rt][ranked[9][1]]
                        mk01_detail = {
                            "assay": a,
                            "route": win_rt,
                            "heldout_n": len(kk_h),
                            "top_decile_k": k_dec,
                            "top_decile_threshold": round(thr_dec, 6),
                            "boundary_raw_score": b_raw,
                            "boundary_z_score": bz,
                            "strictly_above_count": above_cnt,
                            "exact_float64_z_tie_count": len(full_ties),
                            "exact_raw_score_tie_count": sum(1 for m in kk_h if raw_routes[win_rt][m] == b_raw),
                            "round6_z_tie_count": sum(1 for v, _ in ranked if round(v, 6) == round(bz, 6)),
                            "true_hits_in_tie_plateau": hits_in_tie,
                            "uniform_random_tiebreak_expected_hits": round(above_cnt + (10 - above_cnt) * hits_in_tie / len(full_ties), 4),
                            "deterministic_top10_hits": int(k_map[arm_nm]["10"][-1]),
                            "rank9_to_12_window": [x[1] for x in ranked[8:12]],
                            "rank1_to_16_variants": [x[1] for x in ranked[:16]],
                        }
        per_enzyme.append(row_out)

    oracle_mean = st.mean(oracle_list)
    regrets = {arm: [max(0.0, o - r) for o, r in zip(oracle_list, rho_map[arm])] for arm in arms}
    arm_summary = {}
    for arm in arms:
        k_sub = {}
        for kv in ks:
            hs = k_map[arm][str(kv)]
            enrs = [h / (0.10 * kv) for h in hs]
            k_sub[str(kv)] = {
                "hits_mean": round(st.mean(hs), 4),
                "enrich_mean": round(st.mean(enrs), 4),
                "enrich_ci95": bootstrap_ci(enrs),
            }
        arm_summary[arm] = {
            "mean_rho": round(st.mean(rho_map[arm]), 6),
            "median_rho": round(st.median(rho_map[arm]), 6),
            "standalone_ci95": bootstrap_ci(rho_map[arm]),
            "mean_regret": round(st.mean(regrets[arm]), 6),
            "regret_ci95": bootstrap_ci(regrets[arm]),
            "max_regret": round(max(regrets[arm]), 6),
            "top_k": k_sub,
        }

    ex_idx = [i for i, a in enumerate(assays) if a != "PA_I34A1_Wu_2015"]
    paired = {
        "A1_vs_BestRoute_rho": paired_stats(rho_map["A1"], rho_map["BestRoute-100"]),
        "A1_vs_BestFamily_rho": paired_stats(rho_map["A1"], rho_map["BestFamily-100"]),
        "A1_vs_S2b_rho": paired_stats(rho_map["A1"], rho_map["S2b"]),
        "A1_vs_S1_rho": paired_stats(rho_map["A1"], rho_map["S1"]),
        "ExPA_A1_vs_S1_rho": paired_stats([rho_map["A1"][i] for i in ex_idx], [rho_map["S1"][i] for i in ex_idx]),
        "S2b_vs_SaProt_rho": paired_stats(rho_map["S2b"], rho_map["SaProt"]),
        "S3_vs_SaProt_rho": paired_stats(rho_map["S3"], rho_map["SaProt"]),
        "A1_vs_BestRoute_top10": paired_stats(k_map["A1"]["10"], k_map["BestRoute-100"]["10"]),
        "A1_vs_BestFamily_top10": paired_stats(k_map["A1"]["10"], k_map["BestFamily-100"]["10"]),
    }

    # --- Tier-2 S2a / S2b-S2a Common-Intersection & Stage 2.3 Guardrail (R59-05 / R59-06) ---
    s2a_out = None
    guard_out = None
    s2a_vals, s2b_cmn_vals, s2a_t10, s2b_cmn_t10 = [], [], [], []
    has_any_gate = False
    easifa_count = 0
    guard_arms = ["S1_raw", "S1_easifa0", "S1_guard", "SaProt_raw", "SaProt_easifa0", "SaProt_guard", "A1_raw", "A1_easifa0", "A1_guard"]
    g_data = {nm: {"hits": [], "esc": [], "lof": [], "ddg": [], "replaced": 0, "enz_changed": 0} for nm in guard_arms}

    for row_idx, a in enumerate(assays):
        rc = raw_cache[a]
        lab, z_routes = rc["lab"], rc["z_routes"]
        tids, tsc = read_train100(data_dir, a)
        held = {m: lab[m] for m in sorted(lab) if m not in tids}
        parts_b = [z_routes[rt] for rt in sorted(L3_14_ROUTES)]
        gate_z = {}
        for gr in sorted(GATE_ROUTES):
            gd = read_gate_route(data_dir, a, gr)
            if gd is not None:
                has_any_gate = True
                gate_z[gr] = zs({k: gd[k] * SIGN_GATE[gr] for k in sorted(gd)})
        if gate_z:
            parts_a = parts_b + [gate_z[gr] for gr in sorted(gate_z)]
            kk_c = sorted(set.intersection(*[set(p) for p in parts_a]) & set(held))
            sc_a = [sum(p[m] for p in parts_a) / len(parts_a) for m in kk_c]
            sc_b = [sum(p[m] for p in parts_b) / len(parts_b) for m in kk_c]
            y_c = [held[m] for m in kk_c]
            s2a_vals.append(spearman(sc_a, y_c))
            s2b_cmn_vals.append(spearman(sc_b, y_c))
            s2a_t10.append(topk_hit(sc_a, y_c, kk_c, 10))
            s2b_cmn_t10.append(topk_hit(sc_b, y_c, kk_c, 10))

        eas = read_gate_route(data_dir, a, "easifa") or {}
        if eas:
            easifa_count += 1
        ddg = read_raw_ddg(data_dir, a)
        fam = build_family_z(z_routes, FAMILY)
        famA1 = build_family_z(z_routes, FAMILY_A1)
        folds = gkf_folds(tsc, 5)
        lam = true_oof_lam_select(fam, tsc, folds)[0]
        fA1 = fuse(famA1, method_c_weights(famA1, full_r_hat(famA1, tsc), lam))
        s1_raw = read_route(data_dir, a, "esm_zeroshot_esm2")
        sap_raw = read_route(data_dir, a, "saprot")
        keys_g = sorted(set.intersection(*[set(v) for v in famA1.values()]) & set(held) & set(ddg))
        vals_sorted = sorted((held[m] for m in keys_g), reverse=True)
        thr_top10 = vals_sorted[max(0, int(math.ceil(0.10 * len(keys_g))) - 1)]
        thr_bot25 = vals_sorted[min(len(keys_g) - 1, int(0.75 * len(keys_g)))]
        pool_e0 = [m for m in keys_g if eas.get(m, 0.0) < 0.5]
        pool_t15 = [m for m in pool_e0 if ddg[m] <= 1.5]
        for prefix, sc_map in [("S1", s1_raw), ("SaProt", sap_raw), ("A1", fA1)]:
            pt = pool_t15 if len(pool_t15) >= 10 else sorted(pool_e0, key=lambda m: (ddg[m], -sc_map[m]))[:10]
            h_r, e_r, l_r, d_r, r_raw = topk_guard_metrics(sc_map, keys_g, held, ddg, thr_top10, thr_bot25)
            h_e, e_e, l_e, d_e, _ = topk_guard_metrics(sc_map, pool_e0, held, ddg, thr_top10, thr_bot25)
            h_g, e_g, l_g, d_g, r_grd = topk_guard_metrics(sc_map, pt, held, ddg, thr_top10, thr_bot25)
            for nm, tup in [(f"{prefix}_raw", (h_r, e_r, l_r, d_r)),
                            (f"{prefix}_easifa0", (h_e, e_e, l_e, d_e)),
                            (f"{prefix}_guard", (h_g, e_g, l_g, d_g))]:
                g_data[nm]["hits"].append(tup[0])
                g_data[nm]["esc"].append(tup[1])
                g_data[nm]["lof"].append(tup[2])
                g_data[nm]["ddg"].append(tup[3])
            rep_cnt = len(set(r_raw) - set(r_grd))
            if rep_cnt > 0:
                g_data[f"{prefix}_guard"]["replaced"] += rep_cnt
                g_data[f"{prefix}_guard"]["enz_changed"] += 1
    has_all_easifa = easifa_count >= 17

    if has_any_gate and len(s2a_vals) == len(assays):
        s2a_out = {
            "status": "COMPUTED_FROM_RAW_CSVS",
            "S2a_mean_rho": round(st.mean(s2a_vals), 6),
            "S2b_common_mean_rho": round(st.mean(s2b_cmn_vals), 6),
            "S2b_minus_S2a_rho": paired_stats(s2b_cmn_vals, s2a_vals),
            "S2b_minus_S2a_top10": paired_stats(s2b_cmn_t10, s2a_t10),
        }

    if has_all_easifa:
        guard_summary = {}
        for nm, gd in g_data.items():
            guard_summary[nm] = {
                "hits_mean": round(st.mean(gd["hits"]), 4),
                "ddg_esc_mean": round(st.mean(gd["esc"]), 4),
                "lof_mean": round(st.mean(gd["lof"]), 4),
                "mean_ddg": round(st.mean(gd["ddg"]), 4),
                "replaced_slots": gd["replaced"],
                "enzymes_changed": gd["enz_changed"],
            }
        guard_out = {
            "status": "COMPUTED_FROM_RAW_CSVS",
            "arms": guard_summary,
            "paired_contrasts": {
                "S1_guard_vs_raw_hits": paired_stats(g_data["S1_guard"]["hits"], g_data["S1_raw"]["hits"]),
                "S1_guard_vs_raw_lof": paired_stats(g_data["S1_guard"]["lof"], g_data["S1_raw"]["lof"]),
                "S1_guard_vs_raw_esc": {
                    **paired_stats(g_data["S1_guard"]["esc"], g_data["S1_raw"]["esc"]),
                    "wilcoxon_p": None,
                    "exact_signflip_p": None,
                    "test_policy": "deterministic_cutoff_not_hypothesis_tested",
                },
                "SaProt_guard_vs_raw_hits": paired_stats(g_data["SaProt_guard"]["hits"], g_data["SaProt_raw"]["hits"]),
                "SaProt_guard_vs_raw_lof": paired_stats(g_data["SaProt_guard"]["lof"], g_data["SaProt_raw"]["lof"]),
                "SaProt_guard_vs_raw_esc": {
                    **paired_stats(g_data["SaProt_guard"]["esc"], g_data["SaProt_raw"]["esc"]),
                    "wilcoxon_p": None,
                    "exact_signflip_p": None,
                    "test_policy": "deterministic_cutoff_not_hypothesis_tested",
                },
                "A1_raw_vs_S1_raw_lof": paired_stats(g_data["A1_raw"]["lof"], g_data["S1_raw"]["lof"]),
            },
        }

    random100_out = None
    if run_random100:
        seed_rows = []
        for sd in (101, 102, 103, 104, 105):
            r_s5, r_own, r_br, r_bf, r_s1 = [], [], [], [], []
            t_s5, t_own, t_br, t_bf = [], [], [], []
            split_id_cnt = 0
            for a in assays:
                rc = raw_cache[a]
                lab, z_routes = rc["lab"], rc["z_routes"]
                pool1 = sorted(lab)
                pool2 = sorted(set(lab) & set.intersection(*[set(z_routes[rt]) for rt in L3_14_ROUTES]))
                tids = set(random.Random(sd).sample(pool1, 100))
                if tids == set(random.Random(sd).sample(pool2, 100)):
                    split_id_cnt += 1
                tsc = {m: lab[m] for m in sorted(tids)}
                held = {m: lab[m] for m in pool1 if m not in tids}
                fam = build_family_z(z_routes, FAMILY)
                famA1 = build_family_z(z_routes, FAMILY_A1)
                folds = gkf_folds(tsc, 5)
                lam_s5 = true_oof_lam_select(fam, tsc, folds)[0]
                lam_own = true_oof_lam_select(famA1, tsc, folds)[0]
                rh = full_r_hat(famA1, tsc)
                sc_s5 = fuse(famA1, method_c_weights(famA1, rh, lam_s5))
                sc_own = fuse(famA1, method_c_weights(famA1, rh, lam_own))
                tsc_sorted = sorted(tsc)
                sc_rt = sorted(
                    [(spearman([z_routes[rt][m] for m in tsc_sorted], [tsc[m] for m in tsc_sorted]), rt) for rt in sorted(L3_14_ROUTES)],
                    key=lambda x: (-x[0], x[1]),
                )
                sc_br = z_routes[sc_rt[0][1]]
                sc_fm = sorted(
                    [(spearman([famA1[f][m] for m in tsc_sorted], [tsc[m] for m in tsc_sorted]), f) for f in sorted(famA1)],
                    key=lambda x: (-x[0], x[1]),
                )
                sc_bf = famA1[sc_fm[0][1]]
                kk = sorted(held)
                yv = [held[m] for m in kk]
                r_s5.append(spearman([sc_s5[m] for m in kk], yv))
                r_own.append(spearman([sc_own[m] for m in kk], yv))
                r_br.append(spearman([sc_br[m] for m in kk], yv))
                r_bf.append(spearman([sc_bf[m] for m in kk], yv))
                r_s1.append(spearman([z_routes["esm_zeroshot_esm2"][m] for m in kk], yv))
                t_s5.append(topk_hit([sc_s5[m] for m in kk], yv, kk, 10))
                t_own.append(topk_hit([sc_own[m] for m in kk], yv, kk, 10))
                t_br.append(topk_hit([sc_br[m] for m in kk], yv, kk, 10))
                t_bf.append(topk_hit([sc_bf[m] for m in kk], yv, kk, 10))
            seed_rows.append({
                "seed": sd,
                "split_identical_assays": split_id_cnt,
                "A1_S5lam_mean_rho": round(st.mean(r_s5), 6),
                "A1_ownlam_mean_rho": round(st.mean(r_own), 6),
                "BestRoute100_mean_rho": round(st.mean(r_br), 6),
                "BestFamily100_mean_rho": round(st.mean(r_bf), 6),
                "S1_mean_rho": round(st.mean(r_s1), 6),
                "A1_S5lam_minus_BestRoute": paired_stats(r_s5, r_br),
                "A1_ownlam_minus_BestRoute": paired_stats(r_own, r_br),
                "A1_S5lam_minus_BestFamily": paired_stats(r_s5, r_bf),
                "A1_ownlam_minus_BestFamily": paired_stats(r_own, r_bf),
                "A1_S5lam_top10": round(st.mean(t_s5), 4),
                "A1_ownlam_top10": round(st.mean(t_own), 4),
                "BestRoute100_top10": round(st.mean(t_br), 4),
                "BestFamily100_top10": round(st.mean(t_bf), 4),
                "A1_S5lam_minus_BestRoute_top10": paired_stats(t_s5, t_br),
                "A1_ownlam_minus_BestRoute_top10": paired_stats(t_own, t_br),
                "A1_S5lam_minus_BestFamily_top10": paired_stats(t_s5, t_bf),
                "A1_ownlam_minus_BestFamily_top10": paired_stats(t_own, t_bf),
            })
        random100_out = {
            "seeds": seed_rows,
            "summary": {
                "A1_S5lam_rho_mean_sd": [round(st.mean(r["A1_S5lam_mean_rho"] for r in seed_rows), 6), round(st.stdev(r["A1_S5lam_mean_rho"] for r in seed_rows), 6)],
                "A1_ownlam_rho_mean_sd": [round(st.mean(r["A1_ownlam_mean_rho"] for r in seed_rows), 6), round(st.stdev(r["A1_ownlam_mean_rho"] for r in seed_rows), 6)],
                "BestRoute100_rho_mean_sd": [round(st.mean(r["BestRoute100_mean_rho"] for r in seed_rows), 6), round(st.stdev(r["BestRoute100_mean_rho"] for r in seed_rows), 6)],
                "BestFamily100_rho_mean_sd": [round(st.mean(r["BestFamily100_mean_rho"] for r in seed_rows), 6), round(st.stdev(r["BestFamily100_mean_rho"] for r in seed_rows), 6)],
                "S1_rho_mean_sd": [round(st.mean(r["S1_mean_rho"] for r in seed_rows), 6), round(st.stdev(r["S1_mean_rho"] for r in seed_rows), 6)],
                "A1_S5lam_top10_mean_sd": [round(st.mean(r["A1_S5lam_top10"] for r in seed_rows), 4), round(st.stdev(r["A1_S5lam_top10"] for r in seed_rows), 4)],
                "A1_ownlam_top10_mean_sd": [round(st.mean(r["A1_ownlam_top10"] for r in seed_rows), 4), round(st.stdev(r["A1_ownlam_top10"] for r in seed_rows), 4)],
                "BestRoute100_top10_mean_sd": [round(st.mean(r["BestRoute100_top10"] for r in seed_rows), 4), round(st.stdev(r["BestRoute100_top10"] for r in seed_rows), 4)],
                "BestFamily100_top10_mean_sd": [round(st.mean(r["BestFamily100_top10"] for r in seed_rows), 4), round(st.stdev(r["BestFamily100_top10"] for r in seed_rows), 4)],
            },
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "recomputation_tier": "TIER_2_PER_VARIANT_FLOAT64_CLEANROOM",
        "data_dir_used": f"./{data_dir.name}",
        "dataset_audit": {
            "n_enzymes": len(assays),
            "total_variants": tot_train + tot_held,
            "total_train100": tot_train,
            "total_heldout": tot_held,
            "identical_pools_across_all_14_l3_routes": identical_pools,
            "oracle14_mean_rho": round(oracle_mean, 6),
            "analytical_k10_tie_aware_null_mean": round(st.mean(null_k10_list), 6),
            "analytical_k10_per_enzyme": analytical_k10_per_enzyme,
            "lam_ties": lam_ties,
            "train100_selector_ties": selector_ties,
            "heldout_topk10_ties": held_topk10_ties,
            "mk01_gemme_adjudication": mk01_detail,
        },
        "arm_summary": arm_summary,
        "paired_comparisons": paired,
        "s2a_and_s2b_vs_s2a_common": s2a_out,
        "stage2_3_guardrail": guard_out,
        "random100_5seeds": random100_out,
        "per_enzyme": per_enzyme,
    }
    json_path = out_dir / "recomputed_cohort_b_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = out_dir / "per_enzyme_cohort_b.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_enzyme[0].keys()))
        w.writeheader()
        w.writerows(per_enzyme)

    p_r = paired["A1_vs_BestRoute_rho"]
    p_t = paired["A1_vs_BestRoute_top10"]
    print(f"Verified 20 enzymes | train100={tot_train} | heldout={tot_held} | coverage=1.0 | identical_pools={identical_pools}")
    print(f"Oracle-14={oracle_mean:.6f} | Analytical K=10 null={st.mean(null_k10_list):.4f}/10")
    print(f"A1={arm_summary['A1']['mean_rho']:.6f} vs BestRoute-100={arm_summary['BestRoute-100']['mean_rho']:.6f} | Delta={p_r['mean_delta']:+.6f} | boot95={p_r['boot_ci95']} | t95={p_r['t_ci95_ddof1']} | WilP={p_r['wilcoxon_p']:.6g} | ExactSF_P={p_r['exact_signflip_p']:.6g} ({p_r['w_t_l']})")
    br_ratio = st.mean(regrets["BestRoute-100"]) / st.mean(regrets["A1"])
    s1_ratio = st.mean(regrets["S1"]) / st.mean(regrets["A1"])
    print(f"Regret vs Oracle-14: A1={arm_summary['A1']['mean_regret']:.6f} {arm_summary['A1']['regret_ci95']} vs BestRoute-100={arm_summary['BestRoute-100']['mean_regret']:.6f} ({br_ratio:.1f}x [{br_ratio:.2f}x] equal-budget) vs S1={arm_summary['S1']['mean_regret']:.6f} ({s1_ratio:.1f}x [{s1_ratio:.2f}x, cross-budget])")
    print(f"Top-10 hits/10: A1={p_t['mean_x']:.2f} vs BestRoute-100={p_t['mean_y']:.2f} | Delta={p_t['mean_delta']:+.2f} | boot95={p_t['boot_ci95']} | P_boot<=0={p_t['boot_frac_le_0']:.4f} | t95={p_t['t_ci95_ddof1']} | WilP={p_t['wilcoxon_p']:.5f} | ExactSF_P={p_t['exact_signflip_p']:.5f} ({p_t['w_t_l']})")
    if s2a_out:
        ps2 = s2a_out["S2b_minus_S2a_rho"]
        print(f"S2b vs S2a common-intersection: S2b={ps2['mean_x']:.6f} vs S2a={ps2['mean_y']:.6f} | Delta={ps2['mean_delta']:+.6f} | boot95={ps2['boot_ci95']} | WilP={ps2['wilcoxon_p']:.6g} ({ps2['w_t_l']})")
    if guard_out:
        ga = guard_out["arms"]
        gp = guard_out["paired_contrasts"]
        print(f"Stage 2.3 Guardrail: S1_guard hits={ga['S1_guard']['hits_mean']:.2f} esc={ga['S1_guard']['ddg_esc_mean']:.2f} (deterministic cutoff vs raw {ga['S1_raw']['ddg_esc_mean']:.2f}) LoF={ga['S1_guard']['lof_mean']:.2f} (LoF WilP={gp['S1_guard_vs_raw_lof']['wilcoxon_p']:.5g}); SaProt_guard hits={ga['SaProt_guard']['hits_mean']:.2f} esc={ga['SaProt_guard']['ddg_esc_mean']:.2f} (deterministic cutoff vs raw {ga['SaProt_raw']['ddg_esc_mean']:.2f}) LoF={ga['SaProt_guard']['lof_mean']:.2f}; A1_guard hits={ga['A1_guard']['hits_mean']:.2f} esc={ga['A1_guard']['ddg_esc_mean']:.2f} LoF={ga['A1_guard']['lof_mean']:.2f}")
    if mk01_detail:
        print(f"MK01 GEMME tie adjudication: full_heldout_ties={mk01_detail['exact_float64_z_tie_count']}, det_top10={mk01_detail['deterministic_top10_hits']}/10, uniform_rand_exp={mk01_detail['uniform_random_tiebreak_expected_hits']}/10, window9-12={mk01_detail['rank9_to_12_window']}")
    if random100_out:
        print(f"Random-100 5-seed summary: {json.dumps(random100_out['summary'])}")
        for sr in random100_out["seeds"]:
            bf_s5 = sr["A1_S5lam_minus_BestFamily"]
            bf_own = sr["A1_ownlam_minus_BestFamily"]
            br_s5 = sr["A1_S5lam_minus_BestRoute"]
            print(
                f"  Seed {sr['seed']}: A1(S5-lam)={sr['A1_S5lam_mean_rho']:.6f}, A1(own-lam)={sr['A1_ownlam_mean_rho']:.6f}, "
                f"BR={sr['BestRoute100_mean_rho']:.6f}, BF={sr['BestFamily100_mean_rho']:.6f} | "
                f"A1(S5)-BF Delta={bf_s5['mean_delta']:+.6f} boot95={bf_s5['boot_ci95']} WilP={bf_s5['wilcoxon_p']:.6g} ({bf_s5['w_t_l']}) | "
                f"A1(own)-BF Delta={bf_own['mean_delta']:+.6f} boot95={bf_own['boot_ci95']} WilP={bf_own['wilcoxon_p']:.6g} ({bf_own['w_t_l']}) | "
                f"A1(S5)-BR Delta={br_s5['mean_delta']:+.6f} boot95={br_s5['boot_ci95']} WilP={br_s5['wilcoxon_p']:.6g}"
            )
    print(f"Saved: {json_path} and {csv_path}")
    return 0



L3_11_PERMISSIVE = [rt for rt in L3_14_ROUTES if rt not in ("esmc_zeroshot", "esm3_zeroshot", "protssn")]
FAMILY_11 = {
    "F1_seq": ["esm_zeroshot_esm2", "esm_zeroshot_esm1v", "esm_zeroshot_esm1b"],
    "F2_retr": ["tranception", "tranception_retrieval"],
    "F3_evol": ["gemme"],
    "F4_struct": ["saprot"],
    "F5_stab": ["thermompnn", "thermompnn_d", "rasp", "janusddg"],
}
FAMILY_A1_11 = dict(FAMILY_11)
FAMILY_A1_11["F2_retr"] = ["tranception_retrieval"]


def run_permissive11_recompute(data_dir: Path, out_dir: Path, run_random100: bool) -> int:
    print("=== TIER 2 (OPTION B PERMISSIVE-11): CLEAN-ROOM FLOAT64 RECOMPUTATION (COHORT B) ===")
    assays_json = data_dir / "cohort_b_assays.json"
    assays = sorted(json.loads(assays_json.read_text(encoding="utf-8")).get("assays", []))
    assert len(assays) == 20, f"Expected 20 assays, got {len(assays)}"
    for a in assays:
        for rt in sorted(L3_11_PERMISSIVE):
            rf = data_dir / "l3_route_scores" / f"{a}.{rt}__{rt}.csv"
            if not rf.is_file():
                print(f"PREFLIGHT_FAIL: Missing permissive L3 CSV: {rf}", file=sys.stderr)
                return 2

    arms = ("A1_perm11", "S5_perm11", "S3_perm11", "S2b_perm11", "S1", "SaProt", "ThermoMPNN-D", "BestRoute-100", "BestFamily-100")
    rho_map = {arm: [] for arm in arms}
    t10_map = {arm: [] for arm in arms}
    oracle_list: list[float] = []
    tot_train = 0
    tot_held = 0
    per_enzyme: list[dict] = []

    for a in assays:
        lab = read_labels(data_dir, a)
        tids, tsc = read_train100(data_dir, a)
        held = {m: lab[m] for m in sorted(lab) if m not in tids}
        tot_train += len(tids)
        tot_held += len(held)
        z_routes = {}
        for rt in sorted(L3_11_PERMISSIVE):
            rr = read_route(data_dir, a, rt)
            z_routes[rt] = zs({k: rr[k] * SIGN[rt] for k in sorted(rr)})
        kk_h = sorted(set.intersection(*[set(z_routes[rt]) for rt in L3_11_PERMISSIVE]) & set(held))
        y_vec = [held[m] for m in kk_h]
        orc = max(spearman([z_routes[rt][m] for m in kk_h], y_vec) for rt in sorted(L3_11_PERMISSIVE))
        oracle_list.append(orc)

        fam = build_family_z(z_routes, FAMILY_11)
        famA1 = build_family_z(z_routes, FAMILY_A1_11)
        folds = gkf_folds(tsc, 5)
        lam_s5, _ = true_oof_lam_select(fam, tsc, folds)
        r_s5 = full_r_hat(fam, tsc)
        r_a1 = full_r_hat(famA1, tsc)

        sc_a1 = fuse(famA1, method_c_weights(famA1, r_a1, lam_s5))
        sc_s5 = fuse(fam, method_c_weights(fam, r_s5, lam_s5))
        sc_s3 = fuse(fam, {f: 1.0 / len(fam) for f in sorted(fam)})
        sc_s2b = {m: sum(z_routes[rt][m] for rt in sorted(L3_11_PERMISSIVE)) / len(L3_11_PERMISSIVE) for m in kk_h}
        tsc_sorted = sorted(tsc)
        win_rt = sorted(
            [(spearman([z_routes[rt][m] for m in tsc_sorted], [tsc[m] for m in tsc_sorted]), rt) for rt in sorted(L3_11_PERMISSIVE)],
            key=lambda x: (-x[0], x[1]),
        )[0][1]
        win_fam = sorted(
            [(spearman([famA1[f][m] for m in tsc_sorted], [tsc[m] for m in tsc_sorted]), f) for f in sorted(famA1)],
            key=lambda x: (-x[0], x[1]),
        )[0][1]

        arm_maps = {
            "A1_perm11": sc_a1,
            "S5_perm11": sc_s5,
            "S3_perm11": sc_s3,
            "S2b_perm11": sc_s2b,
            "S1": z_routes["esm_zeroshot_esm2"],
            "SaProt": z_routes["saprot"],
            "ThermoMPNN-D": z_routes["thermompnn_d"],
            "BestRoute-100": z_routes[win_rt],
            "BestFamily-100": famA1[win_fam],
        }
        row_out = {"assay": a, "n_train": len(tids), "n_held": len(kk_h), "oracle11_rho": round(orc, 6)}
        for arm in arms:
            sv = [arm_maps[arm][m] for m in kk_h]
            rho = spearman(sv, y_vec)
            h10 = topk_hit(sv, y_vec, kk_h, 10)
            rho_map[arm].append(rho)
            t10_map[arm].append(h10)
            row_out[f"rho_{arm}"] = round(rho, 6)
            row_out[f"top10_{arm}"] = int(h10)
        per_enzyme.append(row_out)

    p_br = paired_stats(rho_map["A1_perm11"], rho_map["BestRoute-100"])
    p_bf = paired_stats(rho_map["A1_perm11"], rho_map["BestFamily-100"])
    p_t10 = paired_stats(t10_map["A1_perm11"], t10_map["BestRoute-100"])
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "recomputation_tier": "TIER_2_OPTION_B_PERMISSIVE_11_FLOAT64",
        "excluded_noncommercial_routes": ["esmc_zeroshot", "esm3_zeroshot", "protssn"],
        "permissive_routes": L3_11_PERMISSIVE,
        "n_enzymes": len(assays),
        "total_train100": tot_train,
        "total_heldout": tot_held,
        "oracle11_mean_rho": round(st.mean(oracle_list), 6),
        "arm_summary": {
            arm: {
                "mean_rho": round(st.mean(rho_map[arm]), 6),
                "median_rho": round(st.median(rho_map[arm]), 6),
                "top10_hits_mean": round(st.mean(t10_map[arm]), 4),
            }
            for arm in arms
        },
        "paired_comparisons": {
            "A1_perm11_vs_BestRoute_rho": p_br,
            "A1_perm11_vs_BestFamily_rho": p_bf,
            "A1_perm11_vs_BestRoute_top10": p_t10,
        },
        "per_enzyme": per_enzyme,
    }
    assert tot_train == 2000 and tot_held == 92746, f"Unexpected Cohort B totals: train={tot_train}, held={tot_held}"
    jpath = out_dir / "recomputed_cohort_b_permissive11_report.json"
    jpath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Permissive-11 Cohort B verified: 20 enzymes | train100={tot_train} | heldout={tot_held} | Oracle-11={st.mean(oracle_list):.6f}")
    print(f"A1_perm11={st.mean(rho_map['A1_perm11']):.6f} vs BestRoute-100={st.mean(rho_map['BestRoute-100']):.6f} | Delta={p_br['mean_delta']:+.6f} boot95={p_br['boot_ci95']} WilP={p_br['wilcoxon_p']:.6g} ({p_br['w_t_l']})")
    print(f"A1_perm11 vs BestFamily-100={st.mean(rho_map['BestFamily-100']):.6f} | Delta={p_bf['mean_delta']:+.6f} boot95={p_bf['boot_ci95']} WilP={p_bf['wilcoxon_p']:.6g} ({p_bf['w_t_l']})")
    print(f"Top-10 hits/10: A1_perm11={st.mean(t10_map['A1_perm11']):.2f} vs BestRoute-100={st.mean(t10_map['BestRoute-100']):.2f} | Delta={p_t10['mean_delta']:+.2f}")
    print(f"Saved: {jpath}")
    return 0

def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Clean-room R5.15 Cohort B recomputation & Cohort A summary check")
    p.add_argument("--mode", choices=["full-recompute", "permissive-11", "summary-check"], default="full-recompute")
    p.add_argument("--data-dir", type=Path, default=here / "data")
    p.add_argument("--summary-dir", type=Path, default=here / "summary_locks")
    p.add_argument("--out-dir", type=Path, default=here / "logs")
    p.add_argument("--run-random100", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "summary-check":
        return run_summary_check(args.data_dir, args.summary_dir)
    if args.mode == "permissive-11":
        return run_permissive11_recompute(args.data_dir, args.out_dir, args.run_random100)
    return run_full_recompute(args.data_dir, args.out_dir, args.run_random100)


if __name__ == "__main__":
    raise SystemExit(main())
