#!/usr/bin/env python3
"""Self-contained evaluation core for Cohort B zero-leakage variant ranking.

Reads PG20_RUNTIME and PG20_IN from environment variables (defaulting to ./data)
or runtime configuration overrides, and implements deterministic sorted-key
model groupings, prior sign multipliers, five-fold position-grouped inner CV
for shrinkage selection, full-train100 family-correlation refit, and
deterministic Top-K hit evaluation.
"""

from __future__ import annotations

import csv
import math
import os
import random
import re

RUN = os.environ.get("PG20_RUNTIME", os.path.join(".", "data"))
IN = os.environ.get("PG20_IN", os.path.join(".", "data"))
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

KINETICS = {
    "dlkcat": "dlkcat_kcat_1_per_s",
    "catapro": "pred_log10_kcat_Km",
    "mckcat_local": "mckcat_local_log10kcat_max",
}

GATE_ROUTES = ["catopt", "dynamics_bfactor", "easifa", "dlkcat", "tmprot"]
GATE_MAINCOL = {
    "catopt": "catopt_pred_tm",
    "dynamics_bfactor": "dynamics_flexibility",
    "easifa": "easifa_site_flag",
    "dlkcat": "dlkcat_kcat_1_per_s",
    "tmprot": "tmprot_tm_c",
}
for _k in sorted(GATE_MAINCOL):
    MAINCOL.setdefault(_k, GATE_MAINCOL[_k])

SIGN_GATE = {
    "catopt": -1,
    "dynamics_bfactor": 1,
    "easifa": 1,
    "dlkcat": 1,
    "tmprot": 1,
}


def set_paths(pg20_runtime: str | None = None, pg20_in: str | None = None) -> None:
    global RUN, IN
    if pg20_runtime is not None:
        RUN = str(pg20_runtime)
    if pg20_in is not None:
        IN = str(pg20_in)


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


def bootstrap_ci(vals: list[float], n: int = NBOOT, seed: int = SEED):
    if len(vals) < 3:
        return None, None
    rng = random.Random(seed)
    k = len(vals)
    ms = sorted(sum(vals[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def _resolve_route_path(assay: str, route: str) -> str | None:
    p1 = os.path.join(RUN, "02_runs", f"{assay}.{route}", f"{route}.csv")
    if os.path.isfile(p1):
        return p1
    p2 = os.path.join(RUN, "l3_route_scores", f"{assay}.{route}__{route}.csv")
    if os.path.isfile(p2):
        return p2
    p3 = os.path.join(RUN, "pg20_public_scores", f"{assay}.{route}__{route}.csv")
    if os.path.isfile(p3):
        return p3
    return None


def read_route(assay: str, route: str):
    p = _resolve_route_path(assay, route)
    if p is None:
        return None
    col = MAINCOL.get(route)
    with open(p, encoding="utf-8-sig", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    if col is None or col not in rows[0]:
        cand = [c for c in rows[0] if c not in ("candidate", "n_mut", "note", "detail", "score_direction")]
        if not cand:
            return None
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
    return d if len(d) > 1 else None


def read_labels(assay: str) -> dict[str, float]:
    p = os.path.join(IN, "09_labels", f"{assay}.csv")
    with open(p, encoding="utf-8-sig") as fh:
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


def read_train100(assay: str):
    p = os.path.join(IN, "10_training", f"{assay}.train100.csv")
    if not os.path.isfile(p):
        return set(), {}
    with open(p, encoding="utf-8-sig") as fh:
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


def mut_pos(m: str):
    mm = re.match(r"^([A-Z])(\d+)([A-Z])$", m or "")
    return int(mm.group(2)) if mm else None


def build_family_z(assay: str, family=None):
    family = family or FAMILY
    fam: dict[str, dict[str, float]] = {}
    for f in sorted(family):
        routes = family[f]
        parts = []
        for r in routes:
            d = read_route(assay, r)
            if d is None:
                continue
            parts.append(zs({k: d[k] * SIGN.get(r, 1) for k in sorted(d)}))
        if not parts:
            continue
        keys = sorted(set.intersection(*[set(p) for p in parts]))
        if keys:
            rep = {k: sum(p[k] for p in parts) / len(parts) for k in keys}
            fam[f] = zs(rep)
    return fam


def fuse(fam: dict[str, dict[str, float]], weights: dict[str, float]) -> dict[str, float]:
    if not fam:
        return {}
    keys = sorted(set.intersection(*[set(v) for v in fam.values()]))
    if not keys:
        return {}
    fams = sorted(fam)
    tot = sum(abs(weights.get(f, 0.0)) for f in fams)
    if tot <= 0.0:
        return {}
    return {k: sum(weights.get(f, 0.0) * fam[f][k] for f in fams) / tot for k in keys}


def method_c_weights(fam: dict[str, dict[str, float]], r_hat: dict[str, float], lam: float) -> dict[str, float]:
    fams = sorted(fam)
    k_cnt = len(fams)
    raw = {f: max(r_hat.get(f, 0.0), 0.0) ** 2 for f in fams}
    s = sum(raw.values())
    norm = {f: (raw[f] / s if s > 0.0 else 1.0 / k_cnt) for f in fams}
    return {f: (1.0 - lam) / k_cnt + lam * norm[f] for f in fams}


def gkf_folds(train_sc: dict[str, float], k: int = 5):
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


def true_oof_lam_select(fam, train_sc, folds, lams=(0.0, 0.25, 0.5, 0.75, 1.0)):
    fams = sorted(fam)
    pred = {lam: ([], []) for lam in lams}
    for fi in range(len(folds)):
        test = sorted(folds[fi])
        train: set[str] = set()
        for fj in range(len(folds)):
            if fj != fi:
                train.update(folds[fj])
        train_sorted = sorted(train)
        r_hat: dict[str, float] = {}
        for f in fams:
            tr = [(m, train_sc[m]) for m in train_sorted if m in train_sc and m in fam[f]]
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


def top10_hit(scores: list[float], labels: list[float], muts=None, top_k: int = 10) -> float:
    n = len(scores)
    if n < top_k:
        return float("nan")

    def _key(i: int):
        name = muts[i] if muts is not None and i < len(muts) else str(i)
        return (-scores[i], name)

    pick = sorted(range(n), key=_key)[:top_k]
    k = max(1, int(math.ceil(0.10 * n)))
    thr = sorted(labels, reverse=True)[k - 1]
    return float(sum(1 for i in pick if labels[i] >= thr))


def eval_assay(assay: str, family=None, want_ablation: bool = False):
    family = family or FAMILY
    lab = read_labels(assay)
    tids, tsc = read_train100(assay)
    fam = build_family_z(assay, family)
    if not fam:
        return None
    held = {m: lab[m] for m in sorted(lab) if m not in tids}
    keys = sorted(set.intersection(*[set(v) for v in fam.values()]) & set(held))
    if len(keys) < 10:
        return None

    out = {"assay": assay, "n_held": len(keys)}

    esm2 = read_route(assay, "esm_zeroshot_esm2")
    if esm2:
        kk = sorted(set(esm2) & set(held))
        if len(kk) >= 10:
            out["S1"] = spearman([esm2[m] for m in kk], [held[m] for m in kk])
            out["S1_top10"] = top10_hit([esm2[m] for m in kk], [held[m] for m in kk], kk)
        else:
            out["S1"] = float("nan")
            out["S1_top10"] = float("nan")
        out["esm2"] = out["S1"]
    else:
        out["S1"] = out["esm2"] = float("nan")
        out["S1_top10"] = float("nan")

    fit_routes = [r for rs in FAMILY.values() for r in rs]
    gate_routes = [r for r in GATE_ROUTES if read_route(assay, r) is not None]

    parts_a = []
    for r in fit_routes + gate_routes:
        d = read_route(assay, r)
        if d is not None:
            parts_a.append(zs({k: d[k] * SIGN.get(r, SIGN_GATE.get(r, 1)) for k in sorted(d)}))
    if parts_a:
        kk = sorted(set.intersection(*[set(p) for p in parts_a]) & set(held))
        if len(kk) >= 10:
            f2a = [sum(p[m] for p in parts_a) / len(parts_a) for m in kk]
            out["S2a"] = spearman(f2a, [held[m] for m in kk])
            out["S2a_top10"] = top10_hit(f2a, [held[m] for m in kk], kk)
        else:
            out["S2a"] = float("nan")
            out["S2a_top10"] = float("nan")
    else:
        out["S2a"] = float("nan")
        out["S2a_top10"] = float("nan")

    parts_b = []
    for r in fit_routes:
        d = read_route(assay, r)
        if d is not None:
            parts_b.append(zs({k: d[k] * SIGN.get(r, 1) for k in sorted(d)}))
    if parts_b:
        kk = sorted(set.intersection(*[set(p) for p in parts_b]) & set(held))
        if len(kk) >= 10:
            f2b = [sum(p[m] for p in parts_b) / len(parts_b) for m in kk]
            out["S2b"] = spearman(f2b, [held[m] for m in kk])
            out["S2b_top10"] = top10_hit(f2b, [held[m] for m in kk], kk)
        else:
            out["S2b"] = float("nan")
            out["S2b_top10"] = float("nan")
    else:
        out["S2b"] = float("nan")
        out["S2b_top10"] = float("nan")

    w_eq = {f: 1.0 / len(fam) for f in sorted(fam)}
    f3 = fuse(fam, w_eq)
    kk = sorted(set(f3) & set(held))
    if len(kk) >= 10:
        out["S3"] = spearman([f3[m] for m in kk], [held[m] for m in kk])
        out["S3_top10"] = top10_hit([f3[m] for m in kk], [held[m] for m in kk], kk)
    else:
        out["S3"] = float("nan")
        out["S3_top10"] = float("nan")

    r_full = full_r_hat(fam, tsc)
    w4 = method_c_weights(fam, r_full, 1.0)
    f4 = fuse(fam, w4)
    kk = sorted(set(f4) & set(held))
    if len(kk) >= 10:
        out["S4"] = spearman([f4[m] for m in kk], [held[m] for m in kk])
        out["S4_top10"] = top10_hit([f4[m] for m in kk], [held[m] for m in kk], kk)
    else:
        out["S4"] = float("nan")
        out["S4_top10"] = float("nan")

    folds = gkf_folds(tsc, 5)
    if folds:
        lam, oof_r = true_oof_lam_select(fam, tsc, folds)
    else:
        lam, oof_r = 0.5, float("nan")
    w5 = method_c_weights(fam, r_full, lam)
    f5 = fuse(fam, w5)
    kk = sorted(set(f5) & set(held))
    if len(kk) >= 10:
        out["S5"] = spearman([f5[m] for m in kk], [held[m] for m in kk])
        out["S5_top10"] = top10_hit([f5[m] for m in kk], [held[m] for m in kk], kk)
    else:
        out["S5"] = float("nan")
        out["S5_top10"] = float("nan")
    out["lam"] = lam
    out["oof_r"] = oof_r

    if want_ablation:
        fam_a1 = build_family_z(assay, FAMILY_A1)
        if fam_a1:
            keys_a1 = sorted(set.intersection(*[set(v) for v in fam_a1.values()]) & set(held))
            if len(keys_a1) >= 10:
                r_a1 = full_r_hat(fam_a1, tsc)
                f_a1 = fuse(fam_a1, method_c_weights(fam_a1, r_a1, lam))
                out["A1"] = spearman([f_a1[m] for m in keys_a1], [held[m] for m in keys_a1])
                out["A1_top10"] = top10_hit([f_a1[m] for m in keys_a1], [held[m] for m in keys_a1], keys_a1)
                out["A0"] = out["S5"]
    return out
