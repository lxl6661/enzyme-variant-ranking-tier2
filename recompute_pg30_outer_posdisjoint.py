#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PG30 20-Seed Outer Strict Position-Disjoint vs. Outer Random Learning Curve Sensitivity (v2.2.2)."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
import recompute_all_tier2 as rt2

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA_LIST)}

def build_onehot(muts, pos_arr, pos_map):
    X = np.zeros((len(muts), len(pos_map) + 20), dtype=np.float32)
    for i, (m, p) in enumerate(zip(muts, pos_arr)):
        X[i, pos_map[int(p)]] = 1.0
        mt = m.split(":")[0][-1]
        if mt in AA_IDX:
            X[i, len(pos_map) + AA_IDX[mt]] = 1.0
    return X

def fit_a1_fast(X_tr, y_tr, pos_tr, X_ev):
    folds = rt2.make_pos_folds(pos_tr, 5)
    best_l, best_r = 0.5, -9.0
    if len(folds) >= 2:
        preds = {l: [] for l in rt2.LAM_GRID}
        ys = {l: [] for l in rt2.LAM_GRID}
        for fl in folds:
            m = np.ones(len(y_tr), dtype=bool); m[fl] = False
            if m.sum() < 4:
                continue
            rh = rt2.col_spearmans(X_tr[m], y_tr[m])
            for l in rt2.LAM_GRID:
                w = rt2.method_c_vec(rh, l)
                preds[l].append(X_tr[fl] @ w); ys[l].append(y_tr[fl])
        for l in rt2.LAM_GRID:
            if preds[l]:
                r = rt2.spearman(np.concatenate(preds[l]), np.concatenate(ys[l]))
                if np.isfinite(r) and r > best_r:
                    best_r, best_l = r, l
    w = rt2.method_c_vec(rt2.col_spearmans(X_tr, y_tr), best_l)
    return X_ev @ w

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    out_path = args.out or (root / "out_recomputed" / "pg30_outer_posdisjoint_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pg20_dir, ca_dir = root / "data" / "pg20", root / "data" / "pg30_cohort_a"
    assays20 = sorted(json.loads((pg20_dir / "cohort_b_assays.json").read_text(encoding="utf-8"))["assays"])
    routes_avail = [
        "esm_zeroshot_esm2", "esm_zeroshot_esm1v", "esm_zeroshot_esm1b",
        "tranception", "tranception_retrieval", "gemme", "saprot",
        "thermompnn", "thermompnn_d", "rasp", "janusddg",
    ]
    fams_all = {
        "F1_seq": ["esm_zeroshot_esm2", "esm_zeroshot_esm1v", "esm_zeroshot_esm1b"],
        "F2_retr": ["tranception", "tranception_retrieval"],
        "F3_evol": ["gemme"], "F4_struct": ["saprot"],
        "F5_stab": ["thermompnn", "thermompnn_d", "rasp", "janusddg"],
    }
    fams_a1 = dict(fams_all); fams_a1["F2_retr"] = ["tranception_retrieval"]
    te_cl, tr_cl = {}, {}
    for fn, dst in [("TEST_LABELS_RESTRICTED.csv", te_cl), ("TRAIN_LABELS_N100.csv", tr_cl)]:
        with (ca_dir / fn).open("r", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                dst.setdefault(r["assay_id"], {})[r["mutation"]] = float(r["DMS_score"])
    cache = []
    for cohort, alist in [("PG20", assays20), ("EXT10", sorted(rt2.CA_TAG.keys()))]:
        for assay in alist:
            if cohort == "PG20":
                lab = {r["mutant"].strip(): float(r["DMS_score"]) for r in csv.DictReader((pg20_dir / "09_labels" / f"{assay}.csv").open("r", encoding="utf-8-sig"))}
                tr_map = {r["mutant"].strip(): float(r["DMS_score"]) for r in csv.DictReader((pg20_dir / "10_training" / f"{assay}.train100.csv").open("r", encoding="utf-8-sig"))}
                raw = {rt: rt2.read_csv_score_map(pg20_dir / "l3_route_scores" / f"{assay}.{rt}__{rt}.csv", rt2.MAINCOL.get(rt)) for rt in routes_avail}
            else:
                lab, tr_map = te_cl[assay], tr_cl[assay]
                tag = rt2.CA_TAG[assay]
                raw = {}
                for rt in routes_avail:
                    d1 = rt2.read_csv_score_map(ca_dir / "raw_route_scores" / f"{tag}.{rt}.csv", rt2.MAINCOL.get(rt))
                    raw[rt] = d1 if len(d1) > 1 else rt2.read_csv_score_map(ca_dir / "ext10_runs" / f"{assay}.{rt}.csv", rt2.MAINCOL.get(rt))
            allkeys = sorted(set(lab) | set(tr_map))
            idx = {m: i for i, m in enumerate(allkeys)}; n = len(allkeys)
            y = np.array([lab[m] if m in lab else tr_map[m] for m in allkeys], dtype=np.float64)
            pos = np.array([rt2.parse_mut_pos(m) for m in allkeys], dtype=np.int64)
            z_routes = {}
            for rt in routes_avail:
                d = raw[rt]; ks = [m for m in allkeys if m in d]
                arr = np.full(n, np.nan, dtype=np.float64)
                if ks:
                    arr[[idx[m] for m in ks]] = rt2.zscore(rt2.SIGN[rt] * np.array([d[m] for m in ks], dtype=np.float64))
                z_routes[rt] = arr
            fdef = fams_a1 if cohort == "PG20" else fams_all
            cols = []
            for fn in sorted(fdef):
                rs = [r for r in fdef[fn] if np.isfinite(z_routes[r]).sum() > n * 0.5]
                M = np.vstack([z_routes[r] for r in rs])
                ok = np.all(np.isfinite(M), axis=0)
                arr = np.full(n, np.nan, dtype=np.float64)
                if ok.sum() > 0:
                    arr[ok] = rt2.zscore(M[:, ok].mean(axis=0))
                cols.append(arr)
            X_f5 = np.column_stack(cols)
            ok_all = np.all(np.isfinite(X_f5), axis=1)
            avail_s2b = [z_routes[r] for r in routes_avail if np.all(np.isfinite(z_routes[r][ok_all]))]
            s2b = rt2.zscore(np.vstack(avail_s2b).mean(axis=0))
            cache.append({"assay": assay, "muts": [allkeys[i] for i in np.where(ok_all)[0]], "y": y[ok_all], "pos": pos[ok_all], "X_f5": X_f5[ok_all], "s2b": s2b[ok_all]})
    res = {}
    for mode in ["outer_random", "outer_pos_disjoint"]:
        res[mode] = {}
        for N in (10, 20, 30, 50, 100, 200):
            pe = {"S2b": [], "A1": [], "OrdRidge": [], "AugRidge": []}
            for ed in cache:
                y, pos, Xf, s2b, muts = ed["y"], ed["pos"], ed["X_f5"], ed["s2b"], ed["muts"]
                up = np.unique(pos); pmap = {int(p): i for i, p in enumerate(up)}
                Xoh = build_onehot(muts, pos, pmap)
                ss = {k: [] for k in pe}
                for sd in range(20):
                    rng = np.random.default_rng(1000 * sd + N)
                    if mode == "outer_random":
                        perm = rng.permutation(len(y)); tr, ev = perm[:N], perm[N:]
                    else:
                        sp = rng.permutation(up); ch = []; cnt = 0
                        for p in sp:
                            c = int((pos == p).sum())
                            if cnt + c >= len(y) - 20: break
                            ch.append(p); cnt += c
                            if cnt >= N: break
                        tp = np.where(np.isin(pos, ch))[0]; ev = np.where(~np.isin(pos, ch))[0]
                        if len(tp) < N or len(ev) < 20: continue
                        tr = rng.choice(tp, size=N, replace=False)
                    ss["S2b"].append(rt2.spearman(s2b[ev], y[ev]))
                    ss["A1"].append(rt2.spearman(fit_a1_fast(Xf[tr], y[tr], pos[tr], Xf[ev]), y[ev]))
                    ss["OrdRidge"].append(rt2.spearman(Ridge(alpha=10.0).fit(Xf[tr], y[tr]).predict(Xf[ev]), y[ev]))
                    ss["AugRidge"].append(rt2.spearman(Ridge(alpha=10.0).fit(np.column_stack([s2b[tr], Xoh[tr]]), y[tr]).predict(np.column_stack([s2b[ev], Xoh[ev]])), y[ev]))
                if ss["A1"]:
                    for k in pe: pe[k].append(float(np.nanmean(ss[k])))
            wins = sum(1 for a, b in zip(pe["A1"], pe["AugRidge"]) if a > b)
            res[mode][str(N)] = {
                "n_enz": len(pe["A1"]),
                "S2b": round(float(np.mean(pe["S2b"])), 4), "A1": round(float(np.mean(pe["A1"])), 4),
                "OrdRidge": round(float(np.mean(pe["OrdRidge"])), 4), "AugRidge": round(float(np.mean(pe["AugRidge"])), 4),
                "A1_minus_AugRidge": round(float(np.mean(pe["A1"]) - np.mean(pe["AugRidge"])), 4),
                "A1_vs_AugRidge_wins": f"{wins}/{len(pe['A1'])}",
            }
            print(f"[{mode:18s}] N={N:3d}: {res[mode][str(N)]}")
    out_path.write_text(json.dumps({"package_version": "v2.2.2", "pg30_learning_curves": res}, indent=2), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
