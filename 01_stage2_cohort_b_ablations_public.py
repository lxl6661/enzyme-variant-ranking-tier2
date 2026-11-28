#!/usr/bin/env python3
"""Stage 2.1 - 2.3 Reproducible Cohort B Ablations (R5.15 Public Package).

Strictly read-only with respect to ./data (or --data-dir / --pg20-in / --pg20-runtime).
Supports zero-env-var execution out of the box and eliminates PYTHONHASHSEED
sensitivity via deterministic sorted key traversal.
Gracefully skips Guardrail (Stage 2.3) and S2a gate checks if optional gated
CSVs (e.g., 17 easifa CSVs or catopt) are omitted from the minimal L3 core.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from scipy import stats

SEED = 20261122
NBOOT = 10000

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

L3_14_ROUTES = [
    "esm3_zeroshot", "esm_zeroshot_esm1b", "esm_zeroshot_esm1v", "esm_zeroshot_esm2",
    "esmc_zeroshot", "gemme", "janusddg", "protssn", "rasp", "saprot",
    "thermompnn", "thermompnn_d", "tranception", "tranception_retrieval",
]


def load_s4_module(pg20_runtime: Path, pg20_in: Path):
    local_core = Path(__file__).resolve().parent / "s4_core_public.py"
    spec = importlib.util.spec_from_file_location("s4_core_public", local_core)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.set_paths(str(pg20_runtime), str(pg20_in))
    return mod


def paired_stats(xs: list[float], ys: list[float], nboot: int = NBOOT, seed: int = SEED) -> dict:
    assert len(xs) == len(ys) and len(xs) >= 3
    n = len(xs)
    diffs = [x - y for x, y in zip(xs, ys)]
    mean_d = sum(diffs) / n
    med_d = st.median(diffs)
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(nboot))
    b_lo, b_hi = boots[int(0.025 * nboot)], boots[int(0.975 * nboot)]
    sd = st.stdev(diffs)
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_lo, t_hi = mean_d - t_crit * se, mean_d + t_crit * se
    nz = [d for d in diffs if abs(d) > 1e-12]
    wil_p = float(stats.wilcoxon(nz).pvalue) if nz else 1.0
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
        "t_ci95_ddof1": [round(t_lo, 6), round(t_hi, 6)],
        "wilcoxon_p": wil_p,
        "w_t_l": f"{wins}W/{ties}T/{losses}L" if ties else f"{wins}W/{losses}L",
    }


def boot_mean_ci(vals: list[float], nboot: int = NBOOT, seed: int = SEED) -> tuple[float, list[float]]:
    n = len(vals)
    mu = sum(vals) / n
    rng = random.Random(seed)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(nboot))
    return round(mu, 6), [round(boots[int(0.025 * nboot)], 6), round(boots[int(0.975 * nboot)], 6)]


def rank_z(d: dict[str, float]) -> dict[str, float]:
    """Deterministic pool-internal average rank-z scaling matching Cohort A protocol."""
    keys = sorted(d.keys())
    m = len(keys)
    if m <= 1:
        return {k: 0.0 for k in keys}
    ranks = stats.rankdata([d[k] for k in keys], method="average")
    scaled = (ranks - 1.0) / float(m - 1)
    mu = float(scaled.mean())
    sd = float(scaled.std(ddof=0))
    if sd <= 1e-12:
        return {k: 0.0 for k in keys}
    return {k: float((val - mu) / sd) for k, val in zip(keys, scaled)}


def load_raw_ddg(assay: str, pg20_runtime: Path) -> dict[str, float]:
    candidates = [
        pg20_runtime / "02_runs" / f"{assay}.thermompnn" / "thermompnn.csv",
        pg20_runtime / "l3_route_scores" / f"{assay}.thermompnn__thermompnn.csv",
    ]
    fp = next((p for p in candidates if p.is_file()), candidates[0])
    out = {}
    with fp.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["candidate"] != "WT" and r["ddg_additive_sum"] != "":
                out[r["candidate"]] = float(r["ddg_additive_sum"])
    return out


def load_easifa(assay: str, pg20_runtime: Path) -> dict[str, float]:
    candidates = [
        pg20_runtime / "02_runs" / f"{assay}.easifa" / "easifa.csv",
        pg20_runtime / "l3_route_scores" / f"{assay}.easifa__easifa.csv",
        pg20_runtime / "pg20_public_scores" / f"{assay}.easifa__easifa.csv",
    ]
    fp = next((p for p in candidates if p.is_file()), None)
    if fp is None:
        return {}
    out = {}
    with fp.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["candidate"] != "WT" and r["easifa_site_flag"] != "":
                out[r["candidate"]] = float(r["easifa_site_flag"])
    return out


def topk_metrics(
    score_map: dict[str, float], pool: list[str], held: dict[str, float],
    ddg: dict[str, float], thr_top10: float, thr_bot25: float, K: int = 10,
) -> tuple[float, float, float, float, list[str]]:
    ranked = sorted(pool, key=lambda m: (-score_map[m], m))[:K]
    scale = float(K) / len(ranked)
    hits = sum(1 for m in ranked if held[m] >= thr_top10) * scale
    esc = sum(1 for m in ranked if ddg[m] > 1.5) * scale
    lof = sum(1 for m in ranked if held[m] <= thr_bot25) * scale
    mddg = st.mean(ddg[m] for m in ranked)
    return hits, esc, lof, mddg, ranked


def _load_assays(pg20_in: Path, data_dir: Path) -> list[str]:
    tasks_dir = pg20_in / "01_tasks_filled"
    if tasks_dir.is_dir():
        assays = sorted(p.name.replace(".task.json", "") for p in tasks_dir.iterdir() if p.name.endswith(".task.json"))
        if len(assays) == 20:
            return assays
    assays_json = data_dir / "cohort_b_assays.json"
    if assays_json.is_file():
        obj = json.loads(assays_json.read_text(encoding="utf-8"))
        assays = sorted(obj.get("assays", []))
        if len(assays) == 20:
            return assays
    raise FileNotFoundError(
        f"Missing Cohort B assay index: neither {tasks_dir} nor {assays_json} found."
    )


def main() -> None:
    src_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Cohort B reproducible ablations (R5.15).")
    parser.add_argument("--data-dir", type=Path, default=None, help="Base public data dir (defaults to ./data or PUBLIC_DATA_DIR).")
    parser.add_argument("--pg20-in", type=Path, default=None, help="Staged ProteinGym inputs dir (defaults to --data-dir).")
    parser.add_argument("--pg20-runtime", type=Path, default=None, help="Staged ProteinGym runtime dir (defaults to --data-dir).")
    parser.add_argument("--pg20-delivery", type=Path, default=None, help="Staged delivery TSV dir.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for stage2_cohort_b_results.json.")
    args = parser.parse_args()

    data_dir = args.data_dir or Path(os.environ.get("PUBLIC_DATA_DIR", src_dir / "data"))
    pg20_runtime = args.pg20_runtime or Path(os.environ.get("PG20_RUNTIME", data_dir))
    pg20_in = args.pg20_in or Path(os.environ.get("PG20_IN", data_dir))
    pg20_delivery = args.pg20_delivery or Path(os.environ.get("PG20_DELIVERY", data_dir / "pg20_delivery"))
    if not (pg20_delivery / "PER_ENZYME_SPEARMAN_ALL_ROUTES.tsv").is_file():
        pg20_delivery = data_dir / "pg20_delivery"
    out_dir = args.out_dir or Path(os.environ.get("STAGE2_OUT_DIR", src_dir / "logs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    S4 = load_s4_module(pg20_runtime, pg20_in)
    assays = _load_assays(pg20_in, data_dir)
    assert len(assays) == 20, f"Expected 20 assays, got {len(assays)}"

    all_rt = list(csv.DictReader((pg20_delivery / "PER_ENZYME_SPEARMAN_ALL_ROUTES.tsv").open(encoding="utf-8"), delimiter="\t"))
    rt_map = defaultdict(dict)
    for r in all_rt:
        if r["heldout_test_rho"].strip() not in ("", "nan", "None"):
            rt_map[r["assay"]][r["route"]] = float(r["heldout_test_rho"])

    oracle14 = {a: max(rt_map[a][rt] for rt in sorted(L3_14_ROUTES)) for a in assays}
    oracle14_mean = sum(oracle14[a] for a in assays) / 20.0
    assert abs(oracle14_mean - 0.52126) < 2e-4, f"Oracle14 mismatch: {oracle14_mean}"

    raw_cache = {}
    has_any_gate = False
    easifa_count = 0
    for a in assays:
        lab = S4.read_labels(a)
        tids, tsc = S4.read_train100(a)
        held = {m: lab[m] for m in sorted(lab) if m not in tids}
        routes = {}
        for rt in L3_14_ROUTES + S4.GATE_ROUTES:
            d = S4.read_route(a, rt)
            if d is not None:
                sgn = S4.SIGN.get(rt, S4.SIGN_GATE.get(rt, 1))
                routes[rt] = {k: d[k] * sgn for k in sorted(d)}
                if rt in S4.GATE_ROUTES:
                    has_any_gate = True
        ddg = load_raw_ddg(a, pg20_runtime)
        eas = load_easifa(a, pg20_runtime)
        if eas:
            easifa_count += 1
        raw_cache[a] = {"lab": lab, "tids": tids, "tsc": tsc, "held": held, "routes": routes, "ddg": ddg, "eas": eas}
    has_all_easifa = easifa_count >= 17

    base_res = [S4.eval_assay(a, want_ablation=True) for a in assays]
    b_map = {r["assay"]: r for r in base_res}
    checks = [("A1", 0.5209), ("S5", 0.5189), ("S3", 0.5059), ("S2b", 0.5083), ("S1", 0.4436)]
    if has_any_gate:
        checks.append(("S2a", 0.5016))
    for k, exp in checks:
        got = sum(r[k] for r in base_res) / 20.0
        assert abs(got - exp) < 2e-4, f"Baseline {k} mismatch: got {got}, exp {exp}"
    reg_a1 = [max(0.0, oracle14[a] - b_map[a]["A1"]) for a in assays]
    reg_s1 = [max(0.0, oracle14[a] - b_map[a]["S1"]) for a in assays]
    reg_sap = [max(0.0, oracle14[a] - rt_map[a]["saprot"]) for a in assays]
    assert abs(sum(reg_a1) / 20.0 - 0.0110) < 2e-4
    assert abs(sum(reg_s1) / 20.0 - 0.0777) < 2e-4
    assert abs(sum(reg_sap) / 20.0 - 0.0766) < 2e-4
    s2a_disp = f"{sum(r['S2a'] for r in base_res)/20.0:.4f}" if has_any_gate else "SKIPPED(no_gate_csvs)"
    print(f"0. Baseline parity VERIFIED: S1=0.4436, S2a={s2a_disp}, S2b=0.5083, S3=0.5059, S5=0.5189, A1=0.5209, Oracle14=0.5213")

    results: dict = {
        "baseline_parity": {
            "A1": round(sum(r["A1"] for r in base_res) / 20.0, 6),
            "S5": round(sum(r["S5"] for r in base_res) / 20.0, 6),
            "S3": round(sum(r["S3"] for r in base_res) / 20.0, 6),
            "S2b": round(sum(r["S2b"] for r in base_res) / 20.0, 6),
            "S2a": round(sum(r["S2a"] for r in base_res) / 20.0, 6) if has_any_gate else None,
            "S2a_status": "COMPUTED" if has_any_gate else "SKIPPED_GATED_ROUTES_EXCLUDED",
            "S1": round(sum(r["S1"] for r in base_res) / 20.0, 6),
            "Oracle14": round(oracle14_mean, 6),
            "A1_MeanRegret": round(sum(reg_a1) / 20.0, 6),
            "S1_MeanRegret": round(sum(reg_s1) / 20.0, 6),
            "SaProt_MeanRegret": round(sum(reg_sap) / 20.0, 6),
        }
    }

    best_route_candidates = {}
    cand_modes = ["14L3_full_train100", "14L3_gkf_inner", "13noRetr_full_train100"]
    if has_any_gate:
        cand_modes.append("16all_full_train100")
    for cand_mode in cand_modes:
        rhos, a1s, regs, t10s = [], [], [], []
        for a in assays:
            rc = raw_cache[a]
            tsc, held = rc["tsc"], rc["held"]
            if cand_mode.startswith("14L3"):
                pool_routes = L3_14_ROUTES
            elif cand_mode.startswith("13noRetr"):
                pool_routes = [r for r in L3_14_ROUTES if r != "tranception_retrieval"]
            else:
                pool_routes = [r for r in L3_14_ROUTES + S4.GATE_ROUTES if r in rc["routes"]]
            folds = S4.gkf_folds(tsc, 5)
            scored = []
            for rt in sorted(pool_routes):
                rmap = S4.zs(rc["routes"][rt])
                if "full_train100" in cand_mode:
                    kk_tr = sorted(m for m in tsc if m in rmap)
                    sc_val = S4.spearman([rmap[m] for m in kk_tr], [tsc[m] for m in kk_tr])
                else:
                    f_rs = []
                    for fold in folds:
                        kk_f = sorted(m for m in fold if m in rmap and m in tsc)
                        if len(kk_f) >= 3:
                            fr = S4.spearman([rmap[m] for m in kk_f], [tsc[m] for m in kk_f])
                            if fr == fr:
                                f_rs.append(fr)
                    sc_val = sum(f_rs) / len(f_rs) if f_rs else -9.0
                if sc_val == sc_val:
                    scored.append((sc_val, rt))
            scored.sort(key=lambda x: (-x[0], x[1]))
            win_rt = scored[0][1]
            rmap = S4.zs(rc["routes"][win_rt])
            kk_h = sorted(set(rmap) & set(held))
            rho_h = rt_map[a][win_rt] if win_rt in rt_map[a] else S4.spearman([rmap[m] for m in kk_h], [held[m] for m in kk_h])
            rhos.append(rho_h)
            a1s.append(b_map[a]["A1"])
            regs.append(max(0.0, oracle14[a] - rho_h))
            t10s.append(S4.top10_hit([rmap[m] for m in kk_h], [held[m] for m in kk_h], kk_h))
        ps = paired_stats(a1s, rhos)
        reg_m, reg_ci = boot_mean_ci(regs)
        best_route_candidates[cand_mode] = {
            "mean_rho": round(sum(rhos) / 20.0, 6),
            "median_rho": round(st.median(rhos), 6),
            "a1_minus_cand": ps,
            "matches_cb14": abs(sum(rhos) / 20.0 - 0.4476) <= 2e-4 and abs(ps["mean_delta"] - 0.0733) <= 2e-4,
            "mean_regret": reg_m,
            "regret_ci95": reg_ci,
            "max_regret": round(max(regs), 6),
            "top10_mean": round(sum(t10s) / 20.0, 6),
        }

    best_fam_candidates = {}
    for fam_mode, fdict in [("FAMILY_full_train100", S4.FAMILY), ("FAMILY_A1_full_train100", S4.FAMILY_A1), ("FAMILY_gkf", S4.FAMILY)]:
        rhos, a1s, regs, t10s = [], [], [], []
        for a in assays:
            rc = raw_cache[a]
            tsc, held = rc["tsc"], rc["held"]
            fam = S4.build_family_z(a, fdict)
            folds = S4.gkf_folds(tsc, 5)
            scored = []
            for f in sorted(fam):
                if "full_train100" in fam_mode:
                    kk_tr = sorted(m for m in tsc if m in fam[f])
                    val = S4.spearman([fam[f][m] for m in kk_tr], [tsc[m] for m in kk_tr])
                else:
                    f_rs = []
                    for fold in folds:
                        kk_f = sorted(m for m in fold if m in fam[f] and m in tsc)
                        if len(kk_f) >= 3:
                            fr = S4.spearman([fam[f][m] for m in kk_f], [tsc[m] for m in kk_f])
                            if fr == fr:
                                f_rs.append(fr)
                    val = sum(f_rs) / len(f_rs) if f_rs else -9.0
                if val == val:
                    scored.append((val, f))
            scored.sort(key=lambda x: (-x[0], x[1]))
            win_f = scored[0][1]
            kk_h = sorted(set(fam[win_f]) & set(held))
            rho_h = S4.spearman([fam[win_f][m] for m in kk_h], [held[m] for m in kk_h])
            rhos.append(rho_h)
            a1s.append(b_map[a]["A1"])
            regs.append(max(0.0, oracle14[a] - rho_h))
            t10s.append(S4.top10_hit([fam[win_f][m] for m in kk_h], [held[m] for m in kk_h], kk_h))
        ps = paired_stats(a1s, rhos)
        reg_m, reg_ci = boot_mean_ci(regs)
        best_fam_candidates[fam_mode] = {
            "mean_rho": round(sum(rhos) / 20.0, 6),
            "median_rho": round(st.median(rhos), 6),
            "a1_minus_cand": ps,
            "matches_cb14": abs(sum(rhos) / 20.0 - 0.4657) <= 2e-4 and abs(ps["mean_delta"] - 0.0552) <= 2e-4,
            "mean_regret": reg_m,
            "regret_ci95": reg_ci,
            "max_regret": round(max(regs), 6),
            "top10_mean": round(sum(t10s) / 20.0, 6),
        }

    results["stage2_1a_best_selectors"] = {
        "best_route": best_route_candidates,
        "best_family": best_fam_candidates,
    }
    print("\n2.1(a) BestRoute/BestFamily CB-14 Parity Audit:")
    for nm, d in best_route_candidates.items():
        print(f"  Route  [{nm}]: rho={d['mean_rho']:.4f} match={d['matches_cb14']} Δ={d['a1_minus_cand']['mean_delta']:+.4f} {d['a1_minus_cand']['w_t_l']} Regret={d['mean_regret']:.4f} Top10={d['top10_mean']:.2f}")
    for nm, d in best_fam_candidates.items():
        print(f"  Family [{nm}]: rho={d['mean_rho']:.4f} match={d['matches_cb14']} Δ={d['a1_minus_cand']['mean_delta']:+.4f} {d['a1_minus_cand']['w_t_l']} Regret={d['mean_regret']:.4f} Top10={d['top10_mean']:.2f}")

    if has_any_gate:
        fit_routes = [r for rs in S4.FAMILY.values() for r in rs]
        s2a_cmn, s2b_cmn, s2a_t10, s2b_t10 = [], [], [], []
        s2a_cmn_rez, s2b_cmn_rez = [], []
        per_enz_s2 = []
        for a in assays:
            rc = raw_cache[a]
            held = rc["held"]
            parts_b = [S4.zs(rc["routes"][r]) for r in fit_routes if r in rc["routes"]]
            active_gates = [r for r in S4.GATE_ROUTES if r in rc["routes"]]
            parts_a = parts_b + [S4.zs(rc["routes"][r]) for r in active_gates]
            kk_b = sorted(set.intersection(*[set(p) for p in parts_b]) & set(held))
            kk_c = sorted(set.intersection(*[set(p) for p in parts_a]) & set(held))
            sc_a = [sum(p[m] for p in parts_a) / len(parts_a) for m in kk_c]
            sc_b = [sum(p[m] for p in parts_b) / len(parts_b) for m in kk_c]
            y_c = [held[m] for m in kk_c]
            r_a = S4.spearman(sc_a, y_c)
            r_b = S4.spearman(sc_b, y_c)
            t_a = S4.top10_hit(sc_a, y_c, kk_c)
            t_b = S4.top10_hit(sc_b, y_c, kk_c)
            s2a_cmn.append(r_a)
            s2b_cmn.append(r_b)
            s2a_t10.append(t_a)
            s2b_t10.append(t_b)
            c_pool = sorted(set.intersection(*[set(rc["routes"][r]) for r in fit_routes + active_gates if r in rc["routes"]]))
            pb_r = [S4.zs({m: rc["routes"][r][m] for m in c_pool}) for r in fit_routes if r in rc["routes"]]
            pa_r = pb_r + [S4.zs({m: rc["routes"][r][m] for m in c_pool}) for r in active_gates]
            s2a_cmn_rez.append(S4.spearman([sum(p[m] for p in pa_r) / len(pa_r) for m in kk_c], y_c))
            s2b_cmn_rez.append(S4.spearman([sum(p[m] for p in pb_r) / len(pb_r) for m in kk_c], y_c))
            per_enz_s2.append({
                "assay": a, "n_kk_b": len(kk_b), "n_kk_common": len(kk_c),
                "dropped_by_gates": len(kk_b) - len(kk_c),
                "active_gates": ",".join(active_gates),
                "s2a_common": round(r_a, 6), "s2b_common": round(r_b, 6), "delta": round(r_b - r_a, 6),
            })

        s2_stats = paired_stats(s2b_cmn, s2a_cmn)
        s2_t10_stats = paired_stats(s2b_t10, s2a_t10)
        s2_rez_stats = paired_stats(s2b_cmn_rez, s2a_cmn_rez)
        results["stage2_1b_s2b_vs_s2a_common"] = {
            "status": "COMPUTED",
            "n_enzymes_with_dropped_variants": sum(1 for r in per_enz_s2 if r["dropped_by_gates"] > 0),
            "total_dropped_variants": sum(r["dropped_by_gates"] for r in per_enz_s2),
            "rho_stats": s2_stats,
            "top10_stats": s2_t10_stats,
            "re_z_common_pool_stats": s2_rez_stats,
            "per_enzyme": per_enz_s2,
        }
        print(f"\n2.1(b) Common-Intersection S2b vs S2a: S2b={s2_stats['mean_x']:.4f}, S2a={s2_stats['mean_y']:.4f}, "
              f"Δ={s2_stats['mean_delta']:+.4f} boot={s2_stats['boot_ci95']} t={s2_stats['t_ci95_ddof1']} "
              f"{s2_stats['w_t_l']} WilP={s2_stats['wilcoxon_p']:.4g}; Top10: {s2_t10_stats['mean_x']:.2f} vs {s2_t10_stats['mean_y']:.2f}")
    else:
        results["stage2_1b_s2b_vs_s2a_common"] = {
            "status": "SKIPPED_GATED_ROUTES_EXCLUDED",
            "reason": "Gated L1/L4 channels (catopt, dynamics_bfactor, easifa, dlkcat, tmprot) are excluded from the minimal 80.04 MiB L3 core.",
        }
        print("\n2.1(b) Common-Intersection S2b vs S2a: SKIPPED (gated L1/L4 CSVs excluded from minimal L3 core)")

    FAM3 = {"F1_seq": S4.FAMILY_A1["F1_seq"], "F2_retr": S4.FAMILY_A1["F2_retr"], "F4_struct": S4.FAMILY_A1["F4_struct"]}
    FAM4_NOF3 = {k: v for k, v in S4.FAMILY_A1.items() if k != "F3_evol"}
    FAM5 = S4.FAMILY_A1

    fam5_ref_cache = {a: S4.build_family_z(a) for a in assays}
    fam3_poolz_cache = {a: S4.build_family_z(a, FAM3) for a in assays}
    fam4_poolz_cache = {a: S4.build_family_z(a, FAM4_NOF3) for a in assays}
    fam5_poolz_cache = {a: S4.build_family_z(a, FAM5) for a in assays}

    def fast_spearman(xs, ys) -> float:
        return float(stats.spearmanr(xs, ys).statistic)

    def build_fam_scaled(assay: str, fam_def: dict, fam_label: str, held_keys_set: set[str], train_keys_set: set[str], mode: str):
        if mode == "poolz":
            full_map = {"3fam_F124": fam3_poolz_cache, "4fam_F1245": fam4_poolz_cache, "5fam_A1": fam5_poolz_cache}[fam_label][assay]
            fam_tr = {f: {m: full_map[f][m] for m in sorted(full_map[f]) if m in train_keys_set} for f in sorted(full_map)}
            fam_hl = {f: {m: full_map[f][m] for m in sorted(full_map[f]) if m in held_keys_set} for f in sorted(full_map)}
            return fam_tr, fam_hl
        rc = raw_cache[assay]
        fam_held, fam_tr = {}, {}
        tr_sorted = sorted(train_keys_set)
        hl_sorted = sorted(held_keys_set)
        for f in sorted(fam_def):
            rts = fam_def[f]
            p_h, p_t = [], []
            for r in rts:
                d = rc["routes"].get(r)
                if d is None:
                    continue
                d_tr = {m: d[m] for m in tr_sorted if m in d}
                d_hl = {m: d[m] for m in hl_sorted if m in d}
                p_t.append(rank_z(d_tr))
                p_h.append(rank_z(d_hl))
            common_t = sorted(set.intersection(*[set(p) for p in p_t]))
            common_h = sorted(set.intersection(*[set(p) for p in p_h]))
            rep_t = {m: sum(p[m] for p in p_t) / len(p_t) for m in common_t}
            rep_h = {m: sum(p[m] for p in p_h) / len(p_h) for m in common_h}
            fam_tr[f] = rank_z(rep_t)
            fam_held[f] = rank_z(rep_h)
        return fam_tr, fam_held

    def eval_factorial_arm(assay_list: list[str], fam_def: dict, fam_label: str, scale_mode: str, split_seed: int | None = None):
        rho_0, reg_0, t10_0 = [], [], []
        rho_100, reg_100, t10_100 = [], [], []
        for a in assay_list:
            rc = raw_cache[a]
            lab = rc["lab"]
            if split_seed is None:
                tids, tsc = rc["tids"], rc["tsc"]
                held = rc["held"]
            else:
                fam5_ref = fam5_ref_cache[a]
                pool = sorted(set(lab) & set.intersection(*[set(v) for v in fam5_ref.values()]))
                rng = random.Random(split_seed)
                tids = set(rng.sample(pool, 100))
                tsc = {m: lab[m] for m in sorted(tids)}
                held = {m: lab[m] for m in pool if m not in tids}
            fam_tr, fam_hl = build_fam_scaled(a, fam_def, fam_label, set(held), tids, scale_mode)
            keys_h = sorted(set.intersection(*[set(v) for v in fam_hl.values()]) & set(held))
            y_h = [held[m] for m in keys_h]
            fams = sorted(fam_def)
            w0 = {f: 1.0 / len(fams) for f in fams}
            sc0 = [sum(w0[f] * fam_hl[f][m] for f in fams) for m in keys_h]
            r0 = fast_spearman(sc0, y_h)
            rho_0.append(r0)
            reg_0.append(max(0.0, oracle14[a] - r0))
            t10_0.append(S4.top10_hit(sc0, y_h, keys_h))

            folds = S4.gkf_folds(tsc, 5)
            lam = S4.true_oof_lam_select(fam_tr, tsc, folds)[0] if folds else 0.5
            rf = S4.full_r_hat(fam_tr, tsc)
            w100 = S4.method_c_weights(fam_tr, rf, lam)
            tot = sum(abs(w100[f]) for f in fams) or 1.0
            sc100 = [sum(w100[f] * fam_hl[f][m] for f in fams) / tot for m in keys_h]
            r1 = fast_spearman(sc100, y_h)
            rho_100.append(r1)
            reg_100.append(max(0.0, oracle14[a] - r1))
            t10_100.append(S4.top10_hit(sc100, y_h, keys_h))
        return {
            "0L": {"rho": rho_0, "reg": reg_0, "top10": t10_0,
                   "mean_rho": round(sum(rho_0) / len(assay_list), 6),
                   "mean_reg": round(sum(reg_0) / len(assay_list), 6),
                   "mean_top10": round(sum(t10_0) / len(assay_list), 6)},
            "100L": {"rho": rho_100, "reg": reg_100, "top10": t10_100,
                     "mean_rho": round(sum(rho_100) / len(assay_list), 6),
                     "mean_reg": round(sum(reg_100) / len(assay_list), 6),
                     "mean_top10": round(sum(t10_100) / len(assay_list), 6)},
        }

    fac_20 = {}
    fac_10 = {}
    shared_list = sorted(SHARED_10)
    for label_nm, fdef in [("3fam_F124", FAM3), ("4fam_F1245", FAM4_NOF3), ("5fam_A1", FAM5)]:
        for sm in ("poolz", "rankz"):
            key = f"{label_nm}_{sm}"
            print(f"  Running factorial {key} ...", flush=True)
            fac_20[key] = eval_factorial_arm(assays, fdef, label_nm, sm, split_seed=None)
            fac_10[key] = eval_factorial_arm(shared_list, fdef, label_nm, sm, split_seed=None)

    fac_rand = {}
    for label_nm, fdef in [("3fam_F124", FAM3), ("5fam_A1", FAM5)]:
        for sm in ("poolz", "rankz"):
            key = f"{label_nm}_{sm}"
            print(f"  Running Random-100 {key} ...", flush=True)
            seed_r100, seed_t10 = [], []
            for sd in (101, 102, 103, 104, 105):
                rr = eval_factorial_arm(assays, fdef, label_nm, sm, split_seed=sd)
                seed_r100.append(rr["100L"]["mean_rho"])
                seed_t10.append(rr["100L"]["mean_top10"])
            fac_rand[key] = {
                "mean_rho": round(st.mean(seed_r100), 6),
                "sd_rho": round(st.stdev(seed_r100), 6),
                "mean_top10": round(st.mean(seed_t10), 6),
                "sd_top10": round(st.stdev(seed_t10), 6),
            }

    fac_contrasts_20 = {
        "5fam_vs_3fam_poolz_rho": paired_stats(fac_20["5fam_A1_poolz"]["100L"]["rho"], fac_20["3fam_F124_poolz"]["100L"]["rho"]),
        "5fam_vs_3fam_poolz_top10": paired_stats(fac_20["5fam_A1_poolz"]["100L"]["top10"], fac_20["3fam_F124_poolz"]["100L"]["top10"]),
        "4fam_vs_3fam_poolz_rho": paired_stats(fac_20["4fam_F1245_poolz"]["100L"]["rho"], fac_20["3fam_F124_poolz"]["100L"]["rho"]),
        "4fam_vs_3fam_poolz_top10": paired_stats(fac_20["4fam_F1245_poolz"]["100L"]["top10"], fac_20["3fam_F124_poolz"]["100L"]["top10"]),
        "5fam_poolz_vs_rankz_rho": paired_stats(fac_20["5fam_A1_poolz"]["100L"]["rho"], fac_20["5fam_A1_rankz"]["100L"]["rho"]),
        "5fam_poolz_vs_rankz_top10": paired_stats(fac_20["5fam_A1_poolz"]["100L"]["top10"], fac_20["5fam_A1_rankz"]["100L"]["top10"]),
        "3fam_poolz_vs_rankz_rho": paired_stats(fac_20["3fam_F124_poolz"]["100L"]["rho"], fac_20["3fam_F124_rankz"]["100L"]["rho"]),
        "3fam_poolz_vs_rankz_top10": paired_stats(fac_20["3fam_F124_poolz"]["100L"]["top10"], fac_20["3fam_F124_rankz"]["100L"]["top10"]),
    }

    results["stage2_2_factorial_bridge"] = {
        "cohort_b_20": {k: {tier: {m: v[tier][m] for m in ("mean_rho", "mean_reg", "mean_top10")} for tier in ("0L", "100L")} for k, v in fac_20.items()},
        "shared_10": {k: {tier: {m: v[tier][m] for m in ("mean_rho", "mean_reg", "mean_top10")} for tier in ("0L", "100L")} for k, v in fac_10.items()},
        "random100_5seeds": fac_rand,
        "contrasts_20_100L": fac_contrasts_20,
    }
    print("\n2.2 Factorial Bridge (Cohort B 20 enz, 100L):")
    for k, v in fac_20.items():
        print(f"  {k:18s}: rho={v['100L']['mean_rho']:.4f}, Reg={v['100L']['mean_reg']:.4f}, Top10={v['100L']['mean_top10']:.2f} | (0L: rho={v['0L']['mean_rho']:.4f}, Top10={v['0L']['mean_top10']:.2f})")

    if has_all_easifa:
        guard_arms = ["S1_raw", "S1_easifa0", "S1_guard", "SaProt_raw", "SaProt_easifa0", "SaProt_guard", "A1_raw", "A1_easifa0", "A1_guard"]
        g_data = {nm: {"hits": [], "esc": [], "lof": [], "ddg": [], "replaced": 0, "enz_changed": 0} for nm in guard_arms}

        for a in assays:
            rc = raw_cache[a]
            held, tids, tsc = rc["held"], rc["tids"], rc["tsc"]
            ddg, eas = rc["ddg"], rc["eas"]
            fam = S4.build_family_z(a, S4.FAMILY)
            famA1 = S4.build_family_z(a, S4.FAMILY_A1)
            folds = S4.gkf_folds(tsc, 5)
            lam = S4.true_oof_lam_select(fam, tsc, folds)[0]
            fA1 = S4.fuse(famA1, S4.method_c_weights(famA1, S4.full_r_hat(famA1, tsc), lam))
            s1 = S4.read_route(a, "esm_zeroshot_esm2")
            sap = S4.read_route(a, "saprot")

            keys = sorted(set.intersection(*[set(v) for v in famA1.values()]) & set(held) & set(ddg))
            vals_sorted = sorted((held[m] for m in keys), reverse=True)
            thr_top10 = vals_sorted[max(0, int(math.ceil(0.10 * len(keys))) - 1)]
            thr_bot25 = vals_sorted[min(len(keys) - 1, int(0.75 * len(keys)))]

            pool_e0 = [m for m in keys if eas.get(m, 0.0) < 0.5]
            pool_t15 = [m for m in pool_e0 if ddg[m] <= 1.5]

            for prefix, sc_map in [("S1", s1), ("SaProt", sap), ("A1", fA1)]:
                pt = pool_t15 if len(pool_t15) >= 10 else sorted(pool_e0, key=lambda m: (ddg[m], -sc_map[m]))[:10]
                h_r, e_r, l_r, d_r, r_raw = topk_metrics(sc_map, keys, held, ddg, thr_top10, thr_bot25)
                h_e, e_e, l_e, d_e, _ = topk_metrics(sc_map, pool_e0, held, ddg, thr_top10, thr_bot25)
                h_g, e_g, l_g, d_g, r_grd = topk_metrics(sc_map, pt, held, ddg, thr_top10, thr_bot25)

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

        assert abs(st.mean(g_data["A1_raw"]["hits"]) - 3.70) < 1e-6
        assert abs(st.mean(g_data["A1_guard"]["hits"]) - 3.65) < 1e-6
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
        guard_paired = {
            "S1_guard_vs_raw_hits": paired_stats(g_data["S1_guard"]["hits"], g_data["S1_raw"]["hits"]),
            "S1_guard_vs_raw_lof": paired_stats(g_data["S1_guard"]["lof"], g_data["S1_raw"]["lof"]),
            "S1_guard_vs_raw_esc": {
                **paired_stats(g_data["S1_guard"]["esc"], g_data["S1_raw"]["esc"]),
                "wilcoxon_p": None,
                "test_policy": "deterministic_cutoff_not_hypothesis_tested",
            },
            "SaProt_guard_vs_raw_hits": paired_stats(g_data["SaProt_guard"]["hits"], g_data["SaProt_raw"]["hits"]),
            "SaProt_guard_vs_raw_lof": paired_stats(g_data["SaProt_guard"]["lof"], g_data["SaProt_raw"]["lof"]),
            "SaProt_guard_vs_raw_esc": {
                **paired_stats(g_data["SaProt_guard"]["esc"], g_data["SaProt_raw"]["esc"]),
                "wilcoxon_p": None,
                "test_policy": "deterministic_cutoff_not_hypothesis_tested",
            },
            "A1_raw_vs_S1_raw_lof": paired_stats(g_data["A1_raw"]["lof"], g_data["S1_raw"]["lof"]),
            "A1_raw_vs_SaProt_raw_lof": paired_stats(g_data["A1_raw"]["lof"], g_data["SaProt_raw"]["lof"]),
        }
        results["stage2_3_single_model_guardrail"] = {
            "status": "COMPUTED",
            "arms": guard_summary,
            "paired_contrasts": guard_paired,
        }
        print("\n2.3 Single-Model Safety Guardrail:")
        for nm, gs in guard_summary.items():
            print(f"  {nm:16s}: hits={gs['hits_mean']:.2f}, esc={gs['ddg_esc_mean']:.2f}, LoF={gs['lof_mean']:.2f}, ddG={gs['mean_ddg']:+.4f}, replaced={gs['replaced_slots']}/200 ({gs['enzymes_changed']} enz)")
    else:
        results["stage2_3_single_model_guardrail"] = {
            "status": "SKIPPED_MISSING_EASIFA_CSVS",
            "reason": "17 *__easifa.csv files (1.29 MiB) are excluded from the minimal 80.04 MiB L3 core; Guardrail trade-off figure data remains available in ./data/fig04_guardrail_tradeoff/source_data.csv.",
        }
        print("\n2.3 Single-Model Safety Guardrail: SKIPPED (17 easifa CSVs excluded from minimal 80.04 MiB L3 core)")

    out_json = out_dir / "stage2_cohort_b_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
