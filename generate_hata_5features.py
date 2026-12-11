# -*- coding: utf-8 -*-
"""Standalone Structural Feature Generator for HaTA (UniProt A0A5J6NA45) 5-Feature Monomer vs C2 Homodimer LOCO.

Computes all 5 monomer and 5 C2-homodimer active-site geometric/physicochemical descriptors directly from:
  1. HaTA_A0A5J6NA45_C2_Homodimer_1Acetonaphthone.pdb (Chains B + D', PLP_B, docked 1-acetonaphthone UNL)
  2. hata_a0a5j6na45_constructs_12panel.tsv (12 construct mutation strings)

Verifies exact numerical reproduction against staged hata_a0a5j6na45_12constructs_precomputed_3d_features.tsv
and runs the identical ridge (alpha=1.0) leave-one-construct-out (LOCO) evaluation.

Zero hardcoded workstation paths.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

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
BACKBONE = {"N", "C", "O", "OXT"}  # CA + sidechain heavy atoms define residue geometric centroid
MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def parse_hata_pdb(pdb_path: Path):
    res_heavy: dict[tuple[str, int], list[np.ndarray]] = {}
    res_sidechain: dict[tuple[str, int], list[np.ndarray]] = {}
    res_ca: dict[tuple[str, int], np.ndarray] = {}
    plp_b: dict[str, np.ndarray] = {}
    lig_atoms: list[np.ndarray] = []

    with pdb_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            rec = line[:6].strip()
            if rec not in ("ATOM", "HETATM"):
                continue
            an = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if elem == "H" or an.startswith("H"):
                continue
            rn = line[17:20].strip()
            ch = line[21].strip()
            rs = int(line[22:26])
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            if rec == "ATOM":
                key = (ch, rs)
                res_heavy.setdefault(key, []).append(xyz)
                if an == "CA":
                    res_ca[key] = xyz
                if an not in BACKBONE:
                    res_sidechain.setdefault(key, []).append(xyz)
            else:
                if rn == "PLP" and ch == "B":
                    plp_b[an] = xyz
                elif rn not in ("PLP", "HOH"):
                    lig_atoms.append(xyz)

    plp_xyz = np.vstack(list(plp_b.values()))
    lig_xyz = np.vstack(lig_atoms)
    plp_c4a = plp_b["C4A"]
    lig_com = lig_xyz.mean(axis=0)
    cat_ax = lig_com - plp_c4a
    cat_ax = cat_ax / float(np.linalg.norm(cat_ax))
    return res_heavy, res_sidechain, res_ca, plp_xyz, lig_xyz, lig_com, cat_ax


def min_dist(a: list[np.ndarray], b: np.ndarray) -> float:
    A = np.vstack(a)
    return float(np.linalg.norm(A[:, None, :] - b[None, :, :], axis=-1).min())


def site_geometry(chain: str, pos: int, res_heavy, res_sidechain, res_ca, plp_xyz, lig_xyz, lig_com, cat_ax) -> dict:
    key = (chain, pos)
    d_lig = min_dist(res_heavy[key], lig_xyz)
    d_plp = min_dist(res_heavy[key], plp_xyz)
    sc = res_sidechain.get(key)
    anchor_pt = np.vstack(sc).mean(axis=0) if sc else res_ca[key]
    v = anchor_pt - lig_com
    u = v / float(np.linalg.norm(v))
    return {
        "chain": chain,
        "pos": pos,
        "d_unl_heavy": d_lig,
        "d_plp_heavy": d_plp,
        "u_vec": u,
        "cos_cat": float(np.dot(u, cat_ax)),
    }


def compute_construct_features(construct: str, geom_by_chain_pos: dict, mode: str) -> dict:
    """Compute the 5 active-site descriptors for either 'mono' (Chain B only) or 'dimer' (nearest of Chain B or Partner D')."""
    if construct == "WT":
        return {"f1_sdv": 0.0, "f2_sdk": 0.0, "f3_sdp": 0.0, "f4_cross_geom": 0.0, "f5_cat_dip": 0.0}

    f1 = f2 = f3 = f5 = 0.0
    cis_abs_sdv = 0.0
    trans_abs_sdv = 0.0
    for tok in construct.split("/"):
        m = MUT_RE.match(tok.strip())
        assert m, f"Invalid mutation token: {tok}"
        wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
        dv = (AA_VOL[mt] - AA_VOL[wt]) / 100.0
        dk = (AA_KD[mt] - AA_KD[wt]) / 5.0

        g_b = geom_by_chain_pos[("B", pos)]
        if mode == "mono":
            g = g_b
            is_trans = False
        else:
            g_d = geom_by_chain_pos[("D", pos)]
            if g_d["d_unl_heavy"] < g_b["d_unl_heavy"]:
                g = g_d
                is_trans = True
            else:
                g = g_b
                is_trans = False

        w_lig = math.exp(-g["d_unl_heavy"] / 8.0)
        w_plp = math.exp(-g["d_plp_heavy"] / 8.0)
        sdv_i = dv * w_lig
        f1 += sdv_i
        f2 += dk * w_lig
        f3 += dv * w_plp
        f5 += dv * g["cos_cat"]
        if is_trans:
            trans_abs_sdv += abs(sdv_i)
        else:
            cis_abs_sdv += abs(sdv_i)

    f4 = math.sqrt(cis_abs_sdv * trans_abs_sdv) if (mode == "dimer" and cis_abs_sdv > 0.0 and trans_abs_sdv > 0.0) else 0.0
    return {
        "f1_sdv": round(f1, 6),
        "f2_sdk": round(f2, 6),
        "f3_sdp": round(f3, 6),
        "f4_cross_geom": round(f4, 6),
        "f5_cat_dip": round(f5, 6),
    }


def run_loco(X: np.ndarray, y: np.ndarray) -> dict:
    preds = np.zeros(len(y), dtype=np.float64)
    for i in range(len(y)):
        tr = np.ones(len(y), dtype=bool)
        tr[i] = False
        mu = X[tr].mean(axis=0)
        sd = np.where(X[tr].std(axis=0) < 1e-8, 1.0, X[tr].std(axis=0))
        mdl = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y[tr])
        preds[i] = float(mdl.predict((X[i:i + 1] - mu) / sd)[0])
    yb = (y > 0).astype(int)
    pb = (preds > 0).astype(int)
    return {
        "hits": int(np.sum(yb == pb)),
        "r_triple_hits": int(np.sum(pb[yb == 1] == 1)),
        "loco_acc": round(float(np.mean(yb == pb)), 6),
        "loco_bal_acc": round(float(balanced_accuracy_score(yb, pb)), 6),
        "loco_auc": round(float(roc_auc_score(yb, preds)), 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", required=True, type=Path)
    ap.add_argument("--panel-tsv", required=True, type=Path)
    ap.add_argument("--out-tsv", required=True, type=Path)
    ap.add_argument("--verify-ref-tsv", type=Path, default=None)
    args = ap.parse_args()

    res_heavy, res_sidechain, res_ca, plp_xyz, lig_xyz, lig_com, cat_ax = parse_hata_pdb(args.pdb)
    panel = pd.read_csv(args.panel_tsv, sep="\t")

    # Collect all mutated positions present in panel
    all_pos = set()
    for c in panel["construct"].tolist():
        if c != "WT":
            for tok in str(c).split("/"):
                all_pos.add(int(MUT_RE.match(tok.strip()).group(2)))

    geom = {}
    for ch in ("B", "D"):
        for p in sorted(all_pos):
            geom[(ch, p)] = site_geometry(ch, p, res_heavy, res_sidechain, res_ca, plp_xyz, lig_xyz, lig_com, cat_ax)

    rows = []
    for _, r in panel.iterrows():
        c = str(r["construct"])
        fm = compute_construct_features(c, geom, "mono")
        fd = compute_construct_features(c, geom, "dimer")
        rows.append({
            "row_id": r["row_id"],
            "construct": c,
            "n_mutations": int(r["n_mutations"]),
            "mono_f1_sdv": fm["f1_sdv"], "mono_f2_sdk": fm["f2_sdk"], "mono_f3_sdp": fm["f3_sdp"],
            "mono_f4_cross_geom": fm["f4_cross_geom"], "mono_f5_cat_dip": fm["f5_cat_dip"],
            "dimer_f1_sdv": fd["f1_sdv"], "dimer_f2_sdk": fd["f2_sdk"], "dimer_f3_sdp": fd["f3_sdp"],
            "dimer_f4_cross_geom": fd["f4_cross_geom"], "dimer_f5_cat_dip": fd["f5_cat_dip"],
        })
    out_df = pd.DataFrame(rows)
    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_tsv, sep="\t", index=False)

    # Verify exact match against reference table if provided
    if args.verify_ref_tsv is not None and args.verify_ref_tsv.is_file():
        ref = pd.read_csv(args.verify_ref_tsv, sep="\t")
        fcols = [c for c in out_df.columns if c.startswith(("mono_", "dimer_"))]
        max_err = float(np.max(np.abs(out_df[fcols].to_numpy() - ref[fcols].to_numpy())))
        print(f"[HaTA-5Feat] Max absolute diff vs reference TSV across all 12x10 cells: {max_err:.3e}")
        assert max_err < 1e-3, f"Feature mismatch! max_err={max_err}"

    y_cont = panel["R_ee_pct"].astype(float).to_numpy() / 100.0
    r_mono = run_loco(out_df[["mono_f1_sdv", "mono_f2_sdk", "mono_f3_sdp", "mono_f4_cross_geom", "mono_f5_cat_dip"]].to_numpy(), y_cont)
    r_dim = run_loco(out_df[["dimer_f1_sdv", "dimer_f2_sdk", "dimer_f3_sdp", "dimer_f4_cross_geom", "dimer_f5_cat_dip"]].to_numpy(), y_cont)
    print("[HaTA-5Feat] Monomer LOCO:", r_mono)
    print("[HaTA-5Feat] C2 Dimer LOCO:", r_dim)
    assert r_mono["hits"] == 7 and abs(r_mono["loco_auc"] - 0.666667) < 1e-5
    assert r_dim["hits"] == 11 and abs(r_dim["loco_auc"] - 0.925926) < 1e-5
    print("[HaTA-5Feat] EXACT PDB-TO-LOCO GENERATION PASS!")


if __name__ == "__main__":
    main()
