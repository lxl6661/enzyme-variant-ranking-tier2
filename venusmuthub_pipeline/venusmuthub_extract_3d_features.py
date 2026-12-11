#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portable 3D Structural Pocket, Radial Shell, and Chiral Dipole Feature Extractor for VenusMutHub.

Strictly derives all 10 isotropic shell/distance features and 14 physicochemical/directional chiral dipole
features from WT crystal PDB coordinates + standard amino-acid constants (zero label leakage, zero workstation paths).
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

MUT_RE = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "CSD": "C", "KCX": "K",
}
AA_VOL = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7, "N": 114.1,
    "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7,
    "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}
AA_KD = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8, "G": -0.4,
    "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
AA_CHG = {a: 0.0 for a in AA_VOL}
AA_CHG.update({"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0})
AA_AROM = {a: (1.0 if a in ("F", "W", "Y", "H") else 0.0) for a in AA_VOL}
AA_POL = {a: (1.0 if a in ("D", "E", "K", "R", "H", "N", "Q", "S", "T", "Y") else 0.0) for a in AA_VOL}
COFACTOR_HETS = {"HEM", "FAD", "NAP", "NAD", "NDP", "PLP", "LLP", "FMN"}
APO_CATALYTIC_POS = {"Q9ZAG3": [53, 55, 99, 101, 132], "2Q0Q": [10, 44, 73, 191, 194]}


def parse_pdb_chain_and_cofactors(pdb_path: Path, target_chain: str):
    res_order, res_atoms, res_aa, cof_atoms = [], {}, {}, []
    with pdb_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            rec = line[:6].strip()
            if rec == "ATOM":
                ch = line[21].strip() or "A"
                if ch != target_chain:
                    continue
                atom = line[12:16].strip()
                elem = line[76:78].strip() if len(line) >= 78 else ""
                if elem == "H" or atom.startswith("H"):
                    continue
                if line[16].strip() not in ("", "A", "1"):
                    continue
                resn = line[17:20].strip()
                if resn not in AA3TO1:
                    continue
                rkey = line[22:27].strip()
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
                if rkey not in res_atoms:
                    res_order.append(rkey)
                    res_atoms[rkey] = {}
                    res_aa[rkey] = AA3TO1[resn]
                res_atoms[rkey][atom] = xyz
            elif rec == "HETATM":
                resn = line[17:20].strip()
                ch = line[21].strip() or "A"
                if resn in COFACTOR_HETS and (ch == target_chain or ch == "A"):
                    atom = line[12:16].strip()
                    elem = line[76:78].strip() if len(line) >= 78 else ""
                    if elem == "H" or atom.startswith("H"):
                        continue
                    cof_atoms.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    residues = []
    for rk in res_order:
        amap = res_atoms[rk]
        if "CA" not in amap:
            continue
        ca = amap["CA"]
        cb = amap.get("CB", ca)
        heavy = np.array(list(amap.values()), dtype=np.float64)
        residues.append((rk, res_aa[rk], ca, cb, heavy))
    cof_arr = np.array(cof_atoms, dtype=np.float64) if cof_atoms else np.empty((0, 3), dtype=np.float64)
    return residues, cof_arr


def align_wt_to_pdb(wt_seq: str, pdb_seq: str) -> dict[int, int]:
    idx = wt_seq.find(pdb_seq)
    if idx != -1:
        return {idx + k + 1: k for k in range(len(pdb_seq))}
    sm = SequenceMatcher(None, wt_seq, pdb_seq, autojunk=False)
    wt2pdb = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            if wt_seq[a + k] == pdb_seq[b + k]:
                wt2pdb[a + k + 1] = b + k
    return wt2pdb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    units = json.loads((args.data_dir / "manifest_venusmuthub_primary4.json").read_text(encoding="utf-8"))
    for u in units:
        uid = u["unit_id"]
        wt_seq = u["wt_sequence"]
        pdb_path = args.data_dir / u["pdb_rel_path"]
        chain = u["chain"]
        variants = u["variants"]

        residues, cof_atoms = parse_pdb_chain_and_cofactors(pdb_path, chain)
        wt2pdb = align_wt_to_pdb(wt_seq, "".join(r[1] for r in residues))
        mut_sites, parsed_vars = set(), {}
        for v in variants:
            if v == "WT":
                parsed_vars[v] = []
                continue
            toks = []
            for t in v.split(":"):
                m = MUT_RE.match(t.strip())
                w, p, mu = m.group(1).upper(), int(m.group(2)), m.group(3).upper()
                toks.append((w, p, mu))
                mut_sites.add(p)
            parsed_vars[v] = toks

        mapped_sites = [p for p in sorted(mut_sites) if p in wt2pdb]
        all_cb = np.array([r[3] for r in residues], dtype=np.float64)
        all_ca = np.array([r[2] for r in residues], dtype=np.float64)
        protein_com = all_ca.mean(axis=0)

        if cof_atoms.shape[0] > 0:
            anchor_atoms, anchor_type = cof_atoms, "bound_cofactor_hetatm"
        else:
            cat_pos = [p for p in APO_CATALYTIC_POS.get(uid, []) if p in wt2pdb]
            if cat_pos:
                anchor_atoms = np.vstack([residues[wt2pdb[p]][4] for p in cat_pos])
                anchor_type = f"catalytic_residues_{cat_pos}"
            else:
                anchor_atoms = np.vstack([residues[wt2pdb[p]][4] for p in mapped_sites])
                anchor_type = "mutated_pocket_atoms"

        anchor_center = anchor_atoms.mean(axis=0)
        pocket_ca = np.array([residues[wt2pdb[p]][2] for p in mapped_sites], dtype=np.float64)
        pocket_center = pocket_ca.mean(axis=0)
        centered = pocket_ca - pocket_center[None, :]
        if centered.shape[0] >= 3:
            _, evecs = np.linalg.eigh(centered.T @ centered)
            axes = evecs[:, ::-1]
            ref_vec = protein_com - anchor_center
            for c in range(3):
                if float(np.dot(axes[:, c], ref_vec)) < 0:
                    axes[:, c] *= -1.0
        else:
            axes = np.eye(3, dtype=np.float64)

        site_feat = {}
        for p in mapped_sites:
            _rk, _aa, ca, cb, heavy = residues[wt2pdb[p]]
            d_anchor = float(np.linalg.norm(heavy[:, None, :] - anchor_atoms[None, :, :], axis=-1).min())
            d_pocket = float(np.linalg.norm(ca - pocket_center))
            d_com = float(np.linalg.norm(ca - protein_com))
            d_cb = np.linalg.norm(all_cb - cb[None, :], axis=1)
            rel = ca - anchor_center
            nrm = float(np.linalg.norm(rel))
            u_pc = axes.T @ ((rel / nrm) if nrm > 1e-6 else np.zeros(3))
            site_feat[p] = {
                "d_anchor": d_anchor, "d_pocket": d_pocket, "d_com": d_com,
                "cn8": float(np.sum(d_cb < 8.0) - 1), "cn12": float(np.sum(d_cb < 12.0) - 1),
                "shell_4A": math.exp(-d_anchor / 4.0), "shell_8A": math.exp(-d_anchor / 8.0), "shell_12A": math.exp(-d_anchor / 12.0),
                "u_pc1": float(u_pc[0]), "u_pc2": float(u_pc[1]), "u_pc3": float(u_pc[2]),
            }

        var_feats = {}
        for v in variants:
            muts = parsed_vars[v]
            if not muts:
                var_feats[v] = {k: 0.0 for k in (
                    "n_mut", "d_anchor_min", "d_anchor_mean", "d_pocket_min", "d_com_mean", "cn8_mean", "cn12_mean",
                    "shell_4A_sum", "shell_8A_sum", "shell_12A_sum", "d_vol_sum", "d_kd_sum", "d_chg_sum", "d_arom_sum",
                    "d_pol_sum", "d_vol_abs_sum", "steric_dipole_pc1", "steric_dipole_pc2", "steric_dipole_pc3",
                    "hydro_dipole_pc1", "hydro_dipole_pc2", "hydro_dipole_pc3", "shell8_x_dvol", "shell8_x_dkd",
                )}
                continue
            d_ancs, d_pks, d_cms, cn8s, cn12s = [], [], [], [], []
            s4 = s8 = s12 = dv_sum = dk_sum = dc_sum = da_sum = dp_sum = dv_abs = 0.0
            sd1 = sd2 = sd3 = hd1 = hd2 = hd3 = sh8_dv = sh8_dk = 0.0
            for w, p, mu in muts:
                dv = (AA_VOL[mu] - AA_VOL[w]) / 100.0
                dk = (AA_KD[mu] - AA_KD[w]) / 5.0
                dv_sum += dv; dk_sum += dk; dc_sum += AA_CHG[mu] - AA_CHG[w]
                da_sum += AA_AROM[mu] - AA_AROM[w]; dp_sum += AA_POL[mu] - AA_POL[w]; dv_abs += abs(dv)
                sf = site_feat.get(p)
                if sf is not None:
                    d_ancs.append(sf["d_anchor"]); d_pks.append(sf["d_pocket"]); d_cms.append(sf["d_com"])
                    cn8s.append(sf["cn8"]); cn12s.append(sf["cn12"])
                    s4 += sf["shell_4A"]; s8 += sf["shell_8A"]; s12 += sf["shell_12A"]
                    sd1 += dv * sf["u_pc1"]; sd2 += dv * sf["u_pc2"]; sd3 += dv * sf["u_pc3"]
                    hd1 += dk * sf["u_pc1"]; hd2 += dk * sf["u_pc2"]; hd3 += dk * sf["u_pc3"]
                    sh8_dv += dv * sf["shell_8A"]; sh8_dk += dk * sf["shell_8A"]
            var_feats[v] = {
                "n_mut": float(len(muts)),
                "d_anchor_min": round(float(min(d_ancs)) if d_ancs else 15.0, 4),
                "d_anchor_mean": round(float(np.mean(d_ancs)) if d_ancs else 15.0, 4),
                "d_pocket_min": round(float(min(d_pks)) if d_pks else 15.0, 4),
                "d_com_mean": round(float(np.mean(d_cms)) if d_cms else 15.0, 4),
                "cn8_mean": round(float(np.mean(cn8s)) if cn8s else 0.0, 4),
                "cn12_mean": round(float(np.mean(cn12s)) if cn12s else 0.0, 4),
                "shell_4A_sum": round(s4, 6), "shell_8A_sum": round(s8, 6), "shell_12A_sum": round(s12, 6),
                "d_vol_sum": round(dv_sum, 6), "d_kd_sum": round(dk_sum, 6), "d_chg_sum": round(dc_sum, 6),
                "d_arom_sum": round(da_sum, 6), "d_pol_sum": round(dp_sum, 6), "d_vol_abs_sum": round(dv_abs, 6),
                "steric_dipole_pc1": round(sd1, 6), "steric_dipole_pc2": round(sd2, 6), "steric_dipole_pc3": round(sd3, 6),
                "hydro_dipole_pc1": round(hd1, 6), "hydro_dipole_pc2": round(hd2, 6), "hydro_dipole_pc3": round(hd3, 6),
                "shell8_x_dvol": round(sh8_dv, 6), "shell8_x_dkd": round(sh8_dk, 6),
            }
        rec = {"unit_id": uid, "pdb_file": pdb_path.name, "chain": chain, "anchor_type": anchor_type, "variant_features": var_feats}
        (args.out_dir / f"{uid}_3d_features.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"[Venus3D-Portable] {uid}: extracted {len(var_feats)} variants from {pdb_path.name} ({anchor_type})")


if __name__ == "__main__":
    main()
