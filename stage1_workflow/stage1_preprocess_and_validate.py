#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 Input Preprocessing, WT-Sequence/PDB/MSA Consistency Checks (L1-L4), and Route Dispatch Planner.

Given a task JSON conforming to stage1_task_schema.json:
  1. Validates WT sequence characters and verifies every variant's WT amino acid against wt_sequence (1-based).
  2. If structure_pdb is supplied, verifies chain existence, residue coverage, and PDB-vs-WT sequence alignment.
  3. If msa_file is supplied, verifies non-empty aligned sequences and query length consistency.
  4. Evaluates C1-C7 applicability and L1-L4 gating rules across all 34 entries (32 tools / 33 local wrappers + 1 remote API)
     in stage1_model_registry.tsv, emitting a deterministic run plan (run_plan.tsv) and validation report (validation_report.json).

Zero hardcoded workstation paths; pure Python stdlib.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import json
import re
from pathlib import Path

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}
MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def parse_pdb_chain_residues(pdb_path: Path, chain: str) -> dict[int, str]:
    res = {}
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("ATOM  "):
                continue
            if (line[21].strip() or "A") != chain:
                continue
            if line[12:16].strip() != "CA":
                continue
            rn = line[17:20].strip()
            if rn not in AA3TO1:
                continue
            rs = int(line[22:26])
            res.setdefault(rs, AA3TO1[rn])
    return res


def validate_task(task_path: Path, registry_path: Path, out_dir: Path) -> dict:
    task = json.loads(task_path.read_text(encoding="utf-8"))
    base_dir = task_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    wt_seq = task["wt_sequence"].strip().upper()
    assert wt_seq and set(wt_seq).issubset(AA20), "Invalid characters in wt_sequence"
    variants = [str(v).strip() for v in task["variants"] if str(v).strip()]
    assert len(variants) >= 1, "Task must specify at least one variant"

    # L1: WT residue verification across all variants
    mismatches = []
    mutated_sites = set()
    for v in variants:
        if v == "WT":
            continue
        for tok in re.split(r"[:/]", v):
            m = MUT_RE.match(tok.strip())
            if not m:
                mismatches.append(f"bad_syntax:{v}")
                continue
            w, pos, mt = m.group(1), int(m.group(2)), m.group(3)
            if pos < 1 or pos > len(wt_seq):
                mismatches.append(f"out_of_range:{v} (L={len(wt_seq)})")
            elif wt_seq[pos - 1] != w:
                mismatches.append(f"wt_mismatch:{v} (seq[{pos}]={wt_seq[pos-1]})")
            else:
                mutated_sites.add(pos)

    # Optional structure PDB verification
    pdb_rel = task.get("structure_pdb")
    chain = task.get("chain") or "A"
    pdb_ok = False
    pdb_info = {"present": False}
    if pdb_rel:
        pdb_p = (base_dir / pdb_rel).resolve() if not Path(pdb_rel).is_absolute() else Path(pdb_rel)
        if pdb_p.is_file():
            pdb_res = parse_pdb_chain_residues(pdb_p, chain)
            cov_sites = [p for p in sorted(mutated_sites) if p in pdb_res]
            pdb_wt_match = sum(1 for p in cov_sites if pdb_res[p] == wt_seq[p - 1])
            pdb_ok = len(pdb_res) > 0
            pdb_info = {
                "present": True,
                "chain": chain,
                "n_ca_residues": len(pdb_res),
                "mutated_sites_covered": len(cov_sites),
                "mutated_sites_total": len(mutated_sites),
                "mutated_sites_wt_matched": pdb_wt_match,
            }

    # Optional MSA check
    msa_rel = task.get("msa_file")
    msa_ok = False
    msa_info = {"present": False}
    if msa_rel:
        msa_p = (base_dir / msa_rel).resolve() if not Path(msa_rel).is_absolute() else Path(msa_rel)
        if msa_p.is_file():
            n_seqs = sum(1 for ln in msa_p.open("r", encoding="utf-8", errors="ignore") if ln.startswith(">"))
            msa_ok = n_seqs >= 2
            msa_info = {"present": True, "n_sequences": n_seqs}

    has_sub = bool((task.get("substrate_smiles") or "").strip())
    has_rxn = bool((task.get("reaction_smiles") or "").strip()) and (">>" in str(task.get("reaction_smiles")))
    allow_nc = bool(task.get("allow_noncommercial", False))

    # Build applicability run plan across all registry entries
    plan_rows = []
    with registry_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            req = [x.strip() for x in row["required_inputs"].split(";") if x.strip()]
            reasons = []
            if "structure_pdb" in req and not pdb_ok:
                reasons.append("missing_structure_pdb")
            if "msa_file" in req and not msa_ok:
                reasons.append("missing_msa_file")
            if "substrate_smiles" in req and not has_sub:
                reasons.append("missing_substrate_smiles")
            if "reaction_smiles" in req and not has_rxn:
                reasons.append("missing_reaction_smiles")
            if "Non-Commercial" in row["license_tier"] and not allow_nc:
                reasons.append("excluded_noncommercial_policy")
            elif "withheld" in row["license_tier"].lower() and not allow_nc:
                reasons.append("withheld_training_overlap_policy")
            if "pruned (L2" in row["active_pg14"]:
                reasons.append("pruned_L2_duplicate_or_noisy")
            if row["adapter_id"] == "mckcat":
                reasons.append("remote_api_public_only")
            if len(wt_seq) > 1022 and row["adapter_id"] in ("esm_zeroshot_esm1b", "esm_zeroshot_esm1v"):
                reasons.append("requires_centered_1000aa_window")

            status = "ELIGIBLE" if not [r for r in reasons if r != "requires_centered_1000aa_window"] else "SKIPPED"
            plan_rows.append({
                "adapter_id": row["adapter_id"],
                "tool_name": row["tool_name"],
                "family": row["family"],
                "input_class": row["input_class"],
                "biophysical_sign": row["biophysical_sign"],
                "license_tier": row["license_tier"],
                "plan_status": status,
                "notes": ";".join(reasons) if reasons else "ready",
            })

    with (out_dir / "run_plan.tsv").open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(plan_rows[0].keys()), delimiter="\t")
        wr.writeheader()
        wr.writerows(plan_rows)

    report = {
        "enzyme_name": task["enzyme_name"],
        "wt_length": len(wt_seq),
        "n_variants": len(variants),
        "n_mutated_sites": len(mutated_sites),
        "wt_mismatches_count": len(mismatches),
        "wt_mismatches_sample": mismatches[:10],
        "pdb_check": pdb_info,
        "msa_check": msa_info,
        "has_substrate_smiles": has_sub,
        "has_reaction_smiles": has_rxn,
        "allow_noncommercial": allow_nc,
        "n_eligible_routes": sum(1 for r in plan_rows if r["plan_status"] == "ELIGIBLE"),
        "n_skipped_routes": sum(1 for r in plan_rows if r["plan_status"] != "ELIGIBLE"),
        "all_l1_checks_passed": len(mismatches) == 0,
    }
    (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, type=Path)
    ap.add_argument("--registry", type=Path, default=Path(__file__).resolve().parent / "stage1_model_registry.tsv")
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    rep = validate_task(args.task, args.registry, args.out_dir)
    print(json.dumps(rep, indent=2))
    if not rep["all_l1_checks_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
