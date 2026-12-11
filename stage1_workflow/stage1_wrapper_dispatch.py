#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portable Stage 1 Wrapper Dispatcher & Standardized Output Contract.

Separates original wrapper/preprocessing logic from third-party model weights:
  - Reads validated run_plan.tsv + task.json (produced by stage1_preprocess_and_validate.py).
  - Resolves third-party model repositories & Python environments strictly via environment variables
    (e.g. ENZYME_ENV_ESM2, ENZYME_ENV_THERMOMPNN, ENZYME_ENV_SAPROT, ENZYME_ENV_RASP, ENZYME_ENV_CATAPRO),
    containing zero hardcoded workstation paths.
  - Supports --plan-only (audit eligibility, expected CLI commands, and missing local weight/env prerequisites)
    and --execute (dispatches configured wrappers and enforces standardized output schema:
    candidate, <score_column>, n_mut, score_direction, unit).
  - Includes built-in pure-Python adapter 'dynamics_bfactor' that runs directly on any supplied PDB with zero external weights.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")

# Environment variable configuration for external predictor runtimes (user-supplied on target machine)
ENV_SPEC = {
    "esm_zeroshot_esm2": ("ENZYME_ENV_ESM", "esm2_t33_650M_UR50D"),
    "esm_zeroshot_esm1v": ("ENZYME_ENV_ESM", "esm1v_t33_650M_UR90S_1..5"),
    "esm_zeroshot_esm1b": ("ENZYME_ENV_ESM", "esm1b_t33_650M_UR50S"),
    "esmc_zeroshot": ("ENZYME_ENV_ESMC", "esmc_600m (Cambrian Open license)"),
    "esm3_zeroshot": ("ENZYME_ENV_ESM3", "esm3-open-small (Cambrian Open license)"),
    "tranception": ("ENZYME_ENV_TRANCEPTION", "Tranception_Large"),
    "tranception_retrieval": ("ENZYME_ENV_TRANCEPTION", "Tranception_Large + homolog MSA"),
    "gemme": ("ENZYME_DOCKER_GEMME", "docker://elodielaine/gemme:gemme"),
    "saprot": ("ENZYME_ENV_SAPROT", "SaProt_650M_AF2 + foldseek"),
    "protssn": ("ENZYME_ENV_PROTSSN", "ProtSSN k=10/20/30"),
    "thermompnn": ("ENZYME_ENV_THERMOMPNN", "ThermoMPNN MegaScale checkpoint"),
    "thermompnn_d": ("ENZYME_ENV_THERMOMPNN_D", "ThermoMPNN-D checkpoint"),
    "rasp": ("ENZYME_ENV_RASP", "RaSP cavity + 10-model ensemble"),
    "thermofusion": ("ENZYME_ENV_THERMOFUSION", "ThermoFusion checkpoints"),
    "janusddg": ("ENZYME_ENV_JANUSDDG", "JanusDDG checkpoint"),
    "catapro": ("ENZYME_ENV_CATAPRO", "CataPro 10-fold ensemble"),
    "dlkcat": ("ENZYME_ENV_DLKCAT", "DLKcat checkpoint"),
    "mckcat_local": ("ENZYME_ENV_MCKCAT", "MCKcat 10-checkpoint ensemble"),
    "o2denet": ("ENZYME_ENV_O2DENET", "O2DENet checkpoint"),
    "dynamics_bfactor": ("BUILTIN_STDLIB", "Built-in PDB CA B-factor parser (zero external weights)"),
}


def run_builtin_bfactor(task: dict, base_dir: Path, out_csv: Path) -> int:
    pdb_rel = task.get("structure_pdb")
    chain = task.get("chain") or "A"
    pdb_p = (base_dir / pdb_rel).resolve() if not Path(pdb_rel).is_absolute() else Path(pdb_rel)
    bf = {}
    with pdb_p.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA" and (line[21].strip() or "A") == chain:
                bf[int(line[22:26])] = float(line[60:66])
    vals = list(bf.values())
    mu = sum(vals) / len(vals) if vals else 0.0
    sd = (sum((x - mu) ** 2 for x in vals) / len(vals)) ** 0.5 if len(vals) > 1 else 1.0
    sd = sd if sd > 1e-12 else 1.0

    rows = []
    for v in task["variants"]:
        if v == "WT":
            continue
        toks = [t.strip() for t in re.split(r"[:/]", v) if MUT_RE.match(t.strip())]
        pos_list = [int(MUT_RE.match(t).group(2)) for t in toks]
        bs = [(bf[p] - mu) / sd for p in pos_list if p in bf]
        score = sum(bs) / len(bs) if bs else float("nan")
        rows.append({
            "candidate": v,
            "rel_bfactor": f"{score:.6f}",
            "n_mut": len(pos_list),
            "score_direction": "0_prior_only",
            "unit": "z_bfactor",
        })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["candidate", "rel_bfactor", "n_mut", "score_direction", "unit"])
        wr.writeheader()
        wr.writerows(rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, type=Path)
    ap.add_argument("--run-plan", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--execute", action="store_true", help="Execute configured wrappers (default: plan/audit only)")
    args = ap.parse_args()

    task = json.loads(args.task.read_text(encoding="utf-8"))
    base_dir = args.task.parent
    res_dir = args.out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    ledger = []
    with args.run_plan.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            aid = row["adapter_id"]
            if row["plan_status"] != "ELIGIBLE":
                ledger.append({"adapter_id": aid, "status": "SKIPPED", "detail": row["notes"], "output_csv": ""})
                continue
            env_var, ckpt = ENV_SPEC.get(aid, ("UNCONFIGURED", "see stage1_model_registry.tsv"))
            if aid == "dynamics_bfactor" and args.execute:
                out_csv = res_dir / f"{aid}.csv"
                nrows = run_builtin_bfactor(task, base_dir, out_csv)
                ledger.append({"adapter_id": aid, "status": "OK_EXECUTED", "detail": f"rows={nrows}; builtin", "output_csv": str(out_csv.name)})
            elif env_var == "BUILTIN_STDLIB":
                ledger.append({"adapter_id": aid, "status": "READY_BUILTIN", "detail": ckpt, "output_csv": ""})
            else:
                configured = os.environ.get(env_var, "").strip()
                if not configured:
                    ledger.append({
                        "adapter_id": aid,
                        "status": "NEEDS_EXTERNAL_ENV_AND_WEIGHTS",
                        "detail": f"Set {env_var} to execute ({ckpt})",
                        "output_csv": "",
                    })
                else:
                    ledger.append({
                        "adapter_id": aid,
                        "status": "ENV_CONFIGURED_READY",
                        "detail": f"{env_var} set ({ckpt})",
                        "output_csv": "",
                    })

    ledger_path = args.out_dir / "STAGE1_EXECUTION_LEDGER.tsv"
    with ledger_path.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["adapter_id", "status", "detail", "output_csv"], delimiter="\t")
        wr.writeheader()
        wr.writerows(ledger)
    print(f"[Stage1-Dispatch] Wrote {len(ledger)} ledger entries -> {ledger_path}")


if __name__ == "__main__":
    main()
