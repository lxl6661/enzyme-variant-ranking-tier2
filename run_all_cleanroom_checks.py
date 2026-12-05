#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-command clean-room verification entrypoint for ACS JCIM Tier-2 Archive (OptionB, v2.0.2)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

REQUIRED_CORE_INPUTS = [
    "manifests/SHA256_MANIFEST.tsv",
    "manifests/input_license_manifest.tsv",
    "manifests/input_manifest.csv",
    "STATISTICAL_ADJUDICATION.md",
    "release_status.md",
    "data/pg20/cohort_b_assays.json",
    "data/pg30_cohort_a/TEST_LABELS_RESTRICTED.csv",
    "data/arsenal/01_stabchip_full/ddg58/ddg58_wide_14routes.tsv",
    "data/arsenal/03_mode1_true2d_pareto/stage2c_own_cases/HABA_master111_oof_table.tsv",
    "data/arsenal/03_mode1_true2d_pareto/stage2c_own_cases/YJD229_prospective_n31_separate.tsv",
    "data/arsenal/04_mode2_selectivity_flip/stage0c_public_and_cc1012/cc1012_patent_constructs_redacted.tsv",
    "data/arsenal/04_mode2_selectivity_flip/stage3a_kinetics_full/g8_cc1012/g8_cc1012_patent_kinetics_redacted.tsv",
    "data/gap_f/cc1012_wt_homodimer_sites_xyz.tsv",
    "data/gap_f/cc1012_unl_22atoms_7ypn_BD_docked.tsv",
    "data/gap_d/daox_epseq_5sub_wide.tsv",
    "data/gap_b/ddgnorm_sources.yaml",
    "reproduce_fig8_and_figs14_panels.py",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="ACS JCIM Clean-Room Reproducibility Verification Runner")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--mode", choices=["full-recompute", "summary-check"], default="full-recompute")
    args = ap.parse_args()
    root = args.root.resolve()

    missing = [rel for rel in REQUIRED_CORE_INPUTS if not (root / rel).is_file()]
    if missing:
        for m in missing:
            print(f"[PREFLIGHT_MISSING_FILES] {m}", file=sys.stderr)
        return 2

    steps = [
        ["verify_package_hygiene.py", "--edition", "OptionB"],
        ["recompute_all_tier2.py", "--mode", args.mode],
    ]
    if args.mode == "full-recompute":
        steps.append(["reproduce_fig8_and_figs14_panels.py", "--root", str(root)])
    for script_args in steps:
        proc = subprocess.run([sys.executable, "-B", str(root / script_args[0]), *script_args[1:]], cwd=str(root))
        if proc.returncode != 0:
            return proc.returncode
    if args.mode == "full-recompute":
        for fig_name in ("Figure_8_Quantitative_Panels.pdf", "Figure_S14_Quantitative_Panels.pdf"):
            fig_path = root / "out_recomputed" / "figures" / fig_name
            if not fig_path.is_file() or fig_path.stat().st_size <= 0:
                print(f"[MISSING_FIGURE_OUTPUT] {fig_path}", file=sys.stderr)
                return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
