#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify ACS Synthetic Biology Tier-2 Reproducibility Package (v2.2.2, HaTA A0A5J6NA45) hygiene, license gate & SHA-256 manifest."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import ast
import csv
import hashlib
import re
from pathlib import Path
import pandas as pd

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
LOCAL_ABS_PATH_RE = re.compile(r"(?:(?<![A-Za-z])[A-Za-z]:[/\\]|" + chr(47) + "mnt" + chr(47) + r"[a-z]/|/Users/[^/\s]+|/home/[^/\s]+)")

FORBIDDEN_SUBSTRINGS_IN_NAMES = (
    "07_delivery", "pg20_delivery", "source_data.csv", "summary_locks",
    "smoke_", "_void_", ".pyc", "__pycache__", ".lock",
)

NC_ROUTE_TOKENS = ("esmc", "esm3", "protssn", "proust")  # v2.2.2: ThermoFusion is MIT/CC-BY-4.0 (excluded from LeakFree3 at runtime)
NC_COMPOSITE_COL_EXACT = {
    "CoreThermo_0L", "CoreThermo_Epi_0L", "CoreThermo_NoJanus_0L", "CoreThermo_Epi_NoJanus_0L",
    "CoreThermo_CleanNoJanus_0L", "CoreThermo_Epi_CleanNoJanus_0L",
    "StabChip_4Fam_0L", "StabChip_3Fam_0L", "StabChip_Borda_4Fam_0L",
    "StabChip_CleanNoJanus_3Fam_0L", "StabChip_CleanNoJanus_Epi3Fam_0L",
    "StabChip_ThermoAnchored_0L", "StabChip_ThermoAnchored_CleanNoJanus_0L",
    "Equal10_0L", "Equal9_CleanNoJanus_0L",
    "cohort_CoreThermo_0L", "cohort_StabChip_4Fam_0L", "cohort_StabChip_3Fam_0L",
    "cohort_StabChip_Borda_4Fam_0L", "cohort_Equal10_0L",
    "score_F5_0L_5route", "score_5Fam_0L_16route", "score_StabChip_ThermoAnchored_0L",
    "score_5Fam_0L", "score_Borda_5Fam_0L", "score_Kish_0L",
    "score_LowN_5Fam_official100", "score_LowN_Route14_official100", "score_LowN_F5Routes_official100",
    "score_LowN_GroupKFold_Route16", "score_LowN_GroupKFold_F5Routes5",
    "slotA_0L_Pure4Fam", "slotB_0L_StabChipF5", "slotB_0L_StabChipF5_5r",
    "slotB_CoreThermo5_0L", "slotB_CoreThermo5_PT", "slotB_StabChip13_PT",
    "S_stab_CoreThermo5_pct", "S_stab_CoreThermo5_z", "additive_slotB_CoreThermo5",
    "chip_Ext18_5Fam_0L", "ours_ActChip_5Fam_NoMSA_0L",
    "fam_F1_seq", "fam_F2_retr", "fam_F3_evol", "fam_F4_struct", "fam_F5_stab", "fam_F5_stab_5r",
    "family_F1_seq", "family_F2_retr", "family_F3_evol", "family_F4_struct", "family_F5_stab",
    "family_F7_kin_CataPro_MCKcat", "chip_S2b_14L3_0L", "chip_S3_5Fam_0L", "chip_Pure4Fam_0L",
    "chip_Borda_5Fam_0L", "chip_Kish_0L", "chip_ActChip_Pure4Fam_5FoldGroupOOF", "chip_ActChip_5Fam_5FoldGroupOOF",
    "slotA_Cal_Pure4Fam", "slotA_Cal_Pure4Fam_plus_CataPro", "slotA_Cal_Pure4Fam_Ridge",
    "pareto_layer_0L", "pareto_layer_cal", "S_act_cal_pct", "S_act_cal_z",
    "slotB_Old3_0L", "slotB_CoreThermo4_0L", "score_F5_0L",
    "SlotA_0L_Pure4Fam", "SlotA_Cal_Pure4Fam_Shrinkage_OOF5", "SlotA_Cal_Pure4Fam_plus_CataPro_OOF5",
    "SlotA_Cal_Pure4Fam_Ridge_OOF5", "SlotA_Cal_16Route_SSM_Ridge_OOF5",
    "SlotA_Cal_Pure4Fam_Shrinkage_LOSO", "SlotA_Cal_Pure4Fam_Ridge_LOSO", "SlotA_Cal_16Route_SSM_Ridge_LOSO",
    "additive_slotA_0L", "additive_slotA_Cal",
    "oof_M1_PLM_Stab_7routes", "oof_M2_Plus_3D_Shells", "oof_M3_Plus_3D_Chiral_Dipole", "oof_M3_Only_3D_Chiral",
    "S_A_M1_PLM_Stab_7routes_oof", "S_B_M1_PLM_Stab_7routes_oof", "S_sel_M1_PLM_Stab_7routes_oof",
}
WIDE_PER_VARIANT_PATTERNS = (
    "_wide", "_standardized", "_oof_table", "_pareto_coords",
    "ptmuld_", "m1261_", "s669_common_cohort", "pethydb_dtm_275", "esta_t50_2172", "p2_wide_",
    "prospective_n14", "prospective_n31", "10pts_thermal", "labeled16_multi", "venus3b_",
)
SKIP_DIRS = {"out_recomputed", "__pycache__", ".git"}
BINARY_EXTS = {".png", ".pdf", ".pyc", ".jpg", ".jpeg", ".tif", ".tiff", ".zip", ".gz"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--edition", choices=["auto", "OptionA", "OptionB"], default="auto")
    args = ap.parse_args()
    root = args.root.resolve()

    if args.edition == "auto":
        is_opt_b = ("perm" in root.name.lower()) or ("optionb" in root.name.lower()) or (not any((root / "data" / "pg20" / "l3_route_scores").glob("*esmc_zeroshot*")))
    else:
        is_opt_b = (args.edition == "OptionB")

    manifest = root / "manifests" / "SHA256_MANIFEST.tsv"
    if not manifest.is_file():
        sys.stderr.write(f"[PREFLIGHT_MISSING_FILES] Missing manifest: {manifest}\n")
        return 2
    with manifest.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    manifested_paths = set()
    missing_manifested = [r["relative_path"] for r in rows if not (root / r["relative_path"]).is_file()]
    if missing_manifested:
        for rel in missing_manifested:
            sys.stderr.write(f"[PREFLIGHT_MISSING_FILES] Missing manifested file: {rel}\n")
        return 2
    for r in rows:
        rel = r["relative_path"]
        fp = root / rel
        assert fp.stat().st_size == int(r["size_bytes"]), f"Size mismatch: {rel}"
        assert sha256_file(fp) == r["sha256"], f"SHA256 mismatch: {rel}"
        manifested_paths.add(rel)

    cjk_hits, path_hits, bad_files, nc_files, nc_cols, nc_comp_cols = [], [], [], [], [], []
    checked = 0
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or any(part in SKIP_DIRS for part in fp.parts):
            continue
        rel = fp.relative_to(root).as_posix()
        if rel not in ("manifests/SHA256_MANIFEST.tsv", ".gitignore"):
            assert rel in manifested_paths, f"Unmanifested file present: {rel}"
        low = rel.lower()
        for bad in FORBIDDEN_SUBSTRINGS_IN_NAMES:
            if bad in low:
                bad_files.append(rel)
        if is_opt_b and rel.startswith("data/") and (any(tok in low for tok in NC_ROUTE_TOKENS) or "_tf_" in low):
            nc_files.append(rel)
        if fp.suffix.lower() in (".tsv", ".csv") and is_opt_b and rel.startswith("data/"):
            sep = "\t" if fp.suffix.lower() == ".tsv" else ","
            cols = pd.read_csv(fp, sep=sep, nrows=0).columns.tolist()
            bad_c = [c for c in cols if any(tok in c.lower() for tok in NC_ROUTE_TOKENS)]
            if bad_c:
                nc_cols.append((rel, bad_c))
            if any(pat in low for pat in WIDE_PER_VARIANT_PATTERNS):
                bad_comp = [c for c in cols if c in NC_COMPOSITE_COL_EXACT]
                if bad_comp:
                    nc_comp_cols.append((rel, bad_comp))

        if fp.suffix.lower() in BINARY_EXTS or fp.name.startswith("verify_"):
            continue
        checked += 1
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for ln, line in enumerate(txt.splitlines(), 1):
            if CJK_RE.search(line):
                cjk_hits.append(f"{rel}:{ln}")
            if LOCAL_ABS_PATH_RE.search(line):
                path_hits.append(f"{rel}:{ln}")

    hata_12 = pd.read_csv(root / "data/arsenal/04_mode2_selectivity_flip/stage0c_public_and_hata/hata_a0a5j6na45_constructs_12panel.tsv", sep="\t")
    assert len(hata_12) == 12
    assert set(hata_12["construct"].tolist()) == {
        "WT", "W64V", "W64T", "F92A", "F92V", "G234I", "G234H",
        "W64V/F92A", "W64V/F92V", "W64V/F92A/G234H", "W64V/F92V/G234H", "W64V/F92V/G234I",
    }
    hata_kin = pd.read_csv(root / "data/arsenal/04_mode2_selectivity_flip/stage3a_kinetics_full/g8_hata/g8_hata_a0a5j6na45_kinetics_12panel.tsv", sep="\t")
    assert len(hata_kin) == 12
    feat_df = pd.read_csv(root / "data/gap_f/hata_a0a5j6na45_12constructs_precomputed_3d_features.tsv", sep="\t")
    assert len(feat_df) == 12
    pose_df = pd.read_csv(root / "data/gap_f/hata_a0a5j6na45_docked_1acetonaphthone_pose_13heavy.tsv", sep="\t")
    assert len(pose_df) == 13
    fasta_txt = (root / "data/reference_sequences_YJD229_HabA_HaTA.fasta").read_text(encoding="utf-8")
    assert fasta_txt.count(">") == 4 and "A0A5J6NA45" in fasta_txt
    haba111 = pd.read_csv(root / "data/arsenal/03_mode1_true2d_pareto/stage2c_own_cases/HABA_master111_oof_table.tsv", sep="\t")
    assert len(haba111) == 111

    for py_name in ("recompute_all_tier2.py", "reproduce_fig8_and_figs14_panels.py"):
        assert (root / py_name).is_file(), f"Missing required script: {py_name}"
        recomp_txt = (root / py_name).read_text(encoding="utf-8")
        tree = ast.parse(recomp_txt)
        doc_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
                if isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                    doc_nodes.add(node.body[0].value)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in doc_nodes:
                low_s = node.value.lower()
                for tok in ("07_delivery", "source_data.csv", "summary_locks"):
                    assert tok not in low_s, f"Forbidden string literal {tok} in {py_name}: {node.value}"

    assert not bad_files, f"Forbidden files: {bad_files[:10]}"
    assert not cjk_hits, f"CJK hits: {cjk_hits[:10]}"
    assert not path_hits, f"Workstation path hits: {path_hits[:10]}"
    assert not nc_files, f"Option B NC files: {nc_files[:10]}"
    assert not nc_cols, f"NC-excluded Tier-2a NC/Proust columns: {nc_cols[:10]}"
    assert not nc_comp_cols, f"NC-excluded Tier-2a precomputed NC-derived composite columns: {nc_comp_cols[:10]}"

    ed = "NC_Excluded_OpenSource_Tier2a" if is_opt_b else "OptionA_Full"
    print(f"[PRIVACY_AND_MANIFEST_PASS] {ed} (v2.2.2): checked={checked} text files, sha256_verified={len(rows)}/{len(rows)}, CJK=0, paths=0, public_HaTA_A0A5J6NA45=True, nc_leaks=0, proust_leaks=0, nc_composite_leaks=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
