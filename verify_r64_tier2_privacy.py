#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify JCIM Tier-2 Reproducibility Package privacy, license boundary, hygiene, and SHA-256 integrity."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import re
from pathlib import Path

import pandas as pd

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
LOCAL_ABS_PATH_RE = re.compile(r"(?:(?<![A-Za-z])[A-Za-z]:[/\\]|/mnt/[a-z]/|/Users/[^/\s]+|/home/[^/\s]+)")

FORBIDDEN_SUBSTRINGS_IN_NAMES = (
    "07_delivery",
    "pg20_delivery",
    "source_data.csv",
    "summary_locks",
    "smoke_",
    "_void_",
    ".pyc",
    "__pycache__",
    ".lock",
    "model-6",
    "panel-11",
)

NC_ROUTE_TOKENS = ("esmc", "esm3", "protssn", "thermofusion")
SKIP_DIRS = {"out_recomputed", "__pycache__", ".git"}
BINARY_EXTS = {".png", ".pdf", ".pyc", ".jpg", ".jpeg", ".tif", ".tiff", ".zip", ".gz"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--edition", choices=["auto", "OptionA", "OptionB"], default="auto")
    args = ap.parse_args()
    root = args.root.resolve()

    if args.edition == "auto":
        is_opt_b = "optionb" in root.name.lower() or not any((root / "data" / "pg20" / "l3_route_scores").glob("*esmc_zeroshot*"))
    else:
        is_opt_b = (args.edition == "OptionB")

    # 1. Verify SHA256_MANIFEST.tsv
    manifest = root / "manifests" / "SHA256_MANIFEST.tsv"
    if not manifest.is_file():
        sys.stderr.write(f"[PREFLIGHT_MISSING_FILES] Missing manifest: {manifest}\n")
        sys.exit(2)
    with manifest.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    manifested_paths = set()
    missing_manifested = [r["relative_path"] for r in rows if not (root / r["relative_path"]).is_file()]
    if missing_manifested:
        for rel in missing_manifested:
            sys.stderr.write(f"[PREFLIGHT_MISSING_FILES] Missing manifested file: {rel}\n")
        sys.exit(2)
    for r in rows:
        rel = r["relative_path"]
        fp = root / rel
        assert fp.stat().st_size == int(r["size_bytes"]), f"Size mismatch: {rel}"
        assert sha256_file(fp) == r["sha256"], f"SHA256 mismatch: {rel}"
        manifested_paths.add(rel)

    # 2. Scan all files for CJK, local paths, forbidden names, and Option B NC leaks
    cjk_hits, path_hits, bad_files, nc_files, nc_cols = [], [], [], [], []
    checked = 0
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        if any(part in SKIP_DIRS for part in fp.parts):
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

        if fp.suffix.lower() in BINARY_EXTS or fp.resolve() == Path(__file__).resolve():
            continue
        checked += 1
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for ln, line in enumerate(txt.splitlines(), 1):
            if CJK_RE.search(line):
                cjk_hits.append(f"{rel}:{ln}")
            if LOCAL_ABS_PATH_RE.search(line):
                path_hits.append(f"{rel}:{ln}")
            if ("R1" + "7.0") in line:
                bad_files.append(f"legacy_rev_leak:{rel}:{ln}")

    # 3. Verify full unredacted CC1012 tables (12/12 patent + 93/93 dual-channel + 7 structural TSVs) & HabA master n=111
    cc_pat = pd.read_csv(root / "data/arsenal/04_mode2_selectivity_flip/stage0c_public_and_cc1012/cc1012_patent_constructs_redacted.tsv", sep="\t")
    assert len(cc_pat) == 12 and int((cc_pat["redaction_status"] == "DISCLOSED").sum()) == 12
    cc_kin = pd.read_csv(root / "data/arsenal/04_mode2_selectivity_flip/stage3a_kinetics_full/g8_cc1012/g8_cc1012_patent_kinetics_redacted.tsv", sep="\t")
    assert len(cc_kin) == 12 and int((cc_kin["redaction_status"] == "DISCLOSED").sum()) == 12
    cc_dual = pd.read_csv(root / "data/arsenal/04_mode2_selectivity_flip/stage0c_public_and_cc1012/cc1012_dual_channel_redacted.tsv", sep="\t")
    assert len(cc_dual) == 93 and int((cc_dual["redaction_status"] == "DISCLOSED").sum()) == 93
    assert (root / "data/gap_f/cc1012_wt_homodimer_sites_xyz.tsv").is_file()
    unl_df = pd.read_csv(root / "data/gap_f/cc1012_unl_22atoms_7ypn_BD_docked.tsv", sep="\t")
    assert len(unl_df) == 22 and unl_df["element"].value_counts().to_dict() == {"C": 11, "H": 10, "O": 1}
    assert len(list((root / "data/arsenal/05_mechanism_ledger").glob("cc1012_*.tsv"))) == 6
    haba111 = pd.read_csv(root / "data/arsenal/03_mode1_true2d_pareto/stage2c_own_cases/HABA_master111_oof_table.tsv", sep="\t")
    assert len(haba111) == 111

    # 4. Verify recompute_all_tier2.py and reproduce_fig8_and_figs14_panels.py have zero code/string reference to 07_delivery or source_data.csv
    import ast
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

    assert not bad_files, f"Forbidden files: {bad_files}"
    assert not cjk_hits, f"CJK hits: {cjk_hits[:10]}"
    assert not path_hits, f"Workstation path hits: {path_hits[:10]}"
    assert not nc_files, f"Option B NC files: {nc_files[:10]}"
    assert not nc_cols, f"Option B NC columns: {nc_cols[:10]}"

    ed = "OptionB_Permissive" if is_opt_b else "OptionA_Full"
    print(f"[PRIVACY_AND_MANIFEST_PASS] {ed}: checked={checked} text files, sha256_verified={len(rows)}/{len(rows)}, CJK=0, paths=0, cc1012_all12_disclosed=True, nc_leaks=0")


if __name__ == "__main__":
    main()
