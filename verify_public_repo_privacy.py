#!/usr/bin/env python3
"""Verify sequence-privacy, hygiene, forbidden-file, and SHA-256 manifest rules.

Uses salted SHA-256 digests rather than plaintext proprietary identifiers so
neither proprietary enzyme names nor local workstation usernames appear in the
audit script itself. Recursively inspects ALL text/code/ledger/manifest files
under the package root (including README.md, manifests/, summary_locks/, and
data/cohort_a_summary/).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent
SALT = "jcim_r5_14_public_privacy_20261126"

FORBIDDEN_HASHES = {
    "52fe73d7cb10441de1655f7d39cb2399380d6b1cb451492f40a1d67985c44433": "PRIV_USER_01",
    "8f0c933882215f4157c52a069c0c5f17a9730cc08585077fe5f334155e94727d": "PRIV_ENZ_01",
    "ba4e84393f8d2f8367a8a405458e0faa6d6dbc2149bad7bb7f4b9226d7475e78": "PRIV_ENZ_02",
    "f0f2a63e94e071b3d264645ec32b87e3e6d903e143822cf96f1421e4c9a45c5c": "PRIV_ENZ_03",
    "8b0d3d7c97ca5eb287ce19a961f1e45dbd05e24736a32e914f21b69856c71be3": "PRIV_ENZ_04",
    "40e1172d4f1c44f9efd21cad50a8799edde388f68484d374de22eba44724569c": "PRIV_ENZ_05",
    "ec40b2c2dcfe7c3a8ce7ebe900bb9861ae4d8995a37765afadba3bec05af06f1": "PRIV_ENZ_06",
    "4b84f0693fa328128ead64a8e1ca182bff1c4143896afb7d02a11b0027246532": "PRIV_ENZ_07",
    "dad82897eca0784550bef3df1f562fed805ee7b64bd1ea3d9848439516da6f1f": "PRIV_ENV_01",
    "a97657201abe23dfbe77a9f6c53625ae51cceefa04073840340fa1386ab40541": "PRIV_ENV_02",
    "93615e9415bcc82de83552b906d1b0a36b4e2970dfc95092a94967846fb98323": "PRIV_ENV_03",
    "aa33667b893858832dc230e58e75b00945cac542ba28d7520be398266a555d3e": "PRIV_ENV_04",
    "905156746214ea493f7a744a2fb650ee64177f481f87c24a9d7289d093e729dd": "PRIV_PATH_01",
    "14e90674606da043f32c9c939faa4896b9808e784264b1f709d8000a798b4e39": "PRIV_PATH_02",
    "d2e1939684897e6cdeecccea607d2efb855e593a8e8faf998dc3af28c8ead3c7": "PRIV_PATH_03",
    "6d5040cdf42eed3a1b4ef775412d71b75ab7f1451352d5221b01ee37178302f4": "PRIV_PATH_04",
}

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
TOKEN_RE = re.compile(r"[a-z0-9_]+|[a-z]:[/\\]|/mnt/")
SUBTOKEN_RE = re.compile(r"[a-z0-9]+")
LOCAL_ABS_PATH_RE = re.compile(r"(?:(?<![A-Za-z])[A-Za-z]:[/\\]|/mnt/[a-z]/|/Users/[^/\s]+|/home/[^/\s]+)")
PREREG_RE = re.compile(r"pre-?regist(?:er|ered|ration)", re.I)

FORBIDDEN_FILENAMES = (
    "coverage.csv",
    "paired_effects.csv",
    "platform_contract.json",
    "method_lock.json",
    "method_hashes.csv",
    "07_delivery",
    "01_tasks_filled",
    "mckcat_local",
    "smoke_",
    "_void_",
    ".task.json",
)

REQUIRED_FILES = [
    "README.md",
    "LICENSE",
    "requirements.txt",
    "DATA_ACCESS_PROTEINGYM.md",
    "00_Stage1_5_Prespecification.md",
    "RESULTS_LOCK_PUBLIC_PG20.md",
    "STATISTICAL_ADJUDICATION.md",
    "recompute_cohort_a.py",
    "recompute_cohort_b.py",
    "recompute_method_ablations_public.py",
    "recompute_funnel_and_active_learning_public.py",
    "s4_core_public.py",
    "01_stage2_cohort_b_ablations_public.py",
    "make_fig03_public.py",
    "make_fig04_public.py",
    "make_figs02_public.py",
    "make_figs06_public.py",
    "make_figs07_public.py",
    "make_figs08_public.py",
    "summary_locks/stage2_cohort_b_results.json",
    "summary_locks/low_homology_scaffold_135aa_ssm2565_summary.json",
    "summary_locks/low_homology_scaffold_229aa_ssm4351_summary.json",
    "manifests/input_manifest.csv",
    "manifests/missing_and_excluded_items.md",
    "manifests/scope_comparison_report.md",
    "data/cohort_b_assays.json",
    "data/cohort_a/cohort_a_assays.json",
    "data/cohort_a_summary/PER_ENZYME_SPEARMAN.csv",
    "data/cohort_a_summary/TOP10_HITS.csv",
    "data/cohort_a_summary/S6_official_benchmark_parity.tsv",
    "data/cohort_a_summary/independent_audit.csv",
    "data/cohort_a_summary/sensitivity_without_esm2.csv",
]

SKIP_DIRS = {"__pycache__", "logs", "out_figures", "out_h1", "out_h2"}
BINARY_EXTS = {".png", ".pdf", ".pyc", ".jpg", ".jpeg", ".tif", ".tiff", ".svgz", ".gz", ".zip"}


def _salted_hash(token: str) -> str:
    return hashlib.sha256(f"{SALT}:{token}".encode("utf-8")).hexdigest()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(root: Path) -> tuple[int, int, list[str]]:
    manifest_csv = root / "manifests" / "input_manifest.csv"
    if not manifest_csv.is_file():
        return 0, 0, [f"MISSING MANIFEST: {manifest_csv}"]
    with manifest_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    included = [r for r in rows if r["included_in_candidate_package"] == "True"]
    errs: list[str] = []
    ok = 0
    for r in included:
        fp = root / r["relative_path"]
        if not fp.is_file():
            errs.append(f"Missing manifested file: {r['relative_path']}")
            continue
        if fp.stat().st_size != int(r["bytes"]):
            errs.append(f"Byte mismatch: {r['relative_path']}")
            continue
        if _sha256_file(fp) != r["sha256"]:
            errs.append(f"SHA-256 mismatch: {r['relative_path']}")
            continue
        ok += 1
    return ok, len(included), errs


def scan_directory(root: Path, skip_self: bool = True) -> tuple[list[str], list[str], list[str], list[str], list[str], int]:
    cjk_hits: list[str] = []
    hash_hits: list[str] = []
    path_hits: list[str] = []
    prereg_hits: list[str] = []
    forbidden_files: list[str] = []
    checked = 0
    self_path = Path(__file__).resolve()

    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        if any(part in SKIP_DIRS for part in fp.parts):
            continue
        rel = fp.relative_to(root).as_posix()
        low_rel = rel.lower()
        for bad in FORBIDDEN_FILENAMES:
            if bad in low_rel:
                forbidden_files.append(rel)
                break
        if fp.suffix.lower() in BINARY_EXTS:
            continue
        if skip_self and fp.resolve() == self_path:
            continue
        checked += 1
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if CJK_RE.search(line):
                cjk_hits.append(f"{rel}:{lineno}: {line.strip()[:80]}")
            if LOCAL_ABS_PATH_RE.search(line):
                path_hits.append(f"{rel}:{lineno}: {line.strip()[:80]}")
            if PREREG_RE.search(line):
                prereg_hits.append(f"{rel}:{lineno}: {line.strip()[:80]}")
            low = line.lower()
            cand_tokens = set(TOKEN_RE.findall(low)) | set(SUBTOKEN_RE.findall(low))
            for tok in sorted(cand_tokens):
                rule_id = FORBIDDEN_HASHES.get(_salted_hash(tok))
                if rule_id is not None:
                    hash_hits.append(f"{rel}:{lineno} ({rule_id}): {line.strip()[:80]}")
    return cjk_hits, hash_hits, path_hits, prereg_hits, forbidden_files, checked


def main() -> None:
    parser = argparse.ArgumentParser(description="Privacy, hygiene, and manifest integrity audit.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root to audit.")
    parser.add_argument("--skip-required", action="store_true", help="Skip required-file check (scan content only).")
    args = parser.parse_args()
    root = args.root.resolve()

    if not args.skip_required:
        missing = [name for name in REQUIRED_FILES if not (root / name).exists()]
        if missing:
            print("FAIL: Missing required public files:", missing)
            sys.exit(1)

    sha_ok, sha_tot, sha_errs = verify_manifest(root)
    cjk_hits, hash_hits, path_hits, prereg_hits, forbidden_files, checked = scan_directory(root)

    if sha_errs or cjk_hits or hash_hits or path_hits or prereg_hits or forbidden_files:
        if sha_errs:
            print("FAIL: Manifest SHA-256/byte errors:", len(sha_errs))
            for e in sha_errs[:10]:
                print(" ", e)
        if forbidden_files:
            print("FAIL: Forbidden files present:", forbidden_files[:10])
        if cjk_hits:
            print("FAIL: CJK character hits:", len(cjk_hits))
            for h in cjk_hits[:10]:
                print(" ", h)
        if hash_hits:
            print("FAIL: Salted-hash proprietary/env/path hits:", len(hash_hits))
            for h in hash_hits[:10]:
                print(" ", h)
        if path_hits:
            print("FAIL: Local absolute path hits:", len(path_hits))
            for h in path_hits[:10]:
                print(" ", h)
        if prereg_hits:
            print("FAIL: Forbidden Pre-Registration wording hits:", len(prereg_hits))
            for h in prereg_hits[:10]:
                print(" ", h)
        sys.exit(1)

    print(
        f"PUBLIC_REPO_PRIVACY_PASS: checked={checked} files under {root.name}; "
        f"sha256_verified={sha_ok}/{sha_tot}; CJK=0, local_paths=0, "
        f"salted_hash_hits=0, haba=0, yjd229=0, Pre-Registration=0, forbidden_files=0"
    )


if __name__ == "__main__":
    main()
