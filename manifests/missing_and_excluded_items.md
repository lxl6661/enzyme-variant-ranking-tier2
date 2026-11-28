# R5.15 Release Candidate Reproducibility Package: Excluded & Missing Items

This manifest enforces strict provenance, license, and confidentiality boundaries for the `525`-file dual-cohort Tier-2 reproducibility archive (`repro_package` Option A). Local workstation paths, development smoke/void artifacts, Tier-3 model weights (`~6.18 GiB`), and proprietary industrial enzyme records are strictly excluded.

## 1. Excluded Workstation, Development & Tier-3 Assets

| Item | Original Scope / Count / Size | Exclusion Reason |
|---|---|---|
| `01_tasks_filled/*.task.json` | 20 files, `1,095,596 B` (`1.04 MiB`) | Embedded workstation-specific local paths; replaced by sanitized `data/cohort_b_assays.json`. |
| `07_delivery/*.tsv` (as recomputation inputs) | 32 files | Pre-aggregated summary tables; `recompute_cohort_b.py --mode full-recompute` never reads `data/pg20_delivery/` or `summary_locks/`. |
| Leaky Cohort A internal metadata (`COVERAGE.csv`, `PAIRED_EFFECTS.csv`, `PLATFORM_CONTRACT.json`, `METHOD_LOCK.json`, `method_hashes.csv`) | 5 files | Excluded to prevent internal contract/CJK/local-hash metadata leakage; replaced by the 5 clean summary CSVs (`data/cohort_a_summary/`) and clean Tier-2 Cohort A CSVs (`data/cohort_a/`). |
| `*__mckcat_local.csv` & `*__catapro.csv` | 30 files | Local L4 kinetics channels outside the Tier-2 L3 + Guardrail bundle (`CatOpt`, `EasIFA`, `dynamics_bfactor`, `DLKcat`, `TmProt` are staged in `data/pg20_public_scores/`). |
| Smoke-test & voided files (`smoke_DYR_*`, `_VOID_*`) | 7 files, `16,717 B` | Development test and voided artifacts; strictly excluded. |
| Upstream MSAs, PDBs, feature tensors (`.pt`, `.a2m`), and pretrained model checkpoints | `~6.18 GiB` | Tier 3 upstream foundation-model inference assets; out of scope for downstream ranking recomputation. |
| Proprietary industrial enzyme systems | Withheld | Proprietary sequences, raw single-well plate exports, and `ON HOLD` constructs remain confidential and excluded. |

## 2. Option A vs. Option B License Separation (`80` Non-Commercial CSVs)

| Sub-Collection | Files | License / Terms | Inclusion Policy |
|---|---:|---|---|
| **Core Permissive & Auxiliary Bundle** | `425` (`402` manifested + `23` root scripts/docs) | MIT / Apache-2.0 (`11` Cohort B L3 routes, `42` Cohort A permissive routes, labels, splits, `EasIFA`, `dynamics_bfactor`, `DLKcat`, `TmProt`, scripts, locks incl. anonymized dual-scaffold Tier-1 SSM summaries) | Included in both **Option A** and **Option B** |
| **`CatOpt` Cohort B L1 Scores (`pg20_public_scores/`)** | `20` | **GPL-3.0** (`Seq2pHopt-2.0` / `CatOpt` open-source derived scores) | Included in both **Option A** and **Option B** (`445` files total in Option B) |
| **`esmc_zeroshot` & `esm3_zeroshot` (`ESMC-600M` / `esm3-sm-open-v1`)** | `40` | **EvolutionaryScale Cambrian Non-Commercial License** | Included in **Option A** for peer-review parity; **excluded from unrestricted Option B** |
| **`protssn` (Cohort B L3 + Cohort A raw)** | `40` | **CC-BY-NC-ND-4.0** (non-commercial, no derivatives) | Included in **Option A** for peer-review parity; **excluded from unrestricted Option B** |

## 3. Option B Permissive-Only Exclusions (80 Non-Commercial CSVs Removed)

- `data/l3_route_scores/*.esmc_zeroshot__esmc_zeroshot.csv` (20 CSVs): excluded for public permissive archival compliance.
- `data/l3_route_scores/*.esm3_zeroshot__esm3_zeroshot.csv` (20 CSVs): excluded for public permissive archival compliance.
- `data/l3_route_scores/*.protssn__protssn.csv` (20 CSVs): excluded (CC-BY-NC-ND-4.0).
- `data/cohort_a/raw_route_scores/*.protssn.csv` (20 CSVs): excluded (CC-BY-NC-ND-4.0).
