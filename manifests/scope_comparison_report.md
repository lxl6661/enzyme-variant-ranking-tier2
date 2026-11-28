# Reproducibility Scope: Byte-Level Three-Tier Breakdown (Cohort A + Cohort B)

This report documents the exact file counts across the Candidate Option A archive (`525` files), Permissive Option B archive (`445` files), clean Cohort B L3 core (`321` files), and full `~6.18 GiB` upstream Tier-3 runtime tree.

---

## 1. Scope Overview

| Scope | Contents | File Count | Uncompressed Size | Status in Archival Bundles |
|---|---|---:|---:|---|
| **Option A (Full Dual-Cohort Tier-2)** | `data/cohort_a/` (`87` files, `96,571` held-out) + Cohort B L3 (`321` files, `92,746` held-out) + `data/pg20_public_scores/` (`71` files incl. `17` EasIFA & `20` GPL-3.0 CatOpt) + Tier-1 ledgers (incl. anonymized `6,916`-variant dual-scaffold SSM summaries)/figures/scripts (`46` files) | **525** | **124.32 MiB** raw | Full dual-cohort `float64` Tier-2 + Stage 2.3 Guardrail + 5-round AL/Site/Bias/BLOSUM62/Winner's Curse |
| **Option B (Permissive Public Edition)** | Identical to Option A minus `80` non-commercial CSVs (`20` `esmc_zeroshot` + `20` `esm3_zeroshot` under EvolutionaryScale Cambrian Non-Commercial License; `40` `protssn` under CC-BY-NC-ND-4.0); retains `CatOpt` (GPL-3.0) in `pg20_public_scores/` | **445** | **112.03 MiB** raw | Full Cohort A evaluation + `permissive-11` Cohort B Tier-2 (`0.5197 vs. 0.4483`) |
| **Clean Cohort B L3 Core Subset** | `data/cohort_b_assays.json` (`742 B`) + `data/09_labels/` (`20`) + `data/10_training/` (`20`) + `data/l3_route_scores/` (`280`) | **321** | **83,927,010 B** (`80.04 MiB`) | Core Cohort B Table 1 (`94,746` total / `92,746` held-out) |
| **Full Upstream Tier-3 Cache (Excluded)** | MSAs (`1,996.26 MiB`), PDBs, `.pt` tensors, `.a2m` alignments, and pretrained checkpoints | **7,997** | **6,632,431,026 B** (`~6.18 GiB`) | Excluded from public archival bundles |

---

## 2. Manifest & Script Hygiene Guarantees

- All `20` workstation-specific `.task.json` files (`1,095,596 B`) are replaced by sanitized `data/cohort_b_assays.json` (`742 B`).
- `502` data and summary lock files (`402` permissive, `20` GPL-3.0, `80` non-commercial in Option A) are SHA-256 verified against `manifests/input_manifest.csv`, while all `525` (Option A) / `445` (Option B) archive files are indexed in `OPTION_A_MANIFEST_SHA256.tsv` and `OPTION_B_MANIFEST_SHA256.tsv`.
- Every script runs with zero environment variables and produces zero CJK strings, local workstation paths, or hidden `.pyc` bytecode during verification.
