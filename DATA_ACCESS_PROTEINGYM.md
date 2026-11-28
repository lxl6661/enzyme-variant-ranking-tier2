# ProteinGym v1.3 Input Access and Staging Guide

This standalone reproducibility package (`repro_package`) bundles all files required for **Tier 1 summary/figure auditing** and **Tier 2 dual-cohort per-variant `float64` recomputation** (Cohort A: `96,571` held-out variants; Cohort B: `92,746` held-out variants across `94,746` total variants minus `2,000` `train100` labels) directly under `./data/` and `./summary_locks/`, so all scripts execute cleanly out of the box with zero external environment variables.

## 1. Upstream Dataset & License

- **Benchmark**: ProteinGym v1.3 substitutions (`Notin et al., NeurIPS 2023`)
- **Official repository / portal**: `https://proteingym.org/` and `https://github.com/OATML-Markslab/ProteinGym`
- **License**: MIT License for ProteinGym benchmark scripts and DMS substitution labels. Upstream predictor checkpoints and derived score tables in Option A are governed by their respective licenses:
  - **MIT / Apache-2.0**: `ESM-2`, `ESM-1v`, `ESM-1b`, `Tranception`, `Tranception-R`, `GEMME`, `SaProt`, `ThermoMPNN`, `ThermoMPNN-D`, `RaSP`, `JanusDDG`, plus permissive auxiliary channels (`EasIFA`, `AlphaFold2 dynamics_bfactor`, `DLKcat`, `TmProt`).
  - **GPL-3.0**: `CatOpt` (`data/pg20_public_scores/*.catopt__catopt.csv`, retained in `pg20_public_scores/`).
  - **EvolutionaryScale Cambrian Non-Commercial License**: `esmc_zeroshot` (`ESMC-600M`) and `esm3_zeroshot` (`esm3-sm-open-v1`) (`40` Cohort B L3 CSVs; Option A only).
  - **CC-BY-NC-ND-4.0**: `protssn` (`20` Cohort B L3 CSVs + `20` Cohort A raw route CSVs; Option A only).

## 2. Bundled Local Directory Layout (`./data/` and `./summary_locks/`)

```text
data/
  cohort_a/                                           # 87 Cohort A Tier-2 files (labels, splits, 62 raw CSVs, Stage-1 predictions)
  cohort_a_summary/                                   # 5 clean English-only Cohort A Tier-1 summary ledgers
  cohort_b_assays.json                                # Sanitized list of 20 Cohort B ProteinGym v1.3 assay IDs
  09_labels/<ASSAY_ID>.csv                            # 20 ProteinGym v1.3 DMS label CSVs (94,746 total variants)
  10_training/<ASSAY_ID>.train100.csv                 # 20 locked train100 splits (2,000 variants; lexicographical site-collapsed)
  l3_route_scores/<ASSAY_ID>.<ROUTE>__<ROUTE>.csv     # 280 verified Layer-L3 score CSVs across 14 predictors (Option A; 220 in Option B)
  pg20_public_scores/                                 # 71 auxiliary L1/L4 CSVs (17 easifa, 20 dynamics_bfactor, 13 dlkcat, 1 tmprot, 20 GPL-3.0 catopt)
  pg20_delivery/                                      # 10 locked Cohort B summary TSVs
  fig02_cross_axis_and_landscape/source_data.csv      # Figure S2a source data
  fig03_dual_cohort_2x2/source_data.csv               # Figure 3 source data
  fig04_guardrail_tradeoff/                           # Figure 4 source data + trpc_spotlight.png
  figs01_pg20_small_budget_and_collinearity/          # Figure S2b/c source data
summary_locks/
  stage2_cohort_b_results.json                        # Deterministic Cohort B Stage 2 ablation JSON lock
```

## 3. Excluded Upstream Assets (Tier 3 & Confidential Laboratory Data)

- `~6.18 GiB` upstream MSAs, PDBs, `.pt` / `.a2m` caches, and model weights (Tier 3 inference).
- `17` `mckcat_local` (`22.78 MiB`) and `13` `catapro` CSVs (excluded from minimal L3 + Guardrail bundle; summary tables retained).
- Proprietary laboratory enzymes, raw single-well plate exports, and `ON HOLD` subsets.

## 4. Included 20 Cohort B Assays

`AACC1_PSEAI_Dandage_2018`, `AMIE_PSEAE_Wrenbeck_2017`, `BLAT_ECOLX_Deng_2012`, `CBS_HUMAN_Sun_2020`, `DYR_ECOLI_Nguyen_2023`, `HEM3_HUMAN_Loggerenberg_2023`, `HXK4_HUMAN_Gersing_2022_activity`, `KKA2_KLEPN_Melnikov_2014`, `LGK_LIPST_Klesmith_2015`, `MK01_HUMAN_Brenan_2016`, `MTH3_HAEAE_RockahShmuel_2015`, `NUD15_HUMAN_Suiter_2020`, `OTC_HUMAN_Lo_2023`, `PA_I34A1_Wu_2015`, `PTEN_HUMAN_Mighell_2018`, `RASH_HUMAN_Bandaru_2017`, `RDRP_I33A0_Li_2023`, `TPK1_HUMAN_Weile_2017`, `TRPC_THEMA_Chan_2017`, `UBC9_HUMAN_Weile_2017`.
