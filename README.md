# Predicting Enantioselectivity and Ranking Enzyme Variants for Activity and Stability: Tier-2a Clean-Room Reproducibility Package (NC-Excluded Open-Source Archive, v2.2.4)

## 1. Scope and Three-Tier Reproducibility Boundary
- **Single-Archive Submission Policy**: **ONLY** this NC-Excluded Open-Source Tier 2a Archive (`ACSSynthBiol_Supporting_Info_Review_Only_Permissive_Tier2.zip`, `v2.2.4`) is supplied for peer review and public release. `Tier 2b` (non-commercial precomputed outputs: `ESM-C`, `ESM-3`, `ProtSSN`, `Proust` [PolyForm Noncommercial 1.0.0], `DeltaCata-DB`) is **WITHHELD / NOT SUPPLIED** (`ThermoFusion` [MIT code / CC-BY-4.0 weights] is restored in Tier 2a v2.2.4 staging TSVs while remaining excluded at runtime from `LeakFree3` ensembles due to ProThermDB/FireProtDB overlap).
- **Tier 2a (NC-Excluded Per-Variant CPU Recomputation, this archive)**: `recompute_all_tier2.py` recomputes NC-excluded reduced-input benchmarks exclusively from staged open-source per-variant CSV/TSV inputs under `./data/` with zero NC routes, zero `Proust` cells, zero precomputed NC-derived composite columns, and clean `Perm3` (`ThermoMPNN + ThermoMPNN-D + RaSP`) Pareto coordinates for `YJD229` and `HabA` (`Mode I 30/110 vs. 28/110`, `0.2727`; `PG30 = 0.5318`; strict leak-free `PTMUL-D 536 = 0.5544` / `362 = 0.5829`, `M1261 dedup 1,005 = 0.4807`; `HaTA C2 homodimer LOCO = 11/12`, `AUC = 0.9259`; 5-round closed-loop active learning scripts & tables under `active_learning_repro/`).
- **Tier 1 (Full-Input Summary & Structural Verification)**: Full-input headline comparisons involving withheld non-commercial predictors (`Mode I 37/110 vs. 30/110`, `0.3364`, `BH q = 0.0577`, exact `Wilcoxon P = 0.1875`) are documented in locked summary tables (`Table S10` and `Source_Data_All_Figures.xlsx`) and are not independently recomputable from the public archive. `run_all_cleanroom_checks.py --mode summary-check` audits four core summary ledgers in place.
- **Public Fold-Type I Transaminase Validation (`HaTA`, `UniProt A0A5J6NA45`, `n = 12`)**: Complete unredacted 12-variant experimental dataset (`N = 3`, `5 g DCW/L`, `20% DMSO v/v`, `0.1% v/v diethylamine [DEA]` on `Chiralcel OX-3`), modeled as an unminimized AlphaFold DB v6 `C2` homodimer superposed onto `PDB 7YPN` (`CA RMSD = 0.77 A`, `mean CA confidence = 96.8`, `BSA = 5,459.7 A^2`/subunit, `335.0 A^3` cavity, 24 inter-chain heavy / 4 backbone clashes < 2.2 A disclosed; docked `1-acetonaphthone` clash-free >= 3.04 A).
- **Tier 3 (From-Model-Weights Inference)**: Upstream raw model checkpoints and MSAs (>6 GiB) are excluded.

## 2. Archival Status (`v2.2.4` Supplied for Review; Public GitHub Update & Standalone Zenodo DOI Pending)
- **Archival Repository & Version Diff (`v2.2.4` vs. `v2.2.3`)**: Supplied for peer review as Tier 2a archive `v2.2.4` (local clean-room verified; all non-YJD229 benchmark outputs remain identical to `v2.2.3`, whereas the YJD229 prospective wet-lab ledger has been substantively updated to true `N = 3` biological replicates across all 102 verified HPLC peak areas [93 variant + 9 batch-matched WT controls archived directly in `YJD229_prospective_n31_separate.tsv` and cross-checked in `recompute_all_tier2.py`] under Formula 2 `g/L -> mmol/L`, including the author-verified `V132H` Tube 3 / cell `F29` primary HPLC peak area `19,225,786` correcting single-digit entry typo `192,257,861`; public repository https://github.com/lxl6661/enzyme-variant-ranking-tier2 hosts prior `v2.2.3`, with `v2.2.4` public upload pending final submission and standalone Zenodo DOI pending acceptance).

## 3. Authors, Affiliation, and Funding
- **Authors**: Heng Tang, Xiao-Long Li, Jia-Meng Su, Jia-Dong Yu, Rui-Hua Chen, Feng Cheng, Ya-Ping Xue*, and Yu-Guo Zheng (State Key Laboratory of Green Chemical Synthesis and Conversion, College of Biotechnology and Bioengineering, Zhejiang University of Technology, 18 Chaowang Road, Hangzhou 310014, P. R. China; corresponding author: Prof. Ya-Ping Xue, xyp@zjut.edu.cn, ORCID 0000-0003-0370-2502)
- **Funding**: Supported by the National Key Research and Development Program of China (2021YFC2102100; 2025YFC3409604) and the National Natural Science Foundation of China (No. 32101888).

## 4. Clean-Room Verification Commands (Pure CPU, Zero Network)
```bash
pip install -r requirements.txt
python -B verify_package_hygiene.py
python -B run_all_cleanroom_checks.py --mode full-recompute
python -B run_all_cleanroom_checks.py --mode summary-check
```

## 5. Additional Standalone Verification Modules (v2.2.4)
- `stage1_workflow/`: Hardened new-enzyme preprocessing, verified model registry (`stage1_model_registry.tsv` with live upstream URLs, `Proust` skipped under NC policy, `CatOpt --task tm` [`SizheQiu/CatOpt`], and `mckcat_local` 10-checkpoint disclosure), and L1/L2/L4 + NC-governed `stage2_rank_new_enzyme.py` with runnable demo.
- `venusmuthub_pipeline/`: Controlled **7-arm** NC-excluded open-source 3D chiral feature extraction and 5-fold anchor-grouped CV.
- `active_learning_repro/`: 5-round closed-loop active-learning scripts and verified Perm-11 / Full-14 TSVs.
- `run_lowN_matched_20seed.py`: Matched 20-seed PG20/PG30 few-shot learning curves and paired contrasts.
- `generate_hata_5features.py`: Standalone PDB-to-5-feature geometric generator for HaTA (`UniProt A0A5J6NA45`).
- `CLAIM_TO_COMMAND_INDEX.md`: Direct mapping from manuscript claims to executable commands and tiers.
