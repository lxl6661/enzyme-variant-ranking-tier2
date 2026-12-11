# Two-Stage Calibration and Routing of Pretrained Predictors for Multi-Trait Enzyme Variant Prioritization: Tier-2 Clean-Room Reproducibility Package (Option B: Permissive Open-License Archive (`Tier 2a`), v2.1.0)

## 1. Scope and Three-Tier Reproducibility Boundary
- **Tier 2 (Per-Variant Recomputation, this archive)**: `recompute_all_tier2.py` recomputes manuscript benchmarks exclusively from staged per-variant CSV/TSV inputs under `./data/` without reading precomputed delivery tables or summary locks.
- **Public Fold-Type I Transaminase Validation (`HaTA`, `UniProt A0A5J6NA45`, `n = 12`)**: Complete unredacted 12-variant experimental dataset (`WT`, `W64V`, `W64T`, `F92A`, `F92V`, `G234I`, `G234H`, `W64V/F92A`, `W64V/F92V`, `W64V/F92A/G234H`, `W64V/F92V/G234H`, `W64V/F92V/G234I`) on *Hypericibacter adhaerens* transaminase (`459 aa`, public UniProt `A0A5J6NA45`), modeled as an AlphaFold DB v6 biological `C2` homodimer (`AF-A0A5J6NA45-F1-model_v6` superposed onto Fold-Type I `C2` homodimer template `PDB 7YPN`, core `CA RMSD = 0.77 A`, `mean CA pLDDT = 96.8`, `BSA = 5,459.7 A^2` per subunit, `335.0 A^3` chiral cavity) with clash-free docked `1-acetonaphthone` (`C12H10O`, `13` heavy atoms, `min pocket clearance = 3.04 A`).
- **Tier 1 (Summary & Structural Reference)**: `run_all_cleanroom_checks.py --mode summary-check` prints the byte-size and row-count integrity inventory of four core summary ledgers (`data/arsenal/05_mechanism_ledger/hata_*.tsv` and `data/gap_c/table3_33route_latency_vram.tsv`) in place without creating `out_recomputed/` or re-deriving structural coordinates.
- **Tier 3 (From-Model-Weights Inference)**: Upstream raw model checkpoints and MSAs (>6 GiB) are excluded due to archive size and third-party model redistribution terms.

## 2. Archival Repository Status (`v2.1.0` Live GitHub Open Release; Standalone Zenodo DOI Pending)
- **Public GitHub Code & Data Repository**: https://github.com/lxl6661/enzyme-variant-ranking-tier2 (live public `v2.1.0` open-license release synchronized to the finalized permissive archive upon submission; standalone Zenodo archival DOI pending acceptance; supersedes prior baseline releases).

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

## 5. Additional Standalone Verification Modules (v2.1.0)
- `stage1_workflow/`: New-enzyme preprocessing (`stage1_preprocess_and_validate.py`), wrapper dispatch (`stage1_wrapper_dispatch.py`), and Stage 2 calibration/ranking (`stage2_rank_new_enzyme.py`) with a runnable toy demo under `stage1_workflow/examples/toy_new_enzyme_demo/`.
- `venusmuthub_pipeline/`: Controlled 11-arm 3D chiral feature extraction (`venusmuthub_extract_3d_features.py`) and 5-fold anchor-grouped CV (`venusmuthub_run_cv_ablation.py`).
- `run_lowN_matched_20seed.py`: Matched 20-seed PG20/PG30 few-shot learning curves and paired contrasts.
- `generate_hata_5features.py`: Standalone PDB-to-5-feature geometric generator for HaTA (`UniProt A0A5J6NA45`).
- `CLAIM_TO_COMMAND_INDEX.md`: Direct mapping from manuscript claims to executable commands and tiers.
