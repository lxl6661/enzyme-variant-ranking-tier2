# Clean-Room Release & External Access Status (NC-Excluded Tier 2a, v2.2.4)

- **Supplied Archive Scope**: **ONLY** this NC-Excluded Open-Source Tier 2a Archive (`v2.2.4`) is supplied for peer review and public release; `Tier 2b` is **WITHHELD / NOT SUPPLIED**.
- **Local Clean-Room Verification (`v2.2.4`)**: **PASS** (`verify_package_hygiene.py` `rc=0`, `run_all_cleanroom_checks.py --mode full-recompute` `rc=0`, `run_all_cleanroom_checks.py --mode summary-check` `rc=0`, `stage1_workflow/stage2_rank_new_enzyme.py` demo `rc=0`, `venusmuthub_run_cv_ablation.py --edition permissive` `rc=0`).
- **External Reviewer Access**: Supplied for peer review (`Supporting Information for Review Only`, local clean-room verified `v2.2.4`; public repository `https://github.com/lxl6661/enzyme-variant-ranking-tier2` hosts prior `v2.2.3`, with `v2.2.4` public upload pending final submission and standalone Zenodo archival DOI pending acceptance).

| Asset Scope | Reproducibility Tier | Package Status | Key Verified Metric |
|---|---|---|---|
| `./data/` & `./active_learning_repro/` open-source CSV/TSVs | **Tier 2a** (NC-Excluded CPU Recomputation) | Included & SHA-256 verified (`0` NC/Proust/NC-composite leaks; clean `Perm3` YJD229/HabA Pareto; `3FCR` 12 corrupt rows removed) | Mode 1 K=10 DualTop25 = `0.2727 (30/110 vs. 28/110)`; `PG30 = 0.5318`; leak-free `PTMUL-D 536 = 0.5544` / `362 = 0.5829`; `M1261 dedup 1,005 = 0.4807`; HaTA C2 Homodimer LOCO = `11/12 (AUC 0.9259)`; 5-round AL Perm-11 `29.20 hits / 4.70 LoF` |
| `05_mechanism_ledger/`, `table3_33route_latency_vram.tsv`, plus `Table S10` & `Source_Data_All_Figures.xlsx` | **Tier 1** (Summary Ledger Integrity Check) | Included (`--mode summary-check`) | Full-input Mode 1 `37/110 vs. 30/110` (`BH q = 0.0577`, `Wilcoxon P = 0.1875`) |
| Non-commercial per-variant outputs (`ESM-C`, `ESM-3`, `ProtSSN`, `Proust`, `DeltaCata-DB`), raw unarchived wet-lab traces & >6 GiB weights | **Withheld Tier 2b / Excluded Tier 3** | Withheld / Not Supplied (`manifests/EXCLUDED_AND_WITHHELD_ITEMS.md`) | Summarized transparently in Table 3, Table S1, Table S5, and Table S10 |
