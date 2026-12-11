# Clean-Room Release & External Access Status (OptionB, v2.1.0)

- **Local Clean-Room Verification (`v2.1.0`)**: **PASS** (`verify_package_hygiene.py` `rc=0`, `run_all_cleanroom_checks.py --mode full-recompute` `rc=0`, `run_all_cleanroom_checks.py --mode summary-check` `rc=0`, missing-file pre-flight `rc=2`).
- **External Reviewer Access**:
 - Prepared for direct upload under ACS Paragon Plus (`Supporting Information for Review Only`) for offline referee execution (verify local SHA-256 digests against `README_for_Reviewers.docx`).
 - Public GitHub repository (`https://github.com/lxl6661/enzyme-variant-ranking-tier2`): hosts live `v2.1.0` open-license release (synchronized to the finalized permissive asset upon submission, listing PDB `7YPN` as the sole bundled HaTA coordinate file; standalone Zenodo DOI pending acceptance).

| Asset Scope | Reproducibility Tier | Package Status | Key Verified Metric |
|---|---|---|---|
| `./data/` per-variant CSV/TSVs | **Tier 2** (Per-Variant Recomputation) | Included & SHA-256 verified | Mode 1 K=10 DualTop25 = `0.2727 (30/110)`; HaTA 3D Homodimer LOCO = `11/12 (AUC 0.9259)` vs Monomer `7/12 (AUC 0.6667)`; ThermoMPNN-D `dDim` `rho = +0.8042` |
| `05_mechanism_ledger/`, `table3_33route_latency_vram.tsv` | **Tier 1** (Summary Ledger Integrity Check) | Included (`--mode summary-check` prints 4-ledger byte/row inventory in place) | 33-route RTX 5080 latency & HaTA 12-residue sub-pocket ledger inventory |
| Raw `HabA` primary-plate replicate logs & >6 GiB model weights | **Excluded (>6 GiB) / Tier 3** | Excluded (`manifests/EXCLUDED_AND_WITHHELD_ITEMS.md`) | Summarized transparently in Table 3 & Supporting Table S5 |
