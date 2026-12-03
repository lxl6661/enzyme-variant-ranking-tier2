# Data Access, Licensing, and Three-Tier Boundary Specification

- **Public Code Repository**: https://github.com/lxl6661/enzyme-variant-ranking-tier2 (release `v2.0.0`)
- **Archival Zenodo Record (`v2.0.0`)**: https://doi.org/10.5281/zenodo.24768237 (concept DOI: https://doi.org/10.5281/zenodo.24622889)
- **Version History Note**: Release `v1.0.1` (`10.5281/zenodo.24622890`) was the initial PG20/Cohort A baseline snapshot (`445` files) and is superseded by this `v2.0.0` release (`686` files) covering the complete manuscript scope (PG20, PG30, EnzyArena comparison, stability benchmarks, Mode I joint selection, and prospective YJD229, HabA, and CC1012 datasets).

## Three Reproducibility Tiers
1. **Tier 1 (Summary & Structural Verification)**: Locked mechanism ledgers (`05_mechanism_ledger/`) and hardware timing profiles (`table3_33route_latency_vram.tsv`).
2. **Tier 2 (Per-Variant Recomputation — This Package)**:
   - **Option A (`JCIM_Supporting_Info_Review_Only_Full_Tier2_Precomputed.zip`)**: Confidential peer-review attachment including all 14/18-route per-variant scores (`ESM-C`, `ESM-3`, `ProtSSN`, `ThermoFusion` included for review only).
   - **Option B (`JCIM_Supporting_Info_Review_Only_Permissive_Tier2.zip`, this archive)**: Public open-license archive stripping all `ESM-C`, `ESM-3`, `ProtSSN`, and `ThermoFusion` files and columns (`106` CSVs and `406` columns removed). `CatOpt` and `TmProt` numerical scores are tagged `OPEN_SOURCE_GPL3_DERIVED_SCORES`. `DeltaCata-DB` (`CC-BY-NC-ND-4.0`) is excluded.
3. **Tier 3 (From-Model-Weights Inference)**: Excluded due to >6 GiB checkpoint/MSA volume, third-party model redistribution terms, full-length proprietary industrial sequences, and downstream follow-up optimization leads.
