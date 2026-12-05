# Data Access, Licensing, and Three-Tier Boundary Specification (v2.0.2)

- **Public Code Repository**: https://github.com/lxl6661/enzyme-variant-ranking-tier2 (live release `v2.0.0`; `v2.0.2` update verified locally in clean room and **pending live public deposit**)
- **Archival Zenodo Record (`v2.0.0`)**: https://doi.org/10.5281/zenodo.24768237 (concept DOI: https://doi.org/10.5281/zenodo.24622889; `v2.0.2` pending upload)
- **Authors**: Xiaolong Li and Heng Tang* (Zhejiang University of Technology, Hangzhou 310014, P. R. China; corresponding author: merlinczar@gmail.com; first author: a769472142@gmail.com)
- **Version History Note**: Release `v1.0.1` (`10.5281/zenodo.24622890`) was the initial PG20/Cohort A baseline snapshot; `v2.0.0` is live on GitHub/Zenodo; `v2.0.1` added reference FASTAs and CataPro `log10(kcat)` columns; `v2.0.2` adds `data/gap_f/cc1012_unl_22atoms_7ypn_BD_docked.tsv` (22-atom docked `UNL` in `PDB 7YPN M9` Chains `B+D`), CC1012 Wells additivity and `All12` vs. `sub9_slice` vs. `sub9_refit` recomputation, `Mode1_All11_K10_BothGtZero`, `GeoStab7_nonredundant_sensitivity`, `STATISTICAL_ADJUDICATION.md`, and `release_status.md`.

## Three Reproducibility Tiers
1. **Tier 1 (Summary and Structural Verification)**: Locked mechanism ledgers (`05_mechanism_ledger/`) and hardware timing profiles (`table3_33route_latency_vram.tsv`).
2. **Tier 2 (Per-Variant Recomputation, this package family)**:
   - **Option A (`JCIM_Supporting_Info_Review_Only_Full_Tier2_Precomputed.zip`, Tier 2b)**: Confidential peer-review attachment including all 14/18-route per-variant scores (`ESM-C`, `ESM-3`, `ProtSSN`, `ThermoFusion` included for review only; `Mode1_All11_K10_DualTop25 = 0.3364`).
   - **Option B (`JCIM_Supporting_Info_Review_Only_Permissive_Tier2.zip`, Tier 2a) (this archive)**: Public open-license archive stripping all `ESM-C`, `ESM-3`, `ProtSSN`, and `ThermoFusion` files and columns (`106` CSVs and `406` columns removed; `Mode1_All11_K10_DualTop25 = 0.2727`). `CatOpt` and `TmProt` numerical scores are tagged `OPEN_SOURCE_GPL3_DERIVED_SCORES`. `DeltaCata-DB` (`CC-BY-NC-ND-4.0`) is excluded.
3. **Tier 3 (From-Model-Weights Inference)**: Excluded due to >6 GiB checkpoint/MSA volume, third-party model redistribution terms, and unpublished downstream follow-up optimization leads. Public reference sequences for YJD229, HabA, and CC1012 are provided in `data/reference_sequences_YJD229_HabA_CC1012.fasta`.
