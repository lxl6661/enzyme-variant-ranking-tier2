# Combining Model Scores for Enzyme Activity, Stability, and Selectivity with Experimental Validation: Tier-2 Clean-Room Reproducibility Package (Option B: Permissive Open-License Archive, v2.0.2)

## Scope and Reproducibility Tier
- **Tier 2 (Per-Variant Recomputation)**: `recompute_all_tier2.py` recomputes core benchmarks exclusively from staged per-variant tabular CSV/TSV files under `./data/` without reading any pre-computed delivery tables, locked result JSONs, or legacy source-data CSVs. Note (`414`-subset EnzyArena boundary): `GapA_EnzyArena_NonPG30_Struct414_*` is reaggregated from staged subset-level correlations in `data/gap_a/enzyarena_439_headtohead_wide.tsv`; per-variant correlations across those external subsets and multiplicity-adjusted q-values (e.g., `q = 0.6175`) are archived outputs not regenerated from raw variants by this command.
- **Tier 1 (Summary and Structural Reference)**: `data/gap_c/table3_33route_latency_vram.tsv` and `data/arsenal/05_mechanism_ledger/*.tsv` provide hardware timing logs and cross-subunit docking/cavity structural ledgers (zero molecular dynamics trajectories). `--mode summary-check` inventories byte sizes and row counts for four reference ledgers (`table3_33route_latency_vram.tsv`, `HABA_master111_oof_table.tsv`, `YJD229_prospective_n31_separate.tsv`, and `cc1012_patent_constructs_redacted.tsv`) without re-evaluating prospective HabA titers or Welch comparisons; the CC1012 Wells directional Fisher test and post-hoc LOCO are executed inside `--mode full-recompute`.
- **Tier 3 (Upstream Model-Weight Inference)**: Raw checkpoints, MSAs, and full PDB trees (>6 GiB) are excluded and documented in `DATA_ACCESS_AND_TIERS.md`.

## Code Scope
The code in this archive covers two-stage score calibration, ranking, and benchmark recomputation operating on staged precomputed predictor outputs. Stage 1 predictor inference wrappers and model weights are not redistributed (non-commercial or GPL-3.0 upstream terms; more than 6 GiB).

## Reference Sequences & Docked Cognate Ligand
- `data/reference_sequences_YJD229_HabA_CC1012.fasta` provides the public wild-type reference sequences used for the prospective cases: YJD229 (UniProt A0A0H3M323, PDB 3GR3), HabA wild type and the L22A/I119Q parent (UniProt O52214), the CC1012 deposited crystal scaffold (PDB 7YPN, UniProt A0ABS0SWN5), and the CC1012 93-variant SSM screening template (F64V and I322S relative to 7YPN).
- `data/gap_f/cc1012_unl_22atoms_7ypn_BD_docked.tsv` bundles all `22` atoms of AutoDock Vina docked `UNL` (`2,6-dimethyl-1H-inden-1-one`, `C11H10O`, `mode 1`, `-7.309 kcal/mol`, `d(PLP:C4A...UNL:C4) = 5.68 A`) inside `PDB 7YPN M9` Chains `B+D` alongside `data/gap_f/cc1012_wt_homodimer_sites_xyz.tsv`.
- Withheld from this archive: unpublished downstream `|R-ee| >= 95%` CC1012 follow-up leads and unrecorded raw HabA replicate logs.

## License, Endpoint Clarification, and Metric Reconciliation
- All non-commercially licensed route files and columns (`esmc`, `esm3`, `protssn`, `thermofusion`) have been excluded or stripped (`106` CSVs and `406` columns omitted). `CatOpt` and `TmProt` derived numerical scores are tagged `OPEN_SOURCE_GPL3_DERIVED_SCORES` (upstream software is GPL-3.0; plain numerical outputs are not copyleft per the FSF GPL FAQ).
- **Mode I All-11 K=10 Boundary (`Tier 2a` vs. `Tier 2b`)**: This permissive open-license edition (**Tier 2a**, excluding non-commercial `ESM-C/ESM-3/ProtSSN/ThermoFusion`) recomputes `Mode1_All11_K10_DualTop25 = 0.2727` (`30/110`, `BothGtZero = 0.6000` [`66/110`]), whereas the full peer-review edition (**Tier 2b**, Option A) recomputes `0.3364` (`37/110`, `BothGtZero = 0.6364` [`70/110`] vs. `OnlySlotA = 0.5727` [`63/110`]).
- All `12/12` `CC1012` constructs (`WT`, `F64V`, `F64T`, `F92A`, `F92V`, `G234L`, `G234V`, `F64V/F92V`, `F64V/F92A`, `F64V/F92V/G234L`, `F64V/F92A/G234L`, `F64V/F92V/G234V`), all `93/93` dual-channel screening variants, and all `7` cross-subunit docking/geometry ledgers plus the `22`-atom docked `UNL` table are disclosed in full. Thermodynamic values represent the `24 h` reversible whole-cell endpoint `apparent_endpoint_minusRTln_R_over_S_kJ_mol` at `310.15 K` on the `PDB 7YPN (M9)` parent (`CC1012_Wells_Additivity`: `0/2` doubles, `3/3` triples, two-sided Fisher `P = 0.100`; `n_mut_ROC_AUC = 1.000`; zero-shot `All-12` AUC `0.7037` [`CataPro`] and `0.6296` [`MCKcat`]; `DLKcat` `Spearman_rho = NA` [constant `0.00`]; `All12` vs `sub9_slice` vs `sub9_refit` LOCO reported explicitly).
- `HabA` (`O52214`) master WT table is locked at `n = 111` single mutants; prospective `L22A/I119Q` (`L22A/I119Q` clone lineage record) titers measure `3AHAP` product (`3-amino-2-hydroxyacetophenone`, `g/L`, whole-cell biotransformation from `3HAAP` substrate, `n = 17`), strictly separating `primary_screen_titer_g_L` (`vs 10.90` parent, `Model-6 N = 1` excluded from Welch t-tests) from `companion_plate_replicated_mean_g_L` / `sd` (`vs 11.27+-0.46` parent, `N = 2-3`, `0/11` statistically significant titer increases by two-sided Welch t-test; `I96Q` and `S103G` decreased significantly). The public publication workbook excludes restricted per-variant predictor scores (`ESM-3`, `ESM-C`, `ProtSSN`, `ThermoFusion`).
- `YJD229` prospective validation set is locked at `n = 31` raw-Excel-verified constructs across three batches (`parallel_assay_replicates_n`: `Batch 1 = 3, Batch 2 = 3, Batch 3 = 2`, `15/31 > 100% WT`, mean `101.83% WT`, `K226E = 99.96%`, `R94H` quarantined as a sequence-mismatched outlier), with `raw_mmol` denoting `3HAAP` intermediate assay readout (`mmol_equiv`, normalized to same-batch WT `Con1 = 59.94`, `Con2 = 54.33`, `Con3 = 54.30`).
- See `STATISTICAL_ADJUDICATION.md` (including `Mode1_CleanSensitivity` excluding `DYR`/`UBE4B`, `GeoStab7_nonredundant_sensitivity` dropping `S461` & `Ssym_inv`, `CoreThermo_0L_clean_slice_z_mean`, Eq. 5 `argsort(pos)` 50/50 conformal split & variant-pooled coverage, and `reproduce_fig8_and_figs14_panels.py`) and `release_status.md` for full local clean-room vs. external upload boundaries.

## Public Archive and Authors
- **Public Code Repository**: https://github.com/lxl6661/enzyme-variant-ranking-tier2 (live release `v2.0.0`; this `v2.0.2` update passes local clean-room verification and is **pending author deposit** to the same repository)
- **Archival Zenodo DOI**: https://doi.org/10.5281/zenodo.24768237 (live `v2.0.0`; concept DOI: https://doi.org/10.5281/zenodo.24622889; `v2.0.2` pending upload)
- **Authors**: Xiaolong Li and Heng Tang* (Zhejiang University of Technology, Hangzhou 310014, P. R. China; corresponding author: merlinczar@gmail.com; first author: a769472142@gmail.com)

## Quick Start (Zero Network, Pure CPU)
```bash
pip install -r requirements.txt
python -B verify_package_hygiene.py
python -B recompute_all_tier2.py
python -B reproduce_fig8_and_figs14_panels.py
python -B run_all_cleanroom_checks.py --mode full-recompute
python -B run_all_cleanroom_checks.py --mode summary-check
```
