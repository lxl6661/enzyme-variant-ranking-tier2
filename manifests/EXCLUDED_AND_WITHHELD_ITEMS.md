# Excluded, Withheld, and License-Separated Items (OptionB, v2.0.2)

1. **CC1012 Construct and Structural Ledgers (disclosed)**:
   - All `12/12` `CC1012` constructs (`P_W01..P_W03` and `P_D01..P_D09`), all `93/93` dual-channel screening variants (`V01..V93`), cross-subunit homodimer coordinates, docking ledgers, and all `22` atoms of AutoDock Vina docked `UNL` (`data/gap_f/cc1012_unl_22atoms_7ypn_BD_docked.tsv`, `C11H10O`, `PDB 7YPN M9` Chains `B+D`) are disclosed in full. Public reference sequences are in `data/reference_sequences_YJD229_HabA_CC1012.fasta`.
2. **Withheld Raw Replicate Logs and Unpublished Leads**:
   - Unrecorded raw `HabA` (`O52214`) replicate assay logs (`L22A/I119Q` `n = 17` g/L `3AHAP` product panel) remain withheld (`master = 111` WT singles included; primary screen `Model-6 N = 1` excluded from Welch t-tests; companion replicated means/SDs for `Mechanistic-11` summarized in Main Figure 8, Table 3, Supporting Table S5, and `SI_S1_to_S14_Source_Data.xlsx`).
   - Unpublished downstream `|R-ee| >= 95%` CC1012 follow-up optimization leads remain withheld.
3. **Excluded Metadata and Audit Files**:
   - Internal JSON/PY/MD metadata files containing local workstation paths or non-ASCII annotations excluded.
   - Pre-computed delivery tables and legacy source-data CSVs excluded.
4. **Tier-3 Upstream Assets Excluded**:
   - Model checkpoints, MSAs, raw PDB structures, and Stage 1 predictor inference wrappers (>6 GiB; third-party terms) excluded.
5. **Non-Commercial and Copyleft License Boundaries**:
   - `DeltaCata-DB` (`CC-BY-NC-ND-4.0`): excluded.
   - `CatOpt` and `TmProt` numerical scores: tagged `OPEN_SOURCE_GPL3_DERIVED_SCORES`.
   - `ESM-C`, `ESM-3`, `ProtSSN`, `ThermoFusion`: EXCLUDED/STRIPPED (106 raw CSVs excluded, 406 columns stripped across 66 wide TSVs).
