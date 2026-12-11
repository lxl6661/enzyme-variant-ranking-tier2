# Excluded, Unlogged, and License-Separated Items (OptionB, v2.1.0)

1. **100% Public Disclosure of `HaTA` (`UniProt A0A5J6NA45`, `n = 12`)**:
   - Unlike closed-source industrial scaffolds, all `12/12` `HaTA` constructs (`WT` through `W64V/F92A/G234H`), the canonical `459`-aa `UniProt A0A5J6NA45` sequence (`data/reference_sequences_YJD229_HabA_HaTA.fasta`), the AlphaFold DB v6 `C2` homodimer + docked `1-acetonaphthone` coordinates (`data/gap_f/HaTA_A0A5J6NA45_C2_Homodimer_1Acetonaphthone.pdb`), Tier-3 kinetic outputs, and zero-shot `ESM-2/1v/1b`/`JanusDDG`/`ThermoMPNN-D` scores are **100% included with zero omitted constructs**.
2. **Unlogged Raw `HabA` Primary-Plate Logs**:
   - Unrecorded raw `HabA` (`O52214`, oligomeric homology model) primary-plate per-replicate logs (`L22A/I119Q` `n = 17` `g/L` `3AHAP` panel, reported as `N = 3` triplicate means on the archived 18-bar summary plot without per-variant SDs) remain unavailable (`Model-6 N = 3` triplicate means without archived SDs excluded from Welch t-tests; companion-plate replicated means/SDs summarized in Figure 8, Table 3, and `SI_S1_to_S19_Source_Data.xlsx`).
3. **Tier-3 Upstream Checkpoints Excluded**:
   - Raw model weights (>6 GiB) and MSAs are excluded due to archive size and upstream license terms.
4. **Non-Commercial and Copyleft License Separation**:
   - `DeltaCata-DB` (`CC-BY-NC-ND-4.0`): excluded from both archives.
   - `CatOpt` and `TmProt` numerical scores: tagged `OPEN_SOURCE_GPL3_DERIVED_SCORES`.
   - `ESM-C`, `ESM-3`, `ProtSSN`, `ThermoFusion`: EXCLUDED/STRIPPED (106 raw CSVs excluded, 406 columns stripped across 66 wide TSVs) in Option B.
