# Combining Model Scores for Enzyme Activity, Stability, and Selectivity with Experimental Validation — Tier-2 Clean-Room Reproducibility Package (Option B: Permissive Open-License Archive, v2.0.0)

## Scope & Reproducibility Tier
- **Tier 2 (Per-Variant Recomputation)**: `recompute_all_tier2.py` recomputes core benchmarks exclusively from staged per-variant tabular CSV/TSV files under `./data/` without reading any pre-computed `07_delivery` tables, locked result JSONs, or legacy `source_data.csv`.
- **Tier 1 (Summary & Structural Reference)**: `data/gap_c/table3_33route_latency_vram.tsv` and `data/arsenal/05_mechanism_ledger/*.tsv` provide hardware timing logs and cross-subunit docking/cavity structural ledgers (zero molecular dynamics trajectories).
- **Tier 3 (Upstream Model-Weight Inference)**: Raw checkpoints, MSAs, and full PDB trees (>6 GiB) are excluded and documented in `DATA_ACCESS_AND_TIERS.md`.

## License & Privacy Governance
- All non-commercially licensed route files and columns (`esmc`, `esm3`, `protssn`, `thermofusion`) have been excluded/stripped (`106` CSVs and `406` columns omitted). `CatOpt` and `TmProt` derived numerical scores are tagged `OPEN_SOURCE_GPL3_DERIVED_SCORES` (upstream software is GPL-3.0; plain numerical outputs are not copyleft per the FSF GPL FAQ).
- All `12/12` `CC1012` constructs (`WT`, `F64V`, `F64T`, `F92A`, `F92V`, `G234L`, `G234V`, `F64V/F92V`, `F64V/F92A`, `F64V/F92V/G234L`, `F64V/F92A/G234L`, `F64V/F92V/G234V`), all `93/93` dual-channel screening variants, and all `7` cross-subunit docking/geometry ledgers are disclosed in full.
- `HabA` (`O52214`) master WT table is locked at `n = 111` single mutants; chart-digitized `L22A/I119Q` prospective `g/L` titers (`n = 17`) are reported in Main Figure 8, Table 3, and Supporting Table S5 while unrecorded raw replicate logs remain withheld.
- `YJD229` prospective validation set is locked at `n = 31` raw-Excel-verified constructs across three batches (`8 + 6 + 17`, `15/31 > 100% WT`, mean `101.83% WT`, `K226E = 99.96%`, `R94H` quarantined as an out-of-range raw outlier).
- **Public Code Repository**: https://github.com/lxl6661/enzyme-variant-ranking-tier2 (release `v2.0.0`)
- **Archival Zenodo DOI**: https://doi.org/10.5281/zenodo.24768237 (concept DOI: https://doi.org/10.5281/zenodo.24622889)
- **Author**: Xiaolong Li, Zhejiang University of Technology, Hangzhou 310014, P. R. China (`a769472142@gmail.com`)

## Quick Start (Zero Network, Pure CPU)
```bash
pip install -r requirements.txt
python -B verify_r140_tier2_privacy.py
python -B recompute_all_tier2.py
python -B run_all_cleanroom_checks.py --mode full-recompute
python -B run_all_cleanroom_checks.py --mode summary-check
```
