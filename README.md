# JCIM R5.15 Reproducibility Package (Option B: Permissive Open-License Archive)

This self-contained package (`repro_package_tier2_permissive`) is the **permissive-license edition** prepared for unrestricted public archival upload (Zenodo / GitHub).

## License Separation vs Full Candidate Package (Option A)

- **Excluded (80 non-commercial CSVs)**:
  - Cohort B `data/l3_route_scores/`: excluded `esmc_zeroshot` (20 CSVs, EvolutionaryScale Cambrian Non-Commercial License), `esm3_zeroshot` (20 CSVs, EvolutionaryScale Cambrian Non-Commercial License), and `protssn` (20 CSVs, CC-BY-NC-ND-4.0).
  - Cohort A `data/cohort_a/raw_route_scores/`: excluded `protssn` (20 CSVs, CC-BY-NC-ND-4.0).
- **Retained (445 clean files total)**:
  - **11 permissive Cohort B L3 routes** (`220` CSVs: `esm_zeroshot_esm2`, `esm_zeroshot_esm1v`, `esm_zeroshot_esm1b`, `tranception`, `tranception_retrieval`, `gemme`, `saprot`, `thermompnn`, `thermompnn_d`, `rasp`, `janusddg`) + `20` labels + `20` `train100` splits.
  - **Cohort B auxiliary & Guardrail channels** (`data/pg20_public_scores/`: `17` `easifa`, `20` `dynamics_bfactor`, `13` `dlkcat`, `1` `tmprot` permissive; plus `20` `catopt` GPL-3.0 derived scores).
  - **Permissive Cohort A raw scores** (`42` CSVs: `esm_zeroshot_esm2`, `tranception`, `esm_zeroshot_esm1v`) + `20` locked Stage-1 prediction tables (`data/cohort_a/predictions/`) + `TRAIN_LABELS_N100.csv` + `TEST_CANDIDATES_UNLABELED.csv` + `TEST_LABELS_RESTRICTED.csv`.
  - **Tier-1 summary ledgers (including anonymized `6,916`-variant dual-scaffold SSM summaries), verification scripts & figure source data** (`data/cohort_a_summary/`, `data/pg20_delivery/`, `data/fig*/`, `summary_locks/`, `make_fig03_public.py`, `make_fig04_public.py`, `make_figs02_public.py`, `make_figs06_public.py`, `make_figs07_public.py`, `make_figs08_public.py`).

## Verification Commands

1. `python -B verify_public_repo_privacy.py`
2. `python -B recompute_cohort_b.py --mode summary-check`
3. `python -B recompute_cohort_b.py --mode permissive-11 --out-dir ./logs`
4. `python -B recompute_method_ablations_public.py --mode permissive-11 --out-dir ./logs` (incl. `Kish_LCB`, 4-module ablations, `Kermut`-GP, 10 ML baselines, true-$N=20$ curve, and Cohort A `pool-z` bridge)
5. `python -B recompute_funnel_and_active_learning_public.py --mode permissive-11 --out-dir ./logs` (5-round Active Learning, `4,926`-site within-site ranking, Top-20 `W/F` bias, 3D orthogonality, `BLOSUM62`, & Winner's Curse)
6. `python -B recompute_cohort_a.py --out-dir ./logs`
7. `python -B make_fig03_public.py && python -B make_fig04_public.py && python -B make_figs02_public.py && python -B make_figs06_public.py && python -B make_figs07_public.py && python -B make_figs08_public.py --mode permissive-11`
