# Stage 1.5 Local Pre-Specification of Result Interpretation Rules

- **Local Pre-Specification Timestamp (ISO-8601)**: `2026-11-25T23:34:00+08:00`
- **Status**: LOCKED PRIOR TO STAGE 2 EXECUTION
- **Rule**: All Stage 2 public benchmark computations are bound by the outcome-agnostic reporting templates below. Wording must never be altered post hoc to inflate statistical significance, rescue a null contrast, or selectively report favorable denominators.

---

## Locally Pre-Specified Interpretation Templates

### Rule 1 — `BestRoute-100` & `BestFamily-100` Regret and Top-K (`Stage 2.1a`)
- **Verification Gate**: Locked `CB-14` Cohort B Spearman means (`0.4476` / `0.4657`; `A1 - BestRoute = +0.0733 [+0.0345, +0.1179]`, `17W/3L`; `A1 - BestFamily = +0.0552 [+0.0234, +0.0931]`, `17W/3L`) must be reproduced within `<= 2e-4` before computing `Oracle-14` regret and `Top-K`.
- **Mandatory Reporting Rule**: Both equal-budget (`6.7-fold`, `0.0736` to `0.0110`) and cross-budget (`7.1-fold [cross-budget]`, `0.0777` to `0.0110`) regret ratios must be co-reported side-by-side; a bare cross-budget ratio must never appear without its `[cross-budget]` label.
- **[R5.15-RC Sign-Off Adjudication Addendum]**: Clean-room `float64` recomputation confirms `A1` mean regret `0.010977`, `BestRoute-100` mean regret `0.073632`, and `S1 (ESM-2)` mean regret `0.077672`. Dividing `0.077672 / 0.010977 = 7.0759x` (`7.08x` at 2 d.p.) yields **`7.1-fold [cross-budget]`** at 1 d.p. (even from 4-d.p. rounded inputs `0.0777 / 0.0110 = 7.0636x -> 7.1-fold`), superseding the earlier `7.0-fold [cross-budget]` label alongside equal-budget **`6.7-fold`** (`0.073632 / 0.010977 = 6.7078x -> 6.71x`).

### Rule 2 — Strict Common-Intersection `S2b vs. S2a` Gate Ablation (`Stage 2.1b`)
- Compute `S2b` vs. `S2a` on the identical per-enzyme valid-key intersection `kk_common = intersect(S2a_routes, held)`.
- If paired 95% CIs (`seed = 20261122`, plus analytic `ddof = 1` `t`-CI) exclude zero cleanly above zero, report the exact common-intersection mean difference, 95% CI, win/loss ratio, and Top-10 hit delta as direct common-sample evidence for `L1/L2/L4` gating; if a CI spans zero, explicitly note insufficient statistical evidence without claiming equivalence.

### Rule 3 — `3-Family vs. 5-Family` x `pool-z vs. rank-z` Factorial Bridge (`Stage 2.2`)
- Evaluate all 6 combinations (`{3-fam [F1+F2+F4], 4-fam [+F5_stab], 5-fam [F1..F5]} x {pool-z, rank-z}`) on Cohort B (`20` enzymes, `10` shared targets, and 5-seed `Random-100` seeds `101-105`), reporting Spearman rho, `Oracle-14 Regret`, and `Top-10` hits (`hits/10`).
- Attribute `Top-10` or rho shifts strictly where paired 95% bootstrap CIs (`seed = 20261122`) exclude zero, avoiding single-factor attribution where variance dominates across enzyme sets.

### Rule 4 — Single-Model Safety Guardrail Ablation (`Stage 2.3`)
- Evaluate `EasIFA = 0 & ThermoMPNN predicted ddG <= +1.5 kcal/mol` on single models `S1 (ESM-2)` and `SaProt` using the locked `CB-16` Cohort B harness.
- Maintain Case B title calibration whenever measured bottom-quartile DMS LoF fails to drop significantly (`P = 0.219` / `P = 1.00`), explicitly restricting guardrail claims to deterministic catalytic-site exclusion and predicted-`ddG` ceiling compliance.

### Rule 5 — Missing Artifact Fallback (`NOT_COMPUTABLE`)
- Any computation lacking verifiable per-enzyme source files must remain explicitly marked `NOT_COMPUTABLE` with `—` in table cells rather than proxy substitutes.

### Rule 6 — Zero-Label Consensus Cross-System Transfer (`Stage 2.4`)
- Evaluate unsupervised `S2b`/`S3` pool `z`-consensus blinded to experimental labels and report exact metrics without selective post hoc filtering.
