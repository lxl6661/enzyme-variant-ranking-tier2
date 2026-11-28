# Statistical Adjudication: `MK01` Top-10 Tie & `Random-100` 5-Seed Comparison

> **Locked Manuscript Policy**: All numbers already locked in R5.14 remain unmodified here. Numbers flagged as divergent or non-independent are explicitly scoped so downstream reporting does not overclaim or insert ambiguous values.

---

## 1. Adjudication of `MK01_HUMAN_Brenan_2016` GEMME Top-10 Tie (`4` vs. `284`)

### 1.1 Exact Verification on the Identical `MK01` Held-Out Pool (`n = 6,709`)
Verified directly from `data/09_labels/MK01_HUMAN_Brenan_2016.csv`, `data/10_training/MK01_HUMAN_Brenan_2016.train100.csv`, and `data/l3_route_scores/MK01_HUMAN_Brenan_2016.gemme__gemme.csv` (recorded in `recomputed_cohort_b_report.json`):

- **Held-out pool**: `6,709` variants (`6,809` total − `100` `train100`); top-decile cutoff `k_dec = ceil(0.10 * 6709) = 671`, truth threshold `DMS_score >= -6.867927`.
- **`BestRoute-100` selected route**: `gemme`.
- **Precision invariance check**: Across all `6,709` held-out variants, `gemme`'s maximum score is an exact flat ceiling at `raw_flt = 0.0` (`"0.000000"` in CSV), which standardizes to `float64 z = 1.2693579739762704` (`1.269358` at 6 decimals).
  - Strictly above cutoff (`z > 1.2693579739762704`): **`0` variants**.
  - Exact ties at rank-10 cutoff across the **full held-out set**:
    - Raw CSV `float64 == 0.0`: **`284`** variants
    - Standardized `z float64 == 1.2693579739762704`: **`284`** variants
    - Standardized `|z - z_10| <= 1e-12`: **`284`** variants
    - Rounded 6-decimal `round(z, 6) == 1.269358`: **`284`** variants
- **Ranks 1–16 sorted deterministically by `(-score, canonical_mut_key)`**:
  `A2D, A2E, A2F, A2G, A2H, A2I, A2K, A2L, [rank 9: A2M], [rank 10: A2N], [rank 11: A2P], [rank 12: A2Q], A2R, A2S, A2T, A2V`.

### 1.2 Why Prior Logs Mentioned `4` vs. `284` (Complete Resolution)
The two counts are **not contradictory**; they reported different subsets of the same plateau:
- **Boundary-window display (`4`)**: Displayed only a 4-variant illustrative window flanking ranks 9–12 (`A2M, A2N, A2P, A2Q`) around the Top-10 cutoff boundary, rather than counting all tied variants across the entire `MK01` held-out library.
- **Full held-out plateau (`284`)**: Counted the **exact number of held-out variants tied at the Top-10 boundary score across the full 6,709-variant pool (`284`)**.
- **Deterministic tie-break outcome & sensitivity**: Under deterministic `(-score, canonical_mut_key)`, `BestRoute-100` (`gemme`) selects `A2D..A2N` and achieves **`6/10`** true top-decile hits (vs. `1/10` for `A1`). Because **`52/284` (`18.31%`)** variants in that 284-variant plateau are true top-decile hits, uniform random tie-breaking yields expected hits **`1.8310/10`** (theoretical min/max across tie-break permutations: `[0, 10]`).

### 1.3 Editorial Ruling for `MK01`
- Keep locked cohort Top-10 values untouched (`3.70` vs. `2.70`, `Δ = +1.00`, 95% CI `[0.00, +1.95]`).
- When documenting the `MK01` tie boundary, state strictly that **284** held-out variants tie at `gemme`'s maximum score (`raw = 0.0`, `z = 1.269358`) on `MK01_HUMAN_Brenan_2016`, and deterministic `(-score, canonical_mut_key)` selects the 10 lexicographically earliest (`A2D`–`A2N`, `6/10` hits). Do **not** cite `4` as the full tie count.

---

## 2. Adjudication of `Random-100` Five Seeds (`101–105`)

### 2.1 Train/Held-Out Pool Identity Check
Across all 5 seeds (`101, 102, 103, 104, 105`) and all `20/20` Cohort B enzymes:
- Both `01_stage2_cohort_b_ablations_public.py` (`pool = sorted(set(lab) & set.intersection(*fam_s5))`) and `recompute_cohort_b.py` (`pool = sorted(lab)`) produce **100% identical 100-variant training sets and held-out sets (`split_identical_assays = 20/20` for every seed)**, because all 14 L3 routes have `coverage = 1.0`.

### 2.2 Exact Source of `0.5252 ± 0.0020` vs. `0.5244 ± 0.0024`
Clean-room recomputation directly confirms why the two numbers differ:
1. **`A1(own-lam)` (`01_stage2_cohort_b_ablations_public.py`; `recompute_cohort_b.py`)**: Inner 5-fold CV selects `lam` **directly on `FAMILY_A1`** (`tranception_retrieval` in `F2`). This gives **`0.525190 ± 0.002045`** (which rounds to `0.5252 ± 0.0020`, or `± 0.0021` when taking SD of 4-decimal seed means).
2. **`A1(S5-lam)` (`recompute_cohort_b.py`)**: Inner 5-fold CV selects `lam` on **`FAMILY` (`S5`)** and applies it to `FAMILY_A1`. This gives **`0.524401 ± 0.002356`** (`0.5244 ± 0.0024`).

### 2.3 Complete Per-Seed Results on Identical Splits (Clean-Room Recomputed)

#### 2.3a `A1` vs. `BestRoute-100`

| Seed | Split Match | `A1(own-λ)` $\rho$ | `A1(S5-λ)` $\rho$ | `BestRoute-100` $\rho$ | `BestFamily-100` $\rho$ | `S1 (ESM-2)` $\rho$ | $\Delta\rho$ (`own-λ` − BR) & 95% Boot CI | $\Delta\rho$ (`S5-λ` − BR) & 95% Boot CI | Top-10 (`own-λ` / `S5-λ` vs. BR; $\Delta$ CI) |
|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **101** | 20/20 | `0.524650` | `0.521497` | `0.488672` | `0.504256` | `0.444168` | `+0.035978` `[+0.015655, +0.060246]` | `+0.032825` `[+0.009314, +0.058634]` | `3.65 / 3.60 vs 3.40` (`[-0.55,+1.10]` / `[-0.65,+1.05]`) |
| **102** | 20/20 | `0.526107` | `0.526136` | `0.479353` | `0.478929` | `0.445835` | `+0.046755` `[+0.022063, +0.073049]` | `+0.046784` `[+0.022639, +0.072837]` | `4.00 / 3.95 vs 3.30` (`[-0.20,+1.55]` / `[-0.25,+1.50]`) |
| **103** | 20/20 | `0.528274` | `0.527080` | `0.498182` | `0.494197` | `0.446598` | `+0.030092` `[+0.008393, +0.052873]` | `+0.028898` `[+0.006887, +0.052016]` | `3.55 / 3.60 vs 3.70` (`[-1.05,+0.75]` / `[-1.00,+0.75]`) |
| **104** | 20/20 | `0.523231` | `0.522542` | `0.505047` | `0.501413` | `0.444544` | `+0.018184` `[+0.002370, +0.035575]` | `+0.017494` `[+0.000440, +0.035270]` | `3.70 / 3.70 vs 3.45` (`[-0.55,+1.00]` / `[-0.55,+1.00]`) |
| **105** | 20/20 | `0.523690` | `0.524751` | `0.511560` | `0.515149` | `0.445282` | `+0.012130` `[-0.004516, +0.030222]` | `+0.013191` `[-0.003060, +0.031030]` | `3.55 / 3.50 vs 3.20` (`[-0.75,+1.45]` / `[-0.80,+1.40]`) |
| **Mean ± SD** | 20/20 | **`0.5252 ± 0.0020`** | **`0.5244 ± 0.0024`** | **`0.4966 ± 0.0128`** | **`0.4988 ± 0.0134`** | **`0.4453 ± 0.0010`** | **`+0.0286` mean** (`4/5` CIs > 0) | **`+0.0278` mean** (`4/5` CIs > 0) | **`3.69 ± 0.19` / `3.67 ± 0.17` vs `3.41 ± 0.19`** (`5/5` span 0) |

#### 2.3b `A1` vs. `BestFamily-100` (5-Seed Paired Contrasts)

| Seed | `A1(own-λ) − BF` $\Delta\rho$ & 95% Boot CI (W/L; WilP) | `A1(S5-λ) − BF` $\Delta\rho$ & 95% Boot CI (W/L; WilP) | `BestFamily-100` Top-10 | Top-10 `own-λ − BF` & 95% Boot CI | Top-10 `S5-λ − BF` & 95% Boot CI |
|---:|---|---|---:|---|---|
| **101** | `+0.020394` `[+0.004833, +0.037594]` (`13W/7L`; `P=0.036234`) | `+0.017240` `[-0.001230, +0.036135]` (`13W/7L`; `P=0.069580`) | `3.75` | `-0.10` `[-1.00, +0.65]` (`8W/7T/5L`) | `-0.15` `[-1.05, +0.60]` (`8W/7T/5L`) |
| **102** | `+0.047179` `[+0.019453, +0.077173]` (`15W/5L`; `P=0.008308`) | `+0.047207` `[+0.019869, +0.076887]` (`15W/5L`; `P=0.007296`) | `3.35` | `+0.65` `[-0.50, +1.85]` (`12W/2T/6L`) | `+0.60` `[-0.50, +1.70]` (`12W/2T/6L`) |
| **103** | `+0.034077` `[+0.013622, +0.055255]` (`15W/5L`; `P=0.007296`) | `+0.032883` `[+0.012178, +0.054399]` (`14W/6L`; `P=0.013617`) | `3.85` | `-0.30` `[-1.15, +0.50]` (`7W/5T/8L`) | `-0.25` `[-1.15, +0.55]` (`7W/5T/8L`) |
| **104** | `+0.021818` `[+0.005175, +0.039920]` (`13W/7L`; `P=0.044054`) | `+0.021129` `[+0.003244, +0.040330]` (`14W/6L`; `P=0.058258`) | `4.00` | `-0.30` `[-1.05, +0.45]` (`8W/3T/9L`) | `-0.30` `[-1.05, +0.45]` (`8W/2T/10L`) |
| **105** | `+0.008541` `[-0.003750, +0.021470]` (`11W/9L`; `P=0.230513`) | `+0.009601` `[-0.002362, +0.022139]` (`11W/9L`; `P=0.216167`) | `3.60` | `-0.05` `[-1.00, +0.95]` (`8W/4T/8L`) | `-0.10` `[-1.05, +0.90]` (`7W/5T/8L`) |
| **Summary** | **`+0.0264` mean** (`4/5` CIs > 0; seed 105 spans 0) | **`+0.0256` mean** (`3/5` CIs > 0; seeds 101, 105 span 0) | **`3.71 ± 0.25`** (`0.2485` SD) | **`-0.02` mean** (`5/5` span 0) | **`-0.04` mean** (`5/5` span 0) |

### 2.4 Editorial Ruling for `Random-100`
1. **Never frame seeds `101–105` as 5 independent external validations** — they resample the same 20 Cohort B enzymes and test **within-cohort `train100` site-collapse sensitivity**.
2. Both `own-λ` and `S5-λ` yield the identical qualitative boundary: when site collapse is removed, `BestRoute-100` recovers from `0.4476` to `0.4966 ± 0.0128` and `BestFamily-100` recovers from `0.4658` to `0.4988 ± 0.0134`, narrowing `A1 − BestRoute-100` Spearman lift (`+0.0286` / `+0.0278` mean; positive across `5/5` seeds, `4/5` CIs > 0) and `A1 − BestFamily-100` Spearman lift (`+0.0264` [`4/5` CIs > 0] / `+0.0256` [`3/5` CIs > 0]) while erasing Top-10 separation against both selectors (`5/5` CIs span 0).
3. Explicitly specify whether `λ` is `own-λ` (`0.5252 ± 0.0020`) or `S5-λ` (`0.5244 ± 0.0024`) and do not pool across seeds as independent cohorts.

---

## 3. Cohort B Top-10 Tie-Aware Random Baselines (`1.0340/10` Analytical vs. Monte Carlo)

### 3.1 Exact Analytical Formula and Cohort B Reconciliation
For each Cohort B enzyme with $n = n_{\text{held}}$ held-out variants and top-decile cutoff $k_{\text{dec}} = \lceil 0.10 \cdot n \rceil$, let $\tau = y_{(k_{\text{dec}})}$ be the $k_{\text{dec}}$-th largest held-out DMS score and $n_{\text{pos}} = |\{i : y_i \ge \tau\}|$. Under a uniform random permutation of held-out variants, every slot has probability $n_{\text{pos}} / n$ of being a top-decile hit, so the exact analytical tie-aware expectation for $K = 10$ draws is:
$$E_{\text{null}}[\text{Top-10}] = 10 \cdot \frac{n_{\text{pos}}}{n}$$

Clean-room recomputation across the 20 Cohort B enzymes (`recompute_cohort_b.py` -> `dataset_audit["analytical_k10_per_enzyme"]`) establishes:
- **Exact analytical tie-aware mean**: **`1.033988/10`** (`1.0340/10` at 4 d.p.; driven primarily by `DYR_ECOLI_Nguyen_2023` with $n_{\text{held}} = 2{,}816$, $k_{\text{dec}} = 282$, $\tau = 1.040000$, $n_{\text{pos}} = 445$, `ties_at_thr = 168`, yielding `1.580256/10`, and `MTH3_HAEAE_RockahShmuel_2015` with $n_{\text{held}} = 1{,}677$, $k_{\text{dec}} = 168$, $\tau = 0.920000$, $n_{\text{pos}} = 181$, `ties_at_thr = 18`, yielding `1.079308/10`).
- **1,000-shuffle Monte Carlo mean** (prior audit ledger): **`1.0347/10`**, agreeing with the exact analytical expectation (`1.0340/10`) within Monte Carlo sampling error (`+0.0007`).
- **Stale 200-shuffle Monte Carlo value (`1.0183/10`)**: Originated solely from an earlier 200-draw Monte Carlo script (`28_verify_top10_null.py`, `NDRAW = 200, SEED = 20261123`) that had high Monte Carlo variance (`0.0157` below exact `1.0340/10`). It is **not** the analytical expectation and is superseded by `1.0340/10`.

### 3.2 Adjudicated Tie-Adjusted Enrichment Ratios
Using the exact analytical `1.033988/10` (`1.0340/10`) tie-aware null:
- **`A1` (`3.70/10`)**: $3.70 / 1.033988 = 3.5784\times \rightarrow$ **`3.58×`**.
- **`A1+Guard` (`3.65/10`)**: $3.65 / 1.033988 = 3.5300\times \rightarrow$ **`3.53×`**.
- **Editorial ruling**: Report **`3.58×`** (for `A1`) and **`3.53×`** (for `A1+Guard`) against the exact **`1.0340/10`** (`1.034/10`) analytical tie-aware null; omit the spurious `3.63×` / `3.58×` upper-bound ranges derived from the stale 200-shuffle `1.0183/10` estimate.

---

## 4. Cross-Budget `Oracle-14` Mean Regret (`7.1× [7.08×, cross-budget]` vs. `6.7× [6.71×]` Equal-Budget)

Clean-room `float64` recomputation over the 20 Cohort B enzymes establishes the exact `Oracle-14` mean regrets ($\text{mean}(\max(0, \text{Oracle-14}_i - \rho_i))$):
- **`A1` (100-label, 5-family simplex)**: `0.010977` (95% bootstrap CI `[0.004766, 0.018646]`; 4-d.p. `0.0110`).
- **`BestRoute-100` (equal-budget 100-label single route)**: `0.073632` (95% bootstrap CI `[0.038271, 0.116837]`; 4-d.p. `0.0736`).
- **`S1 (ESM-2)` (0-label single route)**: `0.077672` (95% bootstrap CI `[0.038874, 0.133908]`; 4-d.p. `0.0777`).

Exact unrounded regret reduction ratios relative to `A1`:
- **Equal-budget `BestRoute-100` / `A1`**: $0.073632 / 0.010977 = 6.7078\times \rightarrow$ **`6.7×` (`6.71×` at 2 d.p.)**.
- **Cross-budget `S1 (ESM-2)` / `A1`**: $0.077672 / 0.010977 = 7.0759\times \rightarrow$ **`7.1× [7.08×, cross-budget]`** (note: even computed from 4-d.p. rounded values `0.0777 / 0.0110 = 7.0636×`, both round to **`7.1×`** at 1 d.p., superseding the earlier `7.0×` label).
- **Editorial ruling**: Co-report equal-budget **`6.7×` (`6.71×`)** alongside cross-budget **`7.1× [7.08×, cross-budget]`** and never print a bare cross-budget ratio without its `[cross-budget]` qualifier.
