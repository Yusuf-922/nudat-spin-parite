# AI Agent Technical Handoff — NuDat / ENSDF Ground-State Spin-Parity Prediction

> **Purpose:** This document gives any AI agent full, source-verified mastery of the repository — raw/derived data provenance, exact CSV caveats vs. raw JSON ground truth, feature engineering, model families, exact benchmark scores (including direct comparison with Wen et al. 2023), known pitfalls, and next steps.

---

## 1. Authoritative Project Overview

- **Research goal:** Predict nuclear ground-state **spin (`J`)**, **parity (`π`)**, and **joint spin-parity (`Jπ`)** from NNDC NuDat / ENSDF nuclear structure data using physically grounded ML models.
- **Primary dataset scope:**
  - **Raw JSON source:** `data/raw/nndc_nudat_data_export.json` (10.35 MB) and formatted `data/raw/nudat_okunabilir.json` (17.86 MB), accompanied by `data/raw/nudat_field_inventory.txt`, raw ENSDF archive `data/raw/ensdf_260901.zip` (40.5 MB), and schema `data/raw/ensdf_schema_1.0.0.zip`.
  - **Derived master tables (`data/processed/`):** `nudat_master_complete.csv` (full flattened schema) and `nudat_master_simplified_91.csv` (**4,361 level-expanded rows × 91 columns**).
  - **Ground-state working dataset:** Filtering for `level_order == 1`, `level_energy_keV == 0`, and empty `level_energy_offset` (excluding `0+X` unconfirmed ground states) yields **3,322 ground-state nuclides** (`results/final/labels.csv`).
- **Nucleon parity groups (`Z` first, `N` second; `E`=even, `O`=odd):**
  - `EE`: Even-Z, Even-N (ground state is universally `0+` → 100% accuracy; excluded from odd-A/odd-odd model difficulty claims so total accuracy is not inflated).
  - `EO`: Even-Z, Odd-N (403 confirmed spin ground states in 75/25 4-fold evaluation).
  - `OE`: Odd-Z, Even-N (383 confirmed spin ground states in 75/25 4-fold evaluation).
  - `OO`: Odd-Z, Odd-N (342 confirmed spin ground states in 10-repeat evaluation: 256 train / 86 test).

---

## 2. CRITICAL: CSV Defects vs. Raw JSON Provenance (Read Before Modelling)

A future agent **must understand** the exact relationship between the raw JSON (`data/raw/nndc_nudat_data_export.json`) and the derived CSV files (`data/processed/*.csv`):

1. **255 empty-level placeholder rows (`levels=[]`):**
   - In the raw JSON, 255 nuclides have an empty `levels: []` array.
   - When flattened into `nudat_levels.csv` and `nudat_master_simplified_91.csv`, those 255 nuclides became placeholder rows with missing `level_order` and `level_energy_keV` (documented in `data/processed/nudat_missing_level_energy.csv`).
   - **Status:** Diagnosed and excluded in `ground_state/` via strict ground-state filtering (`level_order == 1`, `level_energy_keV == 0`, empty offset). Never treat these 255 NaNs as random missing measurements.
2. **Level-expanded multi-row nuclides & unconfirmed `0+X` ground states:**
   - `nudat_master_simplified_91.csv` has **4,361 rows**, NOT 4,361 unique nuclides (multiple nuclear levels/isomers per `(Z, N)`).
   - In the earliest `baseline_spin_parite/` run (`results/final/baseline/joint_results.json`), 260 test nuclides had multiple joint labels, artificially capping any single-label-per-nuclide predictor at **85.17%**.
   - **Status:** Fixed in the `ground_state/` stage by enforcing unique `(Z, N)` ground-state selection (`level_order == 1`, `level_energy_keV == 0`, and no `X` energy offset → 3,322 rows).
3. **NDS systematic-flag loss in `nudat_master_simplified_91.csv`:**
   - Simplification to 91 columns dropped NDS format strings (e.g., `*.formats.NDS` containing `AP`, `SY`, `CA`, `Syst`, `#`, `?`) that distinguish **true experimental measurements** from **systematics/estimates**.
   - **Status:** **Partially mitigated, NOT yet rebuilt into a single JSON-direct pipeline.** In `scripts/ground_state/spin_physical_screen.py`, the code worked around this by cross-joining `master_ground_state.csv` with `nudat_master_complete.csv` to filter out `AP/SY/CA/Syst/#/?` flags and missing uncertainties.
   - **Action for next agent:** Treat `data/raw/nndc_nudat_data_export.json` as the authoritative source of truth. The CSV caveats were diagnosed and worked around via filtering/cross-joins in `ground_state/`, **not** yet replaced by a clean end-to-end JSON-direct parser. Also note that `scripts/ground_state/spin_physical_screen.py` line 41 contains a legacy local path (`Path.home() / "Downloads/nudat/demo/nudat_master_complete.csv"`) that should be repointed to `data/processed/nudat_master_complete.csv` before re-running.
4. **Retired exploratory steps (do NOT revive):**
   - The early **23-feature ML subset** omitted `level_energy_keV` and contained zero FY16 fields; it was explicitly abandoned (`docs/NUDAT_PROJECT_CHRONOLOGY_AND_ANALYSIS.md`, Section 5).
   - The **FY16 reference-mask expansion** (attempting to union 6 high-coverage sparse variables into the 3,094-row FY16 missing mask) suffered a set-difference direction error (`|M_FY \ M_X|` confused with `|M_X \ M_FY|`) and collapsed the entire 4,361-row dataset; expansion was explicitly rejected (Section 13).

---

## 3. Repository Map & File Inventory

| Path | Role | Key Files |
| :--- | :--- | :--- |
| `data/raw/` | Authoritative raw data & metadata | `nndc_nudat_data_export.json`, `nudat_okunabilir.json`, `nudat_field_inventory.txt`, `ensdf_260901.zip`, `ensdf_schema_1.0.0.zip` |
| `data/processed/` | Flattened CSV tables | `nudat_master_complete.csv`, `nudat_master_simplified_91.csv`, `nudat_levels.csv`, `nudat_missing_level_energy.csv`, `nudat-spin-parite.csv` |
| `data/processed/diagnostics/` | Missingness & FY16 regime analysis | `missingness_by_column.csv`, `identical_missingness_groups.csv`, `missingness_jaccard_matrix.csv`, `fission16_complete_case_summary.csv`, `fy_expansion_summary.csv` |
| `scripts/data_prep/` | JSON→CSV extraction & missingness scripts | `nudat_inventory.py`, `nudat_levels.py`, `nudat_create_master_csv.py`, `nudat_simplify_master.py`, `analyze_missing_data_patterns.py`, `analyze_fy_expansion.py` |
| `scripts/baseline_spin_parite/` | Earliest baseline scripts (2026-11-13 03:33) | `build_labels.py`, `parity_model.py`, `spin_model.py`, `joint_model.py`, `verify.py` |
| `scripts/ground_state/` | Main ground-state ML & physics pipeline (69 scripts) | `spin_nested_75.py`, `spin_wen_comparison.py`, `spin_physical_screen.py`, `spin_group_finalists.py`, `spin_odd_odd_10.py`, `spin_physical_residual_pilot.py` |
| `results/final/` | Clean final outputs & predictions (20 files) | `spin_group_finalists_10_scores.csv`, `spin_odd_odd_10_scores.csv`, `spin_nested_75_metrics.json`, `spin_wen_comparison_metrics.json`, `labels.csv`, `baseline/*.json` |
| `results/archive_experiments/` | Historical screening outputs (149 files) | Intermediate CV/screening tables, pilot predictions, joblib models |
| `docs/` | Detailed historical records | `NUDAT_PROJECT_CHRONOLOGY_AND_ANALYSIS.md`, `ground_state_README.md`, `matrix_cleaned_preview.png` |

---

## 4. Features & Modelling Methodology

### Stage A — Coordinate, Shell, Weak-Label, and Transfer Models (`Z, N` only)
- **Inputs:** `(Z, N)`, nucleon parity category (`EO`, `OE`, `OO`), spherical magic-number shell filling (`filling`), valence nucleon structure (`structure`).
- **Methods evaluated:**
  - Shell-aware kernel / adaptive-distance nearest-neighbor voting (`spin_adaptive.py`, `spin_adaptive_ensemble.py`).
  - Cross-group transfer between `EO` and `OE` using training rows only (`spin_transfer.py`).
  - Weakly supervised training incorporating **tentative spin assignments** (44 `EO` and 49 `OE` tentative labels in fixed 20/80 train split; equal split votes across candidate spins; never using test labels) (`spin_weak.py`, `spin_diffusion.py`).
  - Ensemble blending of shell-aware neighbor voting + Extra Trees (`spin_nested_75.py`, `spin_forest_blend.py`), with all hyperparameters and blend weights selected strictly by inner CV inside each outer training fold.

### Stage B — Measured Physical Observables (2026-11-13 Finalists)
Implemented in `scripts/ground_state/spin_physical_screen.py`, `spin_physical_adaptive.py`, `spin_physical_residual.py`, and `spin_group_finalists.py`. Strictly filtered to exclude systematics (`AP`, `SY`, `CA`, `Syst`, `#`, `?`) and entries without finite uncertainties:
1. **`separation`:** Unpaired nucleon separation energy (`neutronSeparationEnergy_keV` for `EO`, `protonSeparationEnergy_keV` for `OE`).
2. **`pairing`:** Pairing gap (`pairingGap_keV`, excluding `pairingGap_isSystematics == true`).
3. **`excitation`:** First excited state energy (`firstExcitedStateEnergy_keV > 0` with finite uncertainty).
4. **`deformation`:** **Quadrupole deformation (`quadrupoleDeformation`) of the adjacent even-even neighbor** (`(Z, N-1)` for `EO`, `(Z-1, N)` for `OE`, with finite uncertainty).
   - **Key empirical result:** Adding even-even neighbor quadrupole deformation into adaptive distance (`distances(raw, train, query, (3,), 6.0)`) produced the top **OE** finalist (**80.94%** mean over 10 repeats). For **EO**, the pure coordinate/shell adaptive ensemble remained best (**78.12%** mean over 10 repeats).

---

## 5. Authoritative Results & Comparison with Wen et al. (2023)

### 5.1 Primary Fixed 20% Train / 80% Test Ground-State Benchmark (3,322 nuclides)
*Source: `docs/ground_state_README.md` (note: multiple exploratory iterations viewed this fixed holdout, so treat as exploratory).*

| Group (`Z, N`) | Joint Spin-Parity | Parity | Spin |
| :--- | :---: | :---: | :---: |
| `EE` (Even, Even) | 100.00% | 100.00% | 100.00% |
| `EO` (Even, Odd) | 56.11% | 88.99% | 54.72% |
| `OE` (Odd, Even) | 56.58% | 85.94% | 59.87% |
| `OO` (Odd, Odd) | 24.42% | 76.90% | 36.88% |
| **Total** | **70.05%** | **90.94%** | **71.74%** |

*(Earlier level-expanded baseline in `results/final/baseline/`: joint exact `57.69%` on 1,827 test rows; parity `81.76%` balanced `78.26%` on 1,897 test rows.)*

### 5.2 Direct Comparison with Wen et al. (2023) — 75% Train / 25% Test (4-Fold Nested CV)
*Literature reference:* Wen et al. (2023), *Acta Physica Sinica*, DOI `10.7498/aps.72.20230530` (Decision Tree, Gini criterion, `max_depth=11`, inputs `Z, N`; paper reports single-split EO `71.6%` / OE `79.3%`, 1,000-repeat mean EO `67.1%` / OE `72.3%`).  
*Sources:* `results/final/spin_nested_75_metrics.json` and `results/final/spin_wen_comparison_metrics.json`.

| Group | Our Nested Ensemble (`spin_nested_75.py`) | Wen Decision Tree (Same 4 NuDat Folds) | Gain vs. Wen (Same Folds) | Wen Paper Single Split | Wen Paper 1,000-Split Mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`EO`** (403 test) | **77.92%** *(314/403)* | 68.98% *(278/403)* | **+8.94 pp** | 71.6% | 67.1% |
| **`OE`** (383 test) | **79.90%** *(306/383)* | 72.58% *(278/383)* | **+7.32 pp** | 79.3% | 72.3% |

Per-fold breakdown (`spin_wen_comparison_metrics.json`):
- **EO folds (test sizes 101, 101, 101, 100):** Our model `77, 76, 81, 80` vs. Wen tree `72, 66, 68, 72`.
- **OE folds (test sizes 96, 96, 96, 95):** Our model `72, 80, 80, 74` vs. Wen tree `72, 67, 74, 65`.
- *Methodological note:* Our nested ensemble uses confirmed + tentative training labels and cross-group odd-A information inside each training fold, whereas Wen's tree uses confirmed single-group `(Z, N)` only.

### 5.3 Latest 10-Repeat Outer Holdout Finalists (2026-11-13)
*Sources:* `results/final/spin_group_finalists_10_scores.csv` and `results/final/spin_odd_odd_10_scores.csv`.

| Group | Model & Features | Repeats × Test Size | Mean Accuracy | Min – Max Across 10 Repeats |
| :--- | :--- | :---: | :---: | :---: |
| **`EO`** | Adaptive ensemble (`Z, N` + shell coordinates) | 10 × 101 = 1,010 | **78.12%** *(789/1010)* | 69.31% – 85.15% |
| **`OE`** | Adaptive distance + **even-even neighbor `quadrupoleDeformation`** | 10 × 96 = 960 | **80.94%** *(777/960)* | 72.92% – 85.42% |
| **`OO`** | Adaptive ensemble (`Z, N`) | 10 × 86 = 860 | **39.77%** *(342/860)* | 32.56% – 46.51% |
| **`OO`** | Kernel classifier (`Z, N`) | 10 × 86 = 860 | **39.07%** *(336/860)* | 30.23% – 47.67% |
| **`OO`** | Majority baseline | 10 × 86 = 860 | **37.44%** *(322/860)* | 26.74% – 47.67% |

---

## 6. Open Problems & Recommended Next Steps for Future Agents

1. **Direct JSON-to-ground-state reproducible pipeline:** Build a clean, single-entry Python script reading directly from `data/raw/nndc_nudat_data_export.json` (eliminating hardcoded `Downloads` paths and intermediate CSV flag loss) and verify exact row-for-row parity against `results/final/labels.csv` (3,322 ground states).
2. **Odd-Odd (`OO`) ground-state spin (~39.8%):** Currently barely above majority baseline (37.4%). Next high-value physics features: **Gallagher–Moszkowski / Nordheim coupling rules** using the spins and parities of the adjacent `EO` `(Z-1, N)` and `OE` `(Z, N-1)` odd-A neighbors (`|j_p - j_n|` to `j_p + j_n` coupling bounds), plus even-even neighbor deformation.
3. **Joint spin-parity (`Jπ`) at 75/25 split:** Produce a unified 75/25 nested-CV and 10-repeat benchmark combining the best parity classifier and the group-specific spin finalists (`EO` adaptive ensemble, `OE` deformation-assisted adaptive distance, improved `OO` model).
4. **Strict leakage & hygiene checklist for every new experiment:**
   - Never leak test labels into tentative-label voting, label diffusion, normalization, or residual fitting.
   - Always report group-level accuracy (`EO`, `OE`, `OO`) separately from `EE`-inflated overall accuracy.
   - Distinguish exploratory holdout tuning from locked outer-CV / 10-repeat confirmation.
