# NuDat / ENSDF Project Chronology and Analysis Record

## Purpose of this document

This is a chronological handoff record for the NuDat/ENSDF data-preparation and missingness-analysis project. It is intended to be supplied to a future analyst or AI so that it can distinguish: (1) source data from derived data, (2) executed results from exploratory ideas, (3) physical variables from availability masks, and (4) conclusions that were retained from approaches that were explicitly abandoned.

The project is not simply a conventional feature-selection exercise. Its central question became whether non-random patterns of missingness reveal natural *availability regimes*: groups of variables that are defined on nearly the same rows and should be analysed together before any broad multivariable modelling.

## Status and authoritative facts

- The working master table was `nudat_master_simplified_91.csv`, with **4,361 rows** and **91 columns**.
- Rows are level-expanded: a nuclide may occupy multiple rows, one per nuclear level/state. Therefore row count is not necessarily the number of unique nuclides.
- The current data-architecture decision is to preserve `level_order` and `level_energy_keV` as required state-identifying coordinates.
- The earlier 23-feature ML subset was exploratory only and was later abandoned as the organising framework. It did **not** contain any FY/cFY fission-yield fields.
- The FY16 reference mask has **3,094 rows** with at least one FY16 value missing (70.9473%) and **1,267 rows** where all 16 FY fields are present (29.0527%).
- The FY16 mask is retained as an availability reference, not adopted as a universal modelling feature set and not expanded with the six candidate variables.

## Terminology and notation

For a variable `X`, let:

\[
M_X=\{r: X_r\text{ is missing}\},\qquad V_X=\{r: X_r\text{ is available}\}.
\]

Thus `V_X` is the complement of `M_X` within the 4,361-row table. For two missingness masks, the NaN Jaccard index is:

\[
J(M_A,M_B)=\frac{|M_A\cap M_B|}{|M_A\cup M_B|}.
\]

`J=1` means *exactly identical masks*, not merely that one mask contains another. Directional coverage is separate:

\[
\frac{|M_X\cap M_{FY}|}{|M_X|}\quad\text{and}\quad
\frac{|M_X\cap M_{FY}|}{|M_{FY}|}.
\]

These two percentages answer different questions and must never be interchanged.

---

## Chronological project record

### 1. Raw NuDat JSON acquisition and inventory

#### Files

- Raw NuDat JSON response files, one or more source snapshots (names varied by download/export step).
- An inventory/report script and its inventory output, typically referred to as the **inventory** stage.

#### Why this stage existed

The raw NuDat responses were not treated as a flat scientific table. They were first inventoried to establish what objects and fields existed, which data were level-specific versus nuclide-level, and whether nested arrays/optional objects would produce structural missing values after flattening.

#### Inputs and outputs

- **Input:** raw JSON from NuDat/ENSDF-derived endpoints.
- **Output:** a field/key inventory and a documented parsing plan for level records, nuclide-wide quantities, uncertainties, flags, and fission-yield fields.

#### Lesson and consequence

The inventory made clear that source sparsity is partly semantic: a missing optional field may mean “not reported/not applicable in this record,” rather than a numeric measurement failure. This justified preserving source fields and their availability patterns instead of immediately imputing or dropping them.

### 2. Levels extraction and level-expanded representation

#### Files

- A levels extraction/normalisation script and an intermediate levels table, referred to as the **levels** stage.
- `nudat_missing_level_energy.csv` (diagnostic output).

#### Why this stage existed

NuDat level information is nested. To analyse individual nuclear states, each level had to become a row while retaining its parent nuclide context. This created the level-expanded row model used by the master table.

#### Important structural issue: empty `levels=[]`

The extraction pipeline produced **255 placeholder rows** for nuclides with `levels=[]`. In those rows, `level_order` and `level_energy_keV` are absent by construction. The diagnostic file `nudat_missing_level_energy.csv` was created to inspect these cases rather than incorrectly interpreting them as ordinary numerical missingness.

#### Correct interpretation

`level_order` and `level_energy_keV` are not interchangeable with optional nuclear observables. They identify which state of a given `(Z,N)` nuclide a row describes. A later tentative ML subset omitted `level_energy_keV`; this was explicitly recognised as an error. The later design requirement is:

\[
(Z,N,\texttt{level\_order},\texttt{level\_energy\_keV})
\]

must remain available as state/row coordinates, with the placeholder mechanism handled explicitly.

### 3. Complete master construction

#### Files

- A “master complete” generation step/script.
- A complete master CSV prior to simplification (exact historical filename may vary).

#### Why this stage existed

The levels table was joined with nuclide-wide quantities: identifiers, mass and binding-energy information, separation energies, decay energies, half-life metadata, collective/structure observables, and fission-yield fields. The purpose was to maintain a broad, auditable source-derived table before making modelling decisions.

#### Design rule established

Do not conflate source absence with preprocessing failure. The complete master preserves fields even if they are sparse, because the missingness itself may encode source coverage, experimental practice, nuclear selection rules, or schema-level co-publication.

### 4. Simplification to the 91-column analysis table

#### File

- `nudat_master_simplified_91.csv`

#### Role

This is the principal analysis input. It condensed the complete master into **91 selected, consistently named columns** while preserving the level-expanded **4,361 rows**. It became the source for all later missingness outputs.

#### Important warning for future users

This file is a feature/analysis table, not a list of 4,361 independent nuclides. Any nuclide-level inference must account for repeated rows by `(Z,N)` and level structure.

### 5. First exploratory ML subset: 23 features

#### Files

- A temporary 23-feature selection/list and related exploratory tables. These were deliberately removed/retired after the next methodological change.

#### Original intent

The project initially tried to build a compact ML-ready subset from basic nuclear descriptors, binding/separation energies, pairing gap, mass excess, spin/parity, and selected collective features.

#### What was corrected

1. `level_energy_keV` was missing from this subset even though rows represent levels/states. This made the subset inadequate as a general state-level design.
2. More fundamentally, direct feature selection before understanding availability risked mixing unrelated sparse measurement regimes.
3. FY16 was **not** in the 23 variables. The exact relationship is:

\[
FY16\cap\text{old 23-feature subset}=\varnothing.
\]

#### Consequence

The 23-feature set is historical context, not the active feature specification. The project returned to the 91-column table and began missingness-first analysis.

### 6. Missing-level-energy diagnostic

#### File

- `nudat_missing_level_energy.csv`

#### Question

Are missing level-energy values ordinary gaps, or artifacts of empty level lists?

#### Finding

The key finding was the 255 `levels=[]` placeholder rows. It prevents the false conclusion that level energy is a dispensable or randomly missing feature.

#### Consequence

Future modelling must either distinguish placeholder/no-level records from level records, or define a careful policy for them. It must not silently drop `level_order` and `level_energy_keV` from a state-level analysis.

### 7. Full 91-column missingness analysis

#### Script and files

- `analyze_missing_data_patterns.py`
- `missingness_by_column.csv`
- `missingness_pairwise_overlap.csv`
- `missingness_jaccard_matrix.csv`

#### Why this stage existed

The 23-feature approach was paused. The new question was: which columns are sparse, and are their missing values concentrated on common rows? A variable with high missingness may still be useful in a natural subpopulation if its availability mask is shared with related variables.

#### Inputs and outputs

- **Input:** `nudat_master_simplified_91.csv`.
- **`missingness_by_column.csv`:** one row per column with `missing_count`, `missing_percent`, `available_count`, and `available_percent`.
- **`missingness_pairwise_overlap.csv`:** all \(\binom{91}{2}=4095\) pairs, including directional NaN overlaps, both-missing count, NaN Jaccard, and missingness phi correlation.
- **`missingness_jaccard_matrix.csv`:** 91×91 matrix of NaN Jaccard similarities, used for inspection and exact-mask grouping.

#### Critical empirical finding: the 70% break

The sorted column report showed a sharp drop from roughly 70% missingness to roughly 38%. This supported a provisional, data-driven operational split:

\[
\text{sparse/special: missingness}\ge70\%,\qquad
\text{main pool: missingness}<70\%.
\]

This was never meant as deletion. The ≥70% group was separated for availability-domain analysis.

### 8. The sparse41 complete-case test

#### Script and files

- `analyze_41_feature_complete_cases.py`
- `sparse41_rows_with_any_nan.csv`
- `sparse41_complete_cases.csv`
- `sparse41_complete_case_summary.csv`

#### Definition

The 41 variables at or above the 70% missingness threshold were selected. The script marked a row if **any one** of the 41 columns was missing and separately sought rows where all 41 were available.

#### Result

- Rows containing at least one missing value among Sparse41: **4,361 / 4,361 (100%)**.
- Sparse41 complete cases: **0**.

#### Incorrect interpretation avoided

This does **not** mean all 41 variables are missing in every row. It only means no row has all 41 available simultaneously:

\[
\bigcap_{j=1}^{41}V_j=\varnothing.
\]

#### Consequence

Treating Sparse41 as a single special dataset was rejected. The outcome supported the more nuanced hypothesis that Sparse41 contains multiple availability domains, such as fission yields, collective/excited-state observables, and half-life metadata.

### 9. Exact missingness pairs and groups

#### Scripts and files

- `find_identical_missingness_pairs.py`
- `identical_missingness_pairs.csv`
- `group_identical_missingness_masks.py`
- `identical_missingness_groups.csv`

#### Why this stage existed

The Jaccard matrix contained off-diagonal `1.0` values. These were converted into interpretable exact-mask equivalence classes rather than left as a matrix.

#### Meaning of an off-diagonal Jaccard of 1

\[
J(M_A,M_B)=1\Longleftrightarrow M_A=M_B\Longleftrightarrow V_A=V_B.
\]

It does not mean merely “A is contained in B.” Exact equality makes grouping transitive, so union-find/connected components are valid for `J=1` links.

#### Findings

- 59 exact pair records contained **70 unique variables**.
- Those variables collapsed to **29 exact availability-mask groups**: six 4-variable groups and 23 2-variable groups.
- Thus, many physical columns are separate variables but not separate availability populations.

Prominent exact groups included value/uncertainty pairs, the four FY/cFY blocks, a binding-energy/LDM group, electron-capture/positron-emission fields, and `level_order` with `level_energy_keV`.

#### Consequence

The intended analysis architecture became:

\[
91\text{ columns}\rightarrow\text{exact masks}\rightarrow\text{near-mask domains}\rightarrow
\text{within-domain analysis}\rightarrow\text{cross-domain representatives}.
\]

For approximate links such as `J≥0.95`, simple connected components are not automatically safe because A–B and B–C can be high while A–C is not. Any later near-mask clustering should use a stricter criterion (for example complete linkage) and report within-cluster minima.

### 10. Identification of the FY16 availability super-cluster

#### Variables

```text
FY239Pu, FY239Pu_uncertainty, cFY239Pu, cFY239Pu_uncertainty
FY252Cf, FY252Cf_uncertainty, cFY252Cf, cFY252Cf_uncertainty
FY235U, FY235U_uncertainty, cFY235U, cFY235U_uncertainty
FY238U, FY238U_uncertainty, cFY238U, cFY238U_uncertainty
```

#### Exact and near-exact structure

Each fissile-system quartet has an exact internal mask. The four quartet missingness rates were approximately 70.35%, 70.56%, 70.67%, and 70.81%; their cross-quartet Jaccards were approximately 0.99, with the reported range 0.9935–1.0000 across FY16 pairs.

The quartet blocks occur contiguously in the sparse41 ordered report (positions 26–41), which is consistent with a compact, high-missingness family rather than a random collection.

#### Physical meaning

FY16 is a single fission-product-yield family across four fissioning systems: \(^{235}\mathrm{U}\), \(^{238}\mathrm{U}\), \(^{239}\mathrm{Pu}\), and \(^{252}\mathrm{Cf}\). For each system:

- `FY...`: independent/direct fission yield;
- `FY..._uncertainty`: uncertainty of that yield;
- `cFY...`: cumulative fission yield, including decays from precursors;
- `cFY..._uncertainty`: uncertainty of the cumulative yield.

Their co-missingness can reflect both scientific linkage and how source data are bundled. It is evidence of an availability family, not proof that the numerical fields are redundant or physically identical.

### 11. FY16 complete-case split

#### Script and files

- `analyze_fission16_complete_cases.py`
- `fission16_rows_with_any_nan.csv`
- `fission16_complete_cases.csv`
- `fission16_complete_case_summary.csv`

#### Definition and result

Define the FY reference mask as:

\[
M_{FY}=\{r:\text{at least one FY16 field is missing}\}.
\]

The executed result was:

| Region | Rows | Share |
|---|---:|---:|
| `M_FY` | 3,094 | 70.9473% |
| FY16 complete cases | 1,267 | 29.0527% |
| Total | 4,361 | 100% |

The union was only 0.1379 percentage points larger than the widest FY quartet mask. Hence FY16 behaves as one nearly unified availability regime.

#### Correct reading

The 3,094 rows are not “bad rows” and should not be discarded. Membership only says at least one FY16 item is missing. The 1,267-row complement is fully available **for FY16 only**; it is not automatically complete across the other 75 columns.

#### Consequence

FY16 became a useful reference mask for asking whether other sparse variables are aligned with the same availability regime. A needed follow-up remains: compare overall 91-column missingness within `M_FY` and its complement before calling the complement “clean.”

### 12. FY reference/coverage analysis of high-missingness variables

#### Script and file

- `analyze_fy_coverage_of_top25.py`
- `fy_coverage_of_top25.csv`

#### Why this stage existed

The FY16 reference is smaller than many top-25 high-NaN masks. Simple Jaccard can obscure a nested relationship, so directional coverage was added.

The first six candidates with at least 95% coverage in the relevant directional comparison were:

```text
halfLife_isInclusive
halfLife_limitType
thermalNeutronFission
level_energy_offset
BE4DBE2
BE4DBE2_uncertainty
```

Some candidates had exact internal pairs (`halfLife_isInclusive`/`halfLife_limitType`, and `BE4DBE2`/its uncertainty), so six columns did not imply six independent masks.

#### Essential directionality warning

The two directional metrics mean:

| Quantity | Meaning |
|---|---|
| `fy_covers_x_percent = |M_X∩M_FY|/|M_X|` | Of X-missing rows, fraction already inside FY mask. |
| `x_covers_fy_percent = |M_X∩M_FY|/|M_FY|` | Of FY-missing rows, fraction also missing in X. |

The latter can be high even if X has many missing rows outside FY. Therefore, “strongly related to FY” does not imply “safe to add to FY.”

### 13. FY expansion experiment and the direction error

#### Scripts and files

- Earlier expansion draft output: `fy_reference_expansion_summary.csv`.
- Corrected script: `analyze_fy_expansion.py`.
- Corrected outputs: `fy_expansion_summary.csv`, `fy_expansion_pairwise_overlap.csv`, `fy_expansion_rows.csv`.

#### Original hypothesis

The first six high-coverage variables were tentatively considered for union with FY16. A mistaken reading treated values such as 40, 62, 104, and 145 as the extra FY-outside rows that would be added. That produced an apparent expected range near 3,239–3,445 rows.

#### Exact error

The values were actually:

\[
|M_{FY}\setminus M_X|,
\]

the rows already in FY where X is *available*. They are not the expansion cost.

The actual new rows introduced by unioning X into FY are:

\[
|M_X\setminus M_{FY}|.
\]

For example, `BE4DBE2` had only 145 FY rows outside its missing mask, but **1,163** X-missing rows outside FY. Adding it would therefore add 1,163 rows, not 145.

#### Corrected result and decision

Unioning the six candidates made the expanded reference cover **all 4,361 rows**. Once the reference equals the whole dataset, it has no discriminatory value: every remaining variable appears to be fully covered trivially.

The decision was to reject this expansion and preserve the original 3,094-row FY16 mask. The six candidates remain useful as related-but-broader availability layers, not FY16 members.

#### Required interpretation rule for future analysis

Before expanding a reference mask, inspect both:

\[
P(X\text{ missing}\mid FY\text{ missing})
\]

and

\[
|M_X\setminus M_{FY}|.
\]

High reference coverage alone is insufficient. Expansion must have a small outside-reference cost, otherwise it erases the contrast group.

---

## Current methodological position

1. Keep the complete/simplified master and preserve provenance.
2. Retain `Z`, `N`, `level_order`, and `level_energy_keV` as row/state coordinates; separately identify `levels=[]` placeholders.
3. Do not revive the old 23-feature subset as the project’s active schema.
4. Use exact masks to collapse availability duplicates, but keep all physically distinct columns for later scientific modelling.
5. Treat FY16 as a **reference availability regime** with a 3,094-row missing mask, not a feature set to be expanded by broad union.
6. Analyse relationships within availability domains first, then perform cross-domain analysis using carefully selected representatives and jointly available rows.
7. Do not label the 1,267 FY16 complete-case rows as universally clean until their remaining 75-column profile is quantified.

## Recommended next analyses

1. Produce a 91-column missingness comparison for `M_FY` versus FY16-complete rows: per-column missingness, total NaNs per row, and both-available counts for candidate modelling variables.
2. Map FY16 regime membership by unique nuclide `(Z,N)` and level order/energy to determine its physical coverage and avoid treating level multiplicity as independent evidence.
3. Build near-mask clusters from the 29 exact-mask representatives using an explicitly documented clustering rule; report every cluster’s minimum pairwise similarity.
4. For each domain, define the joint-availability sample count before attempting dependency or ML analysis.
5. Only after these checks, construct a new feature plan around the target task, state coordinates, physical meaning, sample size, and missingness domain—not around the retired 23-feature list.

## Artefact availability note

This handoff lists historical scripts and CSV outputs because they were created in the prior working session/conversation. At the time this record was written, the current workspace did not contain those historical CSV/script files. Treat this document as the authoritative reconstruction of their roles and reported findings. Recreate any missing artefact from `nudat_master_simplified_91.csv` with the named script logic, then verify regenerated numbers against the facts above before extending the project.
