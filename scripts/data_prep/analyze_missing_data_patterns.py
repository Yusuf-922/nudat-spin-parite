import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# FILES
# ============================================================

INPUT_FILE = Path("nudat_master_simplified_91.csv")

COLUMN_REPORT_FILE = Path("missingness_by_column.csv")
PAIR_REPORT_FILE = Path("missingness_pairwise_overlap.csv")
MATRIX_FILE = Path("missingness_jaccard_matrix.csv")


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    low_memory=False
)

n_rows = len(df)
n_cols = len(df.columns)

print("=" * 75)
print("MISSING DATA ANALYSIS")
print("=" * 75)
print(f"Rows    : {n_rows}")
print(f"Columns : {n_cols}")


# ============================================================
# 1. COLUMN-BY-COLUMN MISSINGNESS
# ============================================================

column_results = []

for column in df.columns:

    missing_count = df[column].isna().sum()
    available_count = n_rows - missing_count

    missing_percent = (
        missing_count / n_rows * 100
        if n_rows > 0
        else np.nan
    )

    available_percent = (
        available_count / n_rows * 100
        if n_rows > 0
        else np.nan
    )

    column_results.append({
        "column": column,
        "missing_count": missing_count,
        "missing_percent": missing_percent,
        "available_count": available_count,
        "available_percent": available_percent,
    })


column_report = pd.DataFrame(column_results)

# En fazla NaN iceren sutunlar once
column_report = column_report.sort_values(
    by=["missing_percent", "column"],
    ascending=[False, True]
).reset_index(drop=True)


# ============================================================
# 2. PAIRWISE NaN OVERLAP
# ============================================================

pair_results = []

columns = df.columns.tolist()

for i in range(len(columns)):

    col_a = columns[i]
    mask_a = df[col_a].isna()

    missing_a = int(mask_a.sum())

    for j in range(i + 1, len(columns)):

        col_b = columns[j]
        mask_b = df[col_b].isna()

        missing_b = int(mask_b.sum())

        # Both columns are NaN in the same row
        both_missing_mask = mask_a & mask_b
        both_missing = int(both_missing_mask.sum())

        # At least one of the two is NaN
        either_missing_mask = mask_a | mask_b
        either_missing = int(either_missing_mask.sum())

        # ----------------------------------------------------
        # Directional overlap
        #
        # Of rows where A is NaN, what percentage also has B NaN?
        # ----------------------------------------------------

        if missing_a > 0:
            overlap_a_to_b = both_missing / missing_a * 100
        else:
            overlap_a_to_b = np.nan

        # Of rows where B is NaN, what percentage also has A NaN?

        if missing_b > 0:
            overlap_b_to_a = both_missing / missing_b * 100
        else:
            overlap_b_to_a = np.nan

        # ----------------------------------------------------
        # Jaccard similarity of missingness patterns
        # ----------------------------------------------------

        if either_missing > 0:
            jaccard = both_missing / either_missing
        else:
            jaccard = np.nan

        # ----------------------------------------------------
        # Both missing as percentage of the entire dataset
        # ----------------------------------------------------

        both_missing_percent = (
            both_missing / n_rows * 100
            if n_rows > 0
            else np.nan
        )

        # ----------------------------------------------------
        # Phi correlation between binary missing/not-missing
        # indicators
        #
        # 1   -> almost identical missingness pattern
        # 0   -> little/no association
        # -1  -> opposite missingness pattern
        # ----------------------------------------------------

        binary_a = mask_a.astype(int)
        binary_b = mask_b.astype(int)

        if binary_a.nunique() > 1 and binary_b.nunique() > 1:
            phi = binary_a.corr(binary_b)
        else:
            phi = np.nan

        pair_results.append({
            "column_a": col_a,
            "column_b": col_b,

            "a_missing_count": missing_a,
            "a_missing_percent": missing_a / n_rows * 100,

            "b_missing_count": missing_b,
            "b_missing_percent": missing_b / n_rows * 100,

            "both_missing_count": both_missing,
            "both_missing_percent": both_missing_percent,

            "a_nan_also_b_nan_percent": overlap_a_to_b,
            "b_nan_also_a_nan_percent": overlap_b_to_a,

            "nan_jaccard": jaccard,
            "missingness_phi": phi,
        })


pair_report = pd.DataFrame(pair_results)


# ============================================================
# 3. SORT PAIRS BY SIMILARITY
# ============================================================

pair_report = pair_report.sort_values(
    by=[
        "nan_jaccard",
        "both_missing_count"
    ],
    ascending=[
        False,
        False
    ],
    na_position="last"
).reset_index(drop=True)


# ============================================================
# 4. CREATE JACCARD MATRIX
# ============================================================

jaccard_matrix = pd.DataFrame(
    np.nan,
    index=columns,
    columns=columns
)

for column in columns:
    # A column compared with itself
    if df[column].isna().any():
        jaccard_matrix.loc[column, column] = 1.0


for _, row in pair_report.iterrows():

    a = row["column_a"]
    b = row["column_b"]
    value = row["nan_jaccard"]

    jaccard_matrix.loc[a, b] = value
    jaccard_matrix.loc[b, a] = value


# ============================================================
# 5. SAVE RESULTS
# ============================================================

column_report.to_csv(
    COLUMN_REPORT_FILE,
    index=False,
    encoding="utf-8-sig"
)

pair_report.to_csv(
    PAIR_REPORT_FILE,
    index=False,
    encoding="utf-8-sig"
)

jaccard_matrix.to_csv(
    MATRIX_FILE,
    encoding="utf-8-sig"
)


# ============================================================
# 6. TERMINAL SUMMARY
# ============================================================

print()
print("=" * 75)
print("COLUMN MISSINGNESS")
print("=" * 75)

print(
    column_report[
        [
            "column",
            "missing_count",
            "missing_percent",
            "available_count"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)


print()
print("=" * 75)
print("STRONGEST PAIRWISE MISSINGNESS OVERLAPS")
print("=" * 75)

# Ignore pairs where neither column actually has missing values
interesting_pairs = pair_report[
    pair_report["both_missing_count"] > 0
].head(30)

print(
    interesting_pairs[
        [
            "column_a",
            "column_b",
            "a_missing_percent",
            "b_missing_percent",
            "both_missing_count",
            "a_nan_also_b_nan_percent",
            "b_nan_also_a_nan_percent",
            "nan_jaccard",
            "missingness_phi"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


print()
print("=" * 75)
print("OUTPUT FILES")
print("=" * 75)

print(f"Column report : {COLUMN_REPORT_FILE}")
print(f"Pair report   : {PAIR_REPORT_FILE}")
print(f"Jaccard matrix: {MATRIX_FILE}")

print()
print(f"Pairwise comparisons: {len(pair_report)}")