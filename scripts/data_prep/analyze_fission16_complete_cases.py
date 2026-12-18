import pandas as pd
from pathlib import Path

# ============================================================
# FILES
# ============================================================

INPUT_FILE = Path("nudat_master_simplified_91.csv")

ANY_NAN_OUTPUT = Path("fission16_rows_with_any_nan.csv")
COMPLETE_OUTPUT = Path("fission16_complete_cases.csv")
SUMMARY_OUTPUT = Path("fission16_complete_case_summary.csv")


# ============================================================
# 16 FISSION-YIELD VARIABLES
# ============================================================

FISSION16 = [
    "FY239Pu",
    "FY239Pu_uncertainty",
    "cFY239Pu",
    "cFY239Pu_uncertainty",

    "FY252Cf",
    "FY252Cf_uncertainty",
    "cFY252Cf",
    "cFY252Cf_uncertainty",

    "FY235U",
    "FY235U_uncertainty",
    "cFY235U",
    "cFY235U_uncertainty",

    "FY238U",
    "FY238U_uncertainty",
    "cFY238U",
    "cFY238U_uncertainty",
]


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig"
)

# Varsa sadece bosluk iceren hucreleri de NaN kabul et
df = df.replace(r"^\s*$", pd.NA, regex=True)

print("=" * 70)
print("FISSION-16 COMPLETE CASE ANALYSIS")
print("=" * 70)

print(f"Total rows: {len(df)}")
print(f"Selected variables: {len(FISSION16)}")


# ============================================================
# VERIFY COLUMNS
# ============================================================

missing_columns = [
    column
    for column in FISSION16
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "The following columns were not found:\n"
        + "\n".join(missing_columns)
    )


# ============================================================
# BUILD MISSINGNESS MASK
# ============================================================

selected = df[FISSION16]

# Her satirdaki NaN sayisi
nan_count = selected.isna().sum(axis=1)

# Her satirdaki mevcut deger sayisi
available_count = selected.notna().sum(axis=1)

# En az bir NaN
any_nan_mask = nan_count > 0

# 16 degiskenin tamami mevcut
complete_mask = nan_count == 0


# ============================================================
# ROW-LEVEL INFORMATION
# ============================================================

analysis_df = df.copy()

analysis_df["fission16_available_count"] = available_count
analysis_df["fission16_nan_count"] = nan_count

analysis_df["fission16_missing_columns"] = selected.apply(
    lambda row: ";".join(
        column
        for column in FISSION16
        if pd.isna(row[column])
    ),
    axis=1
)


# ============================================================
# SPLIT DATA
# ============================================================

rows_with_any_nan = analysis_df.loc[any_nan_mask].copy()
complete_cases = analysis_df.loc[complete_mask].copy()


# ============================================================
# SAVE DATASETS
# ============================================================

rows_with_any_nan.to_csv(
    ANY_NAN_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

complete_cases.to_csv(
    COMPLETE_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# SUMMARY
# ============================================================

total_rows = len(df)
any_nan_rows = int(any_nan_mask.sum())
complete_rows = int(complete_mask.sum())

summary = pd.DataFrame({
    "metric": [
        "total_rows",
        "selected_columns",
        "rows_with_any_nan",
        "rows_with_any_nan_percent",
        "complete_case_rows",
        "complete_case_percent"
    ],
    "value": [
        total_rows,
        len(FISSION16),
        any_nan_rows,
        any_nan_rows / total_rows * 100,
        complete_rows,
        complete_rows / total_rows * 100
    ]
})

summary.to_csv(
    SUMMARY_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print(f"Rows with at least one NaN: {any_nan_rows}")
print(
    f"Rows with at least one NaN: "
    f"{any_nan_rows / total_rows * 100:.2f}%"
)

print()

print(f"Complete cases (16/16 available): {complete_rows}")
print(
    f"Complete cases: "
    f"{complete_rows / total_rows * 100:.2f}%"
)

print()
print("=" * 70)
print("OUTPUT FILES")
print("=" * 70)

print(ANY_NAN_OUTPUT)
print(COMPLETE_OUTPUT)
print(SUMMARY_OUTPUT)