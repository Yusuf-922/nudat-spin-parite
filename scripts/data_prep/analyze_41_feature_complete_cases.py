import pandas as pd
from pathlib import Path

# ============================================================
# FILES
# ============================================================

INPUT_FILE = Path("nudat_master_simplified_91.csv")

MISSING_ROWS_FILE = Path("sparse41_rows_with_any_nan.csv")
COMPLETE_ROWS_FILE = Path("sparse41_complete_cases.csv")
SUMMARY_FILE = Path("sparse41_complete_case_summary.csv")


# ============================================================
# 41 COLUMNS
# ============================================================

FEATURES = [
    "halfLife_isInclusive",
    "halfLife_limitType",
    "thermalNeutronFission",
    "level_energy_offset",
    "BE4DBE2",
    "BE4DBE2_uncertainty",
    "halfLife_lowerLimit_s",
    "halfLife_upperLimit_s",
    "firstThreeMinusEnergy_uncertainty_keV",
    "firstThreeMinusEnergy_keV",
    "quadrupoleDeformation",
    "quadrupoleDeformation_uncertainty",
    "secondTwoPlusEnergy_uncertainty_keV",
    "secondTwoPlusEnergy_keV",
    "thermalNeutronCapture",
    "firstFourPlusEnergy_uncertainty_keV",
    "firstFourPlusOverFirstTwoPlusEnergy_uncertainty",
    "firstFourPlusEnergy_keV",
    "firstFourPlusOverFirstTwoPlusEnergy",
    "firstTwoPlusEnergy_uncertainty_keV",
    "firstTwoPlusEnergy_keV",
    "massExcess_isSystematics",
    "bindingEnergyLDMFit_isSystematics",
    "bindingEnergy_isSystematics",
    "pairingGap_isSystematics",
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
# LOAD
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    low_memory=False
)

print("=" * 75)
print("41-FEATURE COMPLETE-CASE ANALYSIS")
print("=" * 75)

print(f"Total rows   : {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Selected     : {len(FEATURES)}")


# ============================================================
# VERIFY COLUMN NAMES
# ============================================================

missing_columns = [
    column
    for column in FEATURES
    if column not in df.columns
]

if missing_columns:
    print("\nERROR: These columns were not found:")
    for column in missing_columns:
        print(f"  - {column}")

    raise KeyError(
        "One or more selected columns are missing from the input CSV."
    )


# ============================================================
# NaN MASK
# ============================================================

selected = df[FEATURES]

# Number of NaNs among the 41 selected columns for every row
nan_count = selected.isna().sum(axis=1)

# At least ONE of the 41 columns is NaN
any_nan_mask = nan_count > 0

# NONE of the 41 columns is NaN
complete_mask = nan_count == 0


# ============================================================
# SPLIT DATA
# ============================================================

rows_with_nan = df.loc[any_nan_mask].copy()
complete_rows = df.loc[complete_mask].copy()

# Add diagnostic information
rows_with_nan.insert(
    0,
    "sparse41_nan_count",
    nan_count.loc[any_nan_mask]
)

complete_rows.insert(
    0,
    "sparse41_nan_count",
    nan_count.loc[complete_mask]
)


# ============================================================
# OPTIONAL: LIST WHICH COLUMNS ARE NaN
# ============================================================

def get_missing_columns(row):
    return ";".join(
        column
        for column in FEATURES
        if pd.isna(row[column])
    )


rows_with_nan.insert(
    1,
    "sparse41_missing_columns",
    rows_with_nan.apply(
        get_missing_columns,
        axis=1
    )
)


# ============================================================
# STATISTICS
# ============================================================

total_rows = len(df)

nan_rows_count = len(rows_with_nan)
complete_rows_count = len(complete_rows)

nan_rows_percent = (
    nan_rows_count / total_rows * 100
    if total_rows
    else 0
)

complete_rows_percent = (
    complete_rows_count / total_rows * 100
    if total_rows
    else 0
)


# ============================================================
# SUMMARY
# ============================================================

summary = pd.DataFrame([
    {
        "total_rows": total_rows,
        "selected_columns": len(FEATURES),
        "rows_with_any_nan": nan_rows_count,
        "rows_with_any_nan_percent": nan_rows_percent,
        "complete_case_rows": complete_rows_count,
        "complete_case_percent": complete_rows_percent,
    }
])


# ============================================================
# SAVE
# ============================================================

rows_with_nan.to_csv(
    MISSING_ROWS_FILE,
    index=False,
    encoding="utf-8-sig"
)

complete_rows.to_csv(
    COMPLETE_ROWS_FILE,
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# TERMINAL OUTPUT
# ============================================================

print()
print("=" * 75)
print("RESULT")
print("=" * 75)

print(
    f"Rows where at least one of the 41 columns is NaN:"
    f" {nan_rows_count} / {total_rows}"
    f" ({nan_rows_percent:.2f}%)"
)

print(
    f"Rows where ALL 41 columns have values:"
    f" {complete_rows_count} / {total_rows}"
    f" ({complete_rows_percent:.2f}%)"
)

print()
print("=" * 75)
print("OUTPUT FILES")
print("=" * 75)

print(f"Rows with NaN : {MISSING_ROWS_FILE}")
print(f"Complete cases: {COMPLETE_ROWS_FILE}")
print(f"Summary       : {SUMMARY_FILE}")