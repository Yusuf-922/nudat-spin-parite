import pandas as pd
from pathlib import Path

# ============================================================
# FILES
# ============================================================

INPUT_FILE = Path("missingness_jaccard_matrix.csv")
OUTPUT_FILE = Path("identical_missingness_pairs.csv")

# Floating-point guvenligi icin
TOLERANCE = 1e-12


# ============================================================
# LOAD MATRIX
# ============================================================

# Ilk sutun satir isimlerini iceriyor
matrix = pd.read_csv(
    INPUT_FILE,
    index_col=0,
    encoding="utf-8-sig"
)

print("=" * 70)
print("IDENTICAL MISSINGNESS PAIRS")
print("=" * 70)

print(f"Matrix size: {matrix.shape[0]} x {matrix.shape[1]}")


# ============================================================
# FIND OFF-DIAGONAL JACCARD = 1 PAIRS
# ============================================================

results = []

columns = matrix.columns.tolist()

for i in range(len(columns)):
    for j in range(i + 1, len(columns)):

        column_a = columns[i]
        column_b = columns[j]

        value = matrix.loc[column_a, column_b]

        # NaN hucreleri atla
        if pd.isna(value):
            continue

        # Tam 1'e floating-point toleransiyla bak
        if abs(float(value) - 1.0) <= TOLERANCE:

            results.append({
                "column_a": column_a,
                "column_b": column_b,
                "missingness_jaccard": value
            })


# ============================================================
# CREATE OUTPUT
# ============================================================

result_df = pd.DataFrame(
    results,
    columns=[
        "column_a",
        "column_b",
        "missingness_jaccard"
    ]
)

result_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print(f"Off-diagonal Jaccard = 1 pairs: {len(result_df)}")
print()

if result_df.empty:
    print("No identical missingness pairs found.")

else:
    print(
        result_df.to_string(
            index=False
        )
    )

print()
print("=" * 70)
print(f"Output: {OUTPUT_FILE}")
print("=" * 70)