import pandas as pd
from pathlib import Path


# ============================================================
# FILES
# ============================================================

INPUT_FILE = Path("nudat_master_simplified_91.csv")

SUMMARY_FILE = Path("fy_expansion_summary.csv")
PAIRWISE_FILE = Path("fy_expansion_pairwise_overlap.csv")
ROW_FILE = Path("fy_expansion_rows.csv")


# ============================================================
# ORIGINAL FY16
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
# SIX CANDIDATE VARIABLES
# ============================================================

CANDIDATES = [
    "halfLife_isInclusive",
    "halfLife_limitType",
    "thermalNeutronFission",
    "level_energy_offset",
    "BE4DBE2",
    "BE4DBE2_uncertainty",
]


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig"
)

# Empty strings / whitespace -> NaN
df = df.replace(r"^\s*$", pd.NA, regex=True)

total_rows = len(df)


# ============================================================
# VERIFY COLUMNS
# ============================================================

required_columns = FISSION16 + CANDIDATES

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing columns:\n" +
        "\n".join(missing_columns)
    )


# ============================================================
# STEP 1
# ORIGINAL FY16 MISSINGNESS POOL
#
# A row belongs to the FY pool if AT LEAST ONE
# of the 16 FY variables is NaN.
# ============================================================

fy_mask = df[FISSION16].isna().any(axis=1)

fy_count = int(fy_mask.sum())
fy_percent = fy_count / total_rows * 100

outside_fy_mask = ~fy_mask

outside_fy_count = int(outside_fy_mask.sum())
outside_fy_percent = outside_fy_count / total_rows * 100


# ============================================================
# BASIC VALIDATION
# ============================================================

assert fy_count + outside_fy_count == total_rows

print("=" * 100)
print("ORIGINAL FY16 POOL")
print("=" * 100)

print(f"Total rows:          {total_rows}")
print(f"FY rows:             {fy_count}")
print(f"FY percent:          {fy_percent:.6f}%")
print(f"Outside FY rows:     {outside_fy_count}")
print(f"Outside FY percent:  {outside_fy_percent:.6f}%")
print()


# ============================================================
# STEP 2
# ANALYZE EACH CANDIDATE RELATIVE TO ORIGINAL FY
#
# Four regions:
#
# A = FY AND X_NaN
# B = FY AND X_available
# C = outside_FY AND X_NaN
# D = outside_FY AND X_available
#
# The IMPORTANT expansion quantity is C:
#
#     X NaN AND outside FY
#
# because those are the genuinely NEW rows that would
# enter the FY pool if X were added.
# ============================================================

candidate_results = []

outside_masks = {}

for column in CANDIDATES:

    x_nan = df[column].isna()
    x_available = ~x_nan

    # A: already FY and X missing
    intersection_mask = fy_mask & x_nan

    # B: FY but X available
    fy_outside_x_mask = fy_mask & x_available

    # C: NOT FY but X missing
    # THIS IS THE TRUE EXPANSION COST
    x_outside_fy_mask = outside_fy_mask & x_nan

    # D: neither FY nor X missing
    neither_mask = outside_fy_mask & x_available

    intersection_count = int(intersection_mask.sum())
    fy_outside_x_count = int(fy_outside_x_mask.sum())
    x_outside_fy_count = int(x_outside_fy_mask.sum())
    neither_count = int(neither_mask.sum())

    x_nan_count = int(x_nan.sum())

    # Sanity checks
    assert (
        intersection_count
        + fy_outside_x_count
        + x_outside_fy_count
        + neither_count
        == total_rows
    )

    assert (
        intersection_count
        + x_outside_fy_count
        == x_nan_count
    )

    assert (
        intersection_count
        + fy_outside_x_count
        == fy_count
    )

    # Save the TRUE outside-FY expansion mask
    outside_masks[column] = x_outside_fy_mask

    candidate_results.append({
        "variable": column,

        "x_nan_count": x_nan_count,
        "x_nan_percent": x_nan_count / total_rows * 100,

        "fy_intersection_count": intersection_count,

        # FY rows that X does NOT cover
        "fy_outside_x_count": fy_outside_x_count,

        # Genuine new rows if X is added to FY
        "x_outside_fy_count": x_outside_fy_count,

        # Remaining clean rows if only this X were added
        "outside_both_count": neither_count,

        # Directional containment
        "x_covers_fy_percent": (
            intersection_count / fy_count * 100
        ),

        "fy_covers_x_percent": (
            intersection_count / x_nan_count * 100
            if x_nan_count > 0
            else float("nan")
        ),

        # How much would FY grow if this variable alone is added?
        "fy_growth_if_added_count": x_outside_fy_count,

        "fy_count_if_added_alone": (
            fy_count + x_outside_fy_count
        ),

        "fy_percent_if_added_alone": (
            (fy_count + x_outside_fy_count)
            / total_rows * 100
        )
    })


candidate_df = pd.DataFrame(candidate_results)


# ============================================================
# STEP 3
# TRUE UNION OF THE SIX OUTSIDE-FY SLICES
#
# We union ONLY:
#
#     M_X \ M_FY
#
# This tells us how many unique NEW rows are introduced
# by the six candidates together.
# ============================================================

added_union_mask = pd.Series(
    False,
    index=df.index
)

for column in CANDIDATES:
    added_union_mask |= outside_masks[column]


unique_added_rows = int(added_union_mask.sum())

expanded_fy_mask = fy_mask | added_union_mask

expanded_fy_count = int(expanded_fy_mask.sum())

expanded_fy_percent = (
    expanded_fy_count / total_rows * 100
)

remaining_rows = total_rows - expanded_fy_count

remaining_percent = (
    remaining_rows / total_rows * 100
)


# ============================================================
# VALIDATE UNION MATHEMATICALLY
# ============================================================

assert not (fy_mask & added_union_mask).any()

assert (
    expanded_fy_count
    == fy_count + unique_added_rows
)

assert (
    expanded_fy_count + remaining_rows
    == total_rows
)


# ============================================================
# STEP 4
# NAIVE SUM AND OVERLAP
# ============================================================

individual_additions = {
    column: int(mask.sum())
    for column, mask in outside_masks.items()
}

naive_sum = sum(
    individual_additions.values()
)

largest_single_addition = max(
    individual_additions.values()
)

overlap_saved = (
    naive_sum - unique_added_rows
)


# ============================================================
# PRINT INDIVIDUAL RESULTS
# ============================================================

print("=" * 100)
print("CANDIDATE EXPANSION RELATIVE TO ORIGINAL FY")
print("=" * 100)

print(
    candidate_df[
        [
            "variable",
            "x_nan_count",
            "fy_intersection_count",
            "fy_outside_x_count",
            "x_outside_fy_count",
            "x_covers_fy_percent",
            "fy_count_if_added_alone"
        ]
    ].to_string(index=False)
)

print()


# ============================================================
# STEP 5
# PAIRWISE OVERLAP OF THE TRUE NEW SLICES
#
# Here we compare only the rows outside original FY.
#
# This directly tests:
#
# Are the expansion slices overlapping / nested,
# or are they largely separate?
# ============================================================

pairwise_results = []

for i in range(len(CANDIDATES)):

    for j in range(i + 1, len(CANDIDATES)):

        a = CANDIDATES[i]
        b = CANDIDATES[j]

        mask_a = outside_masks[a]
        mask_b = outside_masks[b]

        count_a = int(mask_a.sum())
        count_b = int(mask_b.sum())

        intersection = int(
            (mask_a & mask_b).sum()
        )

        union = int(
            (mask_a | mask_b).sum()
        )

        a_only = int(
            (mask_a & ~mask_b).sum()
        )

        b_only = int(
            (mask_b & ~mask_a).sum()
        )

        if union > 0:
            jaccard = intersection / union
        else:
            jaccard = float("nan")

        if count_a > 0:
            b_covers_a = (
                intersection / count_a * 100
            )
        else:
            b_covers_a = float("nan")

        if count_b > 0:
            a_covers_b = (
                intersection / count_b * 100
            )
        else:
            a_covers_b = float("nan")

        pairwise_results.append({
            "variable_a": a,
            "variable_b": b,

            "a_outside_fy_count": count_a,
            "b_outside_fy_count": count_b,

            "intersection_count": intersection,

            "a_only_count": a_only,
            "b_only_count": b_only,

            "union_count": union,

            "outside_fy_jaccard": jaccard,

            "b_covers_a_percent": b_covers_a,
            "a_covers_b_percent": a_covers_b
        })


pairwise_df = pd.DataFrame(
    pairwise_results
)


# ============================================================
# STEP 6
# CUMULATIVE EXPANSION
#
# Add candidates one by one and see the ACTUAL
# marginal number of new rows.
# ============================================================

cumulative_mask = fy_mask.copy()

cumulative_results = []

for column in CANDIDATES:

    before_count = int(
        cumulative_mask.sum()
    )

    cumulative_mask |= df[column].isna()

    after_count = int(
        cumulative_mask.sum()
    )

    marginal_added = (
        after_count - before_count
    )

    cumulative_results.append({
        "variable_added": column,

        "rows_before": before_count,

        "marginal_new_rows": marginal_added,

        "rows_after": after_count,

        "percent_after": (
            after_count / total_rows * 100
        )
    })


cumulative_df = pd.DataFrame(
    cumulative_results
)


# ============================================================
# STEP 7
# ROW-LEVEL DIAGNOSTIC
#
# For each row outside original FY:
# how many of the six candidates are NaN?
# ============================================================

row_diagnostic = df[
    CANDIDATES
].isna().sum(axis=1)

row_output = pd.DataFrame({
    "row_index": df.index,

    "in_original_fy": fy_mask,

    "candidate_nan_count": row_diagnostic,

    "added_by_candidates": (
        outside_fy_mask
        & (row_diagnostic > 0)
    ),

    "remains_outside_expanded_fy": (
        outside_fy_mask
        & (row_diagnostic == 0)
    )
})


# ============================================================
# FINAL SUMMARY
# ============================================================

print("=" * 100)
print("TRUE SIX-VARIABLE EXPANSION")
print("=" * 100)

print(f"Original FY rows:              {fy_count}")
print(f"Original FY percent:           {fy_percent:.6f}%")
print()

print("Individual TRUE additions:")

for column, count in individual_additions.items():
    print(
        f"  {column:<45} {count:>5}"
    )

print()

print(f"Naive sum of additions:        {naive_sum}")
print(f"Largest individual addition:   {largest_single_addition}")
print(f"Actual UNIQUE added rows:      {unique_added_rows}")
print(f"Overlap saved:                 {overlap_saved}")

print()

print(f"Expanded FY rows:              {expanded_fy_count}")
print(f"Expanded FY percent:           {expanded_fy_percent:.6f}%")

print()

print(f"Rows remaining outside FY:     {remaining_rows}")
print(f"Remaining percent:             {remaining_percent:.6f}%")

print()


# ============================================================
# CUMULATIVE TABLE
# ============================================================

print("=" * 100)
print("CUMULATIVE EXPANSION")
print("=" * 100)

print(
    cumulative_df.to_string(
        index=False
    )
)

print()


# ============================================================
# SAVE OUTPUTS
# ============================================================

candidate_df.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)

pairwise_df.to_csv(
    PAIRWISE_FILE,
    index=False,
    encoding="utf-8-sig"
)

row_output.to_csv(
    ROW_FILE,
    index=False,
    encoding="utf-8-sig"
)


print("=" * 100)
print("FILES SAVED")
print("=" * 100)

print(SUMMARY_FILE)
print(PAIRWISE_FILE)
print(ROW_FILE)