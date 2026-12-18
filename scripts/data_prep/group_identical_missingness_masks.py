import pandas as pd
from pathlib import Path

# ============================================================
# FILES
# ============================================================

INPUT_FILE = Path("missingness_jaccard_matrix.csv")
OUTPUT_FILE = Path("identical_missingness_groups.csv")

# Floating-point karşılaştırması için tolerans
TOLERANCE = 1e-12


# ============================================================
# UNION-FIND
# ============================================================

class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        # Path compression
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a != root_b:
            self.parent[root_b] = root_a


# ============================================================
# LOAD MATRIX
# ============================================================

matrix = pd.read_csv(
    INPUT_FILE,
    index_col=0,
    encoding="utf-8-sig"
)

# Satır ve sütun isimlerini string yap
matrix.index = matrix.index.astype(str)
matrix.columns = matrix.columns.astype(str)

# Matrisin kare olup olmadığını kontrol et
if matrix.shape[0] != matrix.shape[1]:
    raise ValueError(
        f"Matrix is not square: {matrix.shape[0]} x {matrix.shape[1]}"
    )

# Satır ve sütun değişkenlerinin aynı olup olmadığını kontrol et
if set(matrix.index) != set(matrix.columns):
    raise ValueError(
        "Row and column variable names do not match."
    )

# Sütun sırasına göre satırları hizala
matrix = matrix.loc[matrix.columns, matrix.columns]

variables = matrix.columns.tolist()

print("=" * 70)
print("IDENTICAL MISSINGNESS GROUPS")
print("=" * 70)

print(f"Variables: {len(variables)}")


# ============================================================
# FIND JACCARD = 1 RELATIONSHIPS
# ============================================================

uf = UnionFind(variables)

pair_count = 0

for i in range(len(variables)):
    for j in range(i + 1, len(variables)):

        a = variables[i]
        b = variables[j]

        value = matrix.iloc[i, j]

        if pd.isna(value):
            continue

        if abs(float(value) - 1.0) <= TOLERANCE:
            uf.union(a, b)
            pair_count += 1


# ============================================================
# BUILD GROUPS
# ============================================================

groups = {}

for variable in variables:
    root = uf.find(variable)

    if root not in groups:
        groups[root] = []

    groups[root].append(variable)


# Sadece en az 2 değişken içeren grupları tut
identical_groups = [
    group
    for group in groups.values()
    if len(group) >= 2
]

# Büyük gruplar önce gelsin
identical_groups.sort(
    key=lambda group: (-len(group), group[0])
)


# ============================================================
# CREATE OUTPUT TABLE
# ============================================================

rows = []

for group_number, group in enumerate(identical_groups, start=1):

    for variable in group:
        rows.append({
            "group_id": group_number,
            "group_size": len(group),
            "variable": variable
        })

result_df = pd.DataFrame(
    rows,
    columns=[
        "group_id",
        "group_size",
        "variable"
    ]
)

result_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# PRINT GROUPS
# ============================================================

print(f"Jaccard = 1 pairs found: {pair_count}")
print(f"Identical missingness groups: {len(identical_groups)}")
print()

for group_number, group in enumerate(identical_groups, start=1):

    print("-" * 70)
    print(f"GROUP {group_number} | {len(group)} variables")
    print("-" * 70)

    for variable in group:
        print(variable)

    print()

print("=" * 70)
print(f"Output: {OUTPUT_FILE}")
print("=" * 70)