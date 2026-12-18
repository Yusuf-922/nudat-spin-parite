import json

INPUT_FILE = "nudat_okunabilir.json"

nuclide_leaf_paths = set()
level_leaf_paths = set()


def collect_leaf_paths(obj, prefix, output):
    """
    Bir JSON nesnesindeki gercek yaprak alanlari bulur.
    Dict'lerin kendisini sutun saymaz;
    yalnizca son degerleri sutun olarak kabul eder.
    """

    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key
            collect_leaf_paths(value, path, output)

    elif isinstance(obj, list):
        # Listeleri tek CSV hucresinde JSON olarak saklayacagiz.
        # Bu yuzden listenin kendisi bir yaprak sutundur.
        output.add(prefix)

    else:
        # int, float, str, bool, None vb.
        output.add(prefix)


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)


for nuclide_name, nuclide in data.items():

    if not isinstance(nuclide, dict):
        continue

    # ========================================================
    # NUKLID DUZEYI
    # ========================================================

    for key, value in nuclide.items():

        if key == "levels":
            continue

        collect_leaf_paths(
            value,
            key,
            nuclide_leaf_paths
        )

    # ========================================================
    # ENERJI SEVIYESI DUZEYI
    # ========================================================

    levels = nuclide.get("levels", [])

    if not isinstance(levels, list):
        continue

    for level in levels:

        if not isinstance(level, dict):
            continue

        for key, value in level.items():

            collect_leaf_paths(
                value,
                f"level.{key}",
                level_leaf_paths
            )


# ============================================================
# SONUC
# ============================================================

all_columns = sorted(
    nuclide_leaf_paths | level_leaf_paths
)

print("=" * 70)
print("MASTER CSV SUTUN ANALIZI")
print("=" * 70)

print()
print(
    "Nuklid duzeyi yaprak sutun:",
    len(nuclide_leaf_paths)
)

print(
    "Enerji seviyesi yaprak sutun:",
    len(level_leaf_paths)
)

print(
    "TOPLAM MASTER CSV SUTUNU:",
    len(all_columns)
)

print()
print("=" * 70)
print("NUKLID DUZEYI SUTUNLARI")
print("=" * 70)

for column in sorted(nuclide_leaf_paths):
    print(column)

print()
print("=" * 70)
print("ENERJI SEVIYESI SUTUNLARI")
print("=" * 70)

for column in sorted(level_leaf_paths):
    print(column)

print()
print("=" * 70)
print("TUM MASTER CSV SUTUNLARI")
print("=" * 70)

for i, column in enumerate(all_columns, start=1):
    print(f"{i:3}. {column}")