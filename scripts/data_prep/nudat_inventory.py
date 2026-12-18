import json
from collections import defaultdict, Counter

# ============================================================
# AYARLAR
# ============================================================

INPUT_FILE = "nudat_okunabilir.json"
OUTPUT_FILE = "nudat_field_inventory.txt"


# ============================================================
# ISTATISTIKLER
# ============================================================

# path -> kac kez goruldu
path_counts = Counter()

# path -> gorulen veri tipleri
path_types = defaultdict(Counter)

# path -> birkac ornek deger
path_examples = defaultdict(list)

# Kac farkli nuklidde bulundu?
path_nuclides = defaultdict(set)

# Level icinde mi, nuklid duzeyinde mi?
level_paths = set()
nuclide_paths = set()


# ============================================================
# YARDIMCI FONKSIYONLAR
# ============================================================

def type_name(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def short_value(value, max_length=150):
    """
    Ornek degerleri rapora okunabilir bicimde koyar.
    """

    try:
        if isinstance(value, (dict, list)):
            text = json.dumps(
                value,
                ensure_ascii=False,
                separators=(",", ":")
            )
        else:
            text = str(value)
    except Exception:
        text = repr(value)

    if len(text) > max_length:
        text = text[:max_length] + "..."

    return text


def register(path, value, nuclide_name, is_level):
    """
    Bir JSON yolunun istatistiklerini kaydeder.
    """

    path_counts[path] += 1
    path_types[path][type_name(value)] += 1
    path_nuclides[path].add(nuclide_name)

    if is_level:
        level_paths.add(path)
    else:
        nuclide_paths.add(path)

    example = short_value(value)

    if (
        example not in path_examples[path]
        and len(path_examples[path]) < 3
    ):
        path_examples[path].append(example)


def scan_object(
    obj,
    prefix,
    nuclide_name,
    is_level=False
):
    """
    JSON icindeki tum nested alanlari recursive olarak tarar.

    Ornegin:

    bindingEnergy.value
    bindingEnergy.unit
    bindingEnergy.uncertainty
    bindingEnergy.formats.NDS

    gibi yollar olusturur.
    """

    if isinstance(obj, dict):

        for key, value in obj.items():

            path = f"{prefix}.{key}" if prefix else key

            register(
                path,
                value,
                nuclide_name,
                is_level
            )

            scan_object(
                value,
                path,
                nuclide_name,
                is_level
            )

    elif isinstance(obj, list):

        # Liste elemanlarinin yapisini da incele.
        for item in obj:

            path = f"{prefix}[]"

            register(
                path,
                item,
                nuclide_name,
                is_level
            )

            scan_object(
                item,
                path,
                nuclide_name,
                is_level
            )


# ============================================================
# JSON'U OKU
# ============================================================

print("JSON okunuyor...")

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Toplam ust seviye kayit: {len(data)}")


# ============================================================
# TUM NUKLIDLERI TARA
# ============================================================

total_levels = 0
nuclides_with_levels = 0
nuclides_without_levels = 0


for json_key, nuclide in data.items():

    if not isinstance(nuclide, dict):
        continue

    # --------------------------------------------------------
    # NUKLID DUZEYI
    # --------------------------------------------------------

    for key, value in nuclide.items():

        # levels ayri islenecek.
        if key == "levels":
            continue

        register(
            key,
            value,
            json_key,
            False
        )

        scan_object(
            value,
            key,
            json_key,
            False
        )

    # --------------------------------------------------------
    # LEVEL DUZEYI
    # --------------------------------------------------------

    levels = nuclide.get("levels", [])

    if not isinstance(levels, list):
        levels = []

    if levels:
        nuclides_with_levels += 1
    else:
        nuclides_without_levels += 1

    for level in levels:

        total_levels += 1

        if not isinstance(level, dict):
            continue

        for key, value in level.items():

            path = f"level.{key}"

            register(
                path,
                value,
                json_key,
                True
            )

            scan_object(
                value,
                path,
                json_key,
                True
            )


# ============================================================
# RAPOR OLUSTUR
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as out:

    out.write("=" * 80 + "\n")
    out.write("NNDС / NuDat JSON FIELD INVENTORY\n")
    out.write("=" * 80 + "\n\n")

    out.write(f"Toplam nuklid: {len(data)}\n")
    out.write(
        f"Level iceren nuklid: {nuclides_with_levels}\n"
    )
    out.write(
        f"Levels bos nuklid: {nuclides_without_levels}\n"
    )
    out.write(
        f"Toplam level kaydi: {total_levels}\n"
    )

    out.write(
        f"Toplam benzersiz JSON yolu: "
        f"{len(path_counts)}\n"
    )

    out.write("\n\n")


    # ========================================================
    # NUKLID DUZEYINDEKI ALANLAR
    # ========================================================

    out.write("=" * 80 + "\n")
    out.write("1. NUCLIDE-LEVEL FIELDS\n")
    out.write("=" * 80 + "\n\n")

    for path in sorted(nuclide_paths):

        types = ", ".join(
            f"{t}:{count}"
            for t, count
            in path_types[path].items()
        )

        examples = " | ".join(
            path_examples[path]
        )

        out.write(f"FIELD: {path}\n")
        out.write(
            f"  occurrences : {path_counts[path]}\n"
        )
        out.write(
            f"  nuclides    : "
            f"{len(path_nuclides[path])}\n"
        )
        out.write(
            f"  types       : {types}\n"
        )
        out.write(
            f"  examples    : {examples}\n"
        )
        out.write("\n")


    # ========================================================
    # LEVEL DUZEYINDEKI ALANLAR
    # ========================================================

    out.write("\n")
    out.write("=" * 80 + "\n")
    out.write("2. LEVEL-LEVEL FIELDS\n")
    out.write("=" * 80 + "\n\n")

    for path in sorted(level_paths):

        types = ", ".join(
            f"{t}:{count}"
            for t, count
            in path_types[path].items()
        )

        examples = " | ".join(
            path_examples[path]
        )

        out.write(f"FIELD: {path}\n")
        out.write(
            f"  occurrences : {path_counts[path]}\n"
        )
        out.write(
            f"  nuclides    : "
            f"{len(path_nuclides[path])}\n"
        )
        out.write(
            f"  types       : {types}\n"
        )
        out.write(
            f"  examples    : {examples}\n"
        )
        out.write("\n")


    # ========================================================
    # SADECE UST DUZEY NUKLID ALANLARI
    # ========================================================

    out.write("\n")
    out.write("=" * 80 + "\n")
    out.write("3. TOP-LEVEL NUCLIDE KEYS\n")
    out.write("=" * 80 + "\n\n")

    top_level_keys = set()

    for nuclide in data.values():

        if isinstance(nuclide, dict):
            top_level_keys.update(
                key
                for key in nuclide.keys()
                if key != "levels"
            )

    for key in sorted(top_level_keys):
        out.write(key + "\n")


    # ========================================================
    # SADECE UST DUZEY LEVEL ALANLARI
    # ========================================================

    out.write("\n")
    out.write("=" * 80 + "\n")
    out.write("4. TOP-LEVEL LEVEL KEYS\n")
    out.write("=" * 80 + "\n\n")

    top_level_level_keys = set()

    for nuclide in data.values():

        if not isinstance(nuclide, dict):
            continue

        levels = nuclide.get("levels", [])

        if not isinstance(levels, list):
            continue

        for level in levels:

            if isinstance(level, dict):
                top_level_level_keys.update(
                    level.keys()
                )

    for key in sorted(top_level_level_keys):
        out.write(key + "\n")


# ============================================================
# TERMINAL RAPORU
# ============================================================

print()
print("=" * 60)
print("TARAMA TAMAMLANDI")
print("=" * 60)
print()
print(f"Toplam nuklid           : {len(data)}")
print(f"Level iceren nuklid     : {nuclides_with_levels}")
print(f"Levels bos nuklid       : {nuclides_without_levels}")
print(f"Toplam level            : {total_levels}")
print(f"Benzersiz JSON yolu     : {len(path_counts)}")
print()
print(f"Rapor olusturuldu:")
print(f"  {OUTPUT_FILE}")
print()
print("=" * 60)