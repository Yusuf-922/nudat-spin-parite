import json
import csv
import math
from pathlib import Path

# ============================================================
# AYARLAR
# ============================================================

INPUT_FILE = "nudat_okunabilir.json"
OUTPUT_FILE = "nudat_master_complete.csv"

# levels=[] olan nuklidleri de master tabloda tut.
INCLUDE_NUCLIDES_WITHOUT_LEVELS = True


# ============================================================
# YARDIMCI FONKSIYONLAR
# ============================================================

def compact_json(value):
    """
    Liste veya karmasik JSON yapilarini tek CSV hucresinde
    kayipsiz sekilde saklar.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":")
    )


def flatten_object(obj, prefix="", output=None):
    """
    JSON nesnesini yaprak alanlara kadar duzlestirir.

    Ornek:
        bindingEnergy.value
        bindingEnergy.unit
        bindingEnergy.uncertainty
        bindingEnergy.formats.NDS
        bindingEnergy.formats.STD

    Listeler degisken uzunluklu olduklari icin parcalanmaz;
    tek hucrede JSON olarak saklanir.
    """

    if output is None:
        output = {}

    if isinstance(obj, dict):

        for key, value in obj.items():

            path = f"{prefix}.{key}" if prefix else key

            flatten_object(
                value,
                path,
                output
            )

    elif isinstance(obj, list):

        output[prefix] = compact_json(obj)

    else:

        output[prefix] = obj

    return output


def discover_leaf_paths(obj, prefix="", paths=None):
    """
    JSON icindeki gercek CSV sutunlarini kesfeder.
    Dict nesnelerinin kendisini degil, yapraklarini toplar.
    Listeler tek sutun kabul edilir.
    """

    if paths is None:
        paths = set()

    if isinstance(obj, dict):

        for key, value in obj.items():

            path = f"{prefix}.{key}" if prefix else key

            discover_leaf_paths(
                value,
                path,
                paths
            )

    elif isinstance(obj, list):

        paths.add(prefix)

    else:

        paths.add(prefix)

    return paths


def numeric_energy(level):
    """
    Level enerji degerini siralama amaciyla sayisala cevirir.

    Sayisal enerji yoksa seviyeyi ayni nuklid icindeki
    sayisal enerjilerin arkasina gonderir.

    energy.offset burada enerjiye EKLENMEZ.
    X/Y/Z gibi offset ifadeleri aynen korunur.
    """

    if not isinstance(level, dict):
        return math.inf

    energy = level.get("energy")

    if not isinstance(energy, dict):
        return math.inf

    value = energy.get("value")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)

    try:
        return float(value)
    except (TypeError, ValueError):
        return math.inf


def safe_integer(value, fallback=10**9):
    """
    Z ve N siralamasi icin guvenli integer donusumu.
    """

    if isinstance(value, bool):
        return fallback

    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


# ============================================================
# JSON'U OKU
# ============================================================

input_path = Path(INPUT_FILE)

if not input_path.exists():
    raise FileNotFoundError(
        f"Girdi dosyasi bulunamadi: {INPUT_FILE}"
    )


print("=" * 75)
print("NuDat MASTER CSV OLUSTURUCU")
print("=" * 75)

print()
print(f"JSON okunuyor: {INPUT_FILE}")


with open(
    input_path,
    "r",
    encoding="utf-8"
) as f:

    data = json.load(f)


if not isinstance(data, dict):
    raise TypeError(
        "Beklenen NuDat yapisi bulunamadi. "
        "JSON'un ust seviyesi object/dict olmalidir."
    )


print(f"Toplam nuklid: {len(data)}")


# ============================================================
# 1. TUM SUTUNLARI DINAMIK OLARAK KESFET
# ============================================================

nuclide_columns = set()
level_columns = set()


for nuclide_key, nuclide in data.items():

    if not isinstance(nuclide, dict):
        continue

    # --------------------------------------------------------
    # Nuklid duzeyi
    # --------------------------------------------------------

    for key, value in nuclide.items():

        if key == "levels":
            continue

        discover_leaf_paths(
            value,
            key,
            nuclide_columns
        )

    # --------------------------------------------------------
    # Level duzeyi
    # --------------------------------------------------------

    levels = nuclide.get("levels", [])

    if not isinstance(levels, list):
        continue

    for level in levels:

        if not isinstance(level, dict):
            continue

        for key, value in level.items():

            discover_leaf_paths(
                value,
                f"level.{key}",
                level_columns
            )


nuclide_columns = sorted(nuclide_columns)
level_columns = sorted(level_columns)


# ============================================================
# 2. TEKNIK / IZLENEBILIRLIK SUTUNLARI
# ============================================================

technical_columns = [
    "level_order",
    "original_level_index",
    "has_level"
]


# ============================================================
# 3. SUTUN SIRASINI DAHA KULLANISLI HALE GETIR
# ============================================================

# Kimlik alanlarini tablonun en basina aliyoruz.
identity_preference = [
    "name",
    "z",
    "n",
    "a"
]

identity_columns = [
    column
    for column in identity_preference
    if column in nuclide_columns
]

remaining_nuclide_columns = [
    column
    for column in nuclide_columns
    if column not in identity_columns
]


# Level'in en onemli alanlarini da level bolumunun basina al.
level_preference = [
    "level.energy.value",
    "level.energy.unit",
    "level.energy.offset",
    "level.spinParity",

    "level.halflife.value",
    "level.halflife.unit",

    "level.halflife.inSeconds.value",
    "level.halflife.inSeconds.uncertainty",

    "level.halflife.uncertainty.type",
    "level.halflife.uncertainty.value",
    "level.halflife.uncertainty.lowerLimit",
    "level.halflife.uncertainty.upperLimit",
    "level.halflife.uncertainty.limitType",
    "level.halflife.uncertainty.isInclusive",

    "level.massExcess.value",
    "level.massExcess.unit",
    "level.massExcess.uncertainty",
    "level.massExcess.isSystematics",
    "level.massExcess.formats.NDS",
    "level.massExcess.formats.STD",

    "level.decayModes.observed",
    "level.decayModes.predicted"
]

preferred_level_columns = [
    column
    for column in level_preference
    if column in level_columns
]

remaining_level_columns = [
    column
    for column in level_columns
    if column not in preferred_level_columns
]


fieldnames = (
    identity_columns
    + technical_columns
    + preferred_level_columns
    + remaining_level_columns
    + remaining_nuclide_columns
)


# Guvenlik: yinelenen sutun olmamali.
if len(fieldnames) != len(set(fieldnames)):
    raise RuntimeError(
        "HATA: Ayni isimli sutun birden fazla kez olusturuldu."
    )


print()
print("Sutun kesfi tamamlandi:")
print(f"  Nuklid duzeyi : {len(nuclide_columns)}")
print(f"  Level duzeyi  : {len(level_columns)}")
print(f"  Teknik        : {len(technical_columns)}")
print(f"  TOPLAM        : {len(fieldnames)}")


# ============================================================
# 4. MASTER SATIRLARI OLUSTUR
# ============================================================

rows = []

total_real_levels = 0
placeholder_rows = 0


for nuclide_key, nuclide in data.items():

    if not isinstance(nuclide, dict):
        continue

    # --------------------------------------------------------
    # Nuklid alanlarini flatten et
    # --------------------------------------------------------

    flat_nuclide = {}

    for key, value in nuclide.items():

        if key == "levels":
            continue

        flatten_object(
            value,
            key,
            flat_nuclide
        )

    levels = nuclide.get("levels", [])

    if not isinstance(levels, list):
        levels = []


    # ========================================================
    # LEVEL KAYDI VAR
    # ========================================================

    if levels:

        indexed_levels = []

        for original_index, level in enumerate(levels):

            if not isinstance(level, dict):
                continue

            indexed_levels.append(
                (
                    original_index,
                    level
                )
            )


        # ----------------------------------------------------
        # Ayni nuklid icindeki seviyeleri enerjiye gore sirala
        # ----------------------------------------------------

        indexed_levels.sort(
            key=lambda item: (
                numeric_energy(item[1]),
                item[0]
            )
        )


        # ----------------------------------------------------
        # Satirlari olustur
        # ----------------------------------------------------

        for level_order, (original_index, level) in enumerate(
            indexed_levels,
            start=1
        ):

            row = dict(flat_nuclide)

            flat_level = {}

            for key, value in level.items():

                flatten_object(
                    value,
                    f"level.{key}",
                    flat_level
                )

            row.update(flat_level)

            row["level_order"] = level_order
            row["original_level_index"] = original_index
            row["has_level"] = True

            rows.append(row)

            total_real_levels += 1


    # ========================================================
    # LEVEL KAYDI YOK
    # ========================================================

    elif INCLUDE_NUCLIDES_WITHOUT_LEVELS:

        row = dict(flat_nuclide)

        row["level_order"] = ""
        row["original_level_index"] = ""
        row["has_level"] = False

        rows.append(row)

        placeholder_rows += 1


# ============================================================
# 5. GLOBAL SIRALAMA
# ============================================================

def master_sort_key(row):

    z = safe_integer(row.get("z"))
    n = safe_integer(row.get("n"))

    energy = row.get("level.energy.value")

    try:
        energy_sort = float(energy)
    except (TypeError, ValueError):
        energy_sort = math.inf

    original_index = row.get(
        "original_level_index",
        math.inf
    )

    try:
        original_index = int(original_index)
    except (TypeError, ValueError):
        original_index = math.inf

    return (
        z,
        n,
        energy_sort,
        original_index
    )


rows.sort(key=master_sort_key)


# ============================================================
# 6. GLOBAL SIRALAMADAN SONRA LEVEL_ORDER'I DOGRULA/YENILE
# ============================================================

current_nuclide = None
current_order = 0


for row in rows:

    key = (
        row.get("z"),
        row.get("n")
    )

    if not row.get("has_level"):

        row["level_order"] = ""
        continue

    if key != current_nuclide:

        current_nuclide = key
        current_order = 1

    else:

        current_order += 1

    row["level_order"] = current_order


# ============================================================
# 7. CSV'YE YAZ
# ============================================================

print()
print(f"CSV yaziliyor: {OUTPUT_FILE}")


with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
        extrasaction="ignore",
        quoting=csv.QUOTE_MINIMAL
    )

    writer.writeheader()

    for row in rows:

        writer.writerow(
            {
                column: row.get(column, "")
                for column in fieldnames
            }
        )


# ============================================================
# 8. DOGRULAMA
# ============================================================

expected_rows = total_real_levels

if INCLUDE_NUCLIDES_WITHOUT_LEVELS:
    expected_rows += placeholder_rows


if len(rows) != expected_rows:
    raise RuntimeError(
        "Satir sayisi dogrulamasi basarisiz."
    )


# ------------------------------------------------------------
# Kaynakta bulunan butun kesfedilmis sutunlarin master'da
# bulundugunu kontrol et.
# ------------------------------------------------------------

expected_source_columns = (
    set(nuclide_columns)
    | set(level_columns)
)

actual_source_columns = (
    set(fieldnames)
    - set(technical_columns)
)

missing_columns = (
    expected_source_columns
    - actual_source_columns
)


if missing_columns:

    print()
    print("UYARI: Eksik sutunlar bulundu:")

    for column in sorted(missing_columns):
        print(" ", column)

    raise RuntimeError(
        "Kaynak JSON'daki bazi sutunlar master CSV'ye alinmadi."
    )


# ============================================================
# 9. RAPOR
# ============================================================

print()
print("=" * 75)
print("MASTER CSV BASARIYLA OLUSTURULDU")
print("=" * 75)

print()
print(f"Dosya                 : {OUTPUT_FILE}")
print(f"Toplam nuklid         : {len(data)}")
print(f"Gercek level satiri   : {total_real_levels}")
print(f"Levels bos satir      : {placeholder_rows}")
print(f"Toplam CSV satiri     : {len(rows)}")

print()
print(f"Nuklid veri sutunu    : {len(nuclide_columns)}")
print(f"Level veri sutunu     : {len(level_columns)}")
print(f"Teknik sutun          : {len(technical_columns)}")
print(f"Toplam CSV sutunu     : {len(fieldnames)}")

print()
print("Siralama:")
print("  Z -> N -> enerji seviyesi -> original_level_index")

print()
print("Ek teknik alanlar:")
print("  level_order")
print("  original_level_index")
print("  has_level")

print()
print("Listeler JSON olarak tek hucrede korunmustur.")
print("UTF-8 BOM kullanilmistir.")

print()
print("=" * 75)