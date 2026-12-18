import json
import csv
import math

# ============================================================
# DOSYA AYARLARI
# ============================================================

INPUT_FILE = "nudat_okunabilir.json"
OUTPUT_FILE = "nudat_levels.csv"


# ============================================================
# YARDIMCI FONKSIYONLAR
# ============================================================

def get_value(obj):
    """
    {"value": ...} yapisindan value degerini alir.
    """
    if isinstance(obj, dict):
        return obj.get("value")
    return obj


def get_unit(obj):
    """
    {"unit": ...} yapisindan unit degerini alir.
    """
    if isinstance(obj, dict):
        return obj.get("unit")
    return None


def uncertainty_to_text(uncertainty):
    """
    NuDat'taki uncertainty alanini veri kaybetmeden
    CSV hucresine donusturur.

    Sayi ise dogrudan sayi doner.
    Sozluk ise JSON metni olarak saklanir.

    Ornegin:
    0.08

    veya:

    {"type":"symmetric","value":0.08}

    veya:

    {"type":"asymmetric","upperLimit":8,"lowerLimit":6}
    """

    if uncertainty is None:
        return ""

    if isinstance(uncertainty, dict):
        return json.dumps(
            uncertainty,
            ensure_ascii=False,
            separators=(",", ":")
        )

    return uncertainty


def object_to_json(obj):
    """
    Liste veya sozluk yapilarini veri kaybetmeden
    tek CSV hucresinde JSON biciminde saklar.
    """

    if obj is None:
        return ""

    if isinstance(obj, (dict, list)):
        return json.dumps(
            obj,
            ensure_ascii=False,
            separators=(",", ":")
        )

    return obj


def energy_numeric_value(level):
    """
    Bir level kaydindan enerji degerini alir ve
    siralama icin sayiya donusturur.

    Sayisal olmayan / eksik enerjiler en sona gider.
    """

    energy = level.get("energy")

    if isinstance(energy, dict):
        value = energy.get("value")
    else:
        value = energy

    if isinstance(value, (int, float)):
        return float(value)

    try:
        return float(value)
    except (TypeError, ValueError):
        return math.inf


# ============================================================
# JSON DOSYASINI OKU
# ============================================================

print("JSON dosyasi okunuyor...")

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Toplam nuklid kaydi: {len(data)}")


# ============================================================
# LEVEL SATIRLARINI OLUSTUR
# ============================================================

rows = []

nuclides_with_levels = 0
nuclides_without_levels = 0
total_levels = 0


for json_key, nuclide in data.items():

    if not isinstance(nuclide, dict):
        continue

    # --------------------------------------------------------
    # NUKLID KIMLIGI
    # --------------------------------------------------------

    name = nuclide.get("name", json_key)
    z = nuclide.get("z")
    n = nuclide.get("n")
    a = nuclide.get("a")

    levels = nuclide.get("levels", [])

    if not isinstance(levels, list):
        levels = []

    # --------------------------------------------------------
    # LEVEL OLMAYAN NUKLIDLER
    #
    # Bu ilk tablo yalnizca enerji seviyelerini temsil ettigi
    # icin levels=[] olan nuklidler tabloya bos satir olarak
    # eklenmez.
    # --------------------------------------------------------

    if len(levels) == 0:
        nuclides_without_levels += 1
        continue

    nuclides_with_levels += 1

    # --------------------------------------------------------
    # JSON'DAKI ORIJINAL INDEX'I KORUYARAK
    # ENERJIYE GORE SIRALA
    # --------------------------------------------------------

    indexed_levels = list(enumerate(levels))

    indexed_levels.sort(
        key=lambda item: energy_numeric_value(item[1])
    )

    # --------------------------------------------------------
    # HER ENERJI SEVIYESINI BIR SATIRA DONUSTUR
    # --------------------------------------------------------

    for level_order, (original_index, level) in enumerate(indexed_levels):

        total_levels += 1

        if not isinstance(level, dict):
            continue

        energy = level.get("energy", {})
        halflife = level.get("halflife", {})
        mass_excess = level.get("massExcess", {})
        decay_modes = level.get("decayModes", {})

        # ----------------------------------------------------
        # ENERGY
        # ----------------------------------------------------

        if isinstance(energy, dict):
            energy_value = energy.get("value")
            energy_unit = energy.get("unit")
            energy_uncertainty = energy.get("uncertainty")
            energy_offset = energy.get("offset")
        else:
            energy_value = energy
            energy_unit = None
            energy_uncertainty = None
            energy_offset = None

        # ----------------------------------------------------
        # HALF-LIFE
        # ----------------------------------------------------

        if isinstance(halflife, dict):

            halflife_value = halflife.get("value")
            halflife_unit = halflife.get("unit")

            halflife_uncertainty = uncertainty_to_text(
                halflife.get("uncertainty")
            )

            in_seconds = halflife.get("inSeconds", {})

            if isinstance(in_seconds, dict):
                halflife_seconds = in_seconds.get("value")
                halflife_seconds_uncertainty = (
                    in_seconds.get("uncertainty")
                )
            else:
                halflife_seconds = None
                halflife_seconds_uncertainty = None

        else:

            halflife_value = halflife
            halflife_unit = None
            halflife_uncertainty = ""
            halflife_seconds = None
            halflife_seconds_uncertainty = None

        # ----------------------------------------------------
        # MASS EXCESS
        # ----------------------------------------------------

        if isinstance(mass_excess, dict):

            mass_excess_value = mass_excess.get("value")
            mass_excess_unit = mass_excess.get("unit")

            mass_excess_uncertainty = uncertainty_to_text(
                mass_excess.get("uncertainty")
            )

        else:

            mass_excess_value = mass_excess
            mass_excess_unit = None
            mass_excess_uncertainty = ""

        # ----------------------------------------------------
        # DECAY MODES
        #
        # Liste yapisini bozmuyoruz.
        # observed ve predicted ayri sutunlarda tutuluyor.
        # ----------------------------------------------------

        if isinstance(decay_modes, dict):

            decay_observed = object_to_json(
                decay_modes.get("observed", [])
            )

            decay_predicted = object_to_json(
                decay_modes.get("predicted", [])
            )

        else:

            decay_observed = ""
            decay_predicted = ""

        # ----------------------------------------------------
        # SATIR
        # ----------------------------------------------------

        row = {

            # NUKLID
            "nuclide": name,
            "Z": z,
            "N": n,
            "A": a,

            # SEVIYE SIRASI
            "level_order": level_order,
            "original_level_index": original_index,

            # ENERJI
            "energy_value": energy_value,
            "energy_unit": energy_unit,
            "energy_uncertainty": uncertainty_to_text(
                energy_uncertainty
            ),
            "energy_offset": energy_offset,

            # SPIN / PARITY
            #
            # Bilerek hicbir donusum uygulanmiyor.
            # Orn:
            # 7/2-
            # (7/2-)
            # 5/2(+)
            # oldugu gibi korunur.
            "spinParity": level.get("spinParity", ""),

            # HALF-LIFE
            "halflife_value": halflife_value,
            "halflife_unit": halflife_unit,
            "halflife_uncertainty": halflife_uncertainty,

            # Standart saniye karsiligi
            "halflife_seconds": halflife_seconds,
            "halflife_seconds_uncertainty":
                halflife_seconds_uncertainty,

            # MASS EXCESS
            "massExcess_value": mass_excess_value,
            "massExcess_unit": mass_excess_unit,
            "massExcess_uncertainty":
                mass_excess_uncertainty,

            # DECAY
            "decay_observed": decay_observed,
            "decay_predicted": decay_predicted,
        }

        rows.append(row)


# ============================================================
# NIHAI SIRALAMA
#
# 1) Z
# 2) N
# 3) ENERGY
# 4) OFFSET
# 5) ORIGINAL INDEX
# ============================================================

def number_or_infinity(value):

    if value is None or value == "":
        return math.inf

    try:
        return float(value)
    except (TypeError, ValueError):
        return math.inf


def final_sort_key(row):

    z = number_or_infinity(row["Z"])
    n = number_or_infinity(row["N"])
    energy = number_or_infinity(row["energy_value"])

    # Ayni enerjiye sahip birden fazla durum varsa
    # kaynak JSON sirasini koruyoruz.
    original_index = number_or_infinity(
        row["original_level_index"]
    )

    return (
        z,
        n,
        energy,
        original_index
    )


rows.sort(key=final_sort_key)


# ============================================================
# SIRALAMA SONRASI LEVEL_ORDER'I YENIDEN HESAPLA
#
# Her Z,N grubu icin:
#
# 0
# 1
# 2
# ...
#
# ============================================================

current_nucleus = None
current_level_order = 0

for row in rows:

    nucleus = (
        row["Z"],
        row["N"]
    )

    if nucleus != current_nucleus:

        current_nucleus = nucleus
        current_level_order = 0

    row["level_order"] = current_level_order

    current_level_order += 1


# ============================================================
# CSV SUTUNLARI
# ============================================================

columns = [

    # NUKLID KIMLIGI
    "nuclide",
    "Z",
    "N",
    "A",

    # SEVIYE
    "level_order",
    "original_level_index",

    # ENERJI
    "energy_value",
    "energy_unit",
    "energy_uncertainty",
    "energy_offset",

    # SPIN-PARITY
    "spinParity",

    # HALF-LIFE
    "halflife_value",
    "halflife_unit",
    "halflife_uncertainty",
    "halflife_seconds",
    "halflife_seconds_uncertainty",

    # MASS EXCESS
    "massExcess_value",
    "massExcess_unit",
    "massExcess_uncertainty",

    # DECAY
    "decay_observed",
    "decay_predicted",
]


# ============================================================
# CSV DOSYASINI YAZ
# ============================================================

print("CSV olusturuluyor...")

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=columns,

        # Sutun ayirici kesinlikle virgul
        delimiter=",",

        # Hucre icinde virgul varsa CSV standardina uygun
        # bicimde otomatik cift tirnak kullanilir.
        quoting=csv.QUOTE_MINIMAL
    )

    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# SONUC RAPORU
# ============================================================

print()
print("================================================")
print("              ISLEM TAMAMLANDI")
print("================================================")
print()
print(f"Girdi dosyasi       : {INPUT_FILE}")
print(f"Cikti dosyasi       : {OUTPUT_FILE}")
print()
print(f"Toplam nuklid       : {len(data)}")
print(f"Level iceren nuklid : {nuclides_with_levels}")
print(f"Levels bos nuklid   : {nuclides_without_levels}")
print(f"Toplam level satiri : {len(rows)}")
print()
print("Siralama:")
print("    Z      -> artan")
print("    N      -> artan")
print("    Energy -> artan")
print()
print("Enerji offset bilgileri korunmustur.")
print("Orijinal JSON level sirasi korunmustur.")
print("Spin-parity metin olarak degistirilmeden korunmustur.")
print("Observed/predicted decay ayrimi korunmustur.")
print()
print("================================================")