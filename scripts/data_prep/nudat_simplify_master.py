import pandas as pd
from pathlib import Path

# ============================================================
# AYARLAR
# ============================================================

INPUT_FILE = Path("nudat_master_complete.csv")
OUTPUT_FILE = Path("nudat_master_simplified_91.csv")


# ============================================================
# 1. DOSYAYI OKU
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    low_memory=False
)

print("=" * 70)
print("NUDAT MASTER -> SADELESTIRILMIS VERI SETI")
print("=" * 70)
print(f"Girdi satir sayisi : {len(df)}")
print(f"Girdi sutun sayisi : {len(df.columns)}")


# ============================================================
# 2. YENI SUTUNLARI TANIMLA
#
# Sol taraf  = yeni sütun adı
# Sağ taraf = 188 sütunluk master dosyadaki kaynak sütun
# ============================================================

COLUMN_MAP = {

    # --------------------------------------------------------
    # A. KIMLIK / IZLENEBILIRLIK
    # --------------------------------------------------------
    "name": "name",
    "z": "z",
    "n": "n",
    "a": "a",

    "level_order": "level_order",


    # --------------------------------------------------------
    # B. ENERJI SEVIYESI
    # Enerji keV olarak tutuluyor.
    # --------------------------------------------------------
    "level_energy_keV": "level.energy.value",
    "level_energy_offset": "level.energy.offset",


    # --------------------------------------------------------
    # C. SPIN / PARITE
    # --------------------------------------------------------
    "spinParity": "level.spinParity",


    # --------------------------------------------------------
    # D. YARI OMUR
    # Orijinal value + unit yerine saniye kullanılıyor.
    # --------------------------------------------------------
    "halfLife_s":
        "level.halflife.inSeconds.value",

    "halfLife_uncertainty_s":
        "level.halflife.inSeconds.uncertainty",

    "halfLife_uncertainty_type":
        "level.halflife.uncertainty.type",

    "halfLife_limitType":
        "level.halflife.uncertainty.limitType",

    "halfLife_lowerLimit_s":
        "level.halflife.uncertainty.lowerLimit",

    "halfLife_upperLimit_s":
        "level.halflife.uncertainty.upperLimit",

    "halfLife_isInclusive":
        "level.halflife.uncertainty.isInclusive",


    # --------------------------------------------------------
    # E. MASS EXCESS
    # --------------------------------------------------------
    "massExcess_keV":
        "level.massExcess.value",

    "massExcess_uncertainty_keV":
        "level.massExcess.uncertainty",

    "massExcess_isSystematics":
        "level.massExcess.isSystematics",


    # --------------------------------------------------------
    # F. LEVEL BOZUNMA BILGILERI
    # --------------------------------------------------------
    "decayModes_observed":
        "level.decayModes.observed",

    "decayModes_predicted":
        "level.decayModes.predicted",


    # --------------------------------------------------------
    # G. BAGLANMA ENERJILERI
    # --------------------------------------------------------
    "bindingEnergy_keV":
        "bindingEnergy.value",

    "bindingEnergy_uncertainty_keV":
        "bindingEnergy.uncertainty",

    "bindingEnergy_isSystematics":
        "bindingEnergy.isSystematics",

    "bindingEnergyLDMFit_keV":
        "bindingEnergyLDMFit.value",

    "bindingEnergyLDMFit_uncertainty_keV":
        "bindingEnergyLDMFit.uncertainty",

    "bindingEnergyLDMFit_isSystematics":
        "bindingEnergyLDMFit.isSystematics",


    # --------------------------------------------------------
    # H. AYRILMA ENERJILERI
    # --------------------------------------------------------
    "neutronSeparationEnergy_keV":
        "neutronSeparationEnergy.value",

    "neutronSeparationEnergy_uncertainty_keV":
        "neutronSeparationEnergy.uncertainty",

    "protonSeparationEnergy_keV":
        "protonSeparationEnergy.value",

    "protonSeparationEnergy_uncertainty_keV":
        "protonSeparationEnergy.uncertainty",

    "twoNeutronSeparationEnergy_keV":
        "twoNeutronSeparationEnergy.value",

    "twoNeutronSeparationEnergy_uncertainty_keV":
        "twoNeutronSeparationEnergy.uncertainty",

    "twoProtonSeparationEnergy_keV":
        "twoProtonSeparationEnergy.value",

    "twoProtonSeparationEnergy_uncertainty_keV":
        "twoProtonSeparationEnergy.uncertainty",


    # --------------------------------------------------------
    # I. PAIRING GAP
    # --------------------------------------------------------
    "pairingGap_keV":
        "pairingGap.value",

    "pairingGap_uncertainty_keV":
        "pairingGap.uncertainty",

    "pairingGap_isSystematics":
        "pairingGap.isSystematics",


    # --------------------------------------------------------
    # J. BETA / EC / PARCACIK EMISYONU Q DEGERLERI
    # --------------------------------------------------------
    "betaMinus_keV":
        "betaMinus.value",

    "betaMinus_uncertainty_keV":
        "betaMinus.uncertainty",

    "electronCapture_keV":
        "electronCapture.value",

    "electronCapture_uncertainty_keV":
        "electronCapture.uncertainty",

    "positronEmission_keV":
        "positronEmission.value",

    "positronEmission_uncertainty_keV":
        "positronEmission.uncertainty",

    "doubleBetaMinus_keV":
        "doubleBetaMinus.value",

    "doubleBetaMinus_uncertainty_keV":
        "doubleBetaMinus.uncertainty",

    "doubleElectronCapture_keV":
        "doubleElectronCapture.value",

    "doubleElectronCapture_uncertainty_keV":
        "doubleElectronCapture.uncertainty",

    "electronCaptureOneProtonEmission_keV":
        "electronCaptureOneProtonEmission.value",

    "electronCaptureOneProtonEmission_uncertainty_keV":
        "electronCaptureOneProtonEmission.uncertainty",

    "betaMinusOneNeutronEmission_keV":
        "betaMinusOneNeutronEmission.value",

    "betaMinusOneNeutronEmission_uncertainty_keV":
        "betaMinusOneNeutronEmission.uncertainty",

    "betaMinusTwoNeutronEmission_keV":
        "betaMinusTwoNeutronEmission.value",

    "betaMinusTwoNeutronEmission_uncertainty_keV":
        "betaMinusTwoNeutronEmission.uncertainty",


    # --------------------------------------------------------
    # K. ALPHA
    # --------------------------------------------------------
    "alpha_keV":
        "alpha.value",

    "alpha_uncertainty_keV":
        "alpha.uncertainty",

    "deltaAlpha_keV":
        "deltaAlpha.value",

    "deltaAlpha_uncertainty_keV":
        "deltaAlpha.uncertainty",


    # --------------------------------------------------------
    # L. KARAKTERISTIK ENERJI SEVIYELERI
    # --------------------------------------------------------
    "firstExcitedStateEnergy_keV":
        "firstExcitedStateEnergy.value",

    "firstExcitedStateEnergy_uncertainty_keV":
        "firstExcitedStateEnergy.uncertainty",

    "firstTwoPlusEnergy_keV":
        "firstTwoPlusEnergy.value",

    "firstTwoPlusEnergy_uncertainty_keV":
        "firstTwoPlusEnergy.uncertainty",

    "secondTwoPlusEnergy_keV":
        "secondTwoPlusEnergy.value",

    "secondTwoPlusEnergy_uncertainty_keV":
        "secondTwoPlusEnergy.uncertainty",

    "firstFourPlusEnergy_keV":
        "firstFourPlusEnergy.value",

    "firstFourPlusEnergy_uncertainty_keV":
        "firstFourPlusEnergy.uncertainty",

    "firstThreeMinusEnergy_keV":
        "firstThreeMinusEnergy.value",

    "firstThreeMinusEnergy_uncertainty_keV":
        "firstThreeMinusEnergy.uncertainty",


    # --------------------------------------------------------
    # M. YAPISAL ORANLAR / DEFORMASYON
    # --------------------------------------------------------
    "firstFourPlusOverFirstTwoPlusEnergy":
        "firstFourPlusOverFirstTwoPlusEnergy.value",

    "firstFourPlusOverFirstTwoPlusEnergy_uncertainty":
        "firstFourPlusOverFirstTwoPlusEnergy.uncertainty",

    "quadrupoleDeformation":
        "quadrupoleDeformation.value",

    "quadrupoleDeformation_uncertainty":
        "quadrupoleDeformation.uncertainty",

    "BE4DBE2":
        "BE4DBE2.value",

    "BE4DBE2_uncertainty":
        "BE4DBE2.uncertainty",


    # --------------------------------------------------------
    # N. TERMAL NOTRON
    # --------------------------------------------------------
    "thermalNeutronCapture":
        "thermalNeutronCapture.value",

    "thermalNeutronFission":
        "thermalNeutronFission.value",


    # --------------------------------------------------------
    # O. BAGIMSIZ FISYON VERIMLERI
    # --------------------------------------------------------
    "FY235U":
        "FY235U.value",

    "FY235U_uncertainty":
        "FY235U.uncertainty",

    "FY238U":
        "FY238U.value",

    "FY238U_uncertainty":
        "FY238U.uncertainty",

    "FY239Pu":
        "FY239Pu.value",

    "FY239Pu_uncertainty":
        "FY239Pu.uncertainty",

    "FY252Cf":
        "FY252Cf.value",

    "FY252Cf_uncertainty":
        "FY252Cf.uncertainty",


    # --------------------------------------------------------
    # P. KUMULATIF FISYON VERIMLERI
    # --------------------------------------------------------
    "cFY235U":
        "cFY235U.value",

    "cFY235U_uncertainty":
        "cFY235U.uncertainty",

    "cFY238U":
        "cFY238U.value",

    "cFY238U_uncertainty":
        "cFY238U.uncertainty",

    "cFY239Pu":
        "cFY239Pu.value",

    "cFY239Pu_uncertainty":
        "cFY239Pu.uncertainty",

    "cFY252Cf":
        "cFY252Cf.value",

    "cFY252Cf_uncertainty":
        "cFY252Cf.uncertainty",
}


# ============================================================
# 3. KAYNAK SUTUNLARI KONTROL ET
# ============================================================

missing_columns = [
    source
    for source in COLUMN_MAP.values()
    if source not in df.columns
]

if missing_columns:
    print("\nHATA: Beklenen bazi kaynak sutunlar bulunamadi:")
    for col in missing_columns:
        print("  -", col)

    raise ValueError(
        "Donusum durduruldu. Eksik sutunlar varken "
        "sessizce veri kaybi olmasin diye CSV olusturulmadi."
    )

print("\nTum gerekli kaynak sutunlar bulundu.")


# ============================================================
# 4. SADELESTIRILMIS TABLOYU OLUSTUR
# ============================================================

simplified = pd.DataFrame(index=df.index)

for new_name, source_name in COLUMN_MAP.items():
    simplified[new_name] = df[source_name]


# ============================================================
# 5. SAYISAL OLMASI GEREKEN TEMEL SUTUNLARI SAYISALA CEVIR
#
# errors="coerce":
# Gercekten sayisal olmayan beklenmedik bir ifade varsa NaN olur.
# ============================================================

numeric_columns = [
    # kimlik
    "z",
    "n",
    "a",
    "level_order",

    # level
    "level_energy_keV",
    "halfLife_s",
    "halfLife_uncertainty_s",
    "halfLife_lowerLimit_s",
    "halfLife_upperLimit_s",
    "massExcess_keV",
    "massExcess_uncertainty_keV",

    # binding
    "bindingEnergy_keV",
    "bindingEnergy_uncertainty_keV",
    "bindingEnergyLDMFit_keV",
    "bindingEnergyLDMFit_uncertainty_keV",

    # separation
    "neutronSeparationEnergy_keV",
    "neutronSeparationEnergy_uncertainty_keV",
    "protonSeparationEnergy_keV",
    "protonSeparationEnergy_uncertainty_keV",
    "twoNeutronSeparationEnergy_keV",
    "twoNeutronSeparationEnergy_uncertainty_keV",
    "twoProtonSeparationEnergy_keV",
    "twoProtonSeparationEnergy_uncertainty_keV",

    # pairing
    "pairingGap_keV",
    "pairingGap_uncertainty_keV",

    # decay/Q
    "betaMinus_keV",
    "betaMinus_uncertainty_keV",
    "electronCapture_keV",
    "electronCapture_uncertainty_keV",
    "positronEmission_keV",
    "positronEmission_uncertainty_keV",
    "doubleBetaMinus_keV",
    "doubleBetaMinus_uncertainty_keV",
    "doubleElectronCapture_keV",
    "doubleElectronCapture_uncertainty_keV",
    "electronCaptureOneProtonEmission_keV",
    "electronCaptureOneProtonEmission_uncertainty_keV",
    "betaMinusOneNeutronEmission_keV",
    "betaMinusOneNeutronEmission_uncertainty_keV",
    "betaMinusTwoNeutronEmission_keV",
    "betaMinusTwoNeutronEmission_uncertainty_keV",

    # alpha
    "alpha_keV",
    "alpha_uncertainty_keV",
    "deltaAlpha_keV",
    "deltaAlpha_uncertainty_keV",

    # nuclear structure
    "firstExcitedStateEnergy_keV",
    "firstExcitedStateEnergy_uncertainty_keV",
    "firstTwoPlusEnergy_keV",
    "firstTwoPlusEnergy_uncertainty_keV",
    "secondTwoPlusEnergy_keV",
    "secondTwoPlusEnergy_uncertainty_keV",
    "firstFourPlusEnergy_keV",
    "firstFourPlusEnergy_uncertainty_keV",
    "firstThreeMinusEnergy_keV",
    "firstThreeMinusEnergy_uncertainty_keV",

    "firstFourPlusOverFirstTwoPlusEnergy",
    "firstFourPlusOverFirstTwoPlusEnergy_uncertainty",
    "quadrupoleDeformation",
    "quadrupoleDeformation_uncertainty",
    "BE4DBE2",
    "BE4DBE2_uncertainty",

    # thermal
    "thermalNeutronCapture",
    "thermalNeutronFission",

    # fission yield
    "FY235U",
    "FY235U_uncertainty",
    "FY238U",
    "FY238U_uncertainty",
    "FY239Pu",
    "FY239Pu_uncertainty",
    "FY252Cf",
    "FY252Cf_uncertainty",

    "cFY235U",
    "cFY235U_uncertainty",
    "cFY238U",
    "cFY238U_uncertainty",
    "cFY239Pu",
    "cFY239Pu_uncertainty",
    "cFY252Cf",
    "cFY252Cf_uncertainty",
]

for col in numeric_columns:
    simplified[col] = pd.to_numeric(
        simplified[col],
        errors="coerce"
    )


# ============================================================
# 6. SIRALAMAYI KORU / TEKRAR GARANTI ALTINA AL
#
# Z -> N -> enerji seviyesi -> orijinal index
# ============================================================

simplified = simplified.sort_values(
    by=[
        "z",
        "n",
        "level_energy_keV"
    ],
    na_position="last",
    kind="stable"
).reset_index(drop=True)


# ============================================================
# 7. KONTROLLER
# ============================================================

print("\n" + "=" * 70)
print("SONUC KONTROLU")
print("=" * 70)

print(f"Çikti satir sayisi : {len(simplified)}")
print(f"Çikti sutun sayisi : {len(simplified.columns)}")

# Satir kaybi olmamali
assert len(simplified) == len(df), \
    "HATA: Satir sayisi degisti!"

# Beklenen sutun sayisi
assert len(simplified.columns) == 91, \
    f"HATA: 91 sutun bekleniyordu, {len(simplified.columns)} bulundu."

# Z, N, A gibi kimlik bilgilerinin kaybolmadigini kontrol et
for col in ["name", "z", "n", "a"]:
    assert simplified[col].notna().sum() == df[col].notna().sum(), \
        f"HATA: {col} alaninda veri kaybi olabilir."


# ============================================================
# 8. CSV OLARAK KAYDET
# ============================================================

simplified.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. RAPOR
# ============================================================

removed_count = len(df.columns) - len(simplified.columns)

print("\n" + "=" * 70)
print("DONUSUM TAMAMLANDI")
print("=" * 70)

print(f"Eski sutun sayisi : {len(df.columns)}")
print(f"Yeni sutun sayisi : {len(simplified.columns)}")
print(f"Kaldirilan         : {removed_count}")
print(f"Satir sayisi       : {len(simplified)}")

print(f"\nOlusturulan dosya:")
print(OUTPUT_FILE.resolve())

print("\nSutunlar:")
for i, col in enumerate(simplified.columns, start=1):
    print(f"{i:3}. {col}")