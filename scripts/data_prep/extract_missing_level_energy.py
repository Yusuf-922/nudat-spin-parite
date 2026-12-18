import pandas as pd
from pathlib import Path

INPUT_FILE = Path("nudat_master_simplified_91.csv")
OUTPUT_FILE = Path("nudat_missing_level_energy.csv")

# Veri setini oku
df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    low_memory=False
)

# Gerekli sutunun varligini kontrol et
column = "level_energy_keV"

if column not in df.columns:
    raise ValueError(f"Required column not found: {column}")

# level_energy_keV degeri NaN/bos olan satirlari sec
missing_energy = df[df[column].isna()].copy()

# Sonucu kaydet
missing_energy.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 70)
print("MISSING LEVEL ENERGY EXTRACTION")
print("=" * 70)
print(f"Input rows          : {len(df)}")
print(f"Missing energy rows : {len(missing_energy)}")
print(f"Output file         : {OUTPUT_FILE}")