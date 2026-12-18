import json

DOSYA = "nudat_okunabilir.json"

with open(DOSYA, "r", encoding="utf-8") as f:
    data = json.load(f)

toplam_cekirdek = 0
birden_fazla_seviye = 0
sirali = 0
sirali_degil = 0
kontrol_edilemeyen = 0

hatalilar = []

for key, nuclide in data.items():
    toplam_cekirdek += 1

    levels = nuclide.get("levels", [])

    # 0 veya 1 seviyeli cekirdekte siralama problemi olamaz.
    if len(levels) <= 1:
        continue

    birden_fazla_seviye += 1

    energies = []
    sorun_var = False

    for level in levels:
        energy = level.get("energy")

        # energy bir sozluk bicimindeyse value degerini al.
        if isinstance(energy, dict):
            value = energy.get("value")
        else:
            value = energy

        # Sayisal enerji degerlerini topluyoruz.
        if isinstance(value, (int, float)):
            energies.append(value)
        else:
            sorun_var = True
            break

    if sorun_var:
        kontrol_edilemeyen += 1
        continue

    # JSON'daki mevcut sira ile siralanmis halini karsilastir.
    if energies == sorted(energies):
        sirali += 1
    else:
        sirali_degil += 1

        hatalilar.append({
            "nuclide": nuclide.get("name", key),
            "Z": nuclide.get("z"),
            "N": nuclide.get("n"),
            "energies": energies
        })


print("\n===== SONUC =====")
print("Toplam cekirdek:", toplam_cekirdek)
print("Birden fazla seviyeli cekirdek:", birden_fazla_seviye)
print("Enerjiye gore zaten sirali:", sirali)
print("Enerjiye gore sirali DEGIL:", sirali_degil)
print("Kontrol edilemeyen:", kontrol_edilemeyen)


if hatalilar:
    print("\n===== SIRALI OLMAYAN ILK 20 CEKIRDEK =====")

    for item in hatalilar[:20]:
        print()
        print(
            item["nuclide"],
            "Z =", item["Z"],
            "N =", item["N"]
        )
        print("JSON enerji sirasi:")
        print(item["energies"])
else:
    print("\nTum kontrol edilebilir levels dizileri enerjiye gore sirali.")