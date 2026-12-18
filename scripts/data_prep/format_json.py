import json

with open("nndc_nudat_data_export.json", "r", encoding="utf-8") as f:
    data = json.load(f)

with open("nudat_okunabilir.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print("Tamamlandı: nudat_okunabilir.json oluşturuldu.")