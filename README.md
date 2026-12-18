# NuDat / ENSDF — Atom Çekirdeklerinin Temel Durum Spin-Parite Tahmini

> **Yapay zekâ ajanları için:** Bu depoya başka bir ajan veya sohbetten geliyorsan, önce tam teknik devir ve veri/metodoloji bağlamı için **[AJAN-BILGILENDIRME.md](./AJAN-BILGILENDIRME.md)** dosyasını oku.

Bu proje, **NNDC NuDat / ENSDF** nükleer yapı verilerini kullanarak atom çekirdeklerinin temel durum (*ground state*) **spin** ve **parite** değerlerini makine öğrenmesi ve fiziksel özelliklerle tahmin etmeyi amaçlar.

## Öne Çıkan Sonuçlar

3.322 doğrulanmış temel durum çekirdeği üzerinde (`EE` çift-çift %100 `0+` hariç tek kütle numaralı çekirdeklerde) elde edilen temel sonuçlar:

| Değerlendirme Düzeni | `EO` (Çift Z, Tek N) | `OE` (Tek Z, Çift N) | `OO` (Tek Z, Tek N) |
| :--- | :---: | :---: | :---: |
| **Wen vd. (2023) Karar Ağacı** *(aynı 4 katlı NuDat ayrımı)* | %68,98 *(278/403)* | %72,58 *(278/383)* | — |
| **Wen vd. (2023) Makale** *(tek ayrım / 1.000 ayrım ort.)* | %71,6 / %67,1 | %79,3 / %72,3 | — |
| **Bizim Model (`spin_nested_75`, 4 katlı iç içe CV)** | **%77,92** *(314/403)* | **%79,90** *(306/383)* | — |
| **10 Tekrarlı Dış Test Finalistleri (13 Kasım 2026)** | **%78,12** *(789/1010)* | **%80,94** *(777/960)* | **%39,77** *(342/860)* |

- **Parite tahmini** (%20 eğitim / %80 test sabit ayrımda): toplam **%90,94** (`EE %100`, `EO %88,99`, `OE %85,94`, `OO %76,90`).
- **OE finalistinde (%80,94) öne çıkan fiziksel sinyal:** Çift-çift komşu çekirdeğin (`(Z-1, N)`) deneysel kuadrupol deformasyonu (`quadrupoleDeformation`).

## Depo Yapısı

```text
├── README.md                    # İnsanlar için kısa proje özeti
├── AJAN-BILGILENDIRME.md        # Yapay zekâ ajanları için eksiksiz teknik devir belgesi
├── OZET-RAPOR.md                # Türkçe kısa özet rapor
├── data/
│   ├── raw/                     # Ham NuDat JSON (10,35 MB), okunabilir JSON, alan envanteri ve ENSDF arşivi
│   └── processed/               # İşlenmiş CSV tabloları + diagnostics/ (eksiklik ve FY16 tanıları)
├── scripts/
│   ├── data_prep/               # JSON -> CSV dönüştürme ve eksiklik analizi betikleri
│   ├── baseline_spin_parite/    # İlk taban modeller (parite, spin, ortak spin-parite)
│   └── ground_state/            # Temel durum modelleri, Wen kıyası, fiziksel özellik ve 10 tekrarlı testler
├── results/
│   ├── final/                   # Temiz nihai skor, metrik ve tahmin dosyaları
│   └── archive_experiments/     # Tarihsel ara tarama çıktıları
└── docs/                        # Kronolojik analiz kaydı ve eski çalışma README'si
```

## Referans
- Wen et al. (2023), *Acta Physica Sinica*, DOI: [10.7498/aps.72.20230530](https://wulixb.iphy.ac.cn/article/doi/10.7498/aps.72.20230530)
- NNDC NuDat / ENSDF Nükleer Yapı Veri Tabanı
