# NuDat / ENSDF Temel Durum Spin-Parite Tahmini — Özet Rapor

**Derleme tarihi:** 18 Aralık 2026 *(son deney koşusu: 13 Kasım 2026)*  
**Proje kökü:** `C:\projeler\nudat-spin-parite`

---

## 1. Veri Kaynakları ve CSV Kusurları (Neden Ham JSON Korunmalı?)

Tüm ham veriler ve metadatalar `data/raw/` içine toplandı (`nndc_nudat_data_export.json`, `nudat_okunabilir.json`, `nudat_field_inventory.txt`, `ensdf_260901.zip`, `ensdf_schema_1.0.0.zip`).

Çalışma kronolojisinde tespit edilen ve modellemede dikkat edilmesi gereken **4 temel CSV/tablo kusuru**:
1. **255 boş `levels=[]` yer tutucu satırı:** `nudat_master_simplified_91.csv` (4.361 satır) içinde seviyesi olmayan çekirdekler için üretilen 255 satırda `level_order` ve `level_energy_keV` yapısal olarak eksik (`data/processed/nudat_missing_level_energy.csv`).
2. **Seviye-genişletilmiş çoklu satır yapısı:** 4.361 satır benzersiz çekirdek sayısı değildir; temel durum için `level_order == 1`, `level_energy_keV == 0` ve **enerji ofseti (`X` vb.) boş** koşulu birlikte uygulanarak **3.322 gerçek temel durum çekirdeği** ayrılır.
3. **Basitleştirilmiş CSV’de bayrak kaybı:** `nudat_master_simplified_91.csv`, NDS biçim bayraklarını (`AP`, `SY`, `CA`, `Syst`, `#`, `?`) düşürdüğü için gerçek deneysel ölçüm ile sistematik tahmini ayırmakta tek başına yetersizdir; bu nedenle `nudat_master_complete.csv` ve ham **`nndc_nudat_data_export.json`** esas kaynak olarak korunmalıdır.
4. **FY16 eksiklik genişletme tuzağı:** FY16 fisyon verimi maskesini (3.094 eksik / 1.267 tam) 6 adayla birleştirme denemesi, yön hatası nedeniyle tüm 4.361 satırı kapsayıp kontrast grubunu yok ettiği için reddedilmiştir.

---

## 2. Kullanılan Özellikler ve Yöntemler

### Özellik Grupları
- **Temel çekirdek ve kabuk koordinatları:** Proton (`Z`), nötron (`N`), çekirdek grubu (`EE`, `EO`, `OE`, `OO`), küresel sihirli sayılara göre kabuk doluluk oranı (`filling`) ve valans nükleon yapısı.
- **13 Kasım’da eklenen 4 ölçüm tabanlı fiziksel özellik (`spin_physical_screen.py` — sistematik/tahmini `AP/SY/CA/Syst` kayıtlar ayıklanarak):**
  1. `separation`: Eşleşmemiş nükleonun ayrılma enerjisi (`neutronSeparationEnergy_keV` / `protonSeparationEnergy_keV`)
  2. `pairing`: Çiftlenme aralığı (`pairingGap_keV`)
  3. `excitation`: İlk uyarılmış seviye enerjisi (`firstExcitedStateEnergy_keV`)
  4. `deformation`: **Çift-çift komşu çekirdeğin (`(Z, N-1)` veya `(Z-1, N)`) kuadrupol deformasyonu (`quadrupoleDeformation`)** — özellikle `OE` grubunda en güçlü ek fiziksel sinyal oldu.

### Yöntemler
- Kabuk duyarlı uyarlanabilir uzaklık / çekirdek komşuluğu (`adaptive distance` ve `adaptive ensemble`), Extra Trees, Random Forest, SVM, geçici (tentative) etiketlerle zayıf denetimli eğitim, etiket yayılımı ve fiziksel artık (`residual`) modelleri.

---

## 3. En Son Başarı Ölçümleri (`results/final/`)

### A. Birincil Sabit %20 Eğitim / %80 Test (3.322 Temel Durum)
| Grup (`Z, N`) | Spin-Parite | Parite | Spin |
| :--- | :---: | :---: | :---: |
| `EE` (Çift, Çift) | %100 | %100 | %100 |
| `EO` (Çift, Tek) | %56,11 | %88,99 | %54,72 |
| `OE` (Tek, Çift) | %56,58 | %85,94 | %59,87 |
| `OO` (Tek, Tek) | %24,42 | %76,90 | %36,88 |
| **Toplam** | **%70,05** | **%90,94** | **%71,74** |

### B. Literatür Kıyası — Wen vd. (2023), %75 Eğitim / %25 Test (4 Katlı İç İçe CV)
| Grup | Bizim Model (`spin_nested_75`) | Wen Karar Ağacı (Aynı NuDat Katları) | Wen Makale (Tek / 1000 Ort.) |
| :--- | :---: | :---: | :---: |
| `EO` (Çift, Tek) | **%77,92** *(314/403)* | %68,98 *(278/403)* | %71,6 / %67,1 |
| `OE` (Tek, Çift) | **%79,90** *(306/383)* | %72,58 *(278/383)* | %79,3 / %72,3 |

### C. En Son 13 Kasım 10 Tekrarlı Dış Test Finalistleri
| Grup | Finalist Model / Özellik | 10 Tekrar Ort. Doğruluk | Kaynak Dosya (`results/final/`) |
| :--- | :--- | :---: | :--- |
| **`EO`** | Adaptive ensemble (`Z, N` + kabuk koordinatları) | **%78,12** *(789/1010)* | `spin_group_finalists_10_scores.csv` |
| **`OE`** | Adaptive distance + **çift-çift komşu deformasyonu** | **%80,94** *(777/960)* | `spin_group_finalists_10_scores.csv` |
| **`OO`** | Adaptive ensemble / Kernel (yalnızca `Z, N`) | **%39,77** *(342/860)* / %39,07 *(çoğunluk: %37,44)* | `spin_odd_odd_10_scores.csv` |

---

## 4. Açık Kalanlar ve Sonraki Adımlar
1. **Ham JSON’dan doğrudan yeniden üretilebilir boru hattı:** CSV ara kusurlarını tamamen elemek için temel durum etiket + fiziksel özellik çıkarımını doğrudan `data/raw/nndc_nudat_data_export.json` üzerinden tek temiz scripte bağlamak.
2. **Tek-Tek (`OO`) spin tahmini:** En zayıf halka (~%40); Nordheim kuralları ve komşu `EO`/`OE` tek-parçacık spin eşleşmesiyle fiziksel özellik türetme denenebilir.
3. **Ortak spin-parite (%75/25) final kıyaslaması:** Ayrı parite ve spin modellerini birleştirip tek nihai kıyas tablosu üretmek.
