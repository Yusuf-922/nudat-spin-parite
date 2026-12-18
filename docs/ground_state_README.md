# Temel durum çalışma kapsamı

Ana kaynak NuDat 91 sütunlu tablodur. Temel durum çalışma tablosunda seviye sırası 1, enerji 0 keV ve enerji ofseti boş koşulları birlikte uygulanır. 3.322 çekirdek kalır. Sıfır sayısal enerjiyle birlikte X ofseti bulunan kayıtlar temel durumu doğrulamadığı için kapsam dışında tutulur.

Üç liste kesin spin, kesin parite ve ikisinin birlikte kesin olması koşullarıyla hazırlanır. EE, EO, OE ve OO kodlarında ilk harf Z, ikinci harf N içindir. E çift, O tek anlamına gelir.

Birincil deney önceki sabit çekirdek ayrımını korur. Yaklaşık yüzde 20 eğitim, yüzde 80 test kullanılır. Girdiler yalnızca Z ve N veya bunlardan hesaplanan sayılardır. Model ayarları eğitim içi çapraz doğrulama ile seçilir. Birden fazla geliştirme turundan sonra test sonuçlarının görülmüş olması nedeniyle bu deneyler keşifsel değerlendirme olarak yorumlanmalıdır.

Wen ve arkadaşları temel durum spininde yüzde 75 eğitim ve yüzde 25 doğrulama kullanmıştır. Karşılaştırma eşikleri OE için yüzde 79,3 ve EO için yüzde 71,6 değerleridir. Parite ve ortak spin-parite görevleri için Wen çalışmasında bu eşiklere karşılık gelen bir sonuç bildirilmemiştir.

Kaynak https://wulixb.iphy.ac.cn/article/doi/10.7498/aps.72.20230530

İkincil yüzde 75/25 deney ana yüzde 20/80 deneyden ayrı kaydedilir. EE grubundaki yüzde 100 sonucu bilinen 0+ temel durum düzenini yansıtır. Toplam doğruluk bu grubun ağırlığından etkilenir, OE ve EO karşılaştırmaları kendi grup doğrulukları üzerinden yapılır.

## Birincil test sonuçları

| Z ve N | Spin-parite | Parite | Spin | Wen spin |
|---|---:|---:|---:|---:|
| Çift, çift | %100 | %100 | %100 | — |
| Çift, tek | %56,11 | %88,99 | %54,72 | %71,6 |
| Tek, çift | %56,58 | %85,94 | %59,87 | %79,3 |
| Tek, tek | %24,42 | %76,90 | %36,88 | — |
| Toplam | %70,05 | %90,94 | %71,74 | — |

Sabit ayrımda spin için çift Z ve tek N grubunda 85, tek Z ve çift N grubunda 69 eğitim örneği vardır. Test satırlarının sırasıyla 105 ve 92 tanesinde eşleşmemiş nükleonun sayısı eğitimde bulunmaz.

Ek deneyler `spin_odd_a_search_metrics.json` ve `spin_region_metrics.json` dosyalarında kayıtlıdır. İlk deney 384 komşuluk ve çekirdek regresyonu seçeneğini, ikincisi spin bölgelerini öğrenen 60 ayarı eğitim içi çapraz doğrulamayla değerlendirdi. Her iki deney de Wen eşiklerinin altında kaldı.

Tek kütle numaralı iki grup arasında aktarım deneyi `spin_transfer.py` ile yeniden çalıştırılabilir. 432 ayar, önceki spin modeliyle aynı hedef grup eğitim katlarında değerlendirildi. Diğer grubun yalnızca eğitim satırları aktarım için kullanılabilir. Eğitim içi seçim çift Z ve tek N grubunda aktarımı, tek Z ve çift N grubunda önceki modeli tercih etti. Test sonuçları sırasıyla 183/318 ve 188/314. Model seçimi `spin_transfer_metrics.json` dosyasında, test tahminleri `spin_transfer_predictions.csv` dosyasında kayıtlıdır.

Kabuk dolumu deneyi, eşleşmemiş nükleonun olası spinini şematik küresel kabuk sırasından hesaplar ve komşuluk tahminine ekler. 405 yapılandırma eğitim içi katlarda karşılaştırıldı. Aynı testte çift Z, tek N grubunda 173/318 ve tek Z, çift N grubunda 179/314 doğru tahmin elde edildi. Kod, ölçümler ve tahminler `spin_shell_prior` önekli dosyalardadır. İki grupta da önceki aktarım deneyinden daha düşük doğruluk elde edildi.

Geçici spin atamaları deneyi, yalnızca sabit eğitim bölümündeki 44 EO ve 49 OE geçici etiketi kullanır. Birden fazla spin adayı bulunan satırlarda oy adaylar arasında eşit bölünür. 540 ayar kesin etiketli eğitim katlarında seçildi. Kesin etiketli test satırları aynı kaldı. EO doğruluğu 186/318 (%58,49), OE doğruluğu 189/314 (%60,19). `spin_weak.py`, `spin_weak_metrics.json` ve `spin_weak_predictions.csv` deneyi yeniden üretir veya denetler.

Kesin ve geçici spin atamalarıyla 48 karar ormanı ve destek vektör makinesi yapılandırması her grup için eğitim içi katlarda karşılaştırıldı. Seçilen Extra Trees modelleri sabit testte EO için 172/318 (%54,09) ve OE için 199/314 (%63,38) doğru tahmin yaptı. Önceki komşuluk modeli iki grupta da daha yüksek eğitim içi doğruluk verdi. Karar ormanı OE test sonucundaki artış keşifsel bir bulgudur. `spin_weak_classifiers` önekli dosyalar modeli yeniden eğiten kodu, ölçümleri ve satır tahminlerini içerir.

Etiket yayılımı deneyi, yalnızca eğitim bölümünde bulunan aday spinler arasında komşu çekirdeklerden gelen desteği dağıtır. Kesin etiketleri sabit tutar ve test etiketlerini eğitimde kullanmaz. 540 ayar çapraz doğrulamayla tarandı. EO için çapraz doğrulama yayılım olmadan oylamayı seçti ve 186/318 doğru tahmin elde edildi. OE için iki adım yayılım seçildi. Eğitim içi doğruluk %63,77'den %64,13'e çıktı, test doğruluğu 189/314 kaldı. Kod, ölçümler ve tahminler `spin_diffusion` önekli dosyalardadır.

Eğitim kapsamı denetimi, eşleşmemiş nükleon sayısının kesin veya geçici etiketli eğitim kayıtlarında bulunup bulunmadığına göre test hatalarını sayar. `spin_error_coverage.csv` denetimi ve Wen eşiklerine ulaşmak için gereken ek doğru sayısını içerir. Bu kapsama göre ayrı komşuluk ayarları seçen `spin_coverage.py` sabit testte EO için 179/318 ve OE için 181/314 doğru tahmin yaptı. Eğitim içi iyileşme teste yansımadı.

## Wen ile yüzde 75 eğitim ve yüzde 25 test karşılaştırması

Wen ve arkadaşlarının temel durum spin modeli, Z ve N girdili, Gini ölçütlü ve en fazla 11 derinlikli bir karar ağacıdır. Makalede tek ayrım skorları EO için %71,6 ve OE için %79,3, 1.000 rastgele ayrımın ortalaması ise sırasıyla %67,1 ve %72,3 olarak verilir. Kaynak DOI 10.7498/aps.72.20230530, bölüm 3 ve tablo 1.

`spin_nested_75.py` kesin ve geçici eğitim atamalarından öğrenen komşuluk ve Extra Trees modellerini birleştirir. Model ayarları ve birleştirme ağırlığı her dış katın eğitim kısmında seçilir. Dış test etiketleri yalnızca başarı ölçümünde kullanılır. Dört katın toplamında her kesin etiketli çekirdeğin bir test tahmini vardır. `spin_wen_comparison.py` aynı NuDat katlarında Wen'in karar ağacı ayarlarını kullanır ve satır tahminlerini doğrular.

| Z ve N | Bizim model | Wen ağacı aynı NuDat katlarında | Wen makalesi tek ayrım | Wen makalesi 1.000 ayrım ortalaması |
|---|---:|---:|---:|---:|
| Çift, tek | %77,92 (314/403) | %68,98 (278/403) | %71,6 | %67,1 |
| Tek, çift | %79,90 (306/383) | %72,58 (278/383) | %79,3 | %72,3 |

Yayımlanan skorlar farklı bir NuDat örneklemi ve doğrulama düzeninden gelir. Aynı satırlardaki doğrudan karşılaştırma, buradaki dört kata uygulanmış karar ağacıyla yapılır. Geliştirilmiş modelin eğitimde geçici atamalardan ve diğer tek kütleli gruptan yararlanabilmesi de yöntem farkıdır. Bu karşılaştırma, tek kütleli temel durum spini içindir. Önceki parite ve ortak spin-parite deneyleri kendi sabit ayrımlarıyla raporlanır.

### On tekrarlı değerlendirme ön elemeleri

Sabit on ayrımdaki en yüksek doğruluklar, kesin atamalı kabuk duyarlı komşulukla EO %75,45 (762/1010), OE %81,25 (780/960). İlk üç EO eğitim bölümü üzerinde yapılan yeni ön elemelerde, komşuluk uzaklığını öğrenen model sırasıyla 6,62, 8,28 ve 6,29 yüzde puanı geride kaldı. Kabuk bölgesine göre komşuluk ayarı seçimi için iç tahminler üzerinden yapılan keşifsel tarama +1,32, -1,32 ve -0,99 puan verdi. Bu tarama bağımsız test sonucu olarak kullanılmaz. İki aday da tutarlı gelişme göstermediği için on tekrarlı dış teste taşınmadı.
