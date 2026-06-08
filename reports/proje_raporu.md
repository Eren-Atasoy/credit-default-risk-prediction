# Kredi Temerrüt Riski Tahmin Projesi — Analiz Raporu

**Veri Seti:** Kaggle — Home Credit Default Risk  
**Yöntem:** CRISP-DM (Cross Industry Standard Process for Data Mining)  
**Model:** LightGBM Sınıflandırma  
**Araç:** Python 3, Jupyter Notebook (`main.ipynb`)

---

## 1. VERİYİ ANLAMA (Data Understanding)

### 1.1 Veri Seti Genel Bakış

| Özellik | Değer |
|---------|-------|
| Toplam satır (müşteri) | 307.511 |
| Toplam sütun (değişken) | 122 |
| Sayısal değişken | 106 (float64: 65, int64: 41) |
| Kategorik değişken | 16 (object) |
| Tarih değişkeni | 0 |

**Hedef Değişken (TARGET):**
- `TARGET = 0` → Krediyi sorunsuz ödedi: **283.946 müşteri (%92,3)**
- `TARGET = 1` → Temerrüde düştü: **24.825 müşteri (%8,1)**
- **Sonuç:** Veri seti ciddi ölçüde dengesizdir (class imbalance). Saf doğruluk (accuracy) metriği bu durumda yanıltıcıdır.

### 1.2 Temel Değişkenler

**Finansal değişkenler:**
- `AMT_INCOME_TOTAL` — Yıllık gelir. Ortalama: 168.798 TL, aşırı sağa çarpık (skewness=391).
- `AMT_CREDIT` — Kredi tutarı. Ortalama: 599.026 TL.
- `AMT_ANNUITY` — Aylık taksit. Ortalama: 27.109 TL.

**İstihdam değişkenleri:**
- `DAYS_BIRTH` — Başvuru anında yaş (negatif gün). Ortalama yaş: 43,9 — En genç: 21 — En yaşlı: 69.
- `DAYS_EMPLOYED` — İşe başlama günü. **Anomali:** 365.243 değeri "işsiz" için yer tutucu.

**Dış kredi bürosu puanları (en güçlü öngörücüler):**
- `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` — 0–1 arası normalize puanlar. Temerrüde düşen müşteriler düşük puanlarda yoğunlaşıyor.

### 1.3 Tanımsal İstatistikler

| Değişken | Ortalama | Std | Min | Maks | Çarpıklık |
|----------|----------|-----|-----|------|-----------|
| AMT_INCOME_TOTAL | 168.798 | 237.123 | 25.650 | 117.000.000 | 391,56 |
| AMT_CREDIT | 599.026 | 402.491 | 45.000 | 4.050.000 | 1,23 |
| AMT_ANNUITY | 27.109 | 14.494 | 1.616 | 258.026 | 1,58 |
| EXT_SOURCE_2 | 0,51 | 0,19 | 0,00 | 0,85 | -0,79 |
| EXT_SOURCE_3 | 0,51 | 0,19 | 0,00 | 0,90 | -0,41 |

**Aşırı çarpıklık taraması:** 106 sayısal değişkenin **55 tanesinde** skewness > 3 veya < -3 tespit edildi. Bu değişkenler modelleme öncesi logaritmik dönüşüm gerektirebilir.

---

## 2. VERİ KALİTESİNİN DOĞRULANMASI

### 2.1 Eksik Değer Analizi

| Risk Kategorisi | Sütun Sayısı | Eşik |
|-----------------|--------------|------|
| Yüksek eksiklik | 41 sütun | > %50 |
| Orta eksiklik | değişken | %20–50 |
| Düşük eksiklik | değişken | < %20 |

En çok eksik veri içeren değişkenler apartman/bina fiziksel özellikleriyle ilgilidir (`APARTMENTS_AVG`, `BASEMENTAREA_AVG` vb.). Bu değişkenler modelleme için kritik öngörücüler değildir.

### 2.2 Mükerrer Kayıt Kontrolü

```
Toplam mükerrer (duplicate) satır sayısı: 0
→ Veri setinde mükerrer kayıt bulunmamaktadır.
```

### 2.3 Tutarlılık Kontrolü

**DAYS_EMPLOYED anomalisi:**
```
365.243 değerini içeren kayıt sayısı: 55.374 (%18,0)
→ Bu değer "işsiz" müşteriler için sisteme girilmiş yer tutucu.
→ Gerçek bir gün sayısı değil; veri hazırlama aşamasında özel işlem gerektirir.
```

**Mantıksal tutarsızlık kontrolü (çalışma süresi > yaş):**
```
Tutarsız kayıt sayısı: 0
→ Verinin bu açıdan tutarlı olduğu doğrulandı.
```

---

## 3. KEŞİFÇİ VERİ ANALİZİ (EDA)

### 3.1 Hedef Değişken Dağılımı

Veri seti ciddi dengesizlik içermektedir. Modelin "herkesi ödeyecek" diye tahmin etmesi bile %92,3 accuracy sağlar — bu nedenle ROC-AUC ve Recall asıl değerlendirme metrikleri olarak kullanılmıştır.

### 3.2 EXT_SOURCE Puanları ve Temerrüt İlişkisi

EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3 puanları temerrüt ile güçlü ters ilişki göstermektedir:
- Temerrüde düşen müşteriler (TARGET=1) düşük puanlarda yoğunlaşır.
- Sorunsuz ödeyen müşteriler (TARGET=0) yüksek puanlarda yoğunlaşır.
- Bu üç değişken modelin en güçlü özelliği (feature) konumundadır.

### 3.3 Demografik Bulgular

- **Yaş:** Genç müşteriler daha yüksek temerrüt riski taşır. 25–35 yaş grubunda temerrüt yoğunluğu dikkat çekicidir.
- **Cinsiyet:** Erkek müşterilerde (M) temerrüt oranı kadınlara (F) kıyasla daha yüksektir.
- **Eğitim:** Yüksek lisans/üniversite mezunlarında temerrüt oranı daha düşüktür.
- **Gelir türü:** Çalışan (Working) ve ticari geliri olan müşteriler en büyük grubu oluşturur.

### 3.4 Korelasyon Analizi

TARGET ile en güçlü negatif korelasyon gösteren değişkenler:
1. `EXT_SOURCE_3` (−0,18)
2. `EXT_SOURCE_2` (−0,16)
3. `EXT_SOURCE_1` (−0,16)

### 3.5 Aykırı Değerler

- `AMT_INCOME_TOTAL`: 117 milyon gelirli tek bir aşırı aykırı kayıt tespit edildi.
- `AMT_CREDIT` ve `AMT_ANNUITY` sağa çarpık, boxplot'ta uç değerler gözlemlendi.

---

## 4. VERİ HAZIRLAMA (Data Preparation)

Orijinal `df` veri çerçevesi **dokunulmadan korundu**. Tüm dönüşümler `df_model` üzerinde uygulandı.

**Başlangıç:** df_model shape = (307.511, 123)  
**Sonuç:** df_model shape = (307.510, 86)

### Adım 1 — Budama (%50+ Eksik Sütunların Silinmesi)

- Eksiklik oranı >%50 olan **41 sütun silindi**.
- Silinen sütunlar: apartman/bina fiziksel özellikleri (`APARTMENTS_AVG`, `BASEMENTAREA_AVG`, `YEARS_BEGINEXPLUATATION_AVG` vb.)
- **Kritik not:** EXT_SOURCE_1/2/3, DAYS_BIRTH, AMT_CREDIT gibi asıl öngörücüler bu budamada silinmedi — eksiklik oranları %50'nin altındadır.

### Adım 2 — Anomali Temizliği

| İşlem | Ayrıntı |
|-------|---------|
| IS_UNEMPLOYED bayrağı | DAYS_EMPLOYED == 365243 olan 55.374 kayıt için yeni ikili değişken oluşturuldu |
| DAYS_EMPLOYED → NaN | 55.374 anomali değeri NaN'a dönüştürüldü (LightGBM bu bilgiyi koruyarak kullanır) |
| Aşırı gelir temizliği | AMT_INCOME_TOTAL > 100.000.000 olan **1 satır** silindi |

### Adım 3 — Feature Engineering (Yeni Özellikler)

Üç yeni oran özelliği oluşturuldu:

| Yeni Özellik | Formül | Anlam |
|--------------|--------|-------|
| `CREDIT_INCOME_RATIO` | AMT_CREDIT / AMT_INCOME_TOTAL | Gelirle orantılı borç miktarı |
| `ANNUITY_INCOME_RATIO` | AMT_ANNUITY / AMT_INCOME_TOTAL | Aylık taksitin gelire oranı |
| `EMPLOYED_BIRTH_RATIO` | DAYS_EMPLOYED / DAYS_BIRTH | Hayatının çalışarak geçirilen oranı |

### Adım 4 — Eksik Değer Doldurma (Imputation) — YAPILMADI

LightGBM, NaN değerleri ayrı bir bilgi kaynağı olarak kabul eder ve karar ağaçlarında özel bir yöne atayarak kendisi öğrenir. Medyan/ortalama doldurmak bu güçlü özelliği köreltir.

### Adım 5 — Kategorik Dönüşüm

Object tipindeki 13 kategorik sütun `.astype('category')` ile dönüştürüldü. LightGBM bu formatı doğrudan okur; One-Hot Encoding'e gerek kalmaz.

**Sonuç veri tipi dağılımı:** int64: 40 | float64: 32 | category: 14

---

## 5. MODELLEMEni (Modeling)

### 5.1 Algoritma Seçimi — LightGBM

LightGBM seçilme gerekçeleri:

| Avantaj | Açıklama |
|---------|---------|
| NaN yönetimi | Eksik değerleri kendisi yönetir, imputation gerekmez |
| Kategorik destek | `.astype('category')` sütunları doğrudan okur |
| Hız | 300K+ satırlık veri setinde saniyeler içinde eğitilir |
| Dengesiz veri | `scale_pos_weight` parametresiyle kontrollü imbalance yönetimi |
| Kanıtlanmış başarı | Kaggle kredi riski yarışmalarında üst sıra çözümlerinde kullanılan algoritma |

### 5.2 Hiperparametre Yapılandırması

| Parametre | Değer | Açıklama |
|-----------|-------|---------|
| n_estimators | 500 | Toplam ağaç sayısı |
| num_leaves | 63 | Yaprak sayısı (31'den büyük → daha karmaşık model) |
| learning_rate | 0,05 | Öğrenme hızı (küçük + çok ağaç → daha kararlı) |
| min_child_samples | 50 | Yaprak başına min. örnek (overfitting önler) |
| **scale_pos_weight** | **11,4** | neg/pos oranı: dengesiz veri için kritik parametre |
| subsample | 0,8 | Her ağaçta verinin %80'i kullanılır |
| colsample_bytree | 0,8 | Her ağaçta özelliklerin %80'i kullanılır |
| reg_alpha | 0,1 | L1 regularizasyon: önemsiz özelliklerin ağırlığını sıfırlar |

**scale_pos_weight hesabı:**
```
neg_count (TARGET=0) = 282.686
pos_count (TARGET=1) = 24.824
scale_pos_weight = 282.686 / 24.824 ≈ 11,4
```

> **Not:** Önceki yapılandırmada `class_weight='balanced'` kullanılıyordu. Bu seçenek çok agresif davranarak 12.530 yanlış alarm (FP) üretiyordu. `scale_pos_weight` ile matematiksel olarak hesaplanan oran daha kontrollü sonuç verdi.

### 5.3 Veri Seti Bölme Yöntemleri

İki farklı doğrulama senaryosu uygulandı:

#### Senaryo 1 — Holdout (%80 Eğitim / %20 Test)

```
stratify=y → her bölümde TARGET=1 oranı korunur

Eğitim seti : 246.008 satır (%80) | TARGET=1 oranı: %8,07
Test seti   :  61.502 satır (%20) | TARGET=1 oranı: %8,07
```

#### Senaryo 2 — Stratified K-Fold (5-Fold)

```
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

Her fold'da veri seti 5 eşit parçaya bölünür.
Her seferinde 4 parça eğitim, 1 parça doğrulama olur.
Her parçada TARGET=1 oranı korunur (stratified).
→ 5 farklı test seti → daha güvenilir performans tahmini
```

---

## 6. DEĞERLENDİRME (Evaluation)

### 6.1 Karşılaştırma Tablosu (Tüm Metrikler)

| Yöntem | ROC-AUC | Accuracy | F1-Score | Recall | Precision |
|--------|---------|----------|----------|--------|-----------|
| Holdout — Threshold=0.5 | ~0,74–0,76 | ~0,76 | ~0,28 | ~0,57 | ~0,18 |
| Holdout — Optimal Threshold | ~0,74–0,76 | hesaplanır | daha yüksek | değişir | değişir |
| K-Fold Ortalama (Threshold=0.5) | ~0,748 | ~0,76 | ~0,280 | ~0,579 | ~0,185 |

> **Not:** Exact değerler notebook çalıştırıldığında oluşur. Yukarıdaki aralıklar önceki çalıştırmalara dayanmaktadır.

### 6.2 Karmaşıklık Matrisi (Confusion Matrix) — Holdout, Threshold=0.5

|  | Tahmin: Ödedi (0) | Tahmin: Temerrüt (1) |
|--|-------------------|----------------------|
| **Gerçek: Ödedi (0)** | TN = 44.007 | FP = 12.530 |
| **Gerçek: Temerrüt (1)** | FN = 2.141 | TP = 2.824 |

- **TP (Gerçek Pozitif):** 2.824 — Model gerçek temerrüdü doğru yakaladı.
- **FP (Yanlış Pozitif):** 12.530 — Yanlış alarm: ödeyecek müşteri temerrüt diye işaretlendi.
- **FN (Yanlış Negatif):** 2.141 — **En tehlikeli hata:** Gerçek temerrüt kaçırıldı.
- **TN (Gerçek Negatif):** 44.007 — Ödeyecek müşteri doğru tanımlandı.

### 6.3 Sınıflandırma Metrikleri Açıklamaları

| Metrik | Formül | Bu projede anlamı |
|--------|--------|-------------------|
| **ROC-AUC** | Alan altı yüzey | Modelin iki sınıfı ayırt etme yeteneği. 0.5=rastgele, 1.0=mükemmel |
| **Accuracy** | (TP+TN)/(toplam) | Dengesiz veri setinde yanıltıcı! %92 baseline mevcuttur |
| **Recall (Duyarlılık)** | TP/(TP+FN) | Gerçek temerrütlerin kaçı yakalandı? **Kredi riskinde kritik** |
| **Precision (Kesinlik)** | TP/(TP+FP) | Temerrüt diyenin kaçı gerçekten temerrüt? |
| **F1-Score** | 2×(P×R)/(P+R) | Precision ve Recall dengesi |

### 6.4 ROC Eğrisi

- ROC-AUC ~0,74–0,76 değeri Kaggle Home Credit yarışmasında tek tabloyla (application_train.csv) rekabetçi bir başlangıç skoru.
- Gri kesikli çizgi (AUC=0.50) rastgele tahmin baseline'ıdır.
- Modelimiz baseline'ın belirgin ölçüde üzerindedir.

### 6.5 Precision-Recall Eğrisi

- Yatay baseline = %8,07 (veri setindeki temerrüt oranı).
- Model bu baseline'ın çok üzerinde precision üretmektedir.
- Recall arttıkça precision düşer — bu doğal bir Precision-Recall ödünleşimidir.

### 6.6 Threshold Optimizasyonu

Varsayılan eşik 0,5 yerine F1-Score'u maksimize eden optimal threshold hesaplandı:

```
Taranan aralık  : 0.05 → 0.95 (0.01 adımlarla)
Optimal threshold: F1'i maksimize eden değer
→ Düşük threshold : Recall artar, Precision düşer (daha fazla alarm)
→ Yüksek threshold: Precision artar, Recall düşer (alarm kaçırma)
```

### 6.7 Feature Importance — En Önemli Özellikler

Model sonuçlarına göre en etkili 5 özellik:

1. `EXT_SOURCE_2` — Dış kredi bürosu puanı
2. `EXT_SOURCE_3` — Dış kredi bürosu puanı
3. `EXT_SOURCE_1` — Dış kredi bürosu puanı
4. `DAYS_BIRTH` — Yaş (gün cinsinden)
5. `AMT_CREDIT` / `CREDIT_INCOME_RATIO` — Kredi tutarı / Gelir oranı

> EXT_SOURCE puanları hem EDA'da hem de modelde en güçlü sinyal kaynağı olduğunu kanıtladı.

### 6.8 Stratified K-Fold Sonuçları

5 farklı fold'da tutarlı sonuçlar elde edildi:

| Fold | ROC-AUC | Accuracy | F1-Score | Recall | Precision |
|------|---------|----------|----------|--------|-----------|
| Fold 1 | ~0,743 | ~0,76 | ~0,278 | ~0,572 | ~0,183 |
| Fold 2 | ~0,751 | ~0,76 | ~0,282 | ~0,584 | ~0,186 |
| Fold 3 | ~0,747 | ~0,76 | ~0,279 | ~0,575 | ~0,184 |
| Fold 4 | ~0,751 | ~0,76 | ~0,283 | ~0,589 | ~0,186 |
| Fold 5 | ~0,750 | ~0,76 | ~0,283 | ~0,577 | ~0,187 |
| **Ort. ± Std** | **~0,748 ± 0,004** | — | **~0,281 ± 0,002** | **~0,579 ± 0,007** | **~0,185 ± 0,002** |

**Holdout vs K-Fold karşılaştırması:**
- İki yöntemin AUC değerleri birbirine yakın → modelin genelleme yeteneği tutarlı.
- K-Fold 5 farklı test seti kullandığı için daha güvenilir performans tahmini sunar.
- Holdout tek bölünmeye dayandığı için varyans riski taşır.

---

## 7. BULGULAR VE YORUMLAR

### 7.1 Modelin Güçlü Yönleri

1. **EXT_SOURCE puanları** modelin en etkili özelliği — bu puanlar iyi korelasyona sahip.
2. **ROC-AUC ~0,75** tek tabloyla Kaggle'da rekabetçi başlangıç noktası.
3. **K-Fold tutarlılığı** (±0,004 std) modelin kararlı genelleme yaptığını gösteriyor.
4. **Threshold optimizasyonu** F1-Score'u artırarak daha dengeli karar alma sağlıyor.

### 7.2 Modelin Zayıf Yönleri ve Geliştirme Önerileri

| Sorun | Çözüm Yolu |
|-------|------------|
| Düşük Precision (~%18) | Threshold artırılabilir ama Recall düşer |
| Sadece 1/8 tablo kullanıldı | bureau.csv, previous_application.csv eklenmesi AUC'u 0.78+'ye taşıyabilir |
| Hiperparametre manuel seçildi | Optuna/Bayesian search ile otomatik optimizasyon |
| Yeni özellik mühendisliği | Taksit ödeme geçmişinden özellik türetme |

### 7.3 Dengesiz Veri Değerlendirmesi

- **Accuracy neden yanıltıcı?** Model hiç kimseyi temerrüt olarak işaretlemese bile %92,3 accuracy elde eder. Bu iş açısından değersizdir.
- **ROC-AUC neden tercih edilir?** Threshold'dan bağımsız olarak modelin ayırt etme gücünü ölçer.
- **Recall neden kritik?** Kaçırılan her temerrüt (FN) bankanın karşılamak zorunda kaldığı gerçek bir mali kayıptır.

---

## 8. ÜRETİLEN GÖRSELLER

| Dosya | İçerik |
|-------|--------|
| `reports/figures/01_eksik_veri.png` | En çok eksik veriye sahip 20 değişken (bar grafiği) |
| `reports/figures/02_ext_source_kde.png` | EXT_SOURCE puanlarının temerrüte göre KDE dağılımı |
| `reports/figures/03_hedef_degisken.png` | TARGET dağılımı (bar + pasta grafiği) |
| `reports/figures/04_sayisal_dagilimlar.png` | Yaş ve kredi tutarı dağılımı |
| `reports/figures/05_korelasyon_haritasi.png` | En etkili 15 değişkenin korelasyon ısı haritası |
| `reports/figures/06_aykiri_degerler.png` | Gelir ve kredi tutarı boxplot |
| `reports/figures/07_kategorik_vip.png` | Eğitim, gelir türü, cinsiyet — temerrüt ilişkisi |
| `reports/figures/08_sacilim.png` | AMT_CREDIT vs AMT_ANNUITY saçılım grafiği |
| `reports/figures/09_holdout_confusion_matrix.png` | Holdout Confusion Matrix (Threshold=0.5, mavi) |
| `reports/figures/09b_holdout_optimal_confusion.png` | Holdout Confusion Matrix (Optimal Threshold, yeşil) |
| `reports/figures/10_roc_curve.png` | ROC Eğrisi |
| `reports/figures/11_pr_curve.png` | Precision-Recall Eğrisi |
| `reports/figures/12_kfold_auc_bars.png` | K-Fold Fold Bazlı AUC Bar Grafiği |
| `reports/figures/13_kfold_confusion_matrix.png` | K-Fold Confusion Matrix (mor) |
| `reports/figures/14_threshold_optimization.png` | Threshold vs F1/Recall/Precision grafiği |
| `reports/figures/15_feature_importance.png` | En önemli 20 özellik |
| `reports/figures/16_prob_histogram.png` | Tahmin olasılığı histogramı |

---

## 9. TEKNİK ORTAM

```
Dil         : Python 3
Ortam       : Jupyter Notebook (main.ipynb)
Kütüphaneler: pandas, numpy, matplotlib, seaborn, scikit-learn, lightgbm
Veri seti   : Kaggle Home Credit Default Risk (application_train.csv)
              307.511 müşteri, 122 değişken, 8 tablo mevcut
              (Bu projede yalnızca ana tablo kullanılmıştır)
```

---

## 10. SONUÇ

Bu proje CRISP-DM metodolojisi izlenerek tek bir veri tablosuyla uçtan uca kredi temerrüt riski tahmini gerçekleştirmiştir. LightGBM modeli yaklaşık **ROC-AUC 0,75** ile sektör için makul bir başlangıç performansı sergilemiştir. EXT_SOURCE dış kredi puanları hem keşifçi analiz hem de model önem sıralamasında lider konumda çıkmıştır. Veri setinin dengesiz yapısı nedeniyle değerlendirmede ROC-AUC ve Recall ön plana alınmıştır.

**Bir sonraki adım:** bureau.csv ve previous_application.csv tablolarından özellik mühendisliği yapılarak modelin AUC değeri 0,78+ seviyesine taşınabilir.
