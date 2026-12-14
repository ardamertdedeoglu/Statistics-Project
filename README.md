# BLM2011 — Steam 2026 Veri Seti Üzerinde Hipotez Testleri

**BLM2011 İstatistik ve Olasılık Hesapları** dersi proje ödevi kapsamında geliştirilen bu proje; popüler Steam oyunları veri seti üzerinde betimsel istatistik analizini, 5 temel hipotez testinin ders formülleriyle sıfırdan (manuel) uygulanmasını, `scipy.stats` / `statsmodels` kütüphaneleriyle doğrulanmasını ve sonuçların etkileşimli bir arayüz üzerinden incelenmesini sağlar.

---

## 1. Veri Seti ve Ön İşleme Özeti

- **Ham Veri:** `data/raw/steam_top_games_2026.csv` (`1,495` gözlem, `29` sütun)
- **Temiz Veri:** `data/processed/steam_cleaned.csv` (`1,183` gözlem, `34` sütun)
- **Veri Seti Erişim Bağlantısı:** *https://www.kaggle.com/datasets/patelris/steam-top-1495-games-dataset*

Ön işleme hattı (`src/preprocessing.py`):
1. Veri tiplerini standartlaştırır (`release_date` → `datetime`, mantıksal/sayısal sütunlar, yer tutucu temizliği).
2. Temel hatalı kayıtları eler (`312` kayıt): kaldırılmış/yer tutucu isimli kayıtlar (`2`), ücretsiz işaretli pozitif fiyatlı çelişki (`1`), satıştan kalkmış `$0.00` ve `is_free=False` kayıtlar (`132`), düşük hacimli inceleme filtresi `total_reviews <= 1000` (`177`).
3. Türetilmiş değişkenleri üretir: `total_reviews`, `user_review_score` (0–100), `is_multiplayer` (0/1), `is_very_positive` (`user_review_score >= 80`), `has_dlc` (`dlc_count > 0`).
4. Veri kaybını önlemek için `metacritic_score` boş olan satırları en başta silmez; yalnızca ilgili testlerde (Test 1 ve Test 4, `n = 476`) filtreler.

---

## 2. Uygulanan 5 Hipotez Testi

| # | Test | Araştırma Sorusu | Yön | $n$ | İstatistik | $p$-Değeri | $\alpha = 0.01 / 0.05 / 0.10$ |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | **Tek Örneklem Ortalama t** | Metacritic puanı bulunan oyunlarda ortalama puan 75'ten (Metacritic "genel olarak olumlu" alt sınırı) büyük mü? | Sağ kuyruk ($>$) | `476` | `t = 4.8903` | `6.9×10⁻⁷` | Red / Red / Red |
| 2 | **Tek Örneklem Oran z** | Ücretsiz oyun oranı %50'den (çoğunluk sınırı) küçük mü? | Sol kuyruk ($<$) | `1183` | `z = -21.7184` | `< 10⁻¹⁰⁰` | Red / Red / Red |
| 3 | **Bağımsız İki Örneklem Welch t** | Ücretsiz ve ücretli oyunların $\ln(\text{avg\_playtime\_forever})$ ortalamaları farklı mı? | Çift yönlü ($\neq$) | `198 / 963` | `t = -0.4064` | `0.6848` | Reddedilemez / Reddedilemez / Reddedilemez |
| 4 | **Bağımlı İki Örneklem t** | Aynı oyun için kullanıcı puanı − Metacritic farkı 0'dan farklı mı? | Çift yönlü ($\neq$) | `476` | `t = 17.3968` | `8.3×10⁻⁵³` | Red / Red / Red |
| 5 | **İki Örneklem Oran z** | DLC içeren oyunlarda yüksek puanlı ($\ge 80$) oranı DLC'sizlerden farklı mı? | Çift yönlü ($\neq$) | `672 / 511` | `z = 2.1044` | `0.0353` | Reddedilemez / **Red** / **Red** |

---

## 3. Kurulum

Python **3.10+** önerilir. Proje kök dizininde sanal ortam oluşturup bağımlılıkları kurun:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 4. Arayüzün Çalıştırılması (Streamlit)

Arayüzü başlatmak için proje kök dizininde şu komutu çalıştırın:

```bash
streamlit run app.py
```

Tarayıcıda açılan arayüz 4 ana sekmeden oluşur:
1. **Veri Seti & Ön İşleme:** Ham/temiz gözlem metrikleri, elenme nedenleri tablosu, test alt küme büyüklükleri, değişken türleri ve filtrelenebilir veri önizlemesi.
2. **Betimsel İstatistikler & Grafikler:** 5 nicel değişken için özet istatistik tablosu (ortalama, medyan, varyans, standart sapma, min/maks, $Q_1, Q_2, Q_3$, IQR, çarpıklık), IQR aykırı değer analizi, kovaryans matrisi, etkileşimli yan yana histogram + boxplot, log-oynanma süresi dönüşüm grafiği ve kategorik grafikler (`is_free`, `genres`, `platforms_*`, `has_dlc`).
3. **Hipotez Testleri (11 Adım):** Her test için araştırma sorusu, $H_0/H_1$ ve ders formülü, test seçim gerekçesi, varsayım kontrolleri (CLT, Levene, $n \cdot p \ge 10$), seçili $\alpha$ için teorik dağılım grafiği (ret bölgesi, kritik değer, test istatistiği, $p$-değeri alanı), manuel vs. kütüphane doğrulaması ve araştırma sorusu bağlamında dinamik yorum.
4. **Karşılaştırmalı Analiz & Doğrulama:** Tüm testlerin $\alpha = 0.01 / 0.05 / 0.10$ karar matrisi, anlamlılık düzeyi duyarlılık özeti ve toplu `scipy`/`statsmodels` doğrulama tablosu.

Kenar çubuğundan anlamlılık düzeyi ($\alpha$), hipotez eşikleri ($\mu_0, p_0, d_0$) ve alternatif değişken seçenekleri canlı olarak değiştirilebilir.

---

## 5. Komut Satırı Komutları

```bash
# 1. Ham veriden data/processed/steam_cleaned.csv dosyasını yeniden üretme
python -m src.preprocessing

# 2. Betimsel istatistik, IQR aykırı değer ve kovaryans matrisini konsolda görüntüleme
python -m src.descriptive_stats

# 3. Rapor için tüm 300 DPI PNG grafikleri ve CSV/LaTeX tabloları outputs/ altına üretme
python scripts/export_assets.py

# 4. Manuel formüllerin scipy / statsmodels ile doğrulandığı pytest paketini çalıştırma
pytest -v
```

---

## 6. Proje Dizin Yapısı

```text
Statistics-Project/
├── app.py                        # Etkileşimli Streamlit arayüzü
├── requirements.txt              # Python paket bağımlılıkları
├── README.md                     # Kurulum ve kullanım kılavuzu
├── data/
│   ├── raw/steam_top_games_2026.csv
│   └── processed/steam_cleaned.csv
├── src/
│   ├── preprocessing.py          # Tip dönüşümü, temizlik, özellik türetme, test bazlı filtreler
│   ├── descriptive_stats.py      # Betimsel özet tablo, IQR aykırı değer, kovaryans matrisi
│   ├── manual_tests.py           # 5 hipotez testinin ders formülleriyle manuel kodu
│   ├── library_validation.py     # scipy / statsmodels doğrulaması ve varsayım kontrolleri
│   ├── scenarios.py              # 11 adımlık senaryo tanımları ve dinamik yorumlayıcılar
│   └── visualizations.py         # Betimsel ve teorik dağılım grafikleri (300 DPI)
├── scripts/
│   └── export_assets.py          # Rapor tablo (.csv, .tex) ve grafik (.png) dışa aktarma betiği
├── tests/
│   └── test_validation.py        # Sentetik ve gerçek veri doğrulama testleri (pytest)
├── notebooks/
│   └── 01_eda_ve_kontrol.ipynb   # Keşifsel veri analizi defteri
├── outputs/
│   ├── figures/                  # Üretilen grafikler (.gitignore ile hariç tutulur)
│   └── tables/                   # Üretilen tablolar (.gitignore ile hariç tutulur)
└── report/                       # Rapor taslağı ve kaynaklar
```
