# BIST 100'den Seçilen 20 Hissenin Ortak LSTM ve GRU Modelleriyle Fiyat Tahmini

MYZ301 Derin Öğrenmeye Giriş dönem projesi. Hazırlayan: Yiğit Görkem Özer (240711006), Atatürk Üniversitesi.

Depo: https://github.com/ygtgorkem/bist_proje

20 BIST hissesinin ertesi gün kapanış fiyatı, tüm hisselerden birlikte öğrenen ortak bir LSTM/GRU modeliyle tahmin edilir ve iki basit yöntemle karşılaştırılır: persistence ("yarın = bugün") ve drift (ortalama yükseliş). Ayrıntılı sonuçlar ve yorumlar `report/final_rapor.pdf` içindedir.

**Kısa sonuç:** Doğrulama setinde en iyi model persistence'tan %1.8 daha az hata yaptı. Ancak test setinde (piyasa %15 düştü) %9 daha kötü sonuç verdi. Test sonrası ek analizde göreli getiri sıralamasında zayıf bir sinyal bulundu. Bu analizde en iyi yöntem, son 10 ayla eğitilen LightGBM oldu. Hocanın önerdiği bölmede (ilk 10 ay + son 10 ayla eğitim, aradaki dönemde test) model persistence'a çok yaklaştı (hata oranı 1.008–1.023) ama yine geçemedi.

## Klasör yapısı

```
bist_proje/
├── data/
│   ├── raw/            # 20 hissenin günlük OHLCV verisi (Yahoo Finance)
│   ├── piyasa/         # BIST 100 (XU100) ve dolar/TL
│   ├── guncel/         # 4 Aralık 2026'ya kadar güncellenmiş veri (ileri test)
│   └── processed/      # boş: ön işleme bellekte yapılır, ara dosya yazılmaz
├── src/                # tüm kod (aşağıda)
├── models/             # eğitilmiş modeller (.pt)
├── results/            # metrik tabloları, grafikler, kayıp eğrileri
│   ├── eda/  final/  ek_analiz/  goreli/  walkforward2/  hoca_bolme/
├── notebooks/          # boş: tüm analizler src/ altındaki betiklerle yapıldı
├── report/             # final rapor (PDF + LaTeX kaynağı)
├── requirements.txt
└── README.md
```

`results/` içindeki deney dosyaları (`deney_*_ozet.json` vb.) bilerek tek klasörde bırakıldı, çünkü `final.py`, `ek_analiz.py` ve `inference.py` bu dosyaları bu yollardan okuyor.

## Kurulum

```
py -m pip install -r requirements.txt
```

Ortam: Windows, Python 3.14, PyTorch 2.15.0, CPU (GPU gerekmez). Hocanın önerdiği bölme deneyi (`hoca_bolme.py`) Linux, PyTorch 2.16, CPU ortamında aynı kod ve veriyle çalıştırıldı.

## Çalıştırma sırası

Tüm komutlar proje klasöründen çalıştırılır (`py` yerine sisteminizde `python` da olabilir).

| # | Komut | Ne yapar |
|---|-------|----------|
| 1 | `py src/data_download.py` | 20 hisseyi indirir, temizler, bölünme düzeltmesi yapar |
| 2 | `py src/data_download.py --piyasa` | BIST 100 ve dolar/TL verisini indirir |
| 3 | `py src/eda.py` | Veri analizi grafikleri (`results/eda/`) |
| 4 | `py src/evaluate.py` | Baseline (persistence) sonuçları, doğrulama seti |
| 5 | `py src/train.py --model lstm --hedef getiri --ozellik goreli` | Tek bir modelin eğitimi (örnek) |
| 6 | `py src/deneyler.py` | 21 kontrollü deney × 3 seed + ensemble (uzun sürer) |
| 7 | `py src/final.py` | Final model: doğrulama/test tablosu, hata analizi, açıklanabilirlik |
| 8 | `py src/inference.py --guncelle` | Güncel veriyle ertesi gün tahmini |
| 9 | `py src/ek_analiz.py` | Test sonrası ek analiz: yeniden eğitim ve ileri test |
| 10 | `py src/goreli.py` | Test sonrası ek analiz: göreli getiri sıralaması |
| 11 | `py src/walkforward2.py` | Test sonrası ek analiz: 14 dönemlik walk-forward (tüm geçmiş ve son 10 ay) |
| 12 | `py src/hoca_bolme.py` | Hocanın önerdiği bölme: ilk 10 ay + son 10 ay ile eğitim, aradaki dönemle test (`results/hoca_bolme/`) |

## Ayarlar

Tüm ayarlar `src/config.py` dosyasındadır:

- Model: pencere 30 gün, 2 katman, 64 gizli birim, dropout 0.2
- Eğitim: MSE kaybı, Adam (öğrenme oranı 0.001), batch 128, en fazla 100 epoch, erken durdurma (sabır 10), gradyan kırpma (norm ≤ 1)
- Seed: 42, 43, 44
- Veri bölme (kronolojik): eğitim ≤ 13.05.2025, doğrulama ≤ 09.02.2026, test ≤ 11.11.2026

## Kod dosyaları

| Dosya | İçerik |
|-------|--------|
| `config.py` | Yollar, hisse listesi, hiperparametreler |
| `data_download.py` | Veri indirme, temizlik, bölünme düzeltmesi |
| `preprocessing.py` | Özellikler, hedef, ölçekleme, pencereleme, bölme |
| `model.py` | LSTM/GRU modeli |
| `train.py` | Eğitim döngüsü, erken durdurma, kayıt |
| `evaluate.py` | Metrikler ve baseline'lar |
| `eda.py` | Veri analizi |
| `deneyler.py` | Kontrollü deneyler ve ablation |
| `final.py` | Final değerlendirme, hata analizi, Integrated Gradients |
| `inference.py` | Yeni veriyle tahmin |
| `ek_analiz.py`, `goreli.py`, `walkforward2.py` | Test sonrası ek analizler |
| `hoca_bolme.py` | Hocanın önerdiği bölme (ilk 10 ay + son 10 ay eğitim, aradaki dönem test) |

## Yapay zekâ kullanımı

Kodların yazılması, hata ayıklama ve raporun düzenlenmesinde bir yapay zekâ asistanından (Anthropic Claude) destek alınmıştır. Deneylerin büyük kısmı öğrencinin bilgisayarında çalıştırılmış; hocanın önerdiği bölme deneyi ise süre kısıtı nedeniyle asistanın bulut ortamında aynı kod ve veriyle çalıştırılmıştır. Deney kararları, sonuçlar ve yorumlar öğrenci tarafından gözden geçirilmiştir. Ayrıntılar için raporun "Kısıtlar ve Yapılan Hatalar" bölümüne bakınız.

Bu çalışma yatırım tavsiyesi değildir.
