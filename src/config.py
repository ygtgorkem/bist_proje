"""
config.py — Projedeki TÜM ayarlar tek yerde.

NEDEN: Hoca "reproducibility" (tekrarlanabilirlik) istiyor: seed, hiperparametreler
raporda belirtilmeli. Hepsini buraya toplarsak hem raporda tek tabloda gösteririz
hem de deney yaparken (lr, pencere, dropout) sadece burayı değiştiririz.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 1) Klasör yolları
# ---------------------------------------------------------------------------
# Path(__file__) = bu dosyanın yolu -> .parent = src/ -> .parent = proje kökü
KOK_DIZIN = Path(__file__).resolve().parent.parent
HAM_VERI_DIZINI = KOK_DIZIN / "data" / "raw"          # yfinance'ten inen CSV'ler
ISLENMIS_VERI_DIZINI = KOK_DIZIN / "data" / "processed"
PIYASA_VERI_DIZINI = KOK_DIZIN / "data" / "piyasa"   # dolar/TL ve BIST 100 endeksi
MODEL_DIZINI = KOK_DIZIN / "models"                   # eğitilmiş ağırlıklar (.pt)
SONUC_DIZINI = KOK_DIZIN / "results"                  # grafikler, metrik tabloları

# ---------------------------------------------------------------------------
# 2) Veri ayarları (proposal Bölüm 04)
# ---------------------------------------------------------------------------
HISSELER = [
    "ASELS", "TUPRS", "BIMAS", "THYAO", "AKBNK", "KCHOL", "EREGL", "YKBNK",
    "ISCTR", "SAHOL", "ASTOR", "TCELL", "GARAN", "CCOLA", "SISE", "TAVHL",
    "FROTO", "MGROS", "SASA", "ENKAI",
]
# Yahoo Finance'te Borsa İstanbul hisseleri ".IS" ekiyle aranır (ör. THYAO.IS)
YAHOO_EKI = ".IS"
VERI_PERIYODU = "5y"        # yaklaşık son 5 yıl
OZELLIKLER = ["Open", "High", "Low", "Close", "Volume"]   # OHLCV

# Kronolojik ayırma oranları. Tüm hisseler için AYNI tarih sınırları kullanılır,
# böylece test dönemi her hissede aynı olur (proposal Bölüm 06: "aynı test döneminde").
EGITIM_ORANI = 0.70
DOGRULAMA_ORANI = 0.15
# kalan %15 = test (geliştirme sırasında DOKUNMUYORUZ — hoca Bölüm 5)

# Bir hissenin modele alınması için eğitim döneminde en az bu kadar gün olmalı.
# (ASTOR gibi yakın tarihte halka arz olanlar burada elenebilir -> "ayrıca değerlendirilecek")
# Test döneminin son günü. Verilirse bu tarihten SONRAKİ hedefler "ileri" bölümüne düşer
# (ileri test: final değerlendirmeden sonra gelen, hiçbir modelin görmediği günler).
TEST_SON = None

MIN_EGITIM_GUNU = 250       # ~1 işlem yılı

# ---------------------------------------------------------------------------
# 3) Hedef (target) tipi
# ---------------------------------------------------------------------------
# "fiyat"  : model, ölçeklenmiş bir sonraki günün kapanışını tahmin eder (proposal'daki hâli)
# "getiri" : model log-getiri log(C_t+1 / C_t) tahmin eder, fiyat sonradan geri hesaplanır
# İkisi de sonunda TL cinsinden kapanış fiyatı verir; metrikler hep TL üzerinden hesaplanır.
# İlk deneyde "fiyat" ile başlıyoruz; README'deki "karşılaşılan problemler" kısmına bak.
HEDEF_TIPI = "fiyat"

# Tahmin ufku: kaç işlem günü sonrasını tahmin ediyoruz?
# 1 = yarın, 5 = bir hafta sonra, 21 = yaklaşık bir ay sonra
UFUK = 1

# Girdi tipi
# "fiyat"  : OHLC fiyat seviyesinde, hacim log alınmış (ara rapordaki hâli)
# "indikator": teknik göstergeler (hocanın önerisi). preprocessing.ozellik_matrisi'ne bak.
# "goreli" : her günün OHLC'si bir önceki günün kapanışına göre log oran,
#            hacim de son 20 günün ortalamasına göre log oran. Fiyat seviyesinden
#            bağımsız olduğu için enflasyonla yükselen fiyatlarda kayma yaşamaz.
OZELLIK_TIPI = "fiyat"
HACIM_ORTALAMA_GUN = 20

# Hangi özellik sütunları kullanılsın (ablation için).
# "fiyat"/"goreli" için sıra: Open, High, Low, Close, Volume
# Örnek: [0, 1, 2, 3] = hacimsiz, [3] = sadece kapanış
KULLANILAN_OZELLIKLER = None   # None = hepsi

# Piyasa bilgisi (iyileştirme denemesi): hisseye ek olarak dolar/TL ve BIST 100 endeksinin
# günlük log değişimi girdi olarak eklenebilir. Önce: py data_download.py --piyasa
PIYASA_SEMBOLLERI = {"USDTRY": "USDTRY=X", "XU100": "XU100.IS"}
PIYASA_OZELLIKLERI = []          # ör. ["USDTRY"], ["XU100"], ["USDTRY", "XU100"]

# Kayıp fonksiyonu: "mse" ya da "huber" (uç değerlere, ör. taban/tavan günlerine daha az duyarlı)
KAYIP = "mse"

# ---------------------------------------------------------------------------
# 4) Model ve eğitim hiperparametreleri (ilk/başlangıç değerleri)
# ---------------------------------------------------------------------------
PENCERE_UZUNLUGU = 30       # modele kaç günlük geçmiş verildiği (deney faktörü #2)
GIZLI_BOYUT = 64            # LSTM/GRU hidden size
KATMAN_SAYISI = 2
DROPOUT = 0.2               # deney faktörü #3
OGRENME_ORANI = 1e-3        # deney faktörü #1
BATCH_BOYUTU = 128
MAKS_EPOCH = 100
ERKEN_DURDURMA_SABRI = 10   # val loss 10 epoch iyileşmezse dur
SEED = 42
