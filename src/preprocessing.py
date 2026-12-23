"""
preprocessing.py — Ham CSV'lerden modelin yiyeceği (X, y) pencerelerini üretir.

Akış (proposal Bölüm 05):
  1) CSV'leri oku
  2) Tüm hisseler için ORTAK kronolojik tarih sınırlarını bul (train / val / test)
  3) Her hisse için ölçekleme parametrelerini SADECE eğitim döneminden öğren
  4) Her hisse için ayrı ayrı kayan pencereler oluştur
  5) Tüm hisselerin pencerelerini birleştir -> ortak model bunlarla eğitilecek

Bu dosya bilerek PyTorch kullanmaz; sadece numpy/pandas. Böylece veri tarafını
modelden bağımsız test edebiliriz. Tensor'a çevirme işi train.py'de.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import config


# ---------------------------------------------------------------------------
# 1) Okuma
# ---------------------------------------------------------------------------
def verileri_yukle() -> dict[str, pd.DataFrame]:
    """data/raw/ içindeki her hisse CSV'sini {hisse: DataFrame} olarak döndürür."""
    veriler = {}
    for hisse in config.HISSELER:
        yol = config.HAM_VERI_DIZINI / f"{hisse}.csv"
        if yol.exists():
            veriler[hisse] = pd.read_csv(yol, index_col="Date", parse_dates=True)
    if not veriler:
        raise FileNotFoundError("data/raw/ boş. Önce: python src/data_download.py")
    return veriler


# ---------------------------------------------------------------------------
# 2) Ortak tarih sınırları
# ---------------------------------------------------------------------------
def tarih_sinirlari(veriler: dict[str, pd.DataFrame]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Tüm hisselerin işlem günlerini birleştirip %70 / %15 / %15 noktalarını bulur.

    NEDEN rastgele değil kronolojik? Zaman serisinde rastgele bölersek model
    "gelecekteki" günleri eğitimde görmüş olur -> sızıntı (data leakage), sonuçlar
    gerçekte olduğundan iyi çıkar.
    NEDEN ortak tarih? Her hissenin test dönemi aynı olsun ki hisseleri ve
    modelleri adil karşılaştırabilelim (ör. hepsi aynı piyasa çalkantısını yaşasın).
    """
    tum_tarihler = np.sort(pd.DatetimeIndex(
        np.unique(np.concatenate([df.index.values for df in veriler.values()]))
    ))
    n = len(tum_tarihler)
    egitim_son = pd.Timestamp(tum_tarihler[int(n * config.EGITIM_ORANI) - 1])
    dogrulama_son = pd.Timestamp(
        tum_tarihler[int(n * (config.EGITIM_ORANI + config.DOGRULAMA_ORANI)) - 1]
    )
    return egitim_son, dogrulama_son


# ---------------------------------------------------------------------------
# 3) Özellik hazırlama + ölçekleme
# ---------------------------------------------------------------------------
def ozellik_matrisi(df: pd.DataFrame) -> np.ndarray:
    """
    OHLCV -> (gün, 5) matris. İki seçenek var (config.OZELLIK_TIPI):

    "fiyat":  OHLC olduğu gibi, hacim log1p ile sıkıştırılmış.
              Sorun: fiyat enflasyonla yükseldikçe değerler eğitimde görülmemiş
              seviyelere çıkıyor (dağılım kayması).
    "goreli": Fiyat seviyesinden bağımsız özellikler:
              log(Açılış / dünkü Kapanış), log(Yüksek / dünkü Kapanış),
              log(Düşük / dünkü Kapanış), log(Kapanış / dünkü Kapanış)
              ve log(Hacim / son 20 günün ortalama hacmi).
              İlk günlerde "dün" ve "son 20 gün" olmadığı için NaN çıkar;
              bu satırlar hisse_pencereleri içinde atılır.
    """
    if config.OZELLIK_TIPI == "fiyat":
        X = df[config.OZELLIKLER].to_numpy(dtype=np.float64).copy()
        X[:, 4] = np.log1p(X[:, 4])
        return X
    if config.OZELLIK_TIPI == "goreli":
        dunku = df["Close"].shift(1)
        hacim_ort = df["Volume"].shift(1).rolling(config.HACIM_ORTALAMA_GUN).mean()
        X = np.column_stack([
            np.log(df["Open"] / dunku),
            np.log(df["High"] / dunku),
            np.log(df["Low"] / dunku),
            np.log(df["Close"] / dunku),
            np.log(df["Volume"] / hacim_ort),
        ])
        return X
    if config.OZELLIK_TIPI == "indikator":
        return indikator_matrisi(df)
    raise ValueError(f"Bilinmeyen OZELLIK_TIPI: {config.OZELLIK_TIPI}")


INDIKATOR_ADLARI = ["getiri_1g", "getiri_5g", "getiri_21g", "RSI_14", "MACD_hist",
                    "kapanis/SMA20", "kapanis/SMA50", "oynaklik_20g", "hacim_orani_20g"]


def indikator_matrisi(df: pd.DataFrame) -> np.ndarray:
    """
    Hocanın önerisi: teknik göstergeler + günlük/haftalık/aylık değişim.
    Hepsi SADECE geçmiş veriyle hesaplanır (o güne kadarki veriler), sızıntı yok.
    Hepsi fiyat seviyesinden bağımsızdır (oran ya da yüzde), enflasyondan etkilenmez.

      getiri_1g / 5g / 21g : son 1 gün, 1 hafta (5 işlem günü), 1 ay (21 işlem günü)
                             içindeki log değişim
      RSI_14     : Göreceli Güç Endeksi, 0-1 arası. Son 14 günde yükselişler mi düşüşler
                   mi ağır basmış? 0.7 üstü "aşırı alım", 0.3 altı "aşırı satım" sayılır.
      MACD_hist  : Kısa (12 gün) ve uzun (26 gün) üssel ortalamalar arasındaki farkın,
                   kendi 9 günlük ortalamasından sapması; fiyata bölünerek ölçeklenir.
                   Trendin hızlanıp yavaşladığını gösterir.
      kapanis/SMA20, /SMA50 : Fiyat son 20 / 50 günün ortalamasının yüzde kaç üstünde?
      oynaklik_20g : Son 20 günlük getirilerin standart sapması (risk/dalgalanma)
      hacim_orani_20g : Bugünkü hacim, son 20 günün ortalamasının kaç katı (log)
    """
    c = df["Close"]
    g1 = np.log(c / c.shift(1))
    delta = c.diff()
    kazanc = delta.clip(lower=0).rolling(14).mean()
    kayip = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = kazanc / (kazanc + kayip + 1e-12)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_hist = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    hacim_ort = df["Volume"].shift(1).rolling(20).mean()
    X = np.column_stack([
        g1,
        np.log(c / c.shift(5)),
        np.log(c / c.shift(21)),
        rsi,
        macd_hist,
        np.log(c / c.rolling(20).mean()),
        np.log(c / c.rolling(50).mean()),
        g1.rolling(20).std(),
        np.log(df["Volume"] / hacim_ort),
    ])
    # İlk 50 gün (SMA50 ve 26 günlük EMA'nın oturması için) güvenilmez -> NaN yap, atılsın
    X[:50] = np.nan
    return X


_PIYASA_ONBELLEK = {}


def piyasa_matrisi(tarihler: pd.DatetimeIndex) -> np.ndarray:
    """
    config.PIYASA_OZELLIKLERI'ndeki her seri (ör. dolar/TL, BIST 100) için, hissenin
    işlem günlerine hizalanmış günlük log değişim sütunu döndürür.
    Hizalama: her hisse günü için o güne kadarki SON bilinen değer alınır (ffill),
    yani gelecekten bilgi sızmaz. Değişim = bugünkü değer / hissenin önceki işlem
    günündeki değer.
    """
    sutunlar = []
    for ad in config.PIYASA_OZELLIKLERI:
        if ad not in _PIYASA_ONBELLEK:
            yol = config.PIYASA_VERI_DIZINI / f"{ad}.csv"
            if not yol.exists():
                raise FileNotFoundError(f"{yol} yok. Önce: py data_download.py --piyasa")
            _PIYASA_ONBELLEK[ad] = pd.read_csv(yol, index_col="Date", parse_dates=True)["Close"]
        seri = _PIYASA_ONBELLEK[ad]
        hizali = seri.reindex(seri.index.union(tarihler)).ffill().reindex(tarihler)
        sutunlar.append(np.log(hizali / hizali.shift(1)).to_numpy())
    return np.column_stack(sutunlar) if sutunlar else np.empty((len(tarihler), 0))


def hedef_dizisi(kapanis: np.ndarray, tarihler=None) -> np.ndarray:
    """
    Her gün t için "ham hedef" değeri (h = config.UFUK gün sonrasına ait).
    Son h gün için hedef yok (NaN).
      fiyat         -> C[t+h]
      getiri        -> log(C[t+h] / C[t])
      goreli_getiri -> log(C[t+h] / C[t]) - log(XU100[t+h] / XU100[t])
                       = hissenin BIST 100'e göre fazla (ya da eksik) getirisi.
                       Piyasanın genel yükseliş/düşüşü hedeften çıkar.
    """
    h = config.UFUK
    hedef = np.full_like(kapanis, np.nan)
    if config.HEDEF_TIPI == "fiyat":
        hedef[:-h] = kapanis[h:]
    elif config.HEDEF_TIPI == "getiri":
        hedef[:-h] = np.log(kapanis[h:] / kapanis[:-h])
    elif config.HEDEF_TIPI == "goreli_getiri":
        yol = config.PIYASA_VERI_DIZINI / "XU100.csv"
        xu = pd.read_csv(yol, index_col="Date", parse_dates=True)["Close"]
        xu = xu.reindex(xu.index.union(tarihler)).ffill().reindex(tarihler).to_numpy()
        hedef[:-h] = np.log(kapanis[h:] / kapanis[:-h]) - np.log(xu[h:] / xu[:-h])
    else:
        raise ValueError(f"Bilinmeyen HEDEF_TIPI: {config.HEDEF_TIPI}")
    return hedef


def hedeften_fiyata(y_olcekli, son_kapanis, olcek: dict) -> np.ndarray:
    """
    Modelin ölçekli çıktısını TL cinsinden kapanış fiyatına geri çevirir.
    Metrikleri (MAE, RMSE...) TL üzerinden hesaplamak için gerekli; aksi halde
    ölçekli değerlerde hata küçük görünür ama anlamsız olur.
    """
    y_ham = np.asarray(y_olcekli) * olcek["y_std"] + olcek["y_ort"]
    if config.HEDEF_TIPI == "goreli_getiri":
        raise ValueError("goreli_getiri hedefi fiyata çevrilemez (yarınki endeks bilinmiyor); "
                         "goreli.py kendi ölçüleriyle değerlendirir.")
    if config.HEDEF_TIPI == "fiyat":
        return y_ham
    return np.asarray(son_kapanis) * np.exp(y_ham)


# ---------------------------------------------------------------------------
# 4) Tek hisse için pencereler
# ---------------------------------------------------------------------------
def hisse_pencereleri(df, egitim_son, dogrulama_son, pencere):
    """
    Tek hisse için tüm pencereleri üretir.

    Pencere mantığı (pencere=3 örneği):
        girdi = [gün t-2, gün t-1, gün t]  ->  hedef = gün t+1'in kapanışı
    Bir örnek hangi bölüme (train/val/test) ait? -> HEDEF gününün tarihine göre.
    Böylece val'in ilk örnekleri girdi olarak train'in son günlerini görebilir;
    bu sızıntı değildir, çünkü gerçek hayatta da tahmin anında geçmiş bilinir.
    Önemli olan: hiçbir eğitim örneğinin hedefi val/test döneminde değil.
    """
    X_ham = ozellik_matrisi(df)
    if config.KULLANILAN_OZELLIKLER is not None:
        X_ham = X_ham[:, config.KULLANILAN_OZELLIKLER]
    if config.PIYASA_OZELLIKLERI:                       # dolar/TL, BIST 100 vb.
        X_ham = np.column_stack([X_ham, piyasa_matrisi(df.index)])
    # "goreli" özelliklerde ilk günler NaN olur (dün / 20 günlük ortalama yok) -> at
    gecerli_satir = np.isfinite(X_ham).all(axis=1)
    ilk = int(np.argmax(gecerli_satir))
    df, X_ham = df.iloc[ilk:], X_ham[ilk:]
    tarihler = df.index
    kapanis = df["Close"].to_numpy(dtype=np.float64)
    y_ham = hedef_dizisi(kapanis, tarihler)

    # --- Ölçekleme parametreleri: SADECE eğitim dönemindeki satırlardan ---
    # NEDEN? Tüm veriden ortalama/std alırsak test döneminin bilgisi (ör. fiyatların
    # sonradan ne kadar yükseldiği) eğitime sızar.
    # NEDEN hisse bazında? THYAO ~300 TL, YKBNK ~30 TL; tek ölçek kullansak ucuz
    # hisseler hep sıfıra yakın kalır, ortak model onları "görmez".
    egitim_maske = tarihler <= egitim_son
    h = config.UFUK
    hedef_egitim_maske = np.zeros(len(tarihler), dtype=bool)
    hedef_egitim_maske[:-h] = tarihler[h:] <= egitim_son   # hedefi de train'de olan satırlar

    x_ort = X_ham[egitim_maske].mean(axis=0)
    x_std = X_ham[egitim_maske].std(axis=0) + 1e-8          # 0'a bölmeyi önle
    y_ort = np.nanmean(y_ham[hedef_egitim_maske])
    y_std = np.nanstd(y_ham[hedef_egitim_maske]) + 1e-8
    olcek = {"x_ort": x_ort, "x_std": x_std, "y_ort": y_ort, "y_std": y_std}

    X = (X_ham - x_ort) / x_std                              # z-score (standartlaştırma)
    y = (y_ham - y_ort) / y_std

    # --- Kayan pencereler ---
    # sliding_window_view(X, pencere, axis=0) -> (gün-pencere+1, 5, pencere)
    # transpose ile (örnek, pencere, özellik) yapıyoruz: LSTM bu şekli bekler.
    pencereler = sliding_window_view(X, pencere, axis=0).transpose(0, 2, 1)
    son_gun = np.arange(pencere - 1, len(df))               # her pencerenin son günü (t)

    # Son pencerenin hedefi (t+1) henüz yok -> at (bu pencere ileride inference'ta kullanılacak)
    gecerli = son_gun < len(df) - h
    pencereler, son_gun = pencereler[gecerli], son_gun[gecerli]
    hedef_gun = son_gun + h
    hedef_tarih = tarihler[hedef_gun]

    bolum = np.where(hedef_tarih <= egitim_son, "train",
             np.where(hedef_tarih <= dogrulama_son, "val", "test"))
    if config.TEST_SON is not None:                      # ileri test dönemi
        bolum = np.where((bolum == "test") & (hedef_tarih > pd.Timestamp(config.TEST_SON)),
                         "ileri", bolum)

    return {
        "X": pencereler.astype(np.float32),
        "y": y[son_gun].astype(np.float32),
        "son_kapanis": kapanis[son_gun],        # baseline + getiri->fiyat dönüşümü için
        "gercek_kapanis": kapanis[hedef_gun],   # TL cinsinden gerçek değer
        "tarih": np.asarray(hedef_tarih),
        "bolum": bolum,
        "egitim_gun_sayisi": int(egitim_maske.sum()),
        # Hedefi henüz bilinmeyen EN SON pencere (son 'pencere' gün) -> inference.py kullanır
        "son_pencere": X[-pencere:].astype(np.float32) if len(X) >= pencere else None,
        "son_tarih": tarihler[-1],
        "son_gun_kapanis": float(kapanis[-1]),
    }, olcek


# ---------------------------------------------------------------------------
# 5) Tüm hisseleri birleştir
# ---------------------------------------------------------------------------
def veri_seti_olustur(pencere: int = config.PENCERE_UZUNLUGU, verbose: bool = True,
                      sinirlar: tuple | None = None):
    """
    Dönüş:
      bolumler: {"train": {...}, "val": {...}, "test": {...}}
                her biri X, y, hisse, son_kapanis, gercek_kapanis, tarih dizileri içerir
      olcekler: {hisse: ölçek parametreleri}  -> tahmini TL'ye çevirmek için
      bilgi:    tarih sınırları, elenen hisseler (rapor için), her hissenin son penceresi
    sinirlar: (egitim_son, dogrulama_son) verilirse onlar kullanılır. inference.py,
              güncel veri indirildiğinde modelin EĞİTİLDİĞİ sınırları korumak için verir.
    """
    veriler = verileri_yukle()
    if sinirlar is None:
        egitim_son, dogrulama_son = tarih_sinirlari(veriler)
    else:
        egitim_son, dogrulama_son = (pd.Timestamp(t) for t in sinirlar)

    parcalar = {b: [] for b in ("train", "val", "test", "ileri")}
    olcekler, elenenler, son_pencereler = {}, {}, {}

    for hisse, df in veriler.items():
        if (df.index <= egitim_son).sum() < config.MIN_EGITIM_GUNU:
            # Eğitimde yeterli geçmişi yok: ölçek parametreleri güvenilmez olur.
            elenenler[hisse] = int((df.index <= egitim_son).sum())
            continue
        p, olcek = hisse_pencereleri(df, egitim_son, dogrulama_son, pencere)
        olcekler[hisse] = olcek
        if p["son_pencere"] is not None:
            son_pencereler[hisse] = {"X": p["son_pencere"], "tarih": p["son_tarih"],
                                     "kapanis": p["son_gun_kapanis"]}
        for b in parcalar:
            m = p["bolum"] == b
            parcalar[b].append({
                "X": p["X"][m], "y": p["y"][m],
                "hisse": np.full(m.sum(), hisse),
                "son_kapanis": p["son_kapanis"][m],
                "gercek_kapanis": p["gercek_kapanis"][m],
                "tarih": p["tarih"][m],
            })

    # Her bölüm için hisse parçalarını alt alta ekle (np.concatenate)
    bolumler = {
        b: {k: np.concatenate([parca[k] for parca in liste]) for k in liste[0]}
        for b, liste in parcalar.items()
    }
    bilgi = {"egitim_son": egitim_son, "dogrulama_son": dogrulama_son, "elenenler": elenenler,
             "son_pencereler": son_pencereler}

    if verbose:
        print(f"Train ≤ {egitim_son.date()} < Val ≤ {dogrulama_son.date()} < Test")
        if elenenler:
            print(f"Yetersiz geçmiş nedeniyle elenen: {elenenler} (eğitim günü)")
        for b, d in bolumler.items():
            print(f"  {b:5s}: X={d['X'].shape}  ({len(np.unique(d['hisse']))} hisse)")
    return bolumler, olcekler, bilgi


if __name__ == "__main__":
    veri_seti_olustur()
