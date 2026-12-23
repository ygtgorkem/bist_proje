"""
data_download.py — 20 hissenin OHLCV verisini Yahoo Finance'ten indirir ve
data/raw/<HISSE>.csv olarak kaydeder.

Çalıştırma:
    python src/data_download.py              # gerçek veri (internet + yfinance gerekir)
    python src/data_download.py --sentetik   # internetsiz deneme için sahte veri

NEDEN CSV'ye kaydediyoruz?
  - Her çalıştırmada yeniden indirmek yavaş ve Yahoo bazen hata veriyor.
  - Rapor için "hangi gün indirdim, kaç satır geldi" sabit kalmalı (tekrarlanabilirlik).
"""
import argparse
import sys
import zlib

import numpy as np
import pandas as pd

import config


def hisse_indir(hisse: str) -> pd.DataFrame:
    """Tek bir hisseyi indirir. Boş dönerse boş DataFrame döner."""
    import yfinance as yf  # sadece burada lazım; sentetik modda yüklü olmasa da çalışsın

    # auto_adjust=True -> fiyatlar bölünme (bedelsiz sermaye artırımı) ve temettüye göre
    # DÜZELTİLMİŞ gelir. BIST'te bedelsizler çok sık; düzeltilmezse fiyat bir günde
    # %50 "düşmüş" gibi görünür ve model bunu gerçek bir düşüş sanır.
    df = yf.Ticker(hisse + config.YAHOO_EKI).history(
        period=config.VERI_PERIYODU, auto_adjust=True
    )
    if df.empty:
        return df
    df = df[config.OZELLIKLER].copy()
    # yfinance saat dilimli tarih döndürür (Europe/Istanbul); sadece günü tutuyoruz
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    return df


def temizle(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Veri temizliği. Her adımda kaç satır silindiğini kaydediyoruz çünkü
    hoca "tüm ön işleme adımlarını belgeleyin" diyor.
    """
    rapor = {"ham_satir": len(df)}

    df = df[~df.index.duplicated(keep="last")].sort_index()   # tekrar eden tarih
    rapor["tekrar_silinen"] = rapor["ham_satir"] - len(df)

    n = len(df)
    df = df.dropna()                                           # eksik değer
    rapor["nan_silinen"] = n - len(df)

    n = len(df)
    # Fiyatı 0/negatif olan satır hatalıdır; hacmi 0 olan gün işlem görmemiş
    # (tatil vb.) gün demektir -> tahmin edilecek gerçek bir işlem günü değil.
    gecerli = (df[["Open", "High", "Low", "Close"]] > 0).all(axis=1) & (df["Volume"] > 0)
    df = df[gecerli]
    rapor["gecersiz_silinen"] = n - len(df)

    df, rapor["bolunme_duzeltmeleri"] = bolunme_duzelt(df)

    rapor["temiz_satir"] = len(df)
    return df, rapor


def bolunme_duzelt(df: pd.DataFrame, esik: float = 0.6) -> tuple[pd.DataFrame, str]:
    """
    Yahoo'nun düzeltmeyi unuttuğu bedelsizleri bulur ve düzeltir.

    Borsa İstanbul'da günlük fiyat değişimi yaklaşık ±%10 ile sınırlı. Bu yüzden
    kapanış bir günde %40'tan fazla düşmüşse (oran < 0.6) gerçek bir düşüş değil,
    düzeltilmemiş bir bölünmedir. Örnek: CCOLA'nın %1000 bedelsizi (Ağustos 2024)
    -> 1 hisse 11 hisse oldu -> fiyat 1/11'e indi.

    Çözüm: bölünme oranını bul (ör. 11), o günden ÖNCEKİ fiyatları bu orana böl,
    hacmi bu oranla çarp. Böylece seri baştan sona tutarlı olur.
    """
    df = df.copy()
    notlar = []
    fiyat = ["Open", "High", "Low", "Close"]
    while True:
        oran_seri = df["Close"] / df["Close"].shift(1)
        supheli = oran_seri[oran_seri < esik]
        if supheli.empty:
            break
        tarih = supheli.index[0]
        bolunme = round(1 / supheli.iloc[0])     # ör. 1/0.093 ≈ 10.75 -> 11
        onceki = df.index < tarih
        df.loc[onceki, fiyat] = df.loc[onceki, fiyat] / bolunme
        df.loc[onceki, "Volume"] = df.loc[onceki, "Volume"] * bolunme
        notlar.append(f"{tarih.date()} 1:{bolunme}")
    return df, "; ".join(notlar)


def sentetik_hisse(hisse: str, gun_sayisi: int = 1250) -> pd.DataFrame:
    """
    SADECE TEST İÇİN: geometrik rastgele yürüyüşle sahte OHLCV üretir.
    Raporda bu veri KULLANILMAZ; internet/yfinance olmadan kodun akışını denemek için.
    """
    # zlib.crc32 her çalıştırmada aynı sayıyı verir (Python'un hash()'i vermez!)
    rng = np.random.default_rng(zlib.crc32(hisse.encode()))
    tarihler = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=gun_sayisi)
    getiri = rng.normal(0.0012, 0.022, gun_sayisi)             # günlük ~%0.12 drift (enflasyon)
    kapanis = rng.uniform(10, 300) * np.exp(np.cumsum(getiri))
    acilis = kapanis * np.exp(rng.normal(0, 0.008, gun_sayisi))
    yuksek = np.maximum(acilis, kapanis) * np.exp(np.abs(rng.normal(0, 0.01, gun_sayisi)))
    dusuk = np.minimum(acilis, kapanis) * np.exp(-np.abs(rng.normal(0, 0.01, gun_sayisi)))
    hacim = rng.lognormal(16, 0.5, gun_sayisi)
    df = pd.DataFrame(
        {"Open": acilis, "High": yuksek, "Low": dusuk, "Close": kapanis, "Volume": hacim},
        index=pd.DatetimeIndex(tarihler, name="Date"),
    )
    if hisse == "ASTOR":   # geç halka arz olmuş bir hisseyi taklit et (kısa geçmiş)
        df = df.iloc[-500:]
    return df


def piyasa_indir():
    """
    Dolar/TL ve BIST 100 endeksini, MEVCUT hisse verisiyle aynı tarih aralığında indirir.
    Hisse verisine dokunmaz: hisseler yeniden indirilirse tarihler kayar ve önceki
    bütün deneylerin eğitim/doğrulama sınırları değişirdi.
    """
    import yfinance as yf

    dosyalar = list(config.HAM_VERI_DIZINI.glob("*.csv"))
    if not dosyalar:
        raise FileNotFoundError("Önce hisse verisi indirilmeli: py data_download.py")
    tarihler = pd.concat([pd.read_csv(f, index_col="Date", parse_dates=True).index.to_series()
                          for f in dosyalar])
    bas, son = tarihler.min(), tarihler.max()
    config.PIYASA_VERI_DIZINI.mkdir(parents=True, exist_ok=True)

    for ad, sembol in config.PIYASA_SEMBOLLERI.items():
        df = yf.Ticker(sembol).history(start=bas - pd.Timedelta(days=10),
                                       end=son + pd.Timedelta(days=1), auto_adjust=True)
        if df.empty:
            print(f"[HATA] {ad} ({sembol}): veri gelmedi")
            continue
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df.index.name = "Date"
        seri = df["Close"]
        seri = seri[~seri.index.duplicated(keep="last")].sort_index()
        seri = seri[(seri > 0) & seri.notna()]
        seri.to_frame("Close").to_csv(config.PIYASA_VERI_DIZINI / f"{ad}.csv")
        degisim = np.log(seri / seri.shift(1)).abs().max() * 100
        print(f"{ad}: {len(seri)} gün ({seri.index.min().date()} → {seri.index.max().date()}), "
              f"en büyük günlük değişim %{degisim:.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentetik", action="store_true", help="internetsiz test verisi üret")
    parser.add_argument("--piyasa", action="store_true",
                        help="SADECE dolar/TL ve BIST 100 indir (hisselere dokunmaz)")
    args = parser.parse_args()
    if args.piyasa:
        piyasa_indir()
        return

    config.HAM_VERI_DIZINI.mkdir(parents=True, exist_ok=True)
    ozet = []
    for hisse in config.HISSELER:
        try:
            df = sentetik_hisse(hisse) if args.sentetik else hisse_indir(hisse)
        except Exception as e:  # ağ hatası vb. -> o hisseyi atla, diğerlerine devam et
            print(f"[HATA] {hisse}: {e}", file=sys.stderr)
            continue
        if df.empty:
            print(f"[UYARI] {hisse}: veri gelmedi")
            continue

        df, rapor = temizle(df)
        df.to_csv(config.HAM_VERI_DIZINI / f"{hisse}.csv")
        rapor.update(hisse=hisse, ilk_tarih=df.index.min().date(), son_tarih=df.index.max().date())
        ozet.append(rapor)
        print(f"{hisse}: {rapor['temiz_satir']} satır ({rapor['ilk_tarih']} → {rapor['son_tarih']})")
        if rapor["bolunme_duzeltmeleri"]:
            print(f"    -> bölünme düzeltildi: {rapor['bolunme_duzeltmeleri']}")

    # Rapordaki "Dataset description" tablosu doğrudan bu dosyadan çıkar
    config.SONUC_DIZINI.mkdir(parents=True, exist_ok=True)
    ozet_df = pd.DataFrame(ozet).set_index("hisse")
    ozet_df.to_csv(config.SONUC_DIZINI / "veri_ozeti.csv")
    print(f"\nToplam {len(ozet_df)} hisse, {ozet_df['temiz_satir'].sum()} satır kaydedildi.")


if __name__ == "__main__":
    main()
