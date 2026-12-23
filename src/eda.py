"""
eda.py — Keşifsel veri analizi (hoca Bölüm 5 "Dataset analysis").

Çalıştırma:  python src/eda.py
Çıktılar results/eda/ klasörüne PNG + CSV olarak yazılır, rapora doğrudan girer.

Zaman serisi için uygun görselleştirmeler:
  1) Hisse başına kayıt sayısı          -> veri yeterliliği (ASTOR kısa mı?)
  2) Normalize fiyat serileri            -> "sequence visualization"
  3) Günlük getiri histogramları         -> "histograms" (kalın kuyruk var mı?)
  4) Hisseler arası getiri korelasyonu   -> "correlation matrix" (ortak model mantıklı mı?)
  5) OHLCV özellikleri arası korelasyon  -> özellikler ne kadar tekrar eden bilgi taşıyor?
  6) Temel istatistik tablosu
"""
import matplotlib

matplotlib.use("Agg")      # ekran olmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from preprocessing import tarih_sinirlari, verileri_yukle

CIKTI = config.SONUC_DIZINI / "eda"


def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(CIKTI / ad, dpi=130)
    plt.close(fig)
    print("  kaydedildi:", ad)


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    veriler = verileri_yukle()
    egitim_son, dogrulama_son = tarih_sinirlari(veriler)

    # Tüm kapanışları tek tabloda (sütun = hisse) topla; eksik günler NaN kalır
    kapanis = pd.DataFrame({h: df["Close"] for h, df in veriler.items()})
    getiri = np.log(kapanis / kapanis.shift(1))      # günlük log-getiri

    # 1) Kayıt sayısı ----------------------------------------------------------
    sayi = pd.Series({h: len(df) for h, df in veriler.items()}).sort_values()
    fig, ax = plt.subplots(figsize=(10, 4))
    renkler = ["tab:red" if (veriler[h].index <= egitim_son).sum() < config.MIN_EGITIM_GUNU
               else "tab:blue" for h in sayi.index]
    ax.bar(sayi.index, sayi.values, color=renkler)
    ax.set_title("Hisse başına işlem günü (kırmızı = eğitim için yetersiz geçmiş)")
    ax.tick_params(axis="x", rotation=60)
    kaydet(fig, "01_kayit_sayisi.png")

    # 2) Normalize fiyat serileri ---------------------------------------------
    # Her hisseyi ilk gününe bölüyoruz (=1.0) ki farklı fiyat seviyeleri aynı grafikte görünsün.
    # Dikey çizgiler train/val/test sınırları.
    norm = kapanis / kapanis.bfill().iloc[0]
    fig, ax = plt.subplots(figsize=(12, 5))
    norm.plot(ax=ax, legend=False, lw=0.8, alpha=0.7)
    for t, etiket in [(egitim_son, "train|val"), (dogrulama_son, "val|test")]:
        ax.axvline(t, color="black", ls="--")
        ax.text(t, ax.get_ylim()[1] * 0.95, etiket, ha="right")
    ax.set_yscale("log")
    ax.set_title("Normalize kapanış fiyatları (log ölçek) ve kronolojik ayırma")
    kaydet(fig, "02_normalize_fiyatlar.png")

    # 3) Getiri histogramı -----------------------------------------------------
    # dropna: pandas 3'te stack() boş hücreleri (ASTOR'un 2023 öncesi, SASA'nın eksik
    # günleri) artık atmıyor; atmazsak ortalama/std NaN olur ve kırmızı eğri çizilmez.
    tum_getiri = getiri.stack().dropna().values
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(tum_getiri, bins=150, density=True, alpha=0.7, label="Gerçek getiriler")
    x = np.linspace(tum_getiri.min(), tum_getiri.max(), 300)
    mu, sd = tum_getiri.mean(), tum_getiri.std()
    ax.plot(x, np.exp(-(x - mu) ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi)),
            "r", label="Normal dağılım (aynı ort/std)")
    ax.set_title("Günlük log-getiri dağılımı (tüm hisseler)")
    ax.legend()
    kaydet(fig, "03_getiri_histogrami.png")

    # 4) Hisseler arası getiri korelasyonu ------------------------------------
    # Yüksek korelasyon -> hisseler ortak piyasa davranışı paylaşıyor -> tek ortak
    # modelin hepsinden öğrenmesi mantıklı (proposal'daki "ortak model" gerekçesi).
    kor = getiri.corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(kor, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(kor)), kor.columns, rotation=90)
    ax.set_yticks(range(len(kor)), kor.index)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Hisseler arası günlük getiri korelasyonu")
    kaydet(fig, "04_hisse_korelasyon.png")

    # 5) Özellik korelasyonu (OHLC neredeyse aynı bilgiyi taşır) ------------
    tum = pd.concat(veriler.values())
    ozellik = tum[config.OZELLIKLER].assign(Volume=np.log1p(tum["Volume"]))
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(ozellik.corr(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(5), config.OZELLIKLER)
    ax.set_yticks(range(5), config.OZELLIKLER)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{ozellik.corr().iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("OHLCV özellik korelasyonu")
    kaydet(fig, "05_ozellik_korelasyon.png")

    # 6) İstatistik tablosu ----------------------------------------------------
    istat = pd.DataFrame({
        "gun_sayisi": sayi,
        "ilk_tarih": {h: df.index.min().date() for h, df in veriler.items()},
        "son_kapanis_TL": kapanis.ffill().iloc[-1],
        "toplam_getiri_%": (kapanis.ffill().iloc[-1] / kapanis.bfill().iloc[0] - 1) * 100,
        "gunluk_getiri_std_%": getiri.std() * 100,
        "basiklik(kurtosis)": getiri.kurt(),   # >0 ise normalden kalın kuyruk
    }).sort_index()
    istat.to_csv(CIKTI / "istatistikler.csv")
    print(istat.round(2).to_string())


if __name__ == "__main__":
    main()
