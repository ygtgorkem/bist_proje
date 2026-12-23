"""
evaluate.py — Metrikler, persistence baseline ve model değerlendirmesi.

Çalıştırma:
    python src/evaluate.py --baseline            # sadece baseline (torch gerekmez)
    python src/evaluate.py --model lstm          # eğitilmiş LSTM + baseline karşılaştırma

ÖNEMLİ (hoca Bölüm 5): Geliştirme aşamasında TEST setine bakmıyoruz.
Varsayılan bölüm "val". Test yalnızca final raporda, tüm ayarlar donduktan sonra
BİR KEZ çalıştırılacak (--bolum test).
"""
import argparse

import numpy as np
import pandas as pd

import config
from preprocessing import hedeften_fiyata, veri_seti_olustur


# ---------------------------------------------------------------------------
# Metrikler (proposal Bölüm 08)
# ---------------------------------------------------------------------------
def metrikler(gercek, tahmin) -> dict:
    """
    MAE  : ortalama mutlak hata (TL)             -> yorumlaması kolay
    MSE  : hata karelerinin ortalaması (TL²)     -> büyük hataları daha çok cezalar
    RMSE : sqrt(MSE), tekrar TL biriminde
    R²   : 1 - SSE/SST. Dikkat: fiyat serisinde R² hep ~0.99 çıkar çünkü fiyat
           kendi geçmişine çok benzer; persistence bile çok yüksek R² alır.
           Bu yüzden R²'yi TEK başına başarı ölçüsü olarak sunmamalıyız.
    MAPE : yüzde hata (ekstra). Farklı fiyat seviyesindeki hisseleri
           karşılaştırmak için gerekli (THYAO'da 5 TL hata ≠ YKBNK'da 5 TL hata).
    """
    gercek, tahmin = np.asarray(gercek, float), np.asarray(tahmin, float)
    hata = gercek - tahmin
    mse = np.mean(hata ** 2)
    sst = np.sum((gercek - gercek.mean()) ** 2)
    return {
        "MAE": np.mean(np.abs(hata)),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": 1 - np.sum(hata ** 2) / sst if sst > 0 else np.nan,
        "MAPE_%": np.mean(np.abs(hata / gercek)) * 100,
    }


def yon_dogrulugu(veri: dict, tahmin) -> float:
    """
    Model fiyatın yükseleceğini/düşeceğini yüzde kaç doğru bildi?
    Fiyatın hiç değişmediği günler sayılmaz. Not: Persistence her gün "değişmez"
    dediği için bu ölçü onun için tanımsızdır; kıyas olarak "her gün yükselir"
    tahmininin başarısı (yukarı_gun_orani) kullanılır.
    """
    gercek_yon = np.sign(veri["gercek_kapanis"] - veri["son_kapanis"])
    tahmin_yon = np.sign(np.asarray(tahmin) - veri["son_kapanis"])
    m = gercek_yon != 0
    return float((gercek_yon[m] == tahmin_yon[m]).mean() * 100)


def yukari_gun_orani(veri: dict) -> float:
    """Fiyatın yükseldiği günlerin oranı (%) = 'her gün yükselir' tahmininin başarısı."""
    d = np.sign(veri["gercek_kapanis"] - veri["son_kapanis"])
    return float((d[d != 0] > 0).mean() * 100)


def hisse_bazli_tablo(veri: dict, tahmin: np.ndarray) -> pd.DataFrame:
    """Her hisse için ayrı metrik + en altta 'GENEL' satırı."""
    satirlar = {}
    for hisse in np.unique(veri["hisse"]):
        m = veri["hisse"] == hisse
        satirlar[hisse] = metrikler(veri["gercek_kapanis"][m], tahmin[m])
    satirlar["GENEL"] = metrikler(veri["gercek_kapanis"], tahmin)
    return pd.DataFrame(satirlar).T


# ---------------------------------------------------------------------------
# Baseline: persistence (proposal Bölüm 06)
# ---------------------------------------------------------------------------
def persistence_tahmini(veri: dict) -> np.ndarray:
    """
    Yarının kapanışı = bugünün kapanışı.
    Neden bu kadar basit bir baseline? Finansal fiyatlar rastgele yürüyüşe çok
    yakındır; bu yüzden bu "aptal" tahmin şaşırtıcı derecede güçlüdür. Bir derin
    öğrenme modeli bunu geçemiyorsa, gerçekte hiçbir şey öğrenmemiş demektir.
    """
    return veri["son_kapanis"].copy()


def drift_tahmini(veri: dict, egitim_son) -> np.ndarray:
    """
    İkinci baseline (drift): yarın = bugün x e^(hissenin EĞİTİM dönemindeki ortalama
    günlük log getirisi). Hiçbir şey öğrenmez, sadece "fiyat ortalamada her gün biraz
    yükselir" der. BIST'te enflasyon nedeniyle bu ortalama pozitif (~%0.24/gün).
    Bir model bunu da geçemiyorsa, sadece ortalama yükselişi öğrenmiş demektir.
    Ortalama sadece eğitim döneminden hesaplanır (sızıntı yok).
    """
    from preprocessing import verileri_yukle
    drift = {}
    for hisse, df in verileri_yukle().items():
        getiri = np.log(df["Close"] / df["Close"].shift(1))
        drift[hisse] = getiri[df.index <= egitim_son].mean()
    # Ufuk h gün ise beklenen değişim = h x günlük ortalama
    return veri["son_kapanis"] * np.exp(config.UFUK * np.array([drift[h] for h in veri["hisse"]]))


# ---------------------------------------------------------------------------
# Model tahmini
# ---------------------------------------------------------------------------
def model_tahmini(model, veri: dict, olcekler: dict, batch: int = 1024) -> np.ndarray:
    """Model çıktısını (ölçekli) hisse hisse TL fiyatına çevirir."""
    import torch

    model.eval()                       # dropout kapalı
    cihaz = next(model.parameters()).device
    ciktilar = []
    with torch.no_grad():              # gradyan hesaplama -> hız + bellek
        for i in range(0, len(veri["X"]), batch):
            xb = torch.from_numpy(veri["X"][i:i + batch]).to(cihaz)
            ciktilar.append(model(xb).cpu().numpy())
    y_olcekli = np.concatenate(ciktilar)

    fiyat = np.empty_like(y_olcekli, dtype=np.float64)
    for hisse in np.unique(veri["hisse"]):       # her hisse kendi ölçeğiyle geri çevrilir
        m = veri["hisse"] == hisse
        fiyat[m] = hedeften_fiyata(y_olcekli[m], veri["son_kapanis"][m], olcekler[hisse])
    return fiyat


def tahmin_grafigi(veri, tahminler: dict, hisse: str, dosya):
    """Bir hisse için gerçek vs tahmin çizgi grafiği."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = veri["hisse"] == hisse
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(veri["tarih"][m], veri["gercek_kapanis"][m], label="Gerçek", color="black", lw=1.5)
    for ad, t in tahminler.items():
        ax.plot(veri["tarih"][m], t[m], label=ad, lw=1, alpha=0.8)
    ax.set_title(f"{hisse} — gerçek ve tahmin edilen kapanış")
    ax.set_ylabel("TL")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dosya, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="(varsayılan; baseline her zaman hesaplanır)")
    parser.add_argument("--model", help="models/ içindeki kayıt adı (ör. lstm)")
    parser.add_argument("--bolum", default="val", choices=["train", "val", "test"])
    args = parser.parse_args()
    if args.bolum == "test":
        print("!!! TEST seti kullanılıyor — bunu sadece final değerlendirmede yapın.")

    # Model varsa, veri onun eğitildiği pencere uzunluğuyla hazırlanmalı.
    # Farklı pencerede örnek sayısı değişir -> baseline ile aynı günler karşılaştırılmaz.
    pencere, model = config.PENCERE_UZUNLUGU, None
    if args.model:
        from train import model_yukle
        model, ayarlar = model_yukle(args.model)
        pencere = ayarlar["pencere"]

    bolumler, olcekler, bilgi = veri_seti_olustur(pencere, verbose=False)
    veri = bolumler[args.bolum]
    config.SONUC_DIZINI.mkdir(parents=True, exist_ok=True)

    base = persistence_tahmini(veri)
    tablo_base = hisse_bazli_tablo(veri, base)
    tablo_base.to_csv(config.SONUC_DIZINI / f"baseline_{args.bolum}.csv")
    print(f"\n=== Persistence baseline ({args.bolum}) ===")
    print(tablo_base.round(3).to_string())

    drift = drift_tahmini(veri, bilgi["egitim_son"])
    tablo_drift = hisse_bazli_tablo(veri, drift)
    tablo_drift["RMSE_orani_vs_baseline"] = tablo_drift["RMSE"] / tablo_base["RMSE"]
    tablo_drift.to_csv(config.SONUC_DIZINI / f"drift_{args.bolum}.csv")
    print(f"\nDrift baseline: RMSE oranı {tablo_drift.loc['GENEL', 'RMSE_orani_vs_baseline']:.4f}, "
          f"yön doğruluğu %{yon_dogrulugu(veri, drift):.1f}")

    if model is not None:
        tahmin = model_tahmini(model, veri, olcekler)
        tablo = hisse_bazli_tablo(veri, tahmin)
        # Model RMSE / baseline RMSE < 1 ise model baseline'ı geçmiş demektir
        tablo["RMSE_orani_vs_baseline"] = tablo["RMSE"] / tablo_base["RMSE"]
        tablo.to_csv(config.SONUC_DIZINI / f"{args.model}_{args.bolum}.csv")
        print(f"\n=== {args.model.upper()} ({args.bolum}) ===")
        print(tablo.round(3).to_string())
        gecen = (tablo.drop("GENEL")["RMSE_orani_vs_baseline"] < 1).sum()
        print(f"\nBaseline'ı geçen hisse sayısı: {gecen}/{len(tablo) - 1}")
        print(f"Yön doğruluğu: %{yon_dogrulugu(veri, tahmin):.1f} "
              f"('her gün yükselir' tahmini: %{yukari_gun_orani(veri):.1f})")

        for hisse in np.unique(veri["hisse"])[:3]:   # örnek olarak ilk 3 hisse
            tahmin_grafigi(veri, {"Persistence": base, args.model.upper(): tahmin}, hisse,
                           config.SONUC_DIZINI / f"tahmin_{args.model}_{hisse}_{args.bolum}.png")


if __name__ == "__main__":
    main()
