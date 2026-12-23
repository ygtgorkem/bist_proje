"""
ek_analiz.py — TEST SONRASI ek analiz (post-hoc).

ÖNEMLİ: Bu analizler test sonuçları görüldükten SONRA yapıldı. Bu yüzden resmi sonuç
final.py'nin test sonucudur; buradaki test sayıları "ek analiz" olarak raporlanır.
Hiçbir modelin görmediği tek veri, test döneminden sonra gelen İLERİ TEST dönemidir
(12 Kasım - 4 Aralık 2026; önce: py inference.py --guncelle).

Çalıştırma:  py ek_analiz.py      (ilk sefer ~5 dk: 6 model yeniden eğitilir)

Yaptıkları:
  1) Yeniden eğitim: ayarlar aynı, ama model EĞİTİM + DOĞRULAMA verisiyle eğitilir
     (Şubat 2026'ya kadar). Epoch sayısı = doğrulamadaki en iyi epoch'ların ortalaması.
  2) Temkinli tahmin (küçültme): tahmin edilen değişim alfa ile çarpılır (0 = persistence,
     1 = modelin kendisi). Alfa, DOĞRULAMA setinde seçilir.
  3) Hepsi test ve ileri test döneminde, iki baseline ile karşılaştırılır.
Çıktı: results/ek_analiz/sonuclar.csv
"""
import json

import numpy as np
import pandas as pd

import config
import preprocessing
from deneyler import DENEYLER, REFERANS
from evaluate import (drift_tahmini, hisse_bazli_tablo, metrikler, model_tahmini,
                      persistence_tahmini, yon_dogrulugu)
from final import yon_anlamliligi
from preprocessing import veri_seti_olustur
from train import egit, model_yukle

SEEDLER = [42, 43, 44]
AILELER = {"sadece_kapanis": "LSTM: sadece kapanış", "kapanis_endeks": "LSTM: kapanış + BIST 100"}
CIKTI = config.SONUC_DIZINI / "ek_analiz"
TEST_SON = "2026-11-11"          # final.py'nin test döneminin son günü
HAM, PIYASA = config.HAM_VERI_DIZINI, config.PIYASA_VERI_DIZINI
GUNCEL = config.KOK_DIZIN / "data" / "guncel"

with open(config.SONUC_DIZINI / "deney_kapanis_endeks_s42_ozet.json", encoding="utf-8") as f:
    _oz = json.load(f)
ORJ_SINIRLAR = (_oz["egitim_son"], _oz["dogrulama_son"])


def veri_ortami(guncel: bool):
    """Eğitim verisi (data/raw) ya da güncel veri (data/guncel) arasında geçiş yapar."""
    config.HAM_VERI_DIZINI = GUNCEL / "raw" if guncel else HAM
    config.PIYASA_VERI_DIZINI = GUNCEL / "piyasa" if guncel else PIYASA
    config.TEST_SON = TEST_SON if guncel else None
    preprocessing._PIYASA_ONBELLEK.clear()


# ---------------------------------------------------------------------------
# 1) Yeniden eğitim
# ---------------------------------------------------------------------------
def yeniden_egit():
    detay = pd.read_csv(config.SONUC_DIZINI / "deneyler_detay.csv")
    ayarlar = {ad: {**REFERANS, **degisen} for ad, _, degisen in DENEYLER}
    veri_ortami(guncel=False)
    for ad in AILELER:
        ayar = ayarlar[ad]
        epoch = max(1, int(round(detay.loc[detay.deney == ad, "en_iyi_epoch"].mean())))
        for s in SEEDLER:
            etiket = f"yeniden_{ad}_s{s}"
            if (config.MODEL_DIZINI / f"{etiket}.pt").exists():
                continue
            print(f"Yeniden eğitim: {ad} seed={s} ({epoch} epoch, eğitim+doğrulama verisi)...", flush=True)
            egit(ayar["model"], ayar["lr"], ayar["dropout"], ayar["pencere"], etiket,
                 hedef="getiri", ozellik=ayar["ozellik"], seed=s, katman=ayar["katman"],
                 ozellik_secimi=ayar["ozellik_secimi"], ozellik_secimi_ver=True, ufuk=ayar["ufuk"],
                 piyasa=ayar["piyasa"], kayip=ayar["kayip"], sessiz=True, sabit_epoch=epoch,
                 sinirlar=(ORJ_SINIRLAR[1], ORJ_SINIRLAR[1]))


# ---------------------------------------------------------------------------
# 2) Tahminler
# ---------------------------------------------------------------------------
def ensemble(onek, ad, bolum, guncel):
    """onek='deney' (orijinal) ya da 'yeniden'. (veri, ortalama TL tahmini) döndürür."""
    veri_ortami(guncel)
    modeller = []
    for s in SEEDLER:
        model, ayar = model_yukle(f"{onek}_{ad}_s{s}")
        modeller.append(model)
    sinir = tuple(ayar.get("sinirlar", ORJ_SINIRLAR))   # model hangi sınırlarla ölçeklendiyse
    bolumler, olcekler, _ = veri_seti_olustur(ayar["pencere"], verbose=False, sinirlar=sinir)
    veri = bolumler[bolum]
    return veri, np.mean([model_tahmini(m, veri, olcekler) for m in modeller], axis=0)


def kucult(veri, tahmin, alfa):
    """Tahmin edilen log değişimi alfa ile çarpar: 0 -> persistence, 1 -> model."""
    return veri["son_kapanis"] * np.exp(alfa * np.log(tahmin / veri["son_kapanis"]))


def alfa_sec(ad):
    """Doğrulama setinde RMSE'yi en küçük yapan alfa (orijinal modellerle)."""
    veri, t = ensemble("deney", ad, "val", guncel=False)
    izgara = np.round(np.arange(0, 1.01, 0.1), 1)
    rmse = [metrikler(veri["gercek_kapanis"], kucult(veri, t, a))["RMSE"] for a in izgara]
    return float(izgara[int(np.argmin(rmse))])


# ---------------------------------------------------------------------------
def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    yeniden_egit()

    alfalar = {ad: alfa_sec(ad) for ad in AILELER}
    print("\nDoğrulamada seçilen küçültme katsayıları (alfa):", alfalar)

    donemler = [("test", False, "test (Şub-Kas 2026, ek analiz)")]
    if (GUNCEL / "raw").exists():
        donemler.append(("ileri", True, "İLERİ TEST (12 Kas-4 Ara 2026, hiç görülmemiş)"))
    else:
        print("[UYARI] data/guncel yok, ileri test atlandı. Önce: py inference.py --guncelle")

    satirlar = []
    for bolum, guncel, baslik in donemler:
        sonuclar, veri0 = {}, None
        for ad, isim in AILELER.items():
            for onek, etiket in [("deney", "orijinal"), ("yeniden", "yeniden eğitilmiş")]:
                veri, t = ensemble(onek, ad, bolum, guncel)
                if veri0 is None:
                    veri0 = veri
                assert np.array_equal(veri["tarih"], veri0["tarih"]) and np.array_equal(veri["hisse"], veri0["hisse"])
                sonuclar[f"{isim} ({etiket})"] = t
                sonuclar[f"{isim} ({etiket}, alfa={alfalar[ad]})"] = kucult(veri, t, alfalar[ad])
        veri_ortami(guncel)
        veri = veri0
        drift = drift_tahmini(veri, pd.Timestamp(ORJ_SINIRLAR[0]))
        drift_yon = yon_dogrulugu(veri, drift)
        base = hisse_bazli_tablo(veri, persistence_tahmini(veri))
        drift_rmse = hisse_bazli_tablo(veri, drift)["RMSE"]["GENEL"]
        adaylar = {"Persistence (yarın = bugün)": persistence_tahmini(veri), "Drift": drift, **sonuclar}

        print(f"\n=== {baslik} | {len(veri['y'])} tahmin, {len(np.unique(veri['tarih']))} gün ===")
        for isim, t in adaylar.items():
            tab = hisse_bazli_tablo(veri, t)
            oran = tab["RMSE"] / base["RMSE"]
            yon = np.nan if isim.startswith("Persistence") else yon_dogrulugu(veri, t)
            p = np.nan if np.isnan(yon) or isim == "Drift" else yon_anlamliligi(veri, t, drift_yon)[1]
            satirlar.append({"donem": bolum, "yontem": isim, "RMSE_orani": oran["GENEL"],
                             "model/drift": tab["RMSE"]["GENEL"] / drift_rmse,
                             "gecen_hisse": int((oran.drop("GENEL") < 1).sum()),
                             "MAPE_%": tab.loc["GENEL", "MAPE_%"], "yon_%": yon, "p_deger": p})
            r = satirlar[-1]
            ek = "" if np.isnan(yon) else f" | yön %{yon:.1f}" + ("" if np.isnan(p) else f" (p={p:.3f})")
            print(f"{isim:52s} oran {r['RMSE_orani']:.4f} | model/drift {r['model/drift']:.4f} | "
                  f"geçen {r['gecen_hisse']}/20 | MAPE %{r['MAPE_%']:.2f}{ek}")
    veri_ortami(guncel=False)
    pd.DataFrame(satirlar).to_csv(CIKTI / "sonuclar.csv", index=False)
    print(f"\nKaydedildi: {CIKTI / 'sonuclar.csv'}")
    print("Not: İleri test çok kısa (yaklaşık 17 gün); sonuçlar gösterge niteliğindedir.")


if __name__ == "__main__":
    main()
