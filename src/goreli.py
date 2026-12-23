"""
goreli.py — Göreli getiri deneyi: "Hisse yarın BIST 100'den iyi mi gidecek?"

Çalıştırma:  py goreli.py      (~5 dk; modeller bir kez eğitilir, sonra atlanır)

Neden? Fiyat/getiri tahmininde model, piyasanın genel yükselişini öğrendi ve piyasa
düşüşe geçince (test dönemi) başarısız oldu. Göreli getiride piyasanın genel hareketi
hedeften çıkarılır: hedef = hissenin getirisi - BIST 100'ün getirisi.
Bu hedefin dağılımı dönemden döneme kaymaz (eğitim/val/test ortalaması ~0).

Değerlendirme (finansta standart ölçüler; fiyata çevrilemez çünkü yarınki endeks bilinmiyor):
  IC        : (Final raporda "sıralama skoru" olarak geçer.)
              Her gün, modelin tahmin sıralaması ile gerçek sıralama arasındaki Spearman
              korelasyonu; günlerin ortalaması. 0 = bilgi yok. Finansta ~0.02-0.05 bile anlamlı.
  IC t-ist. : IC ortalamasının istatistiksel anlamlılığı (|t| > 2 ise anlamlı sayılır).
  Yön       : "Hisse endeksi geçer mi?" sorusunu doğru bilme oranı.
  Long-short: Her gün modelin en iyi dediği 5 hisseyi al, en kötü dediği 5 hisseyi sat;
              ertesi günkü getiri farkının günlük ortalaması (%). İşlem maliyeti hariç.
Baseline'lar: "Sıfır" (hiç bilgi yok) ve "dünkü göreli getiri" (dün endeksi geçen yarın
da geçer mi? IC'si pozitifse momentum, negatifse tersine dönüş vardır).

Model seçimi DOĞRULAMA setinde yapılır; test ek analizdir; ileri test hiç görülmemiştir.
"""
import numpy as np
import pandas as pd

import config
from ek_analiz import ORJ_SINIRLAR, GUNCEL, veri_ortami
from preprocessing import veri_seti_olustur
from train import egit, model_yukle

SEEDLER = [42, 43, 44]
TEMEL = dict(model="lstm", lr=1e-3, dropout=0.2, pencere=30, katman=2)
DENEYLER_G = {
    "g_kapanis_endeks":   {"ozellik": "goreli", "ozellik_secimi": [3], "piyasa": ["XU100"]},
    "g_indikator_endeks": {"ozellik": "indikator", "ozellik_secimi": None, "piyasa": ["XU100"]},
}
CIKTI = config.SONUC_DIZINI / "goreli"


def egit_hepsi():
    veri_ortami(guncel=False)
    for ad, d in DENEYLER_G.items():
        for s in SEEDLER:
            etiket = f"{ad}_s{s}"
            if (config.MODEL_DIZINI / f"{etiket}.pt").exists():
                continue
            print(f"Eğitim: {ad} seed={s}...", flush=True)
            egit(TEMEL["model"], TEMEL["lr"], TEMEL["dropout"], TEMEL["pencere"], etiket,
                 hedef="goreli_getiri", ozellik=d["ozellik"], seed=s, katman=TEMEL["katman"],
                 ozellik_secimi=d["ozellik_secimi"], ozellik_secimi_ver=True, ufuk=1,
                 piyasa=d["piyasa"], kayip="mse", sessiz=True, sinirlar=ORJ_SINIRLAR)


def ham(y, hisseler, olcekler):
    """Ölçekli değeri gerçek göreli log getiriye çevirir (her hisse kendi ölçeğiyle)."""
    ort = np.array([olcekler[h]["y_ort"] for h in hisseler])
    std = np.array([olcekler[h]["y_std"] for h in hisseler])
    return np.asarray(y) * std + ort


def tahmin(ad, bolum, guncel):
    """(veri, gerçek göreli getiri, ensemble tahmini, olcekler) döndürür."""
    import torch
    veri_ortami(guncel)
    modeller = [model_yukle(f"{ad}_s{s}")[0] for s in SEEDLER]
    bolumler, olcekler, _ = veri_seti_olustur(TEMEL["pencere"], verbose=False, sinirlar=ORJ_SINIRLAR)
    veri = bolumler[bolum]
    with torch.no_grad():
        y = np.mean([m.eval()(torch.from_numpy(veri["X"])).numpy() for m in modeller], axis=0)
    return veri, ham(veri["y"], veri["hisse"], olcekler), ham(y, veri["hisse"], olcekler), olcekler


def olc(tarih, hisse, t, g, k=5):
    """IC, IC t-istatistiği, yön doğruluğu, long-short getiri."""
    df = pd.DataFrame({"tarih": tarih, "hisse": hisse, "t": t, "g": g})
    ic, ls, gunler = [], [], []
    for tarih, gun in df.groupby("tarih"):
        if len(gun) < 2 * k:
            continue
        # Tahmin her hisse için aynıysa (ör. "sıfır" baseline'ı) sıralama korelasyonu tanımsız
        ic.append(gun["t"].rank().corr(gun["g"].rank()) if gun["t"].nunique() > 1 else np.nan)
        sira = gun.sort_values("t")
        ls.append(sira["g"].iloc[-k:].mean() - sira["g"].iloc[:k].mean())
        gunler.append(tarih)
    ic, ls = np.array(ic, dtype=float), np.array(ls) * 100
    if not np.isfinite(ic).any():
        ic = np.zeros(1)
    m = df["g"] != 0
    return {"gun": len(ic), "IC": np.nanmean(ic),
            "IC_t": np.nanmean(ic) / (np.nanstd(ic) + 1e-12) * np.sqrt(np.isfinite(ic).sum()),
            "yon_%": float((np.sign(df.t[m]) == np.sign(df.g[m])).mean() * 100) if (df.t != 0).any() else np.nan,
            "long_short_gunluk_%": ls.mean(), "long_short_kazanan_gun_%": (ls > 0).mean() * 100,
            "long_short_toplam_%": ls.sum()}, (gunler, ls)


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    egit_hepsi()
    donemler = [("val", False, "DOĞRULAMA (model seçimi)"), ("test", False, "TEST (ek analiz)")]
    if (GUNCEL / "raw").exists():
        donemler.append(("ileri", True, "İLERİ TEST (hiç görülmemiş, ~17 gün)"))

    satirlar, egriler = [], {}
    for bolum, guncel, baslik in donemler:
        print(f"\n=== {baslik} ===")
        sonuclar = {}
        for ad in DENEYLER_G:
            veri, g, t, olcekler = tahmin(ad, bolum, guncel)
            sonuclar[ad] = t
            if ad == "g_kapanis_endeks":       # baseline'lar için aynı veri
                veri0, g0 = veri, g
                x = veri["X"][:, -1, :]          # son gün: [hisse getirisi, endeks getirisi] (ölçekli)
                xo = np.array([olcekler[h]["x_ort"] for h in veri["hisse"]])
                xs = np.array([olcekler[h]["x_std"] for h in veri["hisse"]])
                xr = x * xs + xo
                dunku_goreli = xr[:, 0] - xr[:, 1]
            else:
                assert np.array_equal(veri["tarih"], veri0["tarih"]) and np.array_equal(veri["hisse"], veri0["hisse"])
        adaylar = {"Sıfır (bilgi yok)": np.zeros_like(g0), "Dünkü göreli getiri": dunku_goreli,
                   "LSTM: kapanış + endeks": sonuclar["g_kapanis_endeks"],
                   "LSTM: indikatör + endeks": sonuclar["g_indikator_endeks"]}
        rmse0 = np.sqrt(np.mean(g0 ** 2))
        for isim, t in adaylar.items():
            o, egri = olc(veri0["tarih"], veri0["hisse"], t, g0)
            o["RMSE_orani_vs_sifir"] = np.sqrt(np.mean((t - g0) ** 2)) / rmse0
            satirlar.append({"donem": bolum, "yontem": isim, **o})
            egriler[(bolum, isim)] = egri
            if isim.startswith("Sıfır"):
                print(f"{isim:26s} (karşılaştırma noktası: IC 0, long-short 0)")
                continue
            print(f"{isim:26s} IC {o['IC']:+.4f} (t={o['IC_t']:+.2f}) | yön %{o['yon_%']:.1f} | "
                  f"long-short günlük %{o['long_short_gunluk_%']:+.3f} (kazanan gün %{o['long_short_kazanan_gun_%']:.0f}, "
                  f"toplam %{o['long_short_toplam_%']:+.1f}) | RMSE/sıfır {o['RMSE_orani_vs_sifir']:.4f}")
    veri_ortami(guncel=False)
    pd.DataFrame(satirlar).to_csv(CIKTI / "sonuclar.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4))
    for isim in ["Dünkü göreli getiri", "LSTM: kapanış + endeks", "LSTM: indikatör + endeks"]:
        tar, ls = [], []
        for bolum, _, _ in donemler:
            if (bolum, isim) in egriler:
                tar += list(egriler[(bolum, isim)][0]); ls += list(egriler[(bolum, isim)][1])
        ax.plot(pd.to_datetime(tar), np.cumsum(ls), label=isim)
    for t in [ORJ_SINIRLAR[1], "2026-11-11"]:
        ax.axvline(pd.Timestamp(t), color="gray", ls="--")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Kümülatif long-short getiri (%)")
    ax.set_title("En iyi 5 hisseyi al, en kötü 5'i sat (doğrulama | test | ileri test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "long_short.png", dpi=130)
    plt.close(fig)
    print(f"\nKaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
