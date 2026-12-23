"""
final.py — Dondurulmuş modellerin son değerlendirmesi.

Çalıştırma:  py final.py
Süre: birkaç dakika. Model eğitmez; deneyler.py'nin kaydettiği modelleri kullanır.

Yaptıkları:
  1) TEST seti: iki baseline + iki model (tek seferlik; model seçimi test setine
     bakılmadan, doğrulama sonuçlarına göre yapıldı)
  2) Hata analizi (test seti, final model): en iyi/en kötü 5 tahmin + hataların
     hangi günlerde yoğunlaştığı
  3) Açıklanabilirlik: Integrated Gradients (model son 30 günün hangisine,
     hisseye mi endekse mi bakıyor?) + tepki eğrisi
Çıktılar results/final/ klasörüne yazılır.
"""
import math

import numpy as np
import pandas as pd

import config
from evaluate import (drift_tahmini, hisse_bazli_tablo, metrikler, model_tahmini,
                      persistence_tahmini, tahmin_grafigi, yon_dogrulugu)
from preprocessing import veri_seti_olustur
from train import model_yukle

SEEDLER = [42, 43, 44]
# Doğrulama sonuçlarına göre, TEST SETİNE BAKILMADAN seçilen modeller
MODELLER = {
    "LSTM: sadece kapanış": "sadece_kapanis",
    "LSTM: kapanış + BIST 100 (FINAL)": "kapanis_endeks",
}
FINAL = "kapanis_endeks"
CIKTI = config.SONUC_DIZINI / "final"


# ---------------------------------------------------------------------------
# Ensemble tahmini
# ---------------------------------------------------------------------------
def ensemble_yukle(ad):
    """3 seed'in modellerini yükler. Hepsi aynı ayarlarla eğitildiği için config bir kez ayarlanır."""
    modeller, ayar = [], None
    for s in SEEDLER:
        model, ayar = model_yukle(f"deney_{ad}_s{s}")   # config'i bu modelin ayarlarına getirir
        modeller.append(model)
    return modeller, ayar


def ensemble_tahmin(ad, bolumler_adi=("val", "test")):
    """Her bölüm için (veri, 3 modelin ortalama TL tahmini) döndürür."""
    modeller, ayar = ensemble_yukle(ad)
    bolumler, olcekler, bilgi = veri_seti_olustur(ayar["pencere"], verbose=False)
    sonuc = {}
    for b in bolumler_adi:
        veri = bolumler[b]
        ort = np.mean([model_tahmini(m, veri, olcekler) for m in modeller], axis=0)
        sonuc[b] = (veri, ort)
    return sonuc, modeller, olcekler, bilgi


def yon_anlamliligi(veri, tahmin, karsi_oran):
    """Yön doğruluğu, karşılaştırılan orandan (drift'in yön doğruluğu) anlamlı derecede
    yüksek mi? Tek taraflı z-testi (binom yaklaşımı). p < 0.05 ise anlamlı."""
    d = np.sign(veri["gercek_kapanis"] - veri["son_kapanis"])
    n = int((d != 0).sum())
    p = yon_dogrulugu(veri, tahmin) / 100
    p0 = karsi_oran / 100
    z = (p - p0) / math.sqrt(p0 * (1 - p0) / n)
    p_deger = 0.5 * math.erfc(z / math.sqrt(2))
    return z, p_deger


# ---------------------------------------------------------------------------
# 1) Val + test sonuç tablosu
# ---------------------------------------------------------------------------
def sonuc_tablosu(tahminler, bilgi):
    satirlar = []
    for b in ("val", "test"):
        veri = tahminler[FINAL][b][0]
        base_tab = hisse_bazli_tablo(veri, persistence_tahmini(veri))
        drift = drift_tahmini(veri, bilgi["egitim_son"])
        drift_yon = yon_dogrulugu(veri, drift)
        drift_rmse = hisse_bazli_tablo(veri, drift)["RMSE"]
        adaylar = {"Persistence (yarın = bugün)": persistence_tahmini(veri), "Drift (ortalama yükseliş)": drift}
        adaylar.update({ad: tahminler[k][b][1] for ad, k in MODELLER.items()})
        for ad, t in adaylar.items():
            m = metrikler(veri["gercek_kapanis"], t)
            tab = hisse_bazli_tablo(veri, t)
            oran = tab["RMSE"] / base_tab["RMSE"]
            satir = {"bolum": b, "yontem": ad, **{k: m[k] for k in ["MAE", "MSE", "RMSE", "R2", "MAPE_%"]},
                     "RMSE_orani": oran["GENEL"],
                     "model/drift": tab["RMSE"]["GENEL"] / drift_rmse["GENEL"],
                     "persistence_gecen": int((oran.drop("GENEL") < 1).sum()),
                     "drift_gecen": int((tab["RMSE"] / drift_rmse).drop("GENEL").lt(1).sum())}
            if ad.startswith("Persistence"):
                satir.update({"yon_%": np.nan, "z": np.nan, "p_deger": np.nan})
            else:
                z, p = (np.nan, np.nan) if ad.startswith("Drift") else yon_anlamliligi(veri, t, drift_yon)
                satir.update({"yon_%": yon_dogrulugu(veri, t), "z": z, "p_deger": p})
            satirlar.append(satir)
    df = pd.DataFrame(satirlar)
    df.to_csv(CIKTI / "sonuc_tablosu.csv", index=False)
    print("\n=== 1) SONUÇLAR (val = model seçimi, test = son ve tek ölçüm) ===")
    for b in ("val", "test"):
        print(f"\n--- {b.upper()} ---")
        for _, r in df[df.bolum == b].iterrows():
            yon = "" if np.isnan(r["yon_%"]) else f" | yön %{r['yon_%']:.1f}"
            p = "" if np.isnan(r["p_deger"]) else f" (drift'e göre p={r['p_deger']:.3f})"
            print(f"{r['yontem']:34s} MAE {r['MAE']:.3f} TL | RMSE oranı {r['RMSE_orani']:.4f} | "
                  f"model/drift {r['model/drift']:.4f} | geçen {r['persistence_gecen']}/20{yon}{p}")
    return df


# ---------------------------------------------------------------------------
# 2) Hata analizi (test, final model)
# ---------------------------------------------------------------------------
def hata_tablosu(veri, tahmin):
    """Her test tahmini için bir satır: gerçek/tahmin değişim, hata, yön doğru mu, endeks."""
    df = pd.DataFrame({
        "hisse": veri["hisse"], "tarih": pd.to_datetime(veri["tarih"]),
        "dunku_kapanis": veri["son_kapanis"], "gercek": veri["gercek_kapanis"], "tahmin": tahmin,
    })
    df["gercek_degisim_%"] = (df["gercek"] / df["dunku_kapanis"] - 1) * 100
    df["tahmin_degisim_%"] = (df["tahmin"] / df["dunku_kapanis"] - 1) * 100
    df["mutlak_hata_%"] = (df["tahmin"] - df["gercek"]).abs() / df["gercek"] * 100
    df["yon_dogru"] = np.sign(df["gercek_degisim_%"]) == np.sign(df["tahmin_degisim_%"])
    df["taban_tavan"] = df["gercek_degisim_%"].abs() >= 9.5
    yol = config.PIYASA_VERI_DIZINI / "XU100.csv"
    if yol.exists():                                   # o gün endeks ne yaptı?
        xu = pd.read_csv(yol, index_col="Date", parse_dates=True)["Close"]
        xu_deg = (xu / xu.shift(1) - 1) * 100
        df["endeks_degisim_%"] = xu_deg.reindex(df["tarih"]).to_numpy()
    return df


def hata_analizi(df):
    kolonlar = ["hisse", "tarih", "dunku_kapanis", "gercek", "tahmin", "gercek_degisim_%",
                "tahmin_degisim_%", "mutlak_hata_%"] + (["endeks_degisim_%"] if "endeks_degisim_%" in df else [])
    # "Doğru" örnekler: yönü doğru bilinen ve fiyatın en az %1 oynadığı günlerden en küçük hatalılar
    # (fiyatın hiç değişmediği günler kolay olduğu için hariç)
    iyi = df[df["yon_dogru"] & (df["gercek_degisim_%"].abs() >= 1)].nsmallest(5, "mutlak_hata_%")
    kotu = df.nlargest(5, "mutlak_hata_%")
    iyi[kolonlar].to_csv(CIKTI / "en_iyi_5.csv", index=False)
    kotu[kolonlar].to_csv(CIKTI / "en_kotu_5.csv", index=False)

    araliklar = [0, 1, 2, 5, 9.5, 100]
    etiket = ["<%1", "%1-2", "%2-5", "%5-9.5", "taban/tavan (≥%9.5)"]
    df["gercek_buyukluk"] = pd.cut(df["gercek_degisim_%"].abs(), araliklar, labels=etiket, right=False)
    buyukluk = df.groupby("gercek_buyukluk", observed=False).agg(
        gun=("hisse", "size"), ort_mutlak_hata_yuzde=("mutlak_hata_%", "mean"),
        yon_dogrulugu_yuzde=("yon_dogru", "mean"))
    buyukluk["yon_dogrulugu_yuzde"] *= 100
    buyukluk["toplam_hatadaki_pay_yuzde"] = (df.groupby("gercek_buyukluk", observed=False)["mutlak_hata_%"].sum()
                                            / df["mutlak_hata_%"].sum() * 100)
    buyukluk.to_csv(CIKTI / "hata_buyukluge_gore.csv")

    hisse = df.groupby("hisse").agg(ort_mutlak_hata_yuzde=("mutlak_hata_%", "mean"),
                                    yon_dogrulugu_yuzde=("yon_dogru", "mean"))
    hisse["yon_dogrulugu_yuzde"] *= 100
    hisse.sort_values("ort_mutlak_hata_yuzde").to_csv(CIKTI / "hata_hisseye_gore.csv")

    ay = df.groupby(df["tarih"].dt.to_period("M")).agg(
        ort_mutlak_hata_yuzde=("mutlak_hata_%", "mean"), yon_dogrulugu_yuzde=("yon_dogru", "mean"))
    ay["yon_dogrulugu_yuzde"] *= 100
    ay.to_csv(CIKTI / "hata_aya_gore.csv")

    print("\n=== 2) HATA ANALİZİ (test seti, final model) ===")
    print("\nEn iyi 5 tahmin (yön doğru, fiyat en az %1 oynamış, en küçük hata):")
    print(iyi[kolonlar].round({k: 2 for k in kolonlar if k not in ("hisse", "tarih")}).to_string(index=False))
    print("\nEn kötü 5 tahmin (en büyük hata):")
    print(kotu[kolonlar].round({k: 2 for k in kolonlar if k not in ("hisse", "tarih")}).to_string(index=False))
    print("\nHatanın gerçek değişimin büyüklüğüne göre dağılımı:")
    print(buyukluk.round(2).to_string())
    print(f"\nTahmin edilen değişimlerin büyüklüğü: ortalama ±%{df['tahmin_degisim_%'].abs().mean():.2f} "
          f"(gerçek: ±%{df['gercek_degisim_%'].abs().mean():.2f})")
    return iyi, kotu, buyukluk


def hata_grafikleri(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(df["gercek_degisim_%"], df["tahmin_degisim_%"], s=4, alpha=0.3)
    ax[0].axhline(0, color="gray", lw=0.8)
    ax[0].axvline(0, color="gray", lw=0.8)
    ax[0].set_xlabel("Gerçek günlük değişim (%)")
    ax[0].set_ylabel("Tahmin edilen değişim (%)")
    ax[0].set_title("Tahmin ve gerçek değişim (test)")
    b = df.groupby("gercek_buyukluk", observed=False)["mutlak_hata_%"].mean()
    ax[1].bar(range(len(b)), b.values)
    ax[1].set_xticks(range(len(b)), b.index, rotation=20)
    ax[1].set_ylabel("Ortalama mutlak hata (%)")
    ax[1].set_title("Hata, fiyatın o gün ne kadar oynadığına göre")
    fig.tight_layout()
    fig.savefig(CIKTI / "hata_analizi.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3) Açıklanabilirlik: Integrated Gradients + tepki eğrisi
# ---------------------------------------------------------------------------
def integrated_gradients(model, X, adim=32, batch=512):
    """
    Integrated Gradients (Sundararajan vd., 2017).
    Referans girdi = 0, yani ölçeklenmiş verilerde "ortalama bir gün". Girdiyi
    referanstan gerçek değerine adım adım götürüp her adımda çıktının girdiye göre
    gradyanını toplar. Sonuç: her (gün, özellik) hücresinin tahmine katkısı.
    Katkıların toplamı ≈ model(X) - model(referans).
    """
    import torch

    model = model.cpu().eval()
    sonuc = []
    with torch.backends.cudnn.flags(enabled=False):
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i:i + batch])
            referans = torch.zeros_like(x)
            grad_toplam = torch.zeros_like(x)
            for k in range(1, adim + 1):
                ara = (referans + k / adim * (x - referans)).requires_grad_(True)
                cikti = model(ara).sum()
                grad_toplam += torch.autograd.grad(cikti, ara)[0]
            sonuc.append(((x - referans) * grad_toplam / adim).numpy())
    return np.concatenate(sonuc)


def aciklanabilirlik(modeller, veri, olcekler, ozellik_adlari, ornek=2000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    rng = np.random.default_rng(0)
    sec = rng.choice(len(veri["X"]), size=min(ornek, len(veri["X"])), replace=False)
    X = veri["X"][sec]

    # (a) Integrated Gradients: 3 modelin ortalaması
    ig = np.mean([np.abs(integrated_gradients(m, X)) for m in modeller], axis=0)   # (N, gün, özellik)
    onem = ig.mean(axis=0)                          # (gün, özellik)
    onem = onem / onem.sum() * 100                  # toplam %100
    pencere = onem.shape[0]
    gunler = np.arange(-pencere + 1, 1)             # -29 ... 0 (0 = bugün)
    tablo = pd.DataFrame(onem, columns=ozellik_adlari, index=gunler)
    tablo.index.name = "gun (0 = bugun)"
    tablo.to_csv(CIKTI / "ig_onem.csv")

    # (b) Tepki eğrisi: sadece BUGÜNÜN değerini değiştirip modelin yarın için ne dediğine bak
    izgara = np.linspace(-3, 3, 25)                 # ölçekli birim (standart sapma)
    tepkiler = {}
    for j, ad in enumerate(ozellik_adlari):
        ortalamalar = []
        for z in izgara:
            Xz = X.copy()
            Xz[:, -1, j] = z
            with torch.no_grad():
                y = np.mean([m(torch.from_numpy(Xz)).numpy() for m in modeller], axis=0)
            # ölçekli çıktıyı % getiriye çevir (her hisse kendi ölçeğiyle)
            h = veri["hisse"][sec]
            y_ort = np.array([olcekler[k]["y_ort"] for k in h])
            y_std = np.array([olcekler[k]["y_std"] for k in h])
            ortalamalar.append(np.mean(np.expm1(y * y_std + y_ort)) * 100)
        x_std = np.mean([olcekler[k]["x_std"][j] for k in olcekler]) * 100   # std -> yaklaşık %
        tepkiler[ad] = (izgara * x_std, np.array(ortalamalar))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for ad in ozellik_adlari:
        ax[0].plot(gunler, tablo[ad], marker="o", ms=3, label=ad)
    ax[0].set_xlabel("Gün (0 = tahminin yapıldığı gün, -29 = 29 gün önce)")
    ax[0].set_ylabel("Tahmine katkı payı (%)")
    ax[0].set_title("Integrated Gradients: model hangi günlere bakıyor?")
    ax[0].legend()
    for ad, (x, y) in tepkiler.items():
        ax[1].plot(x, y, marker="o", ms=3, label=ad)
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].axvline(0, color="gray", lw=0.8)
    ax[1].set_xlabel("Bugünkü değişim (%)")
    ax[1].set_ylabel("Modelin yarın için tahmini (%)")
    ax[1].set_title("Tepki eğrisi: bugün ne olursa model yarın ne der?")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "aciklanabilirlik.png", dpi=130)
    plt.close(fig)

    print("\n=== 3) AÇIKLANABİLİRLİK (test seti, final model) ===")
    print("Özelliklerin toplam katkı payı:", {k: f"%{v:.1f}" for k, v in tablo.sum().items()})
    son5 = tablo.loc[-4:].sum()
    print("Son 5 günün katkı payı:", {k: f"%{v:.1f}" for k, v in son5.items()},
          f"(toplam %{son5.sum():.1f})")
    for ad, (x, y) in tepkiler.items():
        print(f"Tepki ({ad}): bugün %{x[0]:.1f} -> yarın tahmini %{y[0]:+.2f} | "
              f"bugün 0 -> %{y[len(y)//2]:+.2f} | bugün %{x[-1]:+.1f} -> %{y[-1]:+.2f}")


# ---------------------------------------------------------------------------
def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    print("Modeller yükleniyor ve tahminler hesaplanıyor...")
    tahminler = {}
    for ad, k in MODELLER.items():
        sonuc, modeller, olcekler, bilgi = ensemble_tahmin(k)
        tahminler[k] = sonuc
        if k == FINAL:
            final_modeller, final_olcekler, final_bilgi = modeller, olcekler, bilgi

    sonuc_tablosu(tahminler, final_bilgi)

    veri, tahmin = tahminler[FINAL]["test"]
    df = hata_tablosu(veri, tahmin)
    hata_analizi(df)
    hata_grafikleri(df)
    df.to_csv(CIKTI / "test_tahminleri.csv", index=False)

    # Test setinde en iyi ve en kötü hisse için tahmin grafiği
    hisse_hata = df.groupby("hisse")["mutlak_hata_%"].mean()
    drift = drift_tahmini(veri, final_bilgi["egitim_son"])
    for h in [hisse_hata.idxmin(), hisse_hata.idxmax()]:
        tahmin_grafigi(veri, {"Persistence": persistence_tahmini(veri), "Drift": drift,
                              "LSTM (final)": tahmin}, h, CIKTI / f"test_tahmin_{h}.png")

    # Final modeli yeniden yükle (config'i final modelin ayarlarına getirmek için)
    final_modeller, ayar = ensemble_yukle(FINAL)
    ozellik_adlari = ["hisse getirisi"] + [{"XU100": "BIST 100 getirisi", "USDTRY": "dolar/TL getirisi"}[p]
                                           for p in ayar.get("piyasa", [])]
    aciklanabilirlik(final_modeller, veri, final_olcekler, ozellik_adlari)
    print(f"\nBütün çıktılar: {CIKTI}")


if __name__ == "__main__":
    main()
