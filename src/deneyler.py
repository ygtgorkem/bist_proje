"""
deneyler.py — Final rapor için bütün deneyleri sırayla çalıştırır.

Çalıştırma:  py deneyler.py
Süre: CPU'da yaklaşık 20-40 dakika (tamamı ilk kez çalışırken). Yarıda kesilirse tekrar çalıştır:
bitmiş deneyleri atlar, kaldığı yerden devam eder.

Ne yapıyor?
  Her deney, REFERANS modelden SADECE BİR ayarı değiştirir (kontrollü deney).
  Her deney 3 farklı seed ile tekrarlanır; sonuçların ortalaması ve standart
  sapması verilir. Böylece küçük farkların tesadüf mü gerçek mi olduğu görülür.

Hepsi doğrulama (val) setinde ölçülür. Test setine dokunulmaz.

Çıktılar:
  results/deneyler_detay.csv  -> her çalıştırma (deney x seed) ayrı satır
  results/deneyler_ozet.csv   -> her deney için ortalama ± std
"""
import numpy as np
import pandas as pd

import config
from evaluate import (drift_tahmini, hisse_bazli_tablo, model_tahmini, persistence_tahmini,
                      yon_dogrulugu, yukari_gun_orani)
from preprocessing import veri_seti_olustur
from train import egit, model_yukle

SEEDLER = [42, 43, 44]

# Referans model: ara rapordan sonra seçtiğimiz ayarlar
REFERANS = dict(model="lstm", lr=1e-3, dropout=0.2, pencere=30, katman=2,
                ozellik="goreli", ozellik_secimi=[0, 1, 2, 3, 4], ufuk=1,
                piyasa=[], kayip="mse")

# (deney adı, grup, referanstan değişen ayar)
DENEYLER = [
    ("referans",        "referans",    {}),
    # Model karşılaştırması
    ("gru",             "model",       {"model": "gru"}),
    # Kontrollü deney 1: öğrenme oranı
    ("lr_0.0001",       "ogrenme_orani", {"lr": 1e-4}),
    ("lr_0.01",         "ogrenme_orani", {"lr": 1e-2}),
    # Kontrollü deney 2: pencere uzunluğu
    ("pencere_10",      "pencere",     {"pencere": 10}),
    ("pencere_60",      "pencere",     {"pencere": 60}),
    # Kontrollü deney 3: dropout (dropout 0 aynı zamanda "dropout'suz" ablation)
    ("dropout_0.0",     "dropout",     {"dropout": 0.0}),
    ("dropout_0.5",     "dropout",     {"dropout": 0.5}),
    # Ablation: bileşenleri tek tek çıkar
    ("tek_katman",      "ablation",    {"katman": 1}),
    ("hacimsiz",        "ablation",    {"ozellik_secimi": [0, 1, 2, 3]}),
    ("sadece_kapanis",  "ablation",    {"ozellik_secimi": [3]}),
    # Hocanın önerisi 1: teknik indikatörler + günlük/haftalık/aylık değişim GİRDİ olarak
    ("indikator",       "indikator",   {"ozellik": "indikator", "ozellik_secimi": None}),
    # Hocanın önerisi 2: günlük yerine haftalık (5 gün) / aylık (21 gün) değişimi TAHMİN et
    ("kapanis_5g",      "ufuk",        {"ozellik_secimi": [3], "ufuk": 5}),
    ("kapanis_21g",     "ufuk",        {"ozellik_secimi": [3], "ufuk": 21}),
    ("indikator_5g",    "ufuk",        {"ozellik": "indikator", "ozellik_secimi": None, "ufuk": 5}),
    ("indikator_21g",   "ufuk",        {"ozellik": "indikator", "ozellik_secimi": None, "ufuk": 21}),
    # İyileştirme turu: en iyi model (sadece kapanış) üzerine tek tek eklemeler
    ("kapanis_dropout05", "iyilestirme", {"ozellik_secimi": [3], "dropout": 0.5}),
    ("kapanis_huber",     "iyilestirme", {"ozellik_secimi": [3], "kayip": "huber"}),
    ("kapanis_dolar",     "iyilestirme", {"ozellik_secimi": [3], "piyasa": ["USDTRY"]}),
    ("kapanis_endeks",    "iyilestirme", {"ozellik_secimi": [3], "piyasa": ["XU100"]}),
    ("kapanis_dolar_endeks", "iyilestirme", {"ozellik_secimi": [3], "piyasa": ["USDTRY", "XU100"]}),
]

# Ensemble (3 seed'in tahminlerinin ortalaması) hesaplanacak deneyler
ENSEMBLE_DENEYLER = ["sadece_kapanis", "kapanis_dropout05", "kapanis_huber",
                     "kapanis_dolar", "kapanis_endeks", "kapanis_dolar_endeks"]


def bir_deney(ad, ayar, seed):
    """Bir modeli eğitir, val setinde ölçer, sonuçları sözlük olarak döndürür."""
    etiket = f"deney_{ad}_s{seed}"
    ozet = egit(ayar["model"], ayar["lr"], ayar["dropout"], ayar["pencere"], etiket,
                hedef="getiri", ozellik=ayar["ozellik"], seed=seed, katman=ayar["katman"],
                ozellik_secimi=ayar["ozellik_secimi"], ozellik_secimi_ver=True,
                ufuk=ayar["ufuk"], piyasa=ayar["piyasa"], kayip=ayar["kayip"], sessiz=True)
    model, _ = model_yukle(etiket)
    bolumler, olcekler, _ = veri_seti_olustur(ayar["pencere"], verbose=False)
    veri = bolumler["val"]
    tahmin = model_tahmini(model, veri, olcekler)
    tablo = hisse_bazli_tablo(veri, tahmin)
    base = hisse_bazli_tablo(veri, persistence_tahmini(veri))
    oran = tablo["RMSE"] / base["RMSE"]
    return {
        "deney": ad, "seed": seed,
        "MAE": tablo.loc["GENEL", "MAE"], "RMSE": tablo.loc["GENEL", "RMSE"],
        "MAPE_%": tablo.loc["GENEL", "MAPE_%"],
        "RMSE_orani": oran["GENEL"],
        "gecen_hisse": int((oran.drop("GENEL") < 1).sum()),
        "yon_dogrulugu_%": yon_dogrulugu(veri, tahmin),
        "yukari_gun_%": yukari_gun_orani(veri),
        "en_iyi_epoch": ozet["en_iyi_epoch"], "toplam_epoch": ozet["toplam_epoch"],
        "sure_sn": ozet["sure_sn"],
    }


def main():
    detay_yol = config.SONUC_DIZINI / "deneyler_detay.csv"
    detay = pd.read_csv(detay_yol) if detay_yol.exists() else pd.DataFrame()
    yapilmis = set(zip(detay.get("deney", []), detay.get("seed", [])))

    toplam = len(DENEYLER) * len(SEEDLER)
    sira = 0
    for ad, grup, degisen in DENEYLER:
        ayar = {**REFERANS, **degisen}
        for seed in SEEDLER:
            sira += 1
            if (ad, seed) in yapilmis:
                print(f"[{sira}/{toplam}] {ad} seed={seed} zaten var, atlandı")
                continue
            print(f"[{sira}/{toplam}] {ad} seed={seed} çalışıyor...", flush=True)
            sonuc = bir_deney(ad, ayar, seed)
            sonuc["grup"] = grup
            detay = pd.concat([detay, pd.DataFrame([sonuc])], ignore_index=True)
            detay.to_csv(detay_yol, index=False)          # her deneyden sonra kaydet
            print(f"      RMSE oranı {sonuc['RMSE_orani']:.4f} | yön %{sonuc['yon_dogrulugu_%']:.1f} "
                  f"| {sonuc['sure_sn']:.0f} sn")

    # Her ufuk için iki baseline (model gerektirmez): persistence = 1, drift
    config.HEDEF_TIPI, config.OZELLIK_TIPI, config.KULLANILAN_OZELLIKLER = "getiri", "goreli", None
    config.PIYASA_OZELLIKLERI = []
    baz = {}
    for u in sorted({({**REFERANS, **d[2]})["ufuk"] for d in DENEYLER}):
        config.UFUK = u
        bolumler, _, bilgi = veri_seti_olustur(30, verbose=False)
        v = bolumler["val"]
        p = hisse_bazli_tablo(v, persistence_tahmini(v))
        dr = drift_tahmini(v, bilgi["egitim_son"])
        baz[u] = {"drift_oran": hisse_bazli_tablo(v, dr)["RMSE"]["GENEL"] / p["RMSE"]["GENEL"],
                  "drift_yon": yon_dogrulugu(v, dr), "yukari": yukari_gun_orani(v)}

    # Ortalama ± standart sapma tablosu
    sira_adlar = [d[0] for d in DENEYLER]
    olcutler = ["RMSE_orani", "gecen_hisse", "yon_dogrulugu_%", "MAPE_%", "en_iyi_epoch"]
    g = detay.groupby("deney")[olcutler]
    ozet = g.mean().add_suffix("_ort").join(g.std().add_suffix("_std"))
    ozet = ozet.reindex([a for a in sira_adlar if a in ozet.index])
    bilgi_d = {d[0]: (d[1], {**REFERANS, **d[2]}["ufuk"]) for d in DENEYLER}
    ozet.insert(0, "grup", [bilgi_d[a][0] for a in ozet.index])
    ozet.insert(1, "ufuk", [bilgi_d[a][1] for a in ozet.index])
    ozet["drift_orani"] = [baz[u]["drift_oran"] for u in ozet["ufuk"]]
    ozet["drift_yon_%"] = [baz[u]["drift_yon"] for u in ozet["ufuk"]]
    # 1'in altı = model drift'ten iyi; pozitif = yön tahmini drift'ten iyi
    ozet["model/drift"] = ozet["RMSE_orani_ort"] / ozet["drift_orani"]
    ozet["yon_farki_puan"] = ozet["yon_dogrulugu_%_ort"] - ozet["drift_yon_%"]
    ozet.to_csv(config.SONUC_DIZINI / "deneyler_ozet.csv")

    print("\n=== BASELINE'LAR (doğrulama seti) ===")
    for u, r in baz.items():
        print(f"ufuk {u:2d} gün: persistence oran 1.0000 | drift oran {r['drift_oran']:.4f} | "
              f"drift yön %{r['drift_yon']:.1f} (= yükselen pencere oranı)")

    print("\n=== ÖZET (3 seed ortalaması ± std, doğrulama seti) ===")
    print("model/drift < 1 ve yön farkı > 0 ise model, 'hep ortalama kadar yükselir' tahmininden iyi.")
    for ad, r in ozet.iterrows():
        print(f"{ad:22s} ufuk {int(r['ufuk']):2d} | oran {r['RMSE_orani_ort']:.4f} ± {r['RMSE_orani_std']:.4f} | "
              f"model/drift {r['model/drift']:.4f} | yön %{r['yon_dogrulugu_%_ort']:.1f} ± {r['yon_dogrulugu_%_std']:.1f} "
              f"({r['yon_farki_puan']:+.1f} puan) | en iyi epoch {r['en_iyi_epoch_ort']:.1f}")

    ensemble_degerlendir(baz)


def ensemble_degerlendir(baz):
    """
    Aynı deneyin 3 seed'le eğitilmiş modellerinin TL tahminlerinin ortalamasını alır.
    Tek tek modellerin rastgele hataları ortalamada birbirini kısmen götürür.
    """
    satirlar = []
    for ad in ENSEMBLE_DENEYLER:
        etiketler = [f"deney_{ad}_s{s}" for s in SEEDLER]
        if not all((config.MODEL_DIZINI / f"{e}.pt").exists() for e in etiketler):
            continue
        tahminler = []
        for e in etiketler:
            model, ayar = model_yukle(e)              # config'i o modelin ayarlarına getirir
            bolumler, olcekler, _ = veri_seti_olustur(ayar["pencere"], verbose=False)
            veri = bolumler["val"]
            tahminler.append(model_tahmini(model, veri, olcekler))
        ort = np.mean(tahminler, axis=0)
        base = hisse_bazli_tablo(veri, persistence_tahmini(veri))
        tab = hisse_bazli_tablo(veri, ort)
        oran = tab["RMSE"] / base["RMSE"]
        u = ayar.get("ufuk", 1)
        satirlar.append({"deney": ad, "RMSE_orani": oran["GENEL"],
                         "model/drift": oran["GENEL"] / baz[u]["drift_oran"],
                         "gecen_hisse": int((oran.drop("GENEL") < 1).sum()),
                         "yon_dogrulugu_%": yon_dogrulugu(veri, ort),
                         "yon_farki_puan": yon_dogrulugu(veri, ort) - baz[u]["drift_yon"]})
    if not satirlar:
        return
    ens = pd.DataFrame(satirlar).set_index("deney")
    ens.to_csv(config.SONUC_DIZINI / "ensemble_ozet.csv")
    print("\n=== ENSEMBLE (3 seed'in ortalama tahmini, doğrulama seti) ===")
    for ad, r in ens.iterrows():
        print(f"{ad:22s} oran {r['RMSE_orani']:.4f} | model/drift {r['model/drift']:.4f} | "
              f"geçen {r['gecen_hisse']}/20 | yön %{r['yon_dogrulugu_%']:.1f} ({r['yon_farki_puan']:+.1f} puan)")


if __name__ == "__main__":
    main()
