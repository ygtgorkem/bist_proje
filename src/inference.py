"""
inference.py — Final modelle her hisse için bir sonraki işlem gününün kapanış tahmini.

Çalıştırma:
    py inference.py              # data/raw'daki mevcut veriyle (son gün: 11 Kasım 2026)
    py inference.py --guncelle   # önce EN GÜNCEL veriyi indirir (data/guncel/), sonra tahmin

--guncelle, eğitim verisine (data/raw) DOKUNMAZ; güncel veri ayrı bir klasöre iner.
Ölçekleme, modelin eğitildiği tarih sınırlarıyla (eğitim dönemi) yapılır.

UYARI: Bu bir ders projesidir, yatırım tavsiyesi değildir. Model doğrulama setinde
basit yöntemlerden biraz iyi, TEST setinde ise "yarın = bugün" tahmininden kötü
sonuç vermiştir (final rapor, Bölüm 9.4). Bu kod modelin yeni veriyle çalıştığını
gösterir; tahminlerin doğru olacağını göstermez.
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
import preprocessing
from preprocessing import hedeften_fiyata, veri_seti_olustur
from train import model_yukle

FINAL = "kapanis_endeks"
SEEDLER = [42, 43, 44]


def guncel_veri_indir():
    """Hisseleri ve piyasa verisini data/guncel/ altına indirir (eğitim verisine dokunmaz)."""
    import data_download

    config.HAM_VERI_DIZINI = config.KOK_DIZIN / "data" / "guncel" / "raw"
    config.PIYASA_VERI_DIZINI = config.KOK_DIZIN / "data" / "guncel" / "piyasa"
    config.HAM_VERI_DIZINI.mkdir(parents=True, exist_ok=True)
    for hisse in config.HISSELER:
        try:
            df, _ = data_download.temizle(data_download.hisse_indir(hisse))
            df.to_csv(config.HAM_VERI_DIZINI / f"{hisse}.csv")
        except Exception as e:
            print(f"[HATA] {hisse}: {e}")
    data_download.piyasa_indir()
    preprocessing._PIYASA_ONBELLEK.clear()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--guncelle", action="store_true", help="önce en güncel veriyi indir")
    args = p.parse_args()

    # Modelin eğitildiği tarih sınırları (eğitim sırasında kaydedildi)
    with open(config.SONUC_DIZINI / f"deney_{FINAL}_s{SEEDLER[0]}_ozet.json", encoding="utf-8") as f:
        ozet = json.load(f)
    sinirlar = (ozet["egitim_son"], ozet["dogrulama_son"])

    if args.guncelle:
        print("Güncel veri indiriliyor...")
        guncel_veri_indir()

    modeller = [model_yukle(f"deney_{FINAL}_s{s}")[0] for s in SEEDLER]   # config'i ayarlar
    _, olcekler, bilgi = veri_seti_olustur(ozet["pencere"], verbose=False, sinirlar=sinirlar)

    import torch
    satirlar = []
    for hisse, sp in bilgi["son_pencereler"].items():
        x = torch.from_numpy(sp["X"][None])                 # (1, pencere, özellik)
        with torch.no_grad():
            y = np.array([m.eval()(x).item() for m in modeller])
        fiyatlar = hedeften_fiyata(y, np.full(len(y), sp["kapanis"]), olcekler[hisse])
        tahmin = float(np.mean(fiyatlar))
        degisim = (tahmin / sp["kapanis"] - 1) * 100
        satirlar.append({"hisse": hisse, "son_veri_tarihi": pd.Timestamp(sp["tarih"]).date(),
                         "son_kapanis": round(sp["kapanis"], 2), "tahmin": round(tahmin, 2),
                         "degisim_%": round(degisim, 2), "yon": "yükseliş" if degisim > 0 else "düşüş",
                         "modeller_arasi_fark_%": round((fiyatlar.max() - fiyatlar.min()) / sp["kapanis"] * 100, 2)})

    df = pd.DataFrame(satirlar).sort_values("degisim_%", ascending=False)
    df.to_csv(config.SONUC_DIZINI / "sonraki_gun_tahmin.csv", index=False)
    print(f"\n=== Bir sonraki işlem günü tahmini (final model: LSTM, kapanış + BIST 100, 3 model ortalaması) ===")
    print(df.to_string(index=False))
    print("\nNot: Ders projesidir, yatırım tavsiyesi değildir.")


if __name__ == "__main__":
    main()
