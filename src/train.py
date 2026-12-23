"""
train.py — Ortak modeli 20 hissenin birleşik pencereleriyle eğitir.

Çalıştırma:
    python src/train.py --model lstm
    python src/train.py --model lstm --lr 1e-4 --dropout 0.0 --pencere 60   # deney için

Çıktılar:
    models/<model>.pt                     en iyi (en düşük val loss) ağırlıklar + ayarlar
    results/<model>_kayip_gecmisi.csv     epoch bazında train/val loss
    results/<model>_kayip_egrisi.png      hoca Bölüm 11 "Training Analysis" grafiği
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config
from model import model_olustur, parametre_sayisi
from preprocessing import veri_seti_olustur


def seed_sabitle(seed: int):
    """Tekrarlanabilirlik: aynı seed -> aynı ağırlık başlangıcı, aynı karıştırma sırası."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def yukleyici(veri: dict, batch: int, karistir: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(veri["X"]), torch.from_numpy(veri["y"]))
    # Train'i karıştırmak (shuffle) burada SORUN DEĞİL: her pencere kendi geçmişini
    # içinde taşıyan bağımsız bir örnek. Zaman sızıntısını engelleyen şey bölmenin
    # kronolojik olması; batch sırası değil. Karıştırmak, bir batch'in tek hisse /
    # tek döneme ait olmasını önleyip gradyanları dengeler.
    return DataLoader(ds, batch_size=batch, shuffle=karistir)


def bir_epoch(model, yukleyici, kayip_fn, optimizer, cihaz) -> float:
    """optimizer verilirse eğitim, verilmezse değerlendirme yapar. Ortalama loss döner."""
    egitim = optimizer is not None
    model.train(egitim)                       # train(): dropout açık, eval(): kapalı
    toplam, n = 0.0, 0
    with torch.set_grad_enabled(egitim):
        for xb, yb in yukleyici:
            xb, yb = xb.to(cihaz), yb.to(cihaz)
            kayip = kayip_fn(model(xb), yb)
            if egitim:
                optimizer.zero_grad()
                kayip.backward()
                # RNN'lerde gradyan patlaması sık görülür; normu 1 ile sınırlıyoruz
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            toplam += kayip.item() * len(xb)
            n += len(xb)
    return toplam / n


def egit(ad: str, lr: float, dropout: float, pencere: int, etiket: str | None = None,
         hedef: str | None = None, ozellik: str | None = None, seed: int | None = None,
         katman: int | None = None, ozellik_secimi: list | None = None, sessiz: bool = False,
         ufuk: int | None = None, ozellik_secimi_ver: bool = False,
         piyasa: list | None = None, kayip: str | None = None,
         sabit_epoch: int | None = None, sinirlar: tuple | None = None):
    """
    sabit_epoch: verilirse doğrulama/erken durdurma YAPILMAZ, tam bu kadar epoch eğitilir.
                 Ayarlar seçildikten sonra modeli eğitim+doğrulama verisiyle yeniden
                 eğitmek için kullanılır (epoch sayısı doğrulamadaki en iyi epoch'tan gelir).
    sinirlar:    (egitim_son, dogrulama_son). Yeniden eğitimde (dogrulama_son, dogrulama_son)
                 verilir: doğrulama dönemi de eğitime katılır, ölçekleme de ona göre yapılır.
    """
    # Verilirse config'teki ayarlar bu çalıştırma için değişir
    if hedef:
        config.HEDEF_TIPI = hedef
    if ozellik:
        config.OZELLIK_TIPI = ozellik
    if ozellik_secimi is not None or ozellik_secimi_ver:
        config.KULLANILAN_OZELLIKLER = None if ozellik_secimi is None else list(ozellik_secimi)
    if ufuk:
        config.UFUK = ufuk
    if piyasa is not None:
        config.PIYASA_OZELLIKLERI = list(piyasa)
    if kayip:
        config.KAYIP = kayip
    seed = config.SEED if seed is None else seed
    katman = config.KATMAN_SAYISI if katman is None else katman
    seed_sabitle(seed)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    etiket = etiket or ad

    bolumler, _, bilgi = veri_seti_olustur(pencere, verbose=not sessiz, sinirlar=sinirlar)
    train_dl = yukleyici(bolumler["train"], config.BATCH_BOYUTU, karistir=True)
    val_dl = (yukleyici(bolumler["val"], config.BATCH_BOYUTU, karistir=False)
              if sabit_epoch is None else None)
    # NOT: test yükleyicisi bilerek yok. Test seti eğitimde hiç kullanılmaz.

    ayarlar = dict(model=ad, girdi_boyutu=int(bolumler["train"]["X"].shape[2]),
                   gizli_boyut=config.GIZLI_BOYUT, katman_sayisi=katman, dropout=dropout,
                   lr=lr, pencere=pencere, batch=config.BATCH_BOYUTU,
                   hedef_tipi=config.HEDEF_TIPI, ozellik_tipi=config.OZELLIK_TIPI,
                   ozellik_secimi=config.KULLANILAN_OZELLIKLER, ufuk=config.UFUK,
                   piyasa=list(config.PIYASA_OZELLIKLERI), kayip=config.KAYIP, seed=seed,
                   sinirlar=[str(bilgi["egitim_son"].date()), str(bilgi["dogrulama_son"].date())],
                   sabit_epoch=sabit_epoch)
    model = model_olustur(ad, ayarlar["girdi_boyutu"], ayarlar["gizli_boyut"],
                          ayarlar["katman_sayisi"], dropout).to(cihaz)
    if not sessiz:
        print(f"{ad.upper()} | parametre: {parametre_sayisi(model):,} | cihaz: {cihaz}")

    # Kayıp fonksiyonu: MSE -> regresyon için standart; büyük hataları daha çok cezalar.
    # Optimizer: Adam -> öğrenme oranını parametre bazında uyarlar, RNN'lerde iyi çalışır.
    # Huber: küçük hatalarda MSE gibi, büyük hatalarda (taban/tavan günleri) doğrusal ceza.
    # Hedef ölçekli (std ~1) olduğu için delta=1, yaklaşık "1 standart sapmadan büyük hata" demek.
    kayip_fn = nn.HuberLoss(delta=1.0) if config.KAYIP == "huber" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    en_iyi_val, sabir, gecmis, en_iyi_durum = float("inf"), 0, [], None
    baslangic = time.time()
    for epoch in range(1, (sabit_epoch or config.MAKS_EPOCH) + 1):
        tr = bir_epoch(model, train_dl, kayip_fn, optimizer, cihaz)
        if sabit_epoch is not None:                  # doğrulama yok: sabit sayıda epoch
            gecmis.append({"epoch": epoch, "train_loss": tr, "val_loss": np.nan})
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            continue
        va = bir_epoch(model, val_dl, kayip_fn, None, cihaz)
        gecmis.append({"epoch": epoch, "train_loss": tr, "val_loss": va})
        if not sessiz:
            print(f"epoch {epoch:3d} | train {tr:.5f} | val {va:.5f}")

        # Erken durdurma: val loss iyileşmeyi bırakınca dur, EN İYİ ağırlıkları sakla.
        # Bu aynı zamanda bir düzenlileştirme (regularization) yöntemidir: aşırı öğrenme
        # başladığında (train düşer, val yükselir) eğitimi keser.
        if va < en_iyi_val - 1e-6:
            en_iyi_val, sabir = va, 0
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            sabir += 1
            if sabir >= config.ERKEN_DURDURMA_SABRI:
                if not sessiz:
                    print(f"Erken durdurma: {config.ERKEN_DURDURMA_SABRI} epoch iyileşme yok.")
                break

    sure = time.time() - baslangic
    config.MODEL_DIZINI.mkdir(parents=True, exist_ok=True)
    config.SONUC_DIZINI.mkdir(parents=True, exist_ok=True)
    torch.save({"durum": en_iyi_durum, "ayarlar": ayarlar}, config.MODEL_DIZINI / f"{etiket}.pt")

    gecmis_df = pd.DataFrame(gecmis)
    gecmis_df.to_csv(config.SONUC_DIZINI / f"{etiket}_kayip_gecmisi.csv", index=False)
    kayip_grafigi(gecmis_df, etiket)

    ozet = {**ayarlar, "en_iyi_val_loss": en_iyi_val,
            "en_iyi_epoch": (int(gecmis_df["val_loss"].idxmin() + 1)
                             if gecmis_df["val_loss"].notna().any() else len(gecmis_df)),
            "toplam_epoch": len(gecmis_df), "sure_sn": round(sure, 1),
            "egitim_son": str(bilgi["egitim_son"].date()),
            "dogrulama_son": str(bilgi["dogrulama_son"].date())}
    with open(config.SONUC_DIZINI / f"{etiket}_ozet.json", "w") as f:
        json.dump(ozet, f, indent=2, ensure_ascii=False)
    if not sessiz:
        print(json.dumps(ozet, indent=2, ensure_ascii=False))
    return ozet


def kayip_grafigi(gecmis: pd.DataFrame, etiket: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gecmis["epoch"], gecmis["train_loss"], label="Train loss")
    ax.plot(gecmis["epoch"], gecmis["val_loss"], label="Validation loss")
    if gecmis["val_loss"].notna().any():          # sabit epoch eğitiminde doğrulama yok
        en_iyi = gecmis["val_loss"].idxmin()
        ax.axvline(gecmis["epoch"][en_iyi], color="gray", ls="--", label="En iyi epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (ölçekli)")
    ax.set_title(f"{etiket} — eğitim/doğrulama kaybı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.SONUC_DIZINI / f"{etiket}_kayip_egrisi.png", dpi=130)
    plt.close(fig)


def model_yukle(etiket: str):
    """Kaydedilmiş modeli ayarlarıyla birlikte geri yükler (evaluate.py kullanır)."""
    kayit = torch.load(config.MODEL_DIZINI / f"{etiket}.pt", map_location="cpu")
    a = kayit["ayarlar"]
    model = model_olustur(a["model"], a["girdi_boyutu"], a["gizli_boyut"],
                          a["katman_sayisi"], a["dropout"])
    model.load_state_dict(kayit["durum"])
    # Model hangi hedefle eğitildiyse değerlendirme de onunla yapılmalı
    config.HEDEF_TIPI = a["hedef_tipi"]
    config.OZELLIK_TIPI = a.get("ozellik_tipi", "fiyat")
    config.KULLANILAN_OZELLIKLER = a.get("ozellik_secimi")
    config.UFUK = a.get("ufuk", 1)
    config.PIYASA_OZELLIKLERI = a.get("piyasa", [])
    return model, a


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="lstm", choices=["lstm", "gru"])
    p.add_argument("--lr", type=float, default=config.OGRENME_ORANI)
    p.add_argument("--dropout", type=float, default=config.DROPOUT)
    p.add_argument("--pencere", type=int, default=config.PENCERE_UZUNLUGU)
    p.add_argument("--etiket", default=None, help="kayıt adı (deneyleri ayırmak için)")
    p.add_argument("--hedef", default=None, choices=["fiyat", "getiri"],
                   help="tahmin hedefi; verilmezse config.HEDEF_TIPI")
    p.add_argument("--ozellik", default=None, choices=["fiyat", "goreli", "indikator"],
                   help="girdi tipi; verilmezse config.OZELLIK_TIPI")
    p.add_argument("--ufuk", type=int, default=None, help="kaç gün sonrası (1, 5, 21)")
    p.add_argument("--piyasa", nargs="*", default=None, help="ör. --piyasa USDTRY XU100")
    p.add_argument("--kayip", default=None, choices=["mse", "huber"])
    a = p.parse_args()
    egit(a.model, a.lr, a.dropout, a.pencere, a.etiket, a.hedef, a.ozellik, ufuk=a.ufuk,
         piyasa=a.piyasa, kayip=a.kayip)
