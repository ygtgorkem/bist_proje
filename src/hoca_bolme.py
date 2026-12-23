"""
hoca_bolme.py — Hocanın önerdiği veri bölme ile final modelin yeniden denenmesi.

Hocanın önerisi:
    11 Kasım 2021'den 10 ay ileri git  -> EĞİTİM bloğu 1 (11.11.2021 - 11.09.2022)
    4 Aralık 2026'dan 10 ay geri git   -> EĞİTİM bloğu 2 (04.02.2026 - 04.12.2026)
    Kalan her şey                      -> TEST            (12.09.2022 - 03.02.2026)

Çalıştırma:  py src/hoca_bolme.py      (CPU'da birkaç dakika; 2 model x 3 seed)

Model ayarları final modelle aynıdır (LSTM, 2 katman, 64 nöron, dropout 0.2, Adam 1e-3,
batch 128, pencere 30, hedef = ertesi günün log getirisi). İki girdi seti denenir:
"sadece kapanış" ve "kapanış + BIST 100" (final model).

Dürüstlük notları:
  - Erken durdurma için ayrı doğrulama dönemi yok; teste bakmamak için epoch sayısı
    final modelin doğrulamada bulduğu en iyi epoch'lardan sabitlenir (9 ve 14).
  - Bloğu 2'nin ilk 30 günündeki örnekler atılır: bu örneklerin girdileri test
    dönemine düşer (sızıntı olmasın diye).
  - Veri: data/raw (11.11.2021 - 11.11.2026) + data/guncel'den 12.11 - 04.12.2026.
    İki indirmenin düzeltilmiş fiyatları 11.11.2026 kapanışında eşitlenerek birleştirilir.
  - Ölçekleme (ortalama/std) sadece eğitim satırlarından hesaplanır.

Çıktı: results/hoca_bolme/sonuclar.csv, hisse_bazli.csv, yila_gore.csv
"""
import numpy as np
import pandas as pd
import torch

import config
from model import model_olustur

EGITIM1_SON = pd.Timestamp("2022-09-11")
EGITIM2_BAS = pd.Timestamp("2026-02-04")
VERI_SON = pd.Timestamp("2026-12-04")
PENCERE = 30
SEEDLER = [42, 43, 44]
AYARLAR = {"LSTM: sadece kapanış": (False, 9), "LSTM: kapanış + BIST 100 (final ayarlar)": (True, 14)}
CIKTI = config.SONUC_DIZINI / "hoca_bolme"


def birlestir(ana, guncel, kolonlar):
    """Ana veri + güncel verinin 11.11.2026 sonrası, aynı günde eşitlenerek."""
    ortak = ana.index.intersection(guncel.index)
    gun = ortak.max()
    oran = ana.loc[gun, "Close"] / guncel.loc[gun, "Close"]
    ek = guncel[guncel.index > ana.index.max()].copy()
    for k in kolonlar:
        ek[k] = ek[k] * oran
    return pd.concat([ana, ek]).sort_index()


def veri_yukle():
    kok = config.KOK_DIZIN / "data"
    xu = birlestir(pd.read_csv(kok / "piyasa" / "XU100.csv", index_col="Date", parse_dates=True),
                   pd.read_csv(kok / "guncel" / "piyasa" / "XU100.csv", index_col="Date", parse_dates=True),
                   ["Close"])["Close"]
    hisseler = {}
    for h in config.HISSELER:
        a = pd.read_csv(kok / "raw" / f"{h}.csv", index_col="Date", parse_dates=True)
        g = pd.read_csv(kok / "guncel" / "raw" / f"{h}.csv", index_col="Date", parse_dates=True)
        hisseler[h] = birlestir(a, g, ["Open", "High", "Low", "Close"])
    return hisseler, xu


def ornekler(hisseler, xu, endeks):
    parca = []
    for h, df in hisseler.items():
        c = df["Close"]
        r = np.log(c / c.shift(1))                                    # bugünkü getiri
        xu_al = xu.reindex(xu.index.union(df.index)).ffill().reindex(df.index)
        xr = np.log(xu_al / xu_al.shift(1))
        F = np.column_stack([r, xr])                                  # satırlar iki ayarda aynı kalsın
        y = np.log(c.shift(-1) / c).to_numpy()                        # yarınki getiri
        t = df.index
        for j in range(PENCERE, len(df) - 1):
            pen = F[j - PENCERE + 1:j + 1]
            if not np.isfinite(pen).all() or not np.isfinite(y[j]):
                continue
            hedef_t, bas_t = t[j + 1], t[j - PENCERE + 1]
            if hedef_t <= EGITIM1_SON:
                bolum = "egitim"
            elif hedef_t >= EGITIM2_BAS:
                bolum = "egitim" if bas_t >= EGITIM2_BAS else "atildi"    # sızıntı önlemi
            else:
                bolum = "test"
            parca.append((h, hedef_t, bolum, pen if endeks else pen[:, :1], y[j], c.iloc[j], c.iloc[j + 1]))
    d = pd.DataFrame(parca, columns=["hisse", "tarih", "bolum", "X", "y", "bugun", "yarin"])
    return d[d.bolum != "atildi"].reset_index(drop=True)


def egit_tahmin(Xtr, ytr, Xte, epoch, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model_olustur("lstm", Xtr.shape[2], config.GIZLI_BOYUT, config.KATMAN_SAYISI, config.DROPOUT)
    opt = torch.optim.Adam(model.parameters(), lr=config.OGRENME_ORANI)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    for _ in range(epoch):
        model.train()
        sira = rng.permutation(len(Xtr))
        for i in range(0, len(sira), config.BATCH_BOYUTU):
            b = sira[i:i + config.BATCH_BOYUTU]
            loss = torch.mean((model(Xt[b]) - yt[b]) ** 2)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(Xte[i:i + 4096])).numpy() for i in range(0, len(Xte), 4096)])


def olc(d, tahmin_tl):
    g, p = d["yarin"].to_numpy(), d["bugun"].to_numpy()
    rmse = lambda t: np.sqrt(np.mean((g - t) ** 2))
    hisse_oran = {h: np.sqrt(np.mean((g[m] - tahmin_tl[m]) ** 2)) / np.sqrt(np.mean((g[m] - p[m]) ** 2))
                  for h in d.hisse.unique() for m in [(d.hisse == h).to_numpy()]}
    yon_m = g != p
    return {"RMSE_orani": rmse(tahmin_tl) / rmse(p),
            "MAPE_%": np.mean(np.abs(g - tahmin_tl) / g) * 100,
            "gecen_hisse": f"{sum(v < 1 for v in hisse_oran.values())}/{len(hisse_oran)}",
            "yon_%": np.mean(np.sign(tahmin_tl - p)[yon_m] == np.sign(g - p)[yon_m]) * 100}, hisse_oran


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    hisseler, xu = veri_yukle()
    print(f"Eğitim: ... - {EGITIM1_SON.date()}  +  {EGITIM2_BAS.date()} - {VERI_SON.date()} | "
          f"Test: {EGITIM1_SON.date()} - {EGITIM2_BAS.date()} arası")
    satirlar, hisse_tablo, yil_tablo = [], {}, []
    for ad, (endeks, epoch) in AYARLAR.items():
        d = ornekler(hisseler, xu, endeks)
        tr, te = d[d.bolum == "egitim"], d[d.bolum == "test"].reset_index(drop=True)
        if not satirlar:
            print(f"Eğitim örneği: {len(tr)} | test örneği: {len(te)} | test günleri: "
                  f"{te.tarih.min().date()} - {te.tarih.max().date()}")
            # Baseline'lar
            p = te["bugun"].to_numpy()
            mu = tr.groupby("hisse")["y"].mean()
            drift = p * np.exp(te["hisse"].map(mu).fillna(0).to_numpy())
            for bad, bt in [("Persistence (yarın = bugün)", p), ("Drift (ortalama yükseliş)", drift)]:
                o, ho = olc(te, bt)
                satirlar.append({"yontem": bad, **o})
                hisse_tablo[bad] = ho
        # Ölçekleme: her hisse kendi eğitim satırlarıyla
        Xtr = np.stack(tr.X.to_numpy()).astype(np.float64)
        Xte = np.stack(te.X.to_numpy()).astype(np.float64)
        ytr = tr.y.to_numpy().copy()
        for h in d.hisse.unique():
            mtr, mte = (tr.hisse == h).to_numpy(), (te.hisse == h).to_numpy()
            if mtr.sum() < 50:
                continue
            xo, xs = Xtr[mtr].reshape(-1, Xtr.shape[2]).mean(0), Xtr[mtr].reshape(-1, Xtr.shape[2]).std(0) + 1e-8
            Xtr[mtr], Xte[mte] = (Xtr[mtr] - xo) / xs, (Xte[mte] - xo) / xs
            yo, ys = ytr[mtr].mean(), ytr[mtr].std() + 1e-8
            ytr[mtr] = (ytr[mtr] - yo) / ys
            te.loc[mte, "yo"], te.loc[mte, "ys"] = yo, ys
        print(f"{ad}: 3 seed x {epoch} epoch eğitiliyor...", flush=True)
        t = np.mean([egit_tahmin(Xtr.astype(np.float32), ytr.astype(np.float32), Xte.astype(np.float32), epoch, s)
                     for s in SEEDLER], axis=0)
        tahmin_tl = te["bugun"].to_numpy() * np.exp(t * te["ys"].to_numpy() + te["yo"].to_numpy())
        assert np.isfinite(tahmin_tl).all(), "eğitimde yeterli satırı olmayan hisse var"
        o, ho = olc(te, tahmin_tl)
        satirlar.append({"yontem": ad, **o})
        hisse_tablo[ad] = ho
        for yil, m in te.groupby(te.tarih.dt.year).groups.items():
            m = np.asarray(list(m))
            g, pp = te["yarin"].to_numpy()[m], te["bugun"].to_numpy()[m]
            yil_tablo.append({"yontem": ad, "yil": yil,
                              "RMSE_orani": np.sqrt(np.mean((g - tahmin_tl[m]) ** 2)) / np.sqrt(np.mean((g - pp) ** 2))})
    s = pd.DataFrame(satirlar)
    s.to_csv(CIKTI / "sonuclar.csv", index=False)
    pd.DataFrame(hisse_tablo).to_csv(CIKTI / "hisse_bazli.csv")
    yt = pd.DataFrame(yil_tablo).pivot(index="yil", columns="yontem", values="RMSE_orani")
    yt.to_csv(CIKTI / "yila_gore.csv")
    print("\n=== Hocanın bölmesi: TEST sonuçları (RMSE oranı < 1 ise persistence'tan iyi) ===")
    print(s.round(4).to_string(index=False))
    print("\nYıllara göre RMSE oranı:")
    print(yt.round(4).to_string())
    print(f"\nKaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
