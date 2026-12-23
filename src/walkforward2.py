"""
walkforward2.py — Hocanın önerisi: kayan (sabit uzunlukta, güncel) eğitim penceresi.
Soru: "Hisse yarın BIST 100'den iyi mi gidecek?" (göreli getiri, sıralama)

Çalıştırma:  py walkforward2.py      (~40-60 dk; yarıda kalırsa kaldığı yerden devam eder)
LightGBM için bir kez:  pip install lightgbm

İki eğitim şeması aynı test dönemlerinde karşılaştırılır:

  genisleyen : modeli o güne kadarki BÜTÜN geçmişle eğit (önceki yöntem)
     [ eğitim (2022'den beri) ................. ][val 2 ay][TEST 3 ay]

  kayan_10ay : modeli sadece SON 10 AYLA eğit (hocanın önerisi). Pencere ileri kayar,
               eski veri atılır; model hep yakın dönemin piyasa koşullarını öğrenir.
                              [ eğitim 10 ay ][val 2 ay][TEST 3 ay]
                                       [ eğitim 10 ay ][val 2 ay][TEST 3 ay]  ...

Her 3 ayda bir model yeniden eğitilir (14 test dönemi, Temmuz 2023 - Aralık 2026).
Test dönemi hiçbir zaman eğitimde görülmez. "val" sadece erken durdurma içindir.

Yöntemler (aynı girdiler: 9 indikatör + BIST 100 getirisi):
  Ridge, LightGBM, LSTM-MSE, LSTM-IC  x  normalizasyon: hisse / kesit
Baseline: "dünkü göreli getiri" ve bilgi yok (IC = 0).

Çıktılar: results/walkforward2/ (ozet.csv, tahminler.csv, walkforward2.png)
"""
import warnings

import numpy as np
import pandas as pd

import config
from preprocessing import INDIKATOR_ADLARI, indikator_matrisi, piyasa_matrisi, verileri_yukle

PENCERE = 30                 # LSTM'in gördüğü gün sayısı
EGITIM_AY = 10               # kayan şemada eğitim penceresi (hocanın önerisi)
VAL_AY = 2                   # erken durdurma için, eğitimden hemen sonraki ay sayısı
TEST_AY = 3                  # her kaç ayda bir yeniden eğitilir
ILK_TEST = "2023-07-01"
SEMALAR = ["genisleyen", "kayan_10ay"]
MODELLER = ["Ridge", "LightGBM", "LSTM-MSE", "LSTM-IC"]
NORMLAR = ["hisse", "kesit"]
SEEDLER = [42]               # süre için 1 seed; zaman varsa [42, 43] yapılabilir
CIKTI = config.SONUC_DIZINI / "walkforward2"
OZ = INDIKATOR_ADLARI + ["XU100"]


# ---------------------------------------------------------------------------
# Veri: (gün, hisse) paneli
# ---------------------------------------------------------------------------
def panel_olustur():
    """Her (gün, hisse): 9 indikatör + BIST 100 getirisi + hedef (ertesi günün göreli getirisi)."""
    config.HAM_VERI_DIZINI = config.KOK_DIZIN / "data" / "guncel" / "raw"
    config.PIYASA_VERI_DIZINI = config.KOK_DIZIN / "data" / "guncel" / "piyasa"
    config.PIYASA_OZELLIKLERI = ["XU100"]
    xu = pd.read_csv(config.PIYASA_VERI_DIZINI / "XU100.csv", index_col="Date", parse_dates=True)["Close"]
    parcalar = []
    for hisse, df in verileri_yukle().items():
        F = indikator_matrisi(df)
        xu_r = piyasa_matrisi(df.index)[:, 0]
        xu_al = xu.reindex(xu.index.union(df.index)).ffill().reindex(df.index)
        c = df["Close"]
        y = np.log(c.shift(-1) / c) - np.log(xu_al.shift(-1) / xu_al)       # yarın: hisse - endeks
        d = pd.DataFrame(F, columns=INDIKATOR_ADLARI)
        d["XU100"] = xu_r
        d["y"] = y.to_numpy()
        d["tarih"] = df.index
        d["hedef_tarih"] = pd.Series(df.index).shift(-1).to_numpy()
        d["hisse"] = hisse
        parcalar.append(d)
    p = pd.concat(parcalar, ignore_index=True)
    p["gecerli"] = np.isfinite(p[OZ].to_numpy()).all(axis=1)
    return p


def pencere_indeksleri(p):
    """Her örnek için son PENCERE satırın panel indeksleri (aynı hissenin ardışık geçerli satırları)."""
    idx, son = [], []
    for _, g in p.groupby("hisse", sort=False):
        satir = g.index.to_numpy()
        ok = g["gecerli"].to_numpy().astype(int)
        tam = np.convolve(ok, np.ones(PENCERE, int), "full")[:len(ok)] == PENCERE
        for j in np.where(tam & g["y"].notna().to_numpy())[0]:
            idx.append(satir[j - PENCERE + 1:j + 1])
            son.append(satir[j])
    return np.array(idx), np.array(son)


def normallestir(p, tur, egitim_satir):
    """hisse: her hissenin EĞİTİM satırlarının ort/std'si. kesit: her günün 20 hisselik ort/std'si."""
    F = p[OZ].to_numpy(dtype=np.float64).copy()
    if tur == "hisse":
        gecerli = p["gecerli"].to_numpy()
        for _, g in p.groupby("hisse", sort=False):
            i = g.index.to_numpy()
            m = egitim_satir[i] & gecerli[i]
            if m.sum() < 20:                      # o pencerede yeterli geçmişi yok -> bu dönem dışarıda
                F[i] = np.nan
                continue
            ort, std = F[i][m].mean(axis=0), F[i][m].std(axis=0) + 1e-8
            F[i] = (F[i] - ort) / std
        return np.clip(F, -6, 6)
    # kesit: BIST 100 sütunu her hissede aynı olduğu için çıkarılır
    D = pd.DataFrame(F[:, :-1])
    G = D.groupby(p["tarih"].to_numpy())
    return np.clip(((D - G.transform("mean")) / (G.transform("std") + 1e-8)).to_numpy(), -6, 6)


# ---------------------------------------------------------------------------
# Ölçüler
# ---------------------------------------------------------------------------
def gunluk_olcu(tarih, t, g, k=5):
    """Her gün: IC (Spearman), long-short (en iyi 5 - en kötü 5, %), yön doğruluğu."""
    df = pd.DataFrame({"tarih": tarih, "t": t, "g": g})
    sat = []
    for gun, d in df.groupby("tarih"):
        if len(d) < 2 * k or d["t"].nunique() < 2:
            continue
        s = d.sort_values("t")
        sat.append({"tarih": gun, "IC": d["t"].rank().corr(d["g"].rank()),
                    "LS": (s["g"].iloc[-k:].mean() - s["g"].iloc[:k].mean()) * 100,
                    "yon": float((np.sign(d["t"]) == np.sign(d["g"]))[d["g"] != 0].mean())})
    return pd.DataFrame(sat)


# ---------------------------------------------------------------------------
# Modeller
# ---------------------------------------------------------------------------
def duz(X):
    """Ridge ve LightGBM için: son günün özellikleri + son 5 günün ortalaması."""
    return np.concatenate([X[:, -1, :], X[:, -5:, :].mean(axis=1)], axis=1)


def ridge(Xtr, ytr, Xte, lam=10.0):
    A = np.c_[duz(Xtr), np.ones(len(Xtr))]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ytr)
    return np.c_[duz(Xte), np.ones(len(Xte))] @ w


def lightgbm(Xtr, ytr, Xva, yva, Xte):
    """LightGBM'in kendi arayüzü (scikit-learn gerektirmez). Doğrulamada 50 tur iyileşme yoksa durur."""
    import lightgbm as lgb
    parametre = {"objective": "regression", "learning_rate": 0.02, "num_leaves": 15,
                 "min_data_in_leaf": 100, "bagging_fraction": 0.8, "bagging_freq": 1,
                 "feature_fraction": 0.8, "lambda_l2": 1.0, "seed": 42, "verbosity": -1}
    egitim = lgb.Dataset(duz(Xtr), ytr)
    dogrulama = lgb.Dataset(duz(Xva), yva, reference=egitim)
    m = lgb.train(parametre, egitim, num_boost_round=1000, valid_sets=[dogrulama],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    return m.predict(duz(Xte), num_iteration=m.best_iteration)


def lstm(Xtr, ytr, dtr, Xva, yva, dva, Xte, kayip, seed, maks_epoch=30, sabir=5):
    """kayip: 'mse' ya da 'ic' (her gün içinde tahmin-gerçek korelasyonunu büyüt).
    Erken durdurma ölçüsü her ikisinde de doğrulama dönemindeki ortalama günlük IC."""
    import torch
    from model import model_olustur
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model_olustur("lstm", Xtr.shape[2], 64, 2, 0.2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    gun_grup = [np.where(dtr == g)[0] for g in np.unique(dtr)]

    def tahmin(X):
        model.eval()
        with torch.no_grad():
            return np.concatenate([model(torch.from_numpy(X[i:i + 4096])).numpy()
                                   for i in range(0, len(X), 4096)])

    en_iyi, durum, bekle = -np.inf, None, 0
    for _ in range(maks_epoch):
        model.train()
        if kayip == "mse":
            sira = rng.permutation(len(Xtr))
            for i in range(0, len(sira), 256):
                b = sira[i:i + 256]
                loss = torch.mean((model(Xt[b]) - yt[b]) ** 2)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        else:
            gunler = rng.permutation(len(gun_grup))
            for i in range(0, len(gunler), 16):
                parca = [gun_grup[j] for j in gunler[i:i + 16]]
                cikti = model(Xt[np.concatenate(parca)])
                kayiplar, bas = [], 0
                for p_ in parca:
                    pr, tr = cikti[bas:bas + len(p_)], yt[p_]
                    bas += len(p_)
                    pr, tr = pr - pr.mean(), tr - tr.mean()
                    kayiplar.append(-(pr * tr).sum() / (torch.sqrt((pr ** 2).sum() * (tr ** 2).sum()) + 1e-8))
                loss = torch.stack(kayiplar).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        o = gunluk_olcu(dva, tahmin(Xva), yva)
        ic = o["IC"].mean() if len(o) else -1.0
        if ic > en_iyi + 1e-5:
            en_iyi, bekle = ic, 0
            durum = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bekle += 1
            if bekle >= sabir:
                break
    model.load_state_dict(durum)
    return tahmin(Xte)


# ---------------------------------------------------------------------------
def donemler(son_gun):
    """Test dönemlerinin başlangıçları: ILK_TEST'ten itibaren TEST_AY ayda bir."""
    bas = pd.Timestamp(ILK_TEST)
    liste = []
    while bas <= son_gun:
        liste.append(bas)
        bas = bas + pd.DateOffset(months=TEST_AY)
    return liste


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    yol = CIKTI / "tahminler.csv"
    onceki = pd.read_csv(yol, parse_dates=["tarih"]) if yol.exists() else pd.DataFrame()
    yapilmis = set(zip(onceki.get("sema", []), onceki.get("yontem", []), onceki.get("donem", [])))
    try:
        import lightgbm as _lgb_kontrol  # noqa: F401  (sadece kurulu mu diye bakar)
        lgb_var = True
    except ImportError:
        lgb_var = False
        print("[UYARI] lightgbm kurulu değil, atlanıyor. Kurmak için: pip install lightgbm")

    print("Veri hazırlanıyor...")
    p = panel_olustur()
    idx, son = pencere_indeksleri(p)
    hedef_tarih = pd.to_datetime(p["hedef_tarih"].to_numpy()[son])
    y = p["y"].to_numpy()[son]
    hisse = p["hisse"].to_numpy()[son]
    dunku = (p["getiri_1g"] - p["XU100"]).to_numpy()[son]
    baslar = donemler(hedef_tarih.max())
    print(f"{len(son)} örnek | {len(baslar)} test dönemi x {len(SEMALAR)} şema | "
          f"son hedef günü {hedef_tarih.max().date()}")

    yeni = []

    def kaydet(df):
        yeni.append(df)
        pd.concat([onceki] + yeni, ignore_index=True).to_csv(yol, index=False)

    for k, bas in enumerate(baslar):
        bitis = bas + pd.DateOffset(months=TEST_AY)
        val_bas = bas - pd.DateOffset(months=VAL_AY)
        donem = str(bas.date())
        te = (hedef_tarih >= bas) & (hedef_tarih < bitis)
        va = (hedef_tarih >= val_bas) & (hedef_tarih < bas)
        if ("-", "Baseline: dünkü göreli getiri", donem) not in yapilmis:
            kaydet(pd.DataFrame({"sema": "-", "yontem": "Baseline: dünkü göreli getiri", "donem": donem,
                                 "tarih": hedef_tarih[te], "hisse": hisse[te], "tahmin": dunku[te], "gercek": y[te]}))
        for sema in SEMALAR:
            if sema == "genisleyen":
                tr = hedef_tarih < val_bas
            else:
                tr = (hedef_tarih >= val_bas - pd.DateOffset(months=EGITIM_AY)) & (hedef_tarih < val_bas)
            egitim_satir = np.zeros(len(p), bool)
            egitim_satir[son[tr]] = True                  # ölçekleme sadece eğitim penceresinden
            ystd = y[tr].std()
            for norm in NORMLAR:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    X = normallestir(p, norm, egitim_satir).astype(np.float32)[idx]
                tamam = np.isfinite(X).all(axis=(1, 2))
                tr_, va_, te_ = tr & tamam, va & tamam, te & tamam
                for model_adi in MODELLER:
                    ad = f"{model_adi} ({norm})"
                    if (sema, ad, donem) in yapilmis or (model_adi == "LightGBM" and not lgb_var):
                        continue
                    print(f"[dönem {k + 1}/{len(baslar)} {donem}] {sema:10s} {ad} "
                          f"(eğitim {tr_.sum()} örnek)...", flush=True)
                    if model_adi == "Ridge":
                        t = ridge(X[tr_ | va_], y[tr_ | va_] / ystd, X[te_])
                    elif model_adi == "LightGBM":
                        t = lightgbm(X[tr_], y[tr_] / ystd, X[va_], y[va_] / ystd, X[te_])
                    else:
                        kayip = "mse" if model_adi == "LSTM-MSE" else "ic"
                        t = np.mean([lstm(X[tr_], y[tr_] / ystd, hedef_tarih[tr_].to_numpy(), X[va_], y[va_],
                                          hedef_tarih[va_].to_numpy(), X[te_], kayip, s) for s in SEEDLER], axis=0)
                    kaydet(pd.DataFrame({"sema": sema, "yontem": ad, "donem": donem, "tarih": hedef_tarih[te_],
                                         "hisse": hisse[te_], "tahmin": t, "gercek": y[te_]}))

    ozetle(pd.read_csv(yol, parse_dates=["tarih"]))


def ozetle(t):
    satir, egri = [], {}
    for (sema, ad), d in t.groupby(["sema", "yontem"], sort=False):
        gun = gunluk_olcu(d["tarih"].to_numpy(), d["tahmin"].to_numpy(), d["gercek"].to_numpy())
        if gun.empty:
            continue
        gun["donem"] = d.groupby("tarih")["donem"].first().reindex(gun["tarih"]).to_numpy()
        don = gun.groupby("donem")["IC"].mean()
        isim = ad if sema == "-" else f"{ad} [{sema}]"
        satir.append({"sema": sema, "yontem": ad, "isim": isim, "IC_ort": gun["IC"].mean(),
                      "IC_t": gun["IC"].mean() / gun["IC"].std() * np.sqrt(len(gun)),
                      "pozitif_donem": int((don > 0).sum()), "donem_sayisi": len(don),
                      "yon_%": gun["yon"].mean() * 100,
                      "LS_gunluk_%": gun["LS"].mean(), "LS_toplam_%": gun["LS"].sum(),
                      **{f"IC_{k}": v for k, v in don.items()}})
        egri[isim] = gun.set_index("tarih")["LS"].cumsum()
    oz = pd.DataFrame(satir).sort_values("IC_ort", ascending=False)
    oz.to_csv(CIKTI / "ozet.csv", index=False)

    print("\n=== WALK-FORWARD 2: genişleyen pencere vs kayan 10 aylık pencere ===")
    print("IC > 0 = sıralama bilgisi var | |t| > 2 anlamlı | pozitif dönem = tutarlılık")
    for _, r in oz.iterrows():
        print(f"{r['isim']:42s} IC {r['IC_ort']:+.4f} (t={r['IC_t']:+.2f}) | pozitif dönem "
              f"{r['pozitif_donem']}/{r['donem_sayisi']} | yön %{r['yon_%']:.1f} | long-short günlük "
              f"%{r['LS_gunluk_%']:+.3f} (toplam %{r['LS_toplam_%']:+.0f})")

    # Şema karşılaştırması: aynı yöntem, iki şema
    print("\n=== Aynı yöntemde şema farkı (kayan 10 ay - genişleyen) ===")
    piv = oz[oz.sema != "-"].pivot(index="yontem", columns="sema", values="IC_ort")
    if set(SEMALAR) <= set(piv.columns):
        piv["fark"] = piv["kayan_10ay"] - piv["genisleyen"]
        print(piv.round(4).to_string())
        piv.to_csv(CIKTI / "sema_karsilastirma.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    if set(SEMALAR) <= set(piv.columns):
        x = np.arange(len(piv))
        ax[0].bar(x - 0.2, piv["genisleyen"], 0.4, label="genişleyen (bütün geçmiş)")
        ax[0].bar(x + 0.2, piv["kayan_10ay"], 0.4, label="kayan (son 10 ay)")
        ax[0].set_xticks(x, piv.index, rotation=30, ha="right")
        ax[0].axhline(0, color="black", lw=0.8)
        bas = oz[oz.sema == "-"]
        if len(bas):
            ax[0].axhline(bas["IC_ort"].iloc[0], color="gray", ls="--", label="baseline: dünkü göreli getiri")
        ax[0].set_ylabel("Ortalama günlük IC (14 test dönemi)")
        ax[0].set_title("Eğitim penceresi: bütün geçmiş mi, son 10 ay mı?")
        ax[0].legend(fontsize=8)
    for isim, e in egri.items():
        ax[1].plot(e.index, e.values, label=isim, lw=2 if isim.startswith("Baseline") else 1,
                   ls="--" if "kayan" in isim else "-")
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set_ylabel("Kümülatif long-short getiri (%)")
    ax[1].set_title("En iyi 5'i al, en kötü 5'i sat (işlem maliyeti hariç)")
    ax[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(CIKTI / "walkforward2.png", dpi=130)
    plt.close(fig)
    print(f"\nKaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
