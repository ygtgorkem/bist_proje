"""
model.py — Ortak LSTM ve GRU modelleri (proposal Bölüm 07).

LSTM ve GRU aynı gövdeyi kullanır; tek fark hücre tipidir. GRU, train.py'de
"--model gru" ile eğitilir (final raporda GRU deneyi: deneyler.py, "gru").

Mimari:
    girdi (batch, pencere, özellik sayısı)   # ör. sadece kapanış + BIST 100 -> 2
      -> LSTM/GRU (katman_sayisi katman, gizli_boyut nöron, katmanlar arası dropout)
      -> SON zaman adımının gizli durumu  (batch, gizli_boyut)
      -> Dropout
      -> Linear(gizli_boyut -> 1)
    çıktı (batch,)  = ölçekli hedef (yarının kapanışı veya getirisi)

NEDEN son zaman adımı? Tahmin "pencerenin sonundan bir gün sonrası" için;
LSTM'in son gizli durumu tüm pencerenin özetini taşır.
"""
import torch
from torch import nn


class RNNRegresyon(nn.Module):
    """LSTM ve GRU için ortak gövde; sadece hücre tipi değişir.
    Böylece iki model arasındaki TEK fark hücre tipi olur -> adil karşılaştırma."""

    def __init__(self, hucre: str, girdi_boyutu: int, gizli_boyut: int,
                 katman_sayisi: int, dropout: float):
        super().__init__()
        rnn_sinifi = {"lstm": nn.LSTM, "gru": nn.GRU}[hucre]
        self.rnn = rnn_sinifi(
            input_size=girdi_boyutu,
            hidden_size=gizli_boyut,
            num_layers=katman_sayisi,
            batch_first=True,                       # girdi şekli (batch, zaman, özellik)
            # PyTorch dropout'u sadece katmanlar ARASINA uygular; tek katmanda uyarı verir
            dropout=dropout if katman_sayisi > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.cikis = nn.Linear(gizli_boyut, 1)

    def forward(self, x):
        cikti, _ = self.rnn(x)              # cikti: (batch, zaman, gizli_boyut)
        son = cikti[:, -1, :]               # son zaman adımı
        return self.cikis(self.dropout(son)).squeeze(-1)


def model_olustur(ad: str, girdi_boyutu: int, gizli_boyut: int,
                  katman_sayisi: int, dropout: float) -> nn.Module:
    return RNNRegresyon(ad, girdi_boyutu, gizli_boyut, katman_sayisi, dropout)


def parametre_sayisi(model: nn.Module) -> int:
    """Raporda 'model kapasitesi' olarak verilecek (GRU < LSTM olmalı)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
