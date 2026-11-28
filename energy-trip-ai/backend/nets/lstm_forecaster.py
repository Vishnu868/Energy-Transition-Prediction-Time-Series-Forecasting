"""LSTM power forecaster: last 60 minutes -> next 10 minutes (multi-output)."""
import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int = 3, hidden: int = 64, layers: int = 2, pred_len: int = 10,
                 dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, pred_len))

    def forward(self, x):                       # x: (B, T, F)
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])                 # (B, pred_len), in units of P_ref
