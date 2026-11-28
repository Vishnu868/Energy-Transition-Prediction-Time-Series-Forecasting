"""Bidirectional LSTM with additive attention for Normal / Warning / Trip classification.

    h_t = [h_t(forward); h_t(backward)],   e_t = v^T tanh(W h_t + b),
    a_t = softmax_t(e_t),                  c = sum_t a_t h_t,   p = softmax(W_c c + b_c)
"""
import torch
import torch.nn as nn


class BiLSTMAttention(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, n_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.att = nn.Sequential(nn.Linear(2 * hidden, 64), nn.Tanh(), nn.Linear(64, 1))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)
        self.last_attention = None

    def forward(self, x):                       # x: (B, T, F)
        h, _ = self.lstm(x)                     # (B, T, 2H)
        a = torch.softmax(self.att(h).squeeze(-1), dim=1)
        self.last_attention = a.detach()
        c = (a.unsqueeze(-1) * h).sum(1)
        return self.fc(self.drop(c))            # logits (B, 3)
