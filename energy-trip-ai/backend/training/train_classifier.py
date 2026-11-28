"""Train the Bi-LSTM + attention trip classifier (Normal / Warning / Trip in the next 10 min).

    python energy-trip-ai/backend/training/train_classifier.py --breaker 15 --voltage 230
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from nets.bilstm_attention import BiLSTMAttention  # noqa: E402
from services.feature_engineer import FEATURES, windows  # noqa: E402
from training.common import class_counts, classification_data, split_positions  # noqa: E402


def macro_f1(y, p, k=3):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        prec = tp / max(1, np.sum(p == c))
        rec = tp / max(1, np.sum(y == c))
        f.append(0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=config.CLASSIFIER_SEQ_LEN)
    ap.add_argument("--breaker", type=float, default=config.DEFAULT_BREAKER)
    ap.add_argument("--voltage", type=float, default=config.DEFAULT_VOLTAGE)
    ap.add_argument("--samples_per_epoch", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    df, F, L, ends, p_max, p_warn = classification_data(args.voltage, args.breaker, seq_len=args.seq_len)
    tr, va, te = split_positions(df, ends)
    print(f"P_max={p_max:.0f} W  P_warn={p_warn:.0f} W  train {len(tr):,}  val {len(va):,}  test {len(te):,}")
    print("train classes", class_counts(L, tr), " test classes", class_counts(L, te))
    counts = np.bincount(L[tr].astype(int), minlength=3)
    weights = torch.tensor((counts.sum() / (3 * counts)) ** 0.5, dtype=torch.float32)  # softened inverse freq.
    print("class weights", weights.numpy().round(3))
    va_s = va[::3]
    Xv = torch.from_numpy(windows(F, va_s, args.seq_len))
    Yv = L[va_s].astype(int)

    net = BiLSTMAttention(n_features=F.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    best, best_state, history = -1, None, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        sample = rng.choice(tr, min(args.samples_per_epoch, len(tr)), replace=False)
        tot = 0.0
        for i in range(0, len(sample), 512):
            e = sample[i:i + 512]
            xb = torch.from_numpy(windows(F, e, args.seq_len))
            yb = torch.from_numpy(L[e].astype(np.int64))
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(e)
        net.eval()
        with torch.no_grad():
            pv = np.concatenate([net(Xv[i:i + 8192]).argmax(1).numpy() for i in range(0, len(Xv), 8192)])
        f1 = macro_f1(Yv, pv)
        history.append({"epoch": ep, "train_loss": tot / len(sample), "val_macro_f1": f1})
        print(f"epoch {ep}: loss {tot / len(sample):.4f}  val macro-F1 {f1:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "features": FEATURES, "seq_len": args.seq_len,
                "classes": config.CLASSES, "train_voltage": args.voltage, "train_breaker": args.breaker,
                "history": history}, os.path.join(config.MODEL_DIR, "classifier.pt"))
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    json.dump({"history": history, "best_val_macro_f1": best, "train_seconds": time.time() - t0,
               "class_counts_train": class_counts(L, tr), "class_weights": weights.tolist()},
              open(os.path.join(config.RESULTS_DIR, "classifier_training.json"), "w"), indent=1)
    print("saved", os.path.join(config.MODEL_DIR, "classifier.pt"))


if __name__ == "__main__":
    main()
