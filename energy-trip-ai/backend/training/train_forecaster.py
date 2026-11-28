"""Train the LSTM power forecaster (60 min -> next 10 min) on the UCI household data.

    python energy-trip-ai/backend/training/train_forecaster.py --epochs 8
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
from nets.lstm_forecaster import LSTMForecaster  # noqa: E402
from services.feature_engineer import forecaster_inputs, valid_ends, windows  # noqa: E402
from training.common import load_minutes, split_positions  # noqa: E402


def targets(power, ends, pred_len):
    return np.stack([power[ends + h] for h in range(1, pred_len + 1)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=config.FORECAST_SEQ_LEN)
    ap.add_argument("--pred_len", type=int, default=config.FORECAST_PRED_LEN)
    ap.add_argument("--samples_per_epoch", type=int, default=200_000)
    ap.add_argument("--voltage", type=float, default=config.DEFAULT_VOLTAGE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    df = load_minutes()
    p_ref = args.voltage * config.DEFAULT_BREAKER            # scale: 3450 W
    X = forecaster_inputs(df, p_ref)
    power = (df["power"].values / p_ref).astype("float32")
    ends = valid_ends(df, args.seq_len, args.pred_len)
    tr, va, _ = split_positions(df, ends)
    va = va[:: 5]                                            # every 5th minute is enough for validation
    print(f"train windows {len(tr):,}  val windows {len(va):,}")
    Xv = torch.from_numpy(windows(X, va, args.seq_len))
    Yv = torch.from_numpy(targets(power, va, args.pred_len))

    net = LSTMForecaster(n_features=X.shape[1], pred_len=args.pred_len)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    best, best_state, history = np.inf, None, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        sample = rng.choice(tr, min(args.samples_per_epoch, len(tr)), replace=False)
        tot = 0.0
        for i in range(0, len(sample), 512):
            e = sample[i:i + 512]
            xb = torch.from_numpy(windows(X, e, args.seq_len))
            yb = torch.from_numpy(targets(power, e, args.pred_len))
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(e)
        net.eval()
        with torch.no_grad():
            vl = sum(loss_fn(net(Xv[i:i + 4096]), Yv[i:i + 4096]).item() * len(Yv[i:i + 4096])
                     for i in range(0, len(Yv), 4096)) / len(Yv)
        history.append({"epoch": ep, "train_mse": tot / len(sample), "val_mse": vl})
        print(f"epoch {ep}: train {tot / len(sample):.5f}  val {vl:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "p_ref": p_ref, "seq_len": args.seq_len, "pred_len": args.pred_len,
                "n_features": X.shape[1], "history": history}, os.path.join(config.MODEL_DIR, "forecaster.pt"))
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    json.dump({"history": history, "best_val_mse": best, "train_seconds": time.time() - t0},
              open(os.path.join(config.RESULTS_DIR, "forecaster_training.json"), "w"), indent=1)
    print("saved", os.path.join(config.MODEL_DIR, "forecaster.pt"))


if __name__ == "__main__":
    main()
