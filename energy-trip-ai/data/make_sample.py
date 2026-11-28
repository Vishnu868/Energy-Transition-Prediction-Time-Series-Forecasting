"""Cut small demo CSVs for the dashboard from the held-out 2010 part of the UCI household data.

    python energy-trip-ai/data/make_sample.py

* sample_upload.csv : 8 hours ending just before an overload (> 3450 W) builds up
* sample_calm.csv   : 8 quiet hours (no minute above the warning level)
Columns: timestamp (Unix seconds), power, kitchen, laundry, heater_ac (W)
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "data", "processed", "uci_minutes.pkl")


def cut(df, end, minutes=480):
    part = df.loc[end - pd.Timedelta(minutes=minutes - 1):end, ["power", "kitchen", "laundry", "heater_ac"]]
    out = part.round(1).reset_index(names="time")
    out.insert(0, "timestamp", (out.pop("time") - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1))
    return out


def main():
    df = pd.read_pickle(SRC).loc["2010-01-01":]
    p = df["power"]
    over = (p > 3450).values
    # first overload onsets preceded by >= 30 normal minutes and a gap-free 8 h history
    onsets = np.where(over[1:] & ~over[:-1])[0] + 1
    for o in onsets[200:]:
        if over[o - 30:o].any() or p.iloc[o - 480:o].isna().any():
            continue
        t_end = p.index[o - 3]                       # history ends 3 minutes before the overload
        if (t_end - p.index[o - 480]) == pd.Timedelta(minutes=477):
            cut(df, t_end).to_csv(os.path.join(HERE, "sample_upload.csv"), index=False)
            print("sample_upload.csv ends", t_end, "(overload starts", p.index[o], ")")
            break
    roll = (p > 2760).rolling(480).sum()
    calm_end = roll[(roll == 0) & (p.index.hour == 14)].index[100]
    cut(df, calm_end).to_csv(os.path.join(HERE, "sample_calm.csv"), index=False)
    print("sample_calm.csv ends", calm_end)


if __name__ == "__main__":
    main()
