"""Raw downloads -> clean hourly series in data/processed/.

    python scripts/prepare_data.py

* data/processed/opsd_de_hourly.csv        load, tso_forecast, solar, wind (MW), UTC index
* data/processed/uci_household_hourly.csv  hourly mean active power (kW), UTC index
* data/processed/uci_minutes.pkl           1-minute household data (W) for EnergyTripAI
* data/processed/data_summary.json         cleaning statistics (missing values filled, ranges)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import pandas as pd  # noqa: E402

from data import PROCESSED, RAW, OPSD_FILE, load_opsd, load_uci_minutes, uci_hourly  # noqa: E402


def main():
    os.makedirs(PROCESSED, exist_ok=True)
    summary = {}

    raw = pd.read_csv(os.path.join(RAW, OPSD_FILE), usecols=["utc_timestamp", "DE_load_actual_entsoe_transparency"])
    de = load_opsd(country="DE")
    de.to_csv(os.path.join(PROCESSED, "opsd_de_hourly.csv"))
    summary["opsd_de"] = {"rows": len(de), "start": str(de.index[0]), "end": str(de.index[-1]),
                          "raw_missing_load": int(raw["DE_load_actual_entsoe_transparency"].isna().sum()),
                          "renewable_share_of_load": {str(y): float(((g.solar + g.wind).sum() / g.load.sum()))
                                                      for y, g in de.groupby(de.index.year)},
                          "load_MW": de["load"].describe().round(1).to_dict()}
    print("OPSD DE:", summary["opsd_de"]["rows"], "hours")

    mins = load_uci_minutes()
    summary["uci_minutes"] = {"rows": len(mins), "start": str(mins.index[0]), "end": str(mins.index[-1]),
                              "missing_fraction": float(mins["power"].isna().mean())}
    mins.to_pickle(os.path.join(PROCESSED, "uci_minutes.pkl"))
    hourly = uci_hourly(mins)
    hourly.to_frame().to_csv(os.path.join(PROCESSED, "uci_household_hourly.csv"))
    summary["uci_household"] = {"rows": len(hourly), "start": str(hourly.index[0]), "end": str(hourly.index[-1]),
                                "load_kW": hourly.describe().round(3).to_dict()}
    print("UCI household:", len(mins), "minutes ->", len(hourly), "hours")
    json.dump(summary, open(os.path.join(PROCESSED, "data_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
