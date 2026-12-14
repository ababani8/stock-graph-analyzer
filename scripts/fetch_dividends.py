"""Download cash dividends (per share, by ex-date) once and save them locally.

Prices in data/history_sp2019 are split-adjusted but do NOT include dividends, so
buy & hold (always invested) was understated. Saved to data/dividends_sp2019/<TK>.csv;
tickers already saved are skipped.

Usage: python -m scripts.fetch_dividends
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history_sp2019"
OUT = ROOT / "data" / "dividends_sp2019"
# 2019 ticker -> today's Yahoo symbol (same map used to download the prices)
RENAME = {"ABC": "COR", "ANTM": "ELV", "ARNC": "HWM", "BHGE": "BKR", "BLL": "BALL", "CBS": "PARA",
          "COG": "CTRA", "CTL": "LUMN", "DISCA": "WBD", "FBHS": "FBIN", "FLT": "CPAY", "GPS": "GAP",
          "HCP": "DOC", "HFC": "DINO", "HRS": "LHX", "JEC": "J", "MYL": "VTRS", "PKI": "RVTY",
          "RE": "EG", "SYMC": "GEN", "TMK": "GL", "UTX": "RTX", "WLTW": "WTW", "ADS": "BFH",
          "VIAB": "PARA"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    tickers = sorted(p.name.replace("_daily.csv", "") for p in HIST.glob("*_daily.csv"))
    for i, tk in enumerate(tickers, 1):
        out = OUT / f"{tk}.csv"
        if out.exists():
            continue
        sym = RENAME.get(tk, tk).replace(".", "-")
        for attempt in range(3):
            try:
                d = yf.Ticker(sym).dividends
                break
            except Exception as e:                       # rate limit / network
                print(f"{tk}: retry ({e})", flush=True)
                time.sleep(5)
        else:
            continue
        d = d.copy()
        d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
        d.rename("dividend").to_frame().to_csv(out, index_label="date")
        print(f"{i}/{len(tickers)} {tk} ({sym}): {len(d)} dividends", flush=True)
    print("done")


if __name__ == "__main__":
    main()
