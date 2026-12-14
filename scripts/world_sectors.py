"""Sector labels for the non-US lists (Tel Aviv, Seoul, Europe), from Yahoo's profile of each stock
(today's classification). Saved once to data/world/<mkt>/sectors.csv like the US lists; names
Yahoo has no profile for get 'Unknown'. Usage: python -m scripts.world_sectors [--markets ta,kospi,europe]
"""
from __future__ import annotations

import argparse
import sys
import time

import pandas as pd
import yfinance as yf

from scripts import world_fetch as wf


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", default="ta,kospi,europe")
    a = ap.parse_args()
    for mkt in a.markets.split(","):
        p = wf.OUT / mkt / "sectors.csv"
        if p.exists():
            print(mkt, "already saved")
            continue
        out = {}
        for tk in wf.universe(mkt):
            sec = "Unknown"
            for _ in range(3):
                try:
                    sec = yf.Ticker(tk).info.get("sector") or "Unknown"
                    break
                except Exception:
                    time.sleep(2)
            out[tk] = sec
        s = pd.Series(out, name="sector")
        s.index.name = "Symbol"
        s.to_csv(p)
        print(mkt, s.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
