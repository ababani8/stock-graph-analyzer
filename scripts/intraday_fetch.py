"""5-minute bars from Alpaca (2026-11-17, user request), for intraday research.

Stocks: today's S&P 500 list + the 2019-01-02 list (companies that left later are kept), from 2020-01-01.
Regular hours only (9:30-16:00 New York). All US exchanges (SIP feed), split-adjusted prices.
One file per stock: data/intraday_5m/<TICKER>.parquet (time in New York, open/high/low/close/volume/
vwap/trades). Resumable: stocks already saved are skipped; `--update` adds the days since the last bar.

Keys: ~/.alpaca.json {"key": ..., "secret": ...} (outside the project; never print them).

Usage: python -m scripts.intraday_fetch [--update] [--workers 3]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "intraday_5m"
START = "2020-01-01"
URL = "https://data.alpaca.markets/v2/stocks/bars"
PER_MIN = 180                                    # free plan allows 200 requests a minute
_lock, _sent = threading.Lock(), []


def keys() -> dict:
    k = json.loads((Path.home() / ".alpaca.json").read_text())
    return {"APCA-API-KEY-ID": k["key"], "APCA-API-SECRET-KEY": k["secret"]}


def tickers() -> list[str]:
    a = pd.read_csv(ROOT / "data" / "universe_sp500_live.csv")["ticker"].tolist()
    b = [x.strip() for x in (ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()
         if x.strip() and not x.startswith("#")]
    first = ["SPY", "QQQ", "AAPL", "NVDA"]              # index funds as market reference; first for early tests
    return first + sorted((set(a) | set(b)) - set(first))


def _wait():
    while True:
        with _lock:
            now = time.time()
            while _sent and now - _sent[0] > 60:
                _sent.pop(0)
            if len(_sent) < PER_MIN:
                _sent.append(now)
                return
        time.sleep(0.5)


def fetch(tk: str, start: str, h: dict) -> pd.DataFrame:
    rows, token = [], None
    while True:
        p = dict(symbols=tk.replace("-", "."), timeframe="5Min", start=start, limit=10000, feed="sip",
                 adjustment="split", sort="asc")
        if token:
            p["page_token"] = token
        for attempt in range(6):
            _wait()
            try:
                r = requests.get(URL, headers=h, params=p, timeout=60)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        else:
            raise RuntimeError(f"{tk}: gave up after retries")
        js = r.json()
        rows += (js.get("bars") or {}).get(tk.replace("-", "."), [])
        token = js.get("next_page_token")
        if not token:
            break
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).rename(columns=dict(t="time", o="open", h="high", l="low", c="close", v="volume",
                                                vw="vwap", n="trades"))
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert("America/New_York")
    df = df.set_index("time").sort_index()
    t = df.index.hour * 60 + df.index.minute
    return df[(t >= 570) & (t < 960)][["open", "high", "low", "close", "volume", "vwap", "trades"]]


def job(tk: str, h: dict, update: bool) -> str:
    f = OUT / f"{tk}.parquet"
    if f.exists() and not update:
        return "skip"
    old = pd.read_parquet(f) if f.exists() else None
    start = START if old is None else (old.index[-1] + pd.Timedelta(minutes=5)).tz_convert("UTC").isoformat()
    df = fetch(tk, start, h)
    if old is not None:
        df = pd.concat([old, df])
        df = df[~df.index.duplicated(keep="last")]
    if df.empty:
        return "none"
    df.to_parquet(f)
    return f"{len(df)}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    h, tks = keys(), tickers()
    t0, none = time.time(), []
    with ThreadPoolExecutor(a.workers) as ex:
        def safe(t):
            try:
                return job(t, h, a.update)
            except Exception as e:                  # one bad stock never stops the run; rerun to retry
                return f"error {type(e).__name__}: {e}"[:200]
        for i, (tk, res) in enumerate(zip(tks, ex.map(safe, tks)), 1):
            if res.startswith("error"):
                print(tk, res, flush=True)
            if res == "none":
                none.append(tk)
            if i % 25 == 0 or i == len(tks):
                print(f"{i}/{len(tks)} done, {(time.time() - t0) / 60:.0f} min", flush=True)
    (OUT / "_no_data.txt").write_text("\n".join(none) + "\n")
    print(f"no data for {len(none)}: {' '.join(none)}")


if __name__ == "__main__":
    main()
