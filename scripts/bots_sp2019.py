"""Run the current bots' engine over the 2019 S&P 500 list (2019–2026) in parallel.

Saves every bot trade to data/bots_sp2019_trades.pkl as
{ticker: {fill_day: (fill_day, entry, exit_day, exit_px)}} for pool().
Slow (~0.1 s per stock-day); engine output is cached in .cache/plans.

Usage: python -m scripts.bots_sp2019 [--workers 14]
"""
from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history_sp2019"
OUT = ROOT / "data" / "bots_sp2019_trades.pkl"
OUT_HONEST = ROOT / "data" / "bots_sp2019_trades_honest.pkl"


def load(tk: str, spy_index) -> pd.DataFrame | None:
    p = HIST / f"{tk}_daily.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    if df.index[0] > spy_index[0] + pd.Timedelta(days=7):      # needs the full history
        return None
    return df.reindex(spy_index).ffill()


def one(tk: str, honest: bool = False):
    warnings.filterwarnings("ignore")
    from scripts.replay import START, ExitRules, find_trades, precompute
    spy = pd.read_csv(HIST / "SPY_daily.csv", index_col=0, parse_dates=True)
    df = load(tk, spy.index)
    if df is None:
        return tk, None
    bt = {}
    for tr in find_trades(df, precompute(tk, df), START, rules=ExitRules(honest_fills=honest)):
        if tr.fill_day is None:
            continue
        k, px, _ = tr.fixed if tr.fixed else (len(df) - 1, float(df["close"].iloc[-1]), "")
        bt[tr.fill_day] = (tr.fill_day, tr.entry, k, px)
    return tk, bt


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--honest", action="store_true", help="realistic fills (see ExitRules.honest_fills)")
    args = ap.parse_args()
    from scripts.universe_sim import read_universe
    tickers = read_universe(ROOT / "data" / "universe_sp500_2019.txt")
    out = {}
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(one, tk, args.honest) for tk in tickers]
        for i, f in enumerate(as_completed(futs), 1):
            tk, bt = f.result()
            if bt is not None:
                out[tk] = bt
            print(f"{i}/{len(tickers)} {tk}", flush=True)
    out_path = OUT_HONEST if args.honest else OUT
    with open(out_path, "wb") as fh:
        pickle.dump(out, fh)
    print(f"written: {out_path} ({len(out)} stocks, {sum(len(v) for v in out.values())} trades)")


if __name__ == "__main__":
    main()
