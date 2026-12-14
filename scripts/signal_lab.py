"""Test candidate buy signals: what happens in the N days after each one?

Every signal is decided at the close of day t using only data up to day t,
and bought at that close. Compared with: buying on a random day, the stock's
normal drift (full-period rise spread evenly over the days), and the current bots.

Usage:
    python -m scripts.signal_lab            # 5-day window
    python -m scripts.signal_lab --days 10
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import pandas as pd

from scripts.replay import START, find_trades, load_daily, precompute
from scripts.universe_sim import read_universe

ROOT = Path(__file__).resolve().parent.parent


def rsi(close: pd.Series, n: int) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def features(df: pd.DataFrame) -> pd.DataFrame:
    c, v = df["close"], df["volume"]
    f = pd.DataFrame(index=df.index)
    f["sma50"], f["sma200"] = c.rolling(50).mean(), c.rolling(200).mean()
    f["ema20"], f["ema50"] = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    f["rsi2"] = rsi(c, 2)
    f["hi20_prev"] = df["high"].rolling(20).max().shift(1)
    f["vol20"] = v.rolling(20).mean().shift(1)
    f["hi252"] = df["high"].rolling(252, min_periods=200).max()
    f["ret63"] = c / c.shift(63) - 1
    return f


SIGNALS = {
    "1 Pullback in uptrend (RSI2 < 10, above 200-day avg)":
        lambda df, f: (df["close"] > f["sma200"]) & (f["rsi2"] < 10),
    "2 Three down days in uptrend (50d > 200d)":
        lambda df, f: (df["close"] > f["sma200"]) & (f["sma50"] > f["sma200"])
        & (df["close"].diff() < 0) & (df["close"].diff().shift(1) < 0)
        & (df["close"].diff().shift(2) < 0),
    "3 20-day high breakout on 1.5x volume":
        lambda df, f: (df["close"] > f["hi20_prev"]) & (df["volume"] > 1.5 * f["vol20"]),
    "4 Fresh trend (EMA20 crosses above EMA50)":
        lambda df, f: (f["ema20"] > f["ema50"]) & (f["ema20"].shift(1) <= f["ema50"].shift(1)),
    "5 Leader near its high (top-20% 3-mo return, within 5% of 1-yr high)":
        None,   # cross-sectional, filled in main()
}


def outcome(df, t: int, n: int):
    """(max gain %, max dip %, close day n %, rule +5%/-3% result) buying at close of t."""
    e = float(df["close"].iloc[t])
    w = df.iloc[t + 1:t + 1 + n]
    hi = (float(w["high"].max()) / e - 1) * 100
    lo = (float(w["low"].min()) / e - 1) * 100
    cl = (float(w["close"].iloc[-1]) / e - 1) * 100
    rule = cl
    for _, r in w.iterrows():
        if r["low"] <= e * 0.97:
            rule = -3.0
            break
        if r["high"] >= e * 1.05:
            rule = 5.0
            break
    return hi, lo, cl, rule, t


def dedupe(days: list[int], n: int) -> list[int]:
    """Count a signal once: ignore repeats on the same stock within the next n days."""
    out, last = [], -10**9
    for t in days:
        if t > last + n:
            out.append(t)
            last = t
    return out


def row(name, rows, mid_t):
    if not rows:
        return f"| {name} | 0 | | | | | | | | | |"
    hi, lo, cl, rule = ([r[i] for r in rows] for i in range(4))
    h1 = [r[2] for r in rows if r[4] < mid_t]
    h2 = [r[2] for r in rows if r[4] >= mid_t]
    reach = lambda x: sum(1 for m in hi if m >= x) / len(hi) * 100  # noqa: E731
    m = lambda xs: f"{st.mean(xs):+.2f}%" if xs else "–"  # noqa: E731
    return (f"| {name} | {len(rows)} | {st.mean(hi):+.1f}% | {st.mean(lo):+.1f}% "
            f"| **{st.mean(cl):+.2f}%** | {sum(1 for c in cl if c > 0)/len(cl)*100:.0f}% "
            f"| {reach(3):.0f}% | {reach(5):.0f}% | {st.mean(rule):+.2f}% | {m(h1)} | {m(h2)} |")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=5)
    args = ap.parse_args()
    N = args.days

    data = {}
    for tk in read_universe(ROOT / "data" / "universe_top100.txt"):
        df = load_daily(tk)
        if len(df) > START + 20:
            data[tk] = (df, features(df))

    # cross-sectional rank of 3-month return (same calendar day across all stocks)
    ret = pd.DataFrame({tk: f["ret63"] for tk, (_, f) in data.items()})
    pct_rank = ret.rank(axis=1, pct=True)

    res = {k: [] for k in SIGNALS}
    rnd, bots, drift = [], [], []
    mid_t = None
    for tk, (df, f) in data.items():
        last = len(df) - 1 - N
        mid_t = START + (last - START) // 2
        e0, e1 = float(df["close"].iloc[START]), float(df["close"].iloc[-1])
        drift.append(((e1 / e0) ** (N / (len(df) - 1 - START)) - 1) * 100)
        for name, fn in SIGNALS.items():
            if fn is None:
                mask = (pct_rank[tk].reindex(df.index) >= 0.8) & (df["close"] >= 0.95 * f["hi252"])
            else:
                mask = fn(df, f)
            days = [t for t in range(START, last + 1) if bool(mask.iloc[t])]
            res[name] += [outcome(df, t, N) for t in dedupe(days, N)]
        rnd += [outcome(df, t, N) for t in range(START, last + 1)]
        pre = precompute(tk, df)
        for tr in find_trades(df, pre, START):
            if tr.fill_day is not None and tr.fill_day <= last:
                bots.append(outcome(df, tr.fill_day, N))

    L = [f"# Candidate buy signals — the {N} trading days after the signal",
         "",
         "100 stocks, 2025-10-28 → 2026-10-23. Signal decided at the close using only past "
         "data; bought at that close. Repeats on the same stock within the window counted once.",
         f"Rule column = sell at +5% or stop at -3%, else sell at close of day {N}. "
         "1st/2nd half = avg close on day N for signals in each half of the year (is it stable?).",
         "",
         f"Stock's normal drift (full-period rise spread evenly): **{st.mean(drift):+.2f}% per {N} days** "
         "(avg of 100 stocks).",
         "",
         f"| Signal | N | Avg max gain | Avg max dip | Avg close day {N} | Up on day {N} "
         "| Reached +3% | Reached +5% | Rule +5/-3 | 1st half | 2nd half |",
         "|---|---|---|---|---|---|---|---|---|---|---|",
         row("Random day (any day)", rnd, mid_t),
         row("Current bots (for reference)", bots, mid_t)]
    for name, rows in res.items():
        L.append(row(name, rows, mid_t))
    text = "\n".join(L)
    print(text)
    out = ROOT / "reports" / f"signal_lab_{N}d.md"
    out.write_text(text, encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
