"""Intraday round 2 (2026-11-17): fewer, bigger trades, so the 0.10% per side cost (0.2% a round trip) can
be beaten. 5-minute bars, SPY / QQQ / AAPL / NVDA, 2020 - Nov 2026. Learn 2020-23, test 2024-26.

Move sizes are in units of the stock's own average daily range (ATR% = mean (high-low)/close of the
prior 20 days), so one rule fits a calm index fund and a wild stock alike.

  Dip buy        at time T (12:00 / 14:00 / 15:55) the price is k x ATR or more below the prior close: buy;
                 sell at the close (same day), the next open, or the next close.
  Afternoon run  at 12:00 up k x ATR from the open and above the day's VWAP: buy, sell at the close.
                 (Short = mirror.)
  Loud ORB       opening-range breakout (first 30 min) only on days whose first-30-min volume is m x its
                 20-day average; stop = other side of the range; sell at the close.
  Prior-high     after 10:00 a 5-min close above yesterday's high (opened below it), stock above its 50-day
                 average: buy; stop = yesterday's close; sell at the close.
  Overnight      buy at the 15:55 bar's close, sell at the next open; only when the stock closed below its
                 5-day average but above its 100-day average (pullback in an uptrend).

Usage: python -m scripts.intraday_play2 -> reports/intraday_play2.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import intraday_play as ip

COST = 0.0010
REPORT = ip.REPORT.with_name("intraday_play2.md")
TKS = ("SPY", "QQQ", "AAPL", "NVDA")


def prep(tk):
    D = ip.days(tk)
    dc = np.array([x["c"][-1] for x in D])
    rng = np.array([(x["h"].max() - x["l"].min()) / x["c"][-1] for x in D])
    dh = np.array([x["h"].max() for x in D])
    v30 = np.array([x["v"][:6].sum() for x in D])
    s = pd.Series(dc)
    atr = pd.Series(rng).shift(1).rolling(20).mean().to_numpy()
    for i, x in enumerate(D):
        x.update(atr=atr[i], pc=dc[i - 1] if i else np.nan, ph=dh[i - 1] if i else np.nan,
                 v30avg=pd.Series(v30).shift(1).rolling(20).mean().iloc[i], v30=v30[i],
                 sma5=s.rolling(5).mean().iloc[i], sma50=s.shift(1).rolling(50).mean().iloc[i],
                 sma100=s.rolling(100).mean().iloc[i],
                 nxt=(D[i + 1]["o"][0], D[i + 1]["c"][-1]) if i + 1 < len(D) else None)
    return [x for x in D if not np.isnan(x["atr"]) and not np.isnan(x["sma100"])]


def at(t, hhmm):
    """index of the bar that ends at hh:mm (starts 5 minutes before)."""
    m = hhmm // 100 * 60 + hhmm % 100 - 5
    i = np.searchsorted(t, m)
    return i if i < len(t) and t[i] == m else None


def run(D):
    R = {}
    add = lambda k, d, r: R.setdefault(k, []).append((d, r))
    for x in D:
        day, t, o, h, l, c, a = x["day"], x["t"], x["o"], x["h"], x["l"], x["c"], x["atr"]
        op, cl, pc = o[0], c[-1], x["pc"]
        # dip buy
        for T in (1200, 1400, 1600):
            i = at(t, T)
            if i is None:
                continue
            ent = c[i]
            down = (pc - ent) / pc / a
            for k in (0.75, 1.0, 1.5):
                if down >= k:
                    tag = f"Dip buy {T // 100}:{T % 100:02d} {k}xATR"
                    if T < 1600:
                        add(tag + " -> close", day, cl / ent - 1)
                    if x["nxt"]:
                        add(tag + " -> next open", day, x["nxt"][0] / ent - 1)
                        add(tag + " -> next close", day, x["nxt"][1] / ent - 1)
        # afternoon run
        i = at(t, 1200)
        if i is not None:
            cumv = np.cumsum(x["vw"] * x["v"]) / np.cumsum(x["v"])
            mv = (c[i] - op) / op / a
            for k in (0.5, 0.75, 1.0):
                if mv >= k and c[i] > cumv[i]:
                    add(f"Afternoon run long {k}xATR", day, cl / c[i] - 1)
                if mv <= -k and c[i] < cumv[i]:
                    add(f"Afternoon run short {k}xATR", day, c[i] / cl - 1)
        # loud ORB
        hi, lo = h[:6].max(), l[:6].min()
        for m in (1.5, 2.0, 3.0):
            if x["v30"] >= m * x["v30avg"]:
                for j in range(6, len(c) - 1):
                    if c[j] > hi:
                        hit = np.flatnonzero(l[j + 1:] <= lo)
                        add(f"Loud ORB long vol {m}x", day, (lo if len(hit) else cl) / c[j] - 1)
                        break
                    if c[j] < lo:
                        hit = np.flatnonzero(h[j + 1:] >= hi)
                        add(f"Loud ORB short vol {m}x", day, c[j] / (hi if len(hit) else cl) - 1)
                        break
        # prior-day high breakout
        if op < x["ph"] and pc > x["sma50"]:
            for j in range(6, len(c) - 1):
                if c[j] > x["ph"]:
                    hit = np.flatnonzero(l[j + 1:] <= pc)
                    add("Prior-high breakout, trend up", day, (pc if len(hit) else cl) / c[j] - 1)
                    break
        # overnight pullback in an uptrend
        if x["nxt"] and x["sma100"] < cl < x["sma5"]:
            add("Overnight: pullback in uptrend", day, x["nxt"][0] / cl - 1)
        if x["nxt"]:
            add("Overnight: every day", day, x["nxt"][0] / cl - 1)
    return R


def stats(rows):
    r = np.array([x[1] for x in rows]) - 2 * COST
    y = np.array([x[0].year for x in rows])
    g = lambda m: (np.prod(1 + r[m]) - 1) * 100 if m.any() else float("nan")
    return dict(n=len(r), win=(r > 0).mean() * 100, avg=r.mean() * 100, total=g(y > 0),
                learn=g(y <= 2023), test=g(y >= 2024), avg_l=r[y <= 2023].mean() * 100 if (y <= 2023).any() else np.nan,
                avg_t=r[y >= 2024].mean() * 100 if (y >= 2024).any() else np.nan)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = {tk: {k: stats(v) for k, v in run(prep(tk)).items()} for tk in TKS}
    names = sorted({k for r in res.values() for k in r}, key=lambda k: list(res["SPY"]).index(k) if k in res["SPY"] else 999)
    L = ["# Intraday round 2: fewer, bigger trades (cost 0.10% per side)", "",
         "Each cell: total after costs (all trades compounded, all money in one stock) and trades; avg = average "
         "result per trade after costs. 'Learn+' = stocks (of 4) with a positive average in 2020–23; 'Both+' = "
         "positive in 2020–23 and in 2024–26.", "",
         "| Idea | " + " | ".join(TKS) + " | Learn+ | Both+ |", "|---|" + "---|" * (len(TKS) + 2)]
    for k in names:
        cells, lp, bp = [], 0, 0
        for tk in TKS:
            s = res[tk].get(k)
            if not s:
                cells.append("—")
                continue
            cells.append(f"{s['total']:+.0f}% ({s['n']}; avg {s['avg']:+.2f}%; {s['learn']:+.0f}/{s['test']:+.0f})")
            lp += s["avg_l"] > 0
            bp += (s["avg_l"] > 0) and (s["avg_t"] > 0)
        L.append(f"| {k} | " + " | ".join(cells) + f" | {lp} | {bp} |")
    L += ["", "Cell = total (trades; average per trade; 2020–23 / 2024–26 totals). Buy & hold: SPY +129%, QQQ +209%, "
          "AAPL +376%, NVDA +2516%."]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
