"""Idea A of swing_lab (momentum close dip) on the six daily data sets (2026-11-18).

Same engine and rules as swing_lab. These sets have daily bars only, so the decision uses the final
close instead of the 15:50 price (a small optimism; the US row on 5-minute data shows the strict number).
Costs 0.10% (US) / 0.11% (others). Random check = 20 runs, same entries per day, random stocks from the top 50.

Usage: python -m scripts.swing_lab_world -> reports/swing_lab_world.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import swing_lab as sl
from scripts import swing_refine as sr
from scripts import world_study as w

REPORT = sl.REPORT.with_name("swing_lab_world.md")


def run(D, start, cut, k):
    O, H, L, C, c50 = (D[x] for x in ("o", "h", "l", "c", "c50"))
    pc = C.shift(1)
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    atr_prev = tr.rolling(14).mean().shift(1)
    ok = C.notna() & c50.notna() & (pc > 0)
    mom6 = pc / C.shift(127) - 1
    elig = (mom6.rank(axis=1, ascending=False) <= 50) & ok
    sma5 = ((C.shift(1).rolling(4).sum() + c50) / 5).to_numpy()
    ca = c50.to_numpy()
    sig = elig & (c50 <= pc - k * atr_prev) & (C.index >= start)[:, None]
    kw = dict(slots=10, exit_close=lambda t, j, p: ca[t, j] > sma5[t, j], max_days=10)
    sl.START = start
    cv, trd = sl.simulate(D, sig, mom6.fillna(-np.inf), **kw)
    s = sl.stats(cv, trd, start)
    a = cv[cv.index >= start]; a = a / a.iloc[0]
    p1 = a[a.index.year <= cut]
    s["p1"], s["p2"] = (p1.iloc[-1] - 1) * 100, (a.iloc[-1] / p1.iloc[-1] - 1) * 100
    r = sl.random_check(D, sig, elig, kw)
    s["rnd"], s["rmed"] = np.mean(np.array(r) < s["total"]) * 100, np.median(r)
    return s, cv


def bench(c, start, cut):
    s = sl.stats(c, [], start)
    a = c[c.index >= start]; a = a / a.iloc[0]
    p1 = a[a.index.year <= cut]
    s["p1"], s["p2"] = (p1.iloc[-1] - 1) * 100, (a.iloc[-1] / p1.iloc[-1] - 1) * 100
    return s


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sl.COST0 = sl.COST
    global REPORT
    REPORT = REPORT.with_name(REPORT.stem + sl.SUFFIX + ".md")
    L_ = ["# Momentum close dip on six markets (honest engine)", "",
          "Top 50 by 6-month gain; down 1 ATR (or 0.5) from the prior close -> buy at the close; sell at the first "
          "close above the 5-day average or after 10 days; 10 slots. Random = share of 20 random-stock runs beaten "
          "(median random in brackets). Daily data: decision on the final close (5-minute US row: 15:50 price).", "",
          "| Market | Version | Total | A year | Worst drop | Sharpe | Part 1 | Part 2 | Trades | Avg per trade | Random |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for mkt, title in w.MARKETS.items():
        cal, S, _ = w.load(mkt)
        D = {x: pd.DataFrame({t: s[x] for t, s in S.items()}, index=cal) for x in "ohlc"}
        D = {x: v.where(D["c"] > 0) for x, v in D.items()}
        D["c50"], D["h50"], D["l50"] = D["c"], D["h"], D["l"]
        sl.COST = (0.0010 if mkt in w.US_LIKE else 0.0011) if not sl.SUFFIX else sl.COST0
        start, cut = cal[200], w.SPLIT.get(mkt, 2023)
        for k in (1.0, 0.5):
            s, _ = run(D, start, cut, k)
            L_.append(f"| {title} | dip {k} ATR | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                      f"{s['p1']:+.0f}% | {s['p2']:+.0f}% | {s['n']} | {s['avg']:+.2f}% | {s['rnd']:.0f}% ({s['rmed']:+.0f}%) |")
            print(L_[-1], flush=True)
        sr.COST = sl.COST
        C = D["c"]
        for name, c in (("Momentum 10, monthly", sr.momentum_monthly(C, C.shift(1) / C.shift(190) - 1)),
                        ("Equal-weight buy & hold", (C.pct_change(fill_method=None).mean(axis=1).fillna(0) + 1).cumprod())):
            s = bench(c, start, cut)
            L_.append(f"| {title} | *{name}* | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                      f"{s['p1']:+.0f}% | {s['p2']:+.0f}% | | | |")
    REPORT.write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
