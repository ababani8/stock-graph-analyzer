"""swing_boost ideas 1 and 2b on the other data sets (2026-11-18). Rules unchanged.

Index + 3x boost on: SPY 2009-2019 (S&P 500 2010 set), TA-125, KOSPI, STOXX 600 (2018-26), and the S&P 400 set
(SPY as its index). Daily bars only: the decision uses the final close (no 15:50 price).
Momentum 10 + margin boost on each market's own momentum account, boosted by its own index's signal.
Leverage costs use US short rates (by year) for every market; 0.10% per side (US) / 0.11% (others).

Usage: python -m scripts.swing_boost_world -> reports/swing_boost_world.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import swing_boost as bo
from scripts import swing_books as sb
from scripts import swing_lab as sl
from scripts import swing_refine as sr
from scripts import world_fetch as wf
from scripts import world_study as w

REPORT = bo.REPORT.with_name("swing_boost_world.md")
RATE_OLD = {2009: 0.002, 2010: 0.002, 2011: 0.001, 2012: 0.001, 2013: 0.001, 2014: 0.001, 2015: 0.002,
            2016: 0.004, 2017: 0.010, 2018: 0.019, 2019: 0.022}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sb.RATE.update(RATE_OLD)
    L_ = ["# Boost ideas on other markets and years", "",
          "Index 1x, 3x while the signal is on (RSI(2) < 10 or Double 7s, above the 200-day average; decided on the close). "
          "Momentum 10 (9-month gain, monthly) x1, x1.5 / x2 on margin while its index signal is on. "
          "Target = 2x the index buy & hold over the same span.", "",
          "| Market | Version | Total | A year | Worst drop | Sharpe | Part 1 | Part 2 | Boost on | ≥ 2x index |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for mkt, title in w.MARKETS.items():
        if mkt == "us":
            continue
        cal, S, _ = w.load(mkt)
        C = pd.DataFrame({t: s["c"] for t, s in S.items()}, index=cal)
        C = C.where(C > 0)
        ix = pd.read_csv(wf.OUT / mkt / "history" / f"{wf.INDEX[mkt]}_daily.csv", index_col=0, parse_dates=True)["close"]
        ix = ix.reindex(cal).ffill()
        start, cut = cal[200], w.SPLIT.get(mkt, 2023)
        bo.START = sl.START = start
        bo.COST = sl.COST = sr.COST = 0.0010 if mkt in w.US_LIKE else 0.0011
        sig = bo.signals(ix, ix)
        r = ix.pct_change().fillna(0)

        def row(name, daily, on=None):
            c = (1 + daily).cumprod()
            s = sl.stats(c, [], start)
            a = c[c.index >= start]; a = a / a.iloc[0]
            p1 = a[a.index.year <= cut]
            return (name, s, (p1.iloc[-1] - 1) * 100, (a.iloc[-1] / p1.iloc[-1] - 1) * 100,
                    on[on.index >= start].mean() * 100 if on is not None else np.nan)

        res = [row("Index buy & hold", bo.boosted(r, sig["RSI(2)"] & False, 1, 1))]
        res.append(row("Index 3x buy & hold", bo.boosted(r, sig["RSI(2)"] & False, 3, 3)))
        for name in ("RSI(2)", "Double 7s", "RSI(2) or Double 7s"):
            res.append(row(f"Index 1x, 3x while {name}", bo.boosted(r, sig[name], 1, 3), sig[name]))
        m10 = sr.momentum_monthly(C, C.shift(1) / C.shift(190) - 1)
        rm = m10.pct_change().fillna(0)
        res.append(row("Momentum 10", bo.boosted(rm, sig["RSI(2)"] & False, 1, 1)))
        for name in ("RSI(2)", "RSI(2) or Double 7s"):
            for top in (1.5, 2.0):
                res.append(row(f"Momentum 10, {top}x while {name}", bo.boosted(rm, sig[name], 1, top, fund=False), sig[name]))
        res.append(row("Momentum 10, always 1.5x", bo.boosted(rm, sig["RSI(2)"] | True, 1.5, 1.5, fund=False)))
        tgt = 2 * res[0][1]["total"]
        for name, s, p1, p2, on in res:
            L_.append(f"| {title} | {name} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                      f"{p1:+.0f}% | {p2:+.0f}% | {'' if np.isnan(on) else f'{on:.0f}%'} | {'✅' if s['total'] >= tgt else ''} |")
        print("done", mkt, flush=True)
    REPORT.write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
