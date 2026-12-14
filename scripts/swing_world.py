"""Momentum dip on the six daily data sets (2026-11-18): rules unchanged from swing_refine.

Markets = world_study.MARKETS (S&P 500 2019 list, TA-125 2019, KOSPI 2017, Europe 2018, S&P 400 2018,
S&P 500 2010 list traded 2010-18). Daily bars (Yahoo), costs 0.10% per side in the US, 0.11% elsewhere
(no local taxes). First 200 days = warm-up. Benchmarks: equal-weight buy & hold of the same list and
plain Momentum 10 monthly (9-month gain).

Usage: python -m scripts.swing_world -> reports/swing_world.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import swing_refine as sr
from scripts import swing_study as ss
from scripts import world_study as w

REPORT = ss.REPORT.with_name("swing_world.md")
THROUGH = 0.0                                  # the low must go this far below the limit to count as filled
CONFIGS = [("Base: top 20, 9 months, dip 0.5, 10 slots", 20, 190, 0.5, 10),
           ("Top 50, 6 months, dip 0.3, 10 slots", 50, 127, 0.3, 10),
           ("Top 20, 6 months, dip 0.3, 10 slots", 20, 127, 0.3, 10),
           ("Best: top 50, 6 months, dip 0.3, 5 slots", 50, 127, 0.3, 5)]


def stats(c, trades, start, cut):
    c = c[c.index >= start]
    c = c / c.iloc[0]
    span = (c.index[-1] - c.index[0]).days / 365.25
    a = c[c.index.year <= cut]
    tr = [x for x in trades if x[0] >= start]
    r = np.array([x[1] for x in tr]) if tr else np.zeros(1)
    return dict(total=(c.iloc[-1] - 1) * 100, cagr=(c.iloc[-1] ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, p1=(a.iloc[-1] - 1) * 100,
                p2=(c.iloc[-1] / a.iloc[-1] - 1) * 100, n=len(tr), avg=r.mean() * 100)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    global REPORT, THROUGH
    if len(sys.argv) > 1:
        THROUGH = float(sys.argv[1])
        REPORT = REPORT.with_name(f"swing_world_through{THROUGH:g}.md")
    L_ = ["# Momentum dip on six markets", "",
          "Rules unchanged from `swing_refine`. Daily bars; costs 0.10% per side (US) / 0.11% (others), no "
          "local taxes. 'Touch = fill' at the limit price (see the caveat in swing_refine).", ""]
    summary = []
    for mkt, title in w.MARKETS.items():
        cal, S, _ = w.load(mkt)
        P = {k: pd.DataFrame({t: s[k] for t, s in S.items()}, index=cal) for k in "ohlc"}
        O, H, L, C = P["o"], P["h"], P["l"], P["c"]
        for k in "ohlc":
            P[k] = P[k].where(C > 0)
        O, H, L, C = P["o"], P["h"], P["l"], P["c"]
        sr.COST = 0.0010 if mkt in w.US_LIKE else 0.0011
        pc = C.shift(1)
        tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
        P["atr"] = tr.rolling(14).mean()
        atr_prev = P["atr"].shift(1)
        sma5 = C.rolling(5).mean()
        ok = C.notna() & ((C > 5) if mkt in w.US_LIKE else True)
        start = cal[200]
        cut = w.SPLIT.get(mkt, 2023)
        l1, l2 = ("2010–14", "2015–18") if mkt == "sp2010" else (f"{start.year}–23", "2024–26")
        L_ += [f"## {title}", "", f"{len(S)} stocks, {start:%b %Y} – {cal[-1]:%b %Y}.", "",
               f"| Version | Total | A year | Worst drop | {l1} | {l2} | Trades | Avg per trade |",
               "|---|---|---|---|---|---|---|---|"]
        for name, top, lb, k, slots in CONFIGS:
            m = C.shift(1) / C.shift(lb) - 1
            lvl = pc - k * atr_prev
            hit = (m.rank(axis=1, ascending=False) <= top) & ok & (L <= lvl * (1 - THROUGH))
            e = np.minimum(lvl, O).where(hit)
            e.loc[e.index < start] = np.nan
            cv, trd, _ = sr.simulate(P, e, m.fillna(-np.inf), sma=sma5, slots=slots)
            s = stats(cv, trd, start, cut)
            summary.append((mkt, name, s))
            L_.append(f"| {name} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['p1']:+.0f}% | "
                      f"{s['p2']:+.0f}% | {s['n']} | {s['avg']:+.2f}% |")
            print(mkt, name, f"{s['total']:+.0f}% {s['cagr']:+.1f}%/yr drop {s['drop']:.0f}%", flush=True)
        mom = sr.momentum_monthly(C, C.shift(1) / C.shift(190) - 1)
        ew = (C.pct_change(fill_method=None).mean(axis=1).fillna(0) + 1).cumprod()
        for name, c in (("Momentum 10, monthly", mom), ("Equal-weight buy & hold", ew)):
            s = stats(c, [], start, cut)
            summary.append((mkt, name, s))
            L_.append(f"| *{name}* | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['p1']:+.0f}% | "
                      f"{s['p2']:+.0f}% | | |")
        L_.append("")
    names = [c[0] for c in CONFIGS] + ["Momentum 10, monthly", "Equal-weight buy & hold"]
    L_ += ["## A year, all markets", "", "| Version | " + " | ".join(w.MARKETS) + " |", "|---|" + "---|" * len(w.MARKETS)]
    for n in names:
        L_.append(f"| {n} | " + " | ".join(f"{s['cagr']:+.1f}%" for m in w.MARKETS for (mm, nn, s) in summary
                                           if mm == m and nn == n) + " |")
    REPORT.write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
