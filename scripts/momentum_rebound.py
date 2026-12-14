"""Momentum + rebound in one bot (2026-11-11, user idea): a stock the momentum bot sold that then
bounces gets priority for a buy.

Base: the live Momentum 10 (top 10 by 9-month gain, monthly re-pick, stayers kept). A 'bounce' is the
Rebound bot's day pattern: opens 2%+ above the prior close and closes above its open. Three kinds:
plain; from a dip (prior close 10%+ under the 3-month high close); under the 200-day average (the
Rebound bot's own signal). See scripts/momentum_exits.bounces and the rb= option of its sim().

First a direct check with no trading rules: the next-month gain after a bounce, minus the average
stock's over the same days, for former holdings, for the leaders, and for all stocks. Then the rules:
  A. at the re-pick a former holding that bounced gets a free slot before the usual newcomers
  B. bought back mid-month at the next open after the bounce, paid for by the weakest holding
  C. a holding out of the top 10 is not sold if it just bounced
  D. any leader that bounced (not only former holdings) gets a free slot first
  E. the main version of each on Momentum 7
Six data sets, before and after 25% tax.

Usage: python -m scripts.momentum_rebound [--workers 3] -> reports/momentum_rebound.md
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import momentum_exits as mx
from scripts import momentum_study as ms
from scripts import momentum_swings as sw
from scripts import momentum_whipsaw as wh
from scripts import momentum_world as mw

REPORT = ms.REPORT.with_name("momentum_rebound.md")
KINDS = {"gap": "Bounce", "dip": "Bounce from a dip", "b200": "Bounce under the 200-day average"}
M7 = dict(top=7, keep_rank=7)


def rb(mode, kind="gap", watch=3, max_rank=30, **kw):
    return dict(rb=dict(mode=mode, kind=kind, watch=watch, max_rank=max_rank, **kw))


TESTS = {
    "A. At the re-pick, a former holding that bounced in the last month gets a free slot first": {
        "Plain (live bot)": {},
        "Sold in the last 3 months, now in the top 30": rb("pick"),
        "Sold in the last 3 months, now in the top 20": rb("pick", max_rank=20),
        "Sold in the last 3 months, any rank": rb("pick", max_rank=None),
        "Sold in the last 6 months, now in the top 30": rb("pick", watch=6),
        "Bounce from a dip, sold in the last 3 months, top 30": rb("pick", "dip"),
        "Bounce under the 200-day average, sold in the last 6 months, any rank": rb("pick", "b200", 6, None),
    },
    "B. Mid-month: bought back at the next open after the bounce, paid for by selling the weakest holding": {
        "Plain (live bot)": {},
        "Sold in the last 3 months, now in the top 30": rb("daily"),
        "Sold in the last month, now in the top 30": rb("daily", watch=1),
        "Sold in the last 3 months, only if it ranks above the weakest holding": rb("daily", max_rank=None, better=True),
        "Bounce from a dip, sold in the last 3 months, top 30": rb("daily", "dip"),
        "Bounce under the 200-day average, sold in the last 6 months, any rank": rb("daily", "b200", 6, None),
    },
    "C. A holding out of the top 10 is not sold if it just bounced": {
        "Plain (live bot)": {},
        "Bounce in the last month, still in the top 30": rb("keep"),
        "Bounce in the last 2 weeks, still in the top 30": rb("keep", recent=10),
        "Bounce from a dip in the last month, still in the top 30": rb("keep", "dip"),
        "Bounce in the last month, any rank": rb("keep", max_rank=None),
    },
    "D. Any leader that bounced in the last month (not only former holdings) gets a free slot first": {
        "Plain (live bot)": {},
        "Any top-15 stock that bounced": rb("pick", watch=None, max_rank=15),
        "Any top-20 stock that bounced": rb("pick", watch=None, max_rank=20),
        "Any top-30 stock that bounced": rb("pick", watch=None, max_rank=30),
        "Any top-20 stock that bounced from a dip": rb("pick", "dip", None, 20),
        "Any top-20 stock that bounced in the last 2 weeks": rb("pick", watch=None, max_rank=20, recent=10),
    },
    "E. The same on Momentum 7": {
        "Momentum 7 (live bot 2)": M7,
        "A: former holding that bounced gets a free slot first (top 30)": {**M7, **rb("pick")},
        "B: bought back mid-month (top 30)": {**M7, **rb("daily")},
        "C: not sold if it bounced in the last month (top 30)": {**M7, **rb("keep")},
        "D: any top-20 stock that bounced gets a free slot first": {**M7, **rb("pick", watch=None, max_rank=20)},
    },
}


def _after(mkt):
    """Gain over the 21 trading days from the open after a bounce, minus the average live stock's over
    the same days. Groups: former holdings of plain Momentum 10 (first bounce within 3 months of the
    sale, before any buy-back); the same stocks on every day of that window (no bounce needed); top-30
    stocks by 9-month gain (on bounce days, and on every day); all stocks."""
    cal, _S, A, live, slip, spread = sw._load(mkt)
    _tks, O, C, _D = A
    T, N = C.shape
    ev = []
    mx.sim(cal, A, live, slip=slip, spread=spread, events=ev)
    fwd = np.full((T, N), np.nan)
    a, b = O[1:T - 21], O[22:]
    with np.errstate(invalid="ignore", divide="ignore"):
        fwd[:T - 22] = np.where((a > 0) & (b > 0), b / a - 1, np.nan)
    fwd[~live] = np.nan
    ex = fwd - np.nanmean(fwd, axis=1, keepdims=True)
    top30 = np.zeros((T, N), bool)
    for t in range(252, T):
        sc = np.where(live[t], np.nan_to_num(mx.mc.scores(C, t, 189, 0), nan=-np.inf), -np.inf)
        top30[t, np.argsort(-sc)[:30]] = True
    buys = {}
    for e in ev:
        if e[0] == "buy":
            buys.setdefault(e[2], []).append(e[1])
    wins = []                                              # (stock, first day, last day) after each sale
    for e in ev:
        if e[0] == "sell":
            nxt = min([d for d in buys.get(e[2], []) if d > e[1]], default=T)
            wins.append((e[2], e[1], min(e[1] + 63, nxt - 1)))
    stat = lambda x: (float(np.nanmean(x)) * 100, float(np.nanmedian(x)) * 100, int(np.isfinite(x).sum())) \
        if np.isfinite(x).any() else (0.0, 0.0, 0)
    out = {"Former holding, any day (no bounce needed)": {
        "all": stat(np.concatenate([ex[s:e + 1, j] for j, s, e in wins if e >= s] or [np.array([np.nan])]))},
        "Top-30 stock by 9-month gain, any day (no bounce needed)": {"all": stat(ex[top30])}}
    for kind in KINDS:
        sig = mx.bounces(O, C, kind)
        first = []
        for j, s, e in wins:
            d = np.flatnonzero(sig[s:e + 1, j])
            if len(d):
                first.append(ex[s + d[0], j])
        out.setdefault("Former holding, first bounce after the sale", {})[kind] = stat(np.array(first or [np.nan]))
        out.setdefault("Top-30 stock by 9-month gain", {})[kind] = stat(ex[sig & top30])
        out.setdefault("Any stock", {})[kind] = stat(ex[sig & live])
    return mkt, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        E = dict(ex.map(_after, mw.ORDER))
    wh.run(TESTS, REPORT, "# Momentum + rebound: a sold stock that bounces gets priority (six data sets)", a.workers)
    H = "| Group | Signal | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    L = ["", "## Direct check, no trading rules: the month after a bounce", "",
         "Average gain over the 21 trading days from the next open, minus the average stock's over the same "
         "days (median; number of cases). 'Former holding' = sold by plain Momentum 10 in the last 3 months "
         "and not bought back yet.", "", H, "|---|---|" + "---|" * len(mw.ORDER)]
    for g in E[mw.ORDER[0]]:
        for k in E[mw.ORDER[0]][g]:
            L.append(f"| {g} | {KINDS.get(k, '—')} | " + " | ".join(
                "{:+.1f}% ({:+.1f}%; {})".format(*E[m][g][k]) for m in mw.ORDER) + " |")
    with REPORT.open("a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
