"""Momentum and idea 3b on the six data sets, with four versions fixed on 2026-11-03 before any
non-US result was seen (scripts/momentum_grid, RESEARCH_SUMMARY 5e):

1. Momentum, textbook: top 20, 12 months skipping the last month, monthly.
2. Momentum, both US splits agree: top 10, 9 months, no skip, monthly.
3. 3b textbook: version 1 + Select 50 rebounds only when the index is below its 200d avg, max 50%.
4. 3b full-period US pick: top 10, 9 months, no skip, every 3 months, rebounds always, max 50%.

Yardsticks: buy & hold of every stock on the list (dividends reinvested), the index itself (abroad a
price index, so without dividends), and today's Rebound Select 50. Costs as world_study.

Usage: python -m scripts.momentum_world [--workers 3] -> reports/momentum_world.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import momentum_study as ms
from scripts import sma_study as sm
from scripts import swap_study as ss
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_world.md")
ORDER = ("us", "sp400", "sp2010", "ta", "kospi", "europe")
SHORT = {"us": "S&P 500 2019–26 (design data)", "sp400": "US mid caps 2019–26", "sp2010": "S&P 500 2010–18",
         "ta": "Tel Aviv", "kospi": "Seoul", "europe": "Europe"}
VERSIONS = {
    "1. Momentum textbook": dict(base="mom", top=20, look=252, skip=21, every=1),
    "2. Momentum 10 / 9 months": dict(base="mom", top=10, look=189, skip=0, every=1),
    "3. 3b textbook": dict(base="mom", top=20, look=252, skip=21, every=1, overlay="sel", when="nervous", conc=0.5),
    "4. 3b US pick": dict(base="mom", top=10, look=189, skip=0, every=3, overlay="sel", when="always", conc=0.5),
}


def _job(mkt):
    ms._init(mkt)
    cal, S, r20 = ms._G["d"]
    F, live = ms._G["F"], ms._G["live"]
    us_like = mkt in w.US_LIKE
    ss.SPREAD = 0.02 if us_like else 0.0
    slip = ss.SLIP if us_like else w.WORLD_SLIP
    res = {"Buy and hold (all stocks)": w.buy_hold(cal, S), "Index": ms.fund_hold(cal, F, len(S)),
           "Rebound Select 50 (today)": sm.simulate(cal, S, r20, 200, 200, 0.20, conc=0.5, slip=slip)}
    for name, kw in VERSIONS.items():
        res[name] = ms.simulate(cal, S, r20, F, slip=slip, live=live, **kw)
    for r in res.values():
        r.pop("curve", None)
        r["learn"], r["test"] = w.halves(mkt, r["years"])
    return mkt, res, len(S)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    R = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for mkt, res, n in ex.map(_job, ORDER):
            R[mkt] = (res, n)
            print(mkt, {k: f"{r['total']:+.0f}%" for k, r in res.items()}, flush=True)
    names = list(next(iter(R.values()))[0])
    L = ["# Momentum and 3b on the six data sets (versions fixed before the test)", "",
         "Versions fixed on 2026-11-03 from the S&P 500 2019–26 only (`reports/momentum_grid.md`, "
         "`momentum_grid_3b.md`). Costs as `reports/world_study.md`. Index abroad = price index (no dividends). "
         "Parts: 2019–23 / 2024–26 (2010–14 / 2015–18).", "",
         "## Total gain", "", "| Data set | Stocks | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for m in ORDER:
        res, n = R[m]
        bh = res["Buy and hold (all stocks)"]["total"]
        cells = []
        for k in names:
            t = res[k]["total"]
            cells.append(f"**{t:+.0f}%**" if k[0].isdigit() and t > bh else f"{t:+.0f}%")
        L.append(f"| {SHORT[m]} | {n} | " + " | ".join(cells) + " |")
    L += ["", "Bold = beats buy & hold of all stocks.", ""]
    for m in ORDER:
        res, _n = R[m]
        a1, a2 = w.labels(m)
        L += [f"## {SHORT[m]}", "", f"| Strategy | Total | Per year | Worst drop | {a1} | {a2} | Rebound trades |",
              "|---|---|---|---|---|---|---|"]
        for k, r in res.items():
            L.append(f"| {k} | {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% | {r['learn']:+.0f}% "
                     f"| {r['test']:+.0f}% | {r.get('trades') or '—'} |")
        L.append("")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
