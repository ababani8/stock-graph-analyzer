"""Two user ideas for momentum (2026-11-04), on the six data sets, main version top 10 / monthly / no skip:

A. Gain measured over 3 months, next to 6 / 9 / 12 months (stayers kept, as plain momentum).
B. Bigger stakes for higher ranks, reset to the target sizes at every monthly re-pick:
   by rank (10, 9 ... 1 parts: #1 about 18%, #10 about 2%) or in proportion to the 9-month gain.
   Compared with equal stakes under the same monthly reset, and with plain momentum.
   Also: stayers kept as in plain momentum, but the newcomers split the cash by rank.

Usage: python -m scripts.momentum_more [--workers 3] -> reports/momentum_more.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import momentum_checks as mc
from scripts import momentum_study as ms
from scripts import momentum_world as mw
from scripts import swap_study as ss
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_more.md")
BASE = dict(top=10, skip=0, every=1)
TESTS = {
    "A. How far back the gain is measured": {
        "3 months": dict(look=63), "6 months": dict(look=126), "9 months (main)": dict(look=189),
        "12 months": dict(look=252)},
    "B. Stake size by rank (9 months, reset monthly)": {
        "Plain (stayers kept, main)": dict(look=189),
        "Equal stakes, reset monthly": dict(look=189, mode="rebal"),
        "By rank: 10, 9 … 1 parts": dict(look=189, mode="rebal", weight="rank"),
        "In proportion to the gain": dict(look=189, mode="rebal", weight="score"),
        "Stayers kept, newcomers by rank": dict(look=189, weight="rank")},
    "C. Fewer stocks (9 months, stayers kept)": {
        "Top 3": dict(look=189, top=3), "Top 5": dict(look=189, top=5), "Top 7": dict(look=189, top=7),
        "Top 10 (main)": dict(look=189)},
    "D. Number of stocks set by a bar (3 to 20 stocks, 9 months)": {
        "Top 10, plain (main)": dict(look=189),
        "Top 10, equal stakes reset monthly": dict(look=189, mode="rebal"),
        **{f"Gain ≥ {g:.0%}, {lab}": dict(look=189, bar=("gain", g, 3, 20), mode=md)
           for g in (0.3, 0.5, 1.0) for lab, md in (("reset monthly", "rebal"), ("make room", "fund"))},
        **{f"Gain ≥ {g:.0%} of the leader's, {lab}": dict(look=189, bar=("lead", g, 3, 20), mode=md)
           for g in (0.5, 0.75, 0.9) for lab, md in (("reset monthly", "rebal"), ("make room", "fund"))}},
}


def _job(mkt):
    ms._init(mkt)
    cal, S, _r20 = ms._G["d"]
    F, live_d = ms._G["F"], ms._G["live"]
    A = mc.arrays(S)
    live = np.column_stack([live_d[t] for t in A[0]])
    slip, spread = (ss.SLIP, 0.02) if mkt in w.US_LIKE else (w.WORLD_SLIP, 0.0)
    out = {"bh": w.buy_hold(cal, S)}
    for test, rows in TESTS.items():
        out[test] = {}
        for name, kw in rows.items():
            r = mc.fast(cal, A, live, F["nerv"], slip=slip, spread=spread, **{**BASE, **kw})
            out[test][name] = r
    for r in [out["bh"]] + [r for t in TESTS for r in out[t].values()]:
        r["learn"], r["test"] = w.halves(mkt, r["years"])
    return mkt, out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    R = dict(ProcessPoolExecutor(a.workers).map(_job, mw.ORDER))
    L = ["# Momentum: look-back, stake sizes and number of stocks (six data sets)", "",
         "Top 10, re-picked monthly, no skip. Fast simulator, costs as `reports/world_study.md`."]
    for test, rows in TESTS.items():
        ref = [n for n in rows if "main" in n][0]
        L += ["", f"## {test}", "", f"Total gain / worst drop. Bold = beats buy & hold; ▲ = beats '{ref}'.", "",
              "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " | Beats buy & hold | ▲ |",
              "|---|" + "---|" * (len(mw.ORDER) + 2)]
        L.append("| Buy and hold | " + " | ".join(f"{R[m]['bh']['total']:+.0f}% / {R[m]['bh']['drop']:.0f}%"
                                                  for m in mw.ORDER) + " | — | — |")
        for name in rows:
            cells, wb, wr = [], 0, 0
            for m in mw.ORDER:
                r, p = R[m][test][name], R[m][test][ref]
                b, up = r["total"] > R[m]["bh"]["total"], name != ref and r["total"] > p["total"]
                wb, wr = wb + b, wr + up
                t = f"{r['total']:+.0f}%"
                cells.append(f"{'**' + t + '**' if b else t}{' ▲' if up else ''} / {r['drop']:.0f}%")
            L.append(f"| {name} | " + " | ".join(cells) + f" | {wb} of 6 | {'—' if name == ref else wr} |")
        if test[0] in "CD":
            L += ["", "Stocks held: average (fewest–most)", "",
                  "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |", "|---|" + "---|" * len(mw.ORDER)]
            for name in rows:
                L.append(f"| {name} | " + " | ".join(f"{R[m][test][name]['avg_n']:.1f} ({R[m][test][name]['min_n']}–"
                                                     f"{R[m][test][name]['max_n']})" for m in mw.ORDER) + " |")
        L += ["", "Both halves (2019–23 / 2024–26; 2010–14 / 2015–18):", "",
              "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |", "|---|" + "---|" * len(mw.ORDER)]
        L.append("| Buy and hold | " + " | ".join(f"{R[m]['bh']['learn']:+.0f}% / {R[m]['bh']['test']:+.0f}%"
                                                  for m in mw.ORDER) + " |")
        for name in rows:
            L.append(f"| {name} | " + " | ".join(f"{R[m][test][name]['learn']:+.0f}% / {R[m][test][name]['test']:+.0f}%"
                                                 for m in mw.ORDER) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
