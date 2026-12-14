"""Step 2 of the moving-average study (scripts/sma_study): change only the B signal's trend
filter (close < N-day average instead of the 200-day) for the other rebound bots. Grade 3's
depth stays "20% under the 200-day average". Realistic costs, BBT/IR/AIV excluded.

Bots: Rebound (10 equal slots, no grade), Rebound Select 33 / 50 / 100, Select 50 Swap,
Select 50 Wide (group-rebound flags from data/results_sp2019/pair_signals.parquet).
Usage: python -m scripts.sma_others [--workers 3] -> reports/sma_others.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import pair_account as pa
from scripts import pair_study as ps
from scripts import sma_study as sm
from scripts import swap_study as ss
from scripts import verify_independent as v

REPORT = v.ROOT / "reports" / "sma_others.md"
LENS = (20, 30, 40, 50, 60, 75, 100, 125, 150, 200)
BOTS = ("Rebound", "Rebound Select", "Rebound Select 50", "Rebound Select 100",
        "Rebound Select 50 Swap", "Rebound Select 50 Wide")
_G = {}


def _init():
    cal, S, r20 = v.load(ss.EXCLUDE)
    sm.prepare(S)
    sig = pd.read_parquet(ps.CACHE)
    g = sig.conf_corr_g2 >= 2
    _G.update(d=(cal, S, r20), conf=set(zip(sig.loc[g, "tk"], sig.loc[g, "t"])))


def _run(job):
    bot, n = job
    cal, S, r20 = _G["d"]
    with np.errstate(invalid="ignore"):
        for s in S.values():
            s["B"] = s["bounce"] & (s["c"] < s["sma"][n])
    if bot == "Rebound":
        r = sm.simulate(cal, S, r20, n, 200, 0.0, conc=None, graded=False)
        r["train"] = r["learn"]
    elif bot in ("Rebound Select", "Rebound Select 50", "Rebound Select 100"):
        conc = {"Rebound Select": 1 / 3, "Rebound Select 50": 0.5, "Rebound Select 100": 1.0}[bot]
        r = sm.simulate(cal, S, r20, n, 200, 0.20, conc=conc)
        r["train"] = r["learn"]
    elif bot == "Rebound Select 50 Swap":
        r = ss.simulate(cal, S, r20, 0.5, "deep", "score_loser")
    else:
        r = pa.simulate(cal, S, r20, 0.5, _G["conf"], "5 ATR / 40d", "confirmed", False)
    return job, r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = [(b, n) for b in BOTS for n in LENS]
    res = {}
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for job, r in ex.map(_run, jobs):
            res[job] = r
            print(job, f"train {r['train']:+.0f}% test {r['test']:+.0f}% total {r['total']:+.0f}% "
                       f"drop {r['drop']:.0f}% trades {r['trades']}", flush=True)
    L = ["# Moving-average length, step 2 — the signal's trend filter for every rebound bot", "",
         "Only the B signal's filter changes: close < N-day average (today 200). Grade 3 still needs "
         "20% under the 200-day average. Realistic costs, BBT/IR/AIV excluded. "
         "Learn = 2019–23, test = 2024–26.", ""]
    for b in BOTS:
        L += [f"## {b}", "", "| Filter N | 2019–23 | 2024–26 | Total | Per year | Worst drop | Trades |",
              "|---|---|---|---|---|---|---|"]
        for n in LENS:
            r = res[(b, n)]
            mark = " (today)" if n == 200 else ""
            L.append(f"| {n}{mark} | {r['train']:+.0f}% | {r['test']:+.0f}% | {r['total']:+.0f}% "
                     f"| {r['per_year']:.1f}% | {r['drop']:.0f}% | {r['trades']} |")
        L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
