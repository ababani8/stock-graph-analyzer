"""Swap study: when the cash is used up and a better-scored grade-3 stock shows up, sell the
weakest holding at the next open and buy the new stock instead.

Built on the independent simulator (scripts/verify_independent): same rules, realistic costs
(0.1% per side + $0.02/share), BBT/IR/AIV excluded.
  score  how grade-3 stocks are compared: calm (-ATR%, current order), deep (further under the
         200d avg), quiet (lower volume vs 20d avg), deep+quiet (both, scaled)
  sell   which holding goes: 'score' = lowest score at its buy (if lower than the new stock's),
         'score_loser' = the same but only a holding that is below its buy price,
         'loser' = the holding with the worst return, if it is losing
A new stock "lacks cash" when it would get less than half of its full share (account x cap).
Swaps happen at the next open: the sale first, then the buy with the freed cash.

Usage: python -m scripts.swap_study [--workers 3]  -> reports/swap_study.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import verify_independent as v

SLIP, SPREAD, EXCLUDE = 0.001, 0.02, {"BBT", "IR", "AIV"}
SCORES = {"calm": lambda s, i: -s["atr"][i] / s["c"][i],
          "deep": lambda s, i: -s["deep"][i],
          "quiet": lambda s, i: -s["volr"][i],
          "deep+quiet": lambda s, i: -s["deep"][i] / 0.2 - s["volr"][i],
          "random": lambda s, i: s["rnd"][i]}
SELLS = ["none", "score", "score_loser", "loser"]
REPORT = v.ROOT / "reports" / "swap_study.md"
_G = {}


def simulate(cal, S, r20, conc, score_name, sell, lack=0.5, slip=SLIP, log=None):
    score = SCORES[score_name]
    start = 1000.0 * len(S)
    cash, pos, plan, to_sell, curve = start, [], [], set(), []
    n_trades = n_swaps = 0
    swap_pnl = []                     # (sold position's result from here, new position) tracked below
    last = len(cal) - 1
    for i in range(v.FIRST_DAY, len(cal)):
        for p in pos:
            cash += p["sh"] * S[p["tk"]]["div"][i]
        keep = []
        for p in pos:                                        # swaps: sell at the open first
            if p["tk"] in to_sell:
                cash += p["sh"] * (S[p["tk"]]["o"][i] * (1 - slip) - SPREAD)
                n_trades += 1
            else:
                keep.append(p)
        pos, to_sell = keep, set()
        for q in plan:
            s = S[q["tk"]]
            size = q["size"] if q["size"] is not None else min(q["target"], cash)
            if q["size"] is None:
                if size < 50:
                    continue
                cash -= size
            px = s["o"][i] * (1 + slip)
            if log is not None:
                log.append((q["tk"], str(cal[i].date())))
            pos.append(dict(tk=q["tk"], sh=size / px, day=i, stop=s["o"][i] - 2 * s["atr"][q["t"]],
                            hi=s["o"][i], px=px, score=q["score"]))
        plan = []
        keep = []
        for p in pos:
            s = S[p["tk"]]
            out = None
            if s["l"][i] <= p["stop"]:
                out = min(s["o"][i], p["stop"])
            else:
                p["hi"] = max(p["hi"], s["c"][i])
                p["stop"] = max(p["stop"], p["hi"] - 3 * s["atr"][i])
                if i - p["day"] >= 20:
                    out = s["c"][i]
            if out is None:
                keep.append(p)
            else:
                cash += p["sh"] * (out * (1 - slip) - SPREAD)
                n_trades += 1
        pos = keep
        eq = cash + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
        curve.append(eq)
        if i == last:
            break
        held = {p["tk"] for p in pos}
        cands = []
        for tk, s in S.items():
            if tk in held or not s["B"][i]:
                continue
            if not (s["deep"][i] <= -0.20 and s["volr"][i] <= 1.0 and r20[i] < 0.0785):
                continue
            cands.append((score(s, i), tk))
        cands.sort(reverse=True)
        each = min(eq * conc, cash / len(cands)) if cands else 0
        full = eq * conc
        for sc, tk in cands:
            size = min(each, cash)
            if sell != "none" and size < lack * full:
                free = [p for p in pos if p["tk"] not in to_sell]
                ret = lambda p: S[p["tk"]]["c"][i] / p["px"] - 1
                if sell == "loser":
                    free = [p for p in free if ret(p) < 0]
                    pick = min(free, key=ret) if free else None
                else:
                    if sell == "score_loser":
                        free = [p for p in free if ret(p) < 0]
                    pick = min(free, key=lambda p: p["score"]) if free else None
                    if pick is not None and pick["score"] >= sc:
                        pick = None
                if pick is not None:
                    to_sell.add(pick["tk"])
                    plan.append(dict(tk=tk, t=i, size=None, target=full, score=sc))
                    n_swaps += 1
                    continue
            if size < 50:
                continue
            cash -= size
            plan.append(dict(tk=tk, t=i, size=size, score=sc))
        curve[-1] = (cash + sum(q["size"] for q in plan if q["size"] is not None)
                     + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos))
    c = pd.Series(curve, index=cal[v.FIRST_DAY:v.FIRST_DAY + len(curve)])
    ye = c.groupby(c.index.year).last()
    span = (c.index[-1] - c.index[0]).days / 365.25
    return dict(total=(c.iloc[-1] / start - 1) * 100, per_year=((c.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, train=(ye.get(2023, np.nan) / start - 1) * 100,
                test=(ye.iloc[-1] / ye.get(2023, np.nan) - 1) * 100, trades=n_trades, swaps=n_swaps,
                years={y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index})


def _init():
    _G["d"] = v.load(EXCLUDE)


def _run(job):
    conc, score_name, sell = job
    return job, simulate(*_G["d"], conc, score_name, sell)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = [(c, sc, se) for c in (1 / 3, 0.5) for sc in SCORES for se in SELLS]
    res = {}
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for job, r in ex.map(_run, jobs):
            res[job] = r
            print(f"max {job[0]:.0%} | {job[1]:10s} | sell {job[2]:11s} total {r['total']:+6.0f}%  "
                  f"drop {r['drop']:4.0f}%  19-23 {r['train']:+5.0f}%  24-26 {r['test']:+5.0f}%  "
                  f"swaps {r['swaps']}", flush=True)
    pd.to_pickle(res, v.ROOT / "data" / "results_sp2019" / "swap_study.pkl")
    L = ["# Swap study — sell the weakest holding for a better new grade-3 stock", "",
         "Rebound Select (B, grade 3), realistic costs (0.1% per side + $0.02/share), BBT/IR/AIV "
         "excluded, 2019-01 → 2026-10. 'none' = today's rules (no swaps) with that pick order.", ""]
    for conc in (1 / 3, 0.5):
        L += [f"## Max {conc:.0%} per stock", "",
              "| Score | Sell | Total | Per year | Worst drop | 2019–23 | 2024–26 | Trades | Swaps |",
              "|---|---|---|---|---|---|---|---|---|"]
        for sc in SCORES:
            for se in SELLS:
                r = res[(conc, sc, se)]
                L.append(f"| {sc} | {se} | {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% "
                         f"| {r['train']:+.0f}% | {r['test']:+.0f}% | {r['trades']} | {r['swaps']} |")
        L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
