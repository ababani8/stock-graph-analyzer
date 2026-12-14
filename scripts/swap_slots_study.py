"""Swap study, 10 equal slots: plain Rebound (every B signal, each buy = account / 10) but when all
slots are full and a better-scored B signal shows up, the weakest holding is sold at the next
open and the new stock bought instead.

Same simulator rules as scripts/swap_study (realistic costs, BBT/IR/AIV excluded).
  score  grade = the Rebound Select points (0-3; the new stock needs MORE points), then calmest
         deep  = further under the 200d avg
         random = control (4 seeds)
  sell   score = the holding with the lowest score (if lower than the new stock's)
         score_loser = the same, but only a holding below its buy price

Usage: python -m scripts.swap_slots_study [--workers 3]  -> reports/swap_slots_study.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import swap_study as ss
from scripts import verify_independent as v

SLOTS = 10
REPORT = v.ROOT / "reports" / "swap_slots_study.md"
_G = {}


def score_fn(name, r20):
    if name == "calm":
        return lambda s, i: -s["atr"][i] / s["c"][i]
    if name == "deep":
        return lambda s, i: -s["deep"][i]
    if name == "random":
        return lambda s, i: s["rnd"][i]
    # grade points first; calm only breaks ties in the pick ORDER (swap needs more points)
    return lambda s, i: (int(s["deep"][i] <= -0.20) + int(s["volr"][i] <= 1.0) + int(r20[i] < 0.0785)
                         - s["atr"][i] / s["c"][i] / 10)


def simulate(cal, S, r20, score_name, sell, slip=ss.SLIP):
    score = score_fn(score_name, r20)
    better = ((lambda new, old: np.floor(new) > np.floor(old)) if score_name == "grade"
              else (lambda new, old: new > old))
    start = 1000.0 * len(S)
    cash, pos, plan, to_sell, curve = start, [], [], set(), []
    n_trades = n_swaps = 0
    last = len(cal) - 1
    for i in range(v.FIRST_DAY, len(cal)):
        for p in pos:
            cash += p["sh"] * S[p["tk"]]["div"][i]
        keep = []
        for p in pos:
            if p["tk"] in to_sell:
                cash += p["sh"] * (S[p["tk"]]["o"][i] * (1 - slip) - ss.SPREAD)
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
                cash += p["sh"] * (out * (1 - slip) - ss.SPREAD)
                n_trades += 1
        pos = keep
        eq = cash + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
        curve.append(eq)
        if i == last:
            break
        held = {p["tk"] for p in pos}
        cands = sorted(((score(s, i), tk) for tk, s in S.items() if tk not in held and s["B"][i]),
                       reverse=True)
        each, free = eq / SLOTS, SLOTS - len(pos)
        for sc, tk in cands:
            if free > 0:
                size = min(each, cash)
                if size >= 50:
                    cash -= size
                    plan.append(dict(tk=tk, t=i, size=size, score=sc))
                free -= 1
                continue
            if sell == "none":
                break
            ok = [p for p in pos if p["tk"] not in to_sell
                  and (sell == "score" or S[p["tk"]]["c"][i] < p["px"])]
            pick = min(ok, key=lambda p: p["score"]) if ok else None
            if pick is None or not better(sc, pick["score"]):
                break                     # candidates are sorted: no later one can do better
            to_sell.add(pick["tk"])
            plan.append(dict(tk=tk, t=i, size=None, target=each, score=sc))
            n_swaps += 1
        curve[-1] = (cash + sum(q["size"] for q in plan if q["size"] is not None)
                     + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos))
    c = pd.Series(curve, index=cal[v.FIRST_DAY:v.FIRST_DAY + len(curve)])
    ye = c.groupby(c.index.year).last()
    span = (c.index[-1] - c.index[0]).days / 365.25
    return dict(total=(c.iloc[-1] / start - 1) * 100, per_year=((c.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, train=(ye.loc[2023] / start - 1) * 100,
                test=(ye.iloc[-1] / ye.loc[2023] - 1) * 100, trades=n_trades, swaps=n_swaps)


def _init():
    _G["d"] = v.load(ss.EXCLUDE)


def _run(job):
    sc, se, seed = job
    cal, S, r20 = _G["d"]
    if sc == "random":
        rng = np.random.default_rng(seed)
        for s in S.values():
            s["rnd"] = rng.random(len(cal))
    return job, simulate(cal, S, r20, sc, se)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = [("calm", "none", 0), ("grade", "none", 0)]
    jobs += [(sc, se, 0) for sc in ("grade", "deep") for se in ("score", "score_loser")]
    jobs += [("random", se, k) for se in ("score", "score_loser") for k in range(4)]
    res = {}
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for job, r in ex.map(_run, jobs):
            res[job] = r
            print(f"{job[0]:6s} {job[1]:11s} seed {job[2]}: total {r['total']:+5.0f}%  drop {r['drop']:4.0f}%  "
                  f"19-23 {r['train']:+5.0f}%  24-26 {r['test']:+5.0f}%  trades {r['trades']}  swaps {r['swaps']}",
                  flush=True)
    L = ["# Swap study — 10 equal slots (plain Rebound) with swaps", "",
         "Every B signal, each buy = account / 10, realistic costs (0.1% per side + $0.02/share), "
         "BBT/IR/AIV excluded, 2019-01 → 2026-10.", "",
         "| Score | Sell | Total | Per year | Worst drop | 2019–23 | 2024–26 | Trades | Swaps |",
         "|---|---|---|---|---|---|---|---|---|"]
    for job in jobs:
        r = res[job]
        name = job[0] + (f" (seed {job[2]})" if job[0] == "random" else "")
        L.append(f"| {name} | {job[1]} | {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% "
                 f"| {r['train']:+.0f}% | {r['test']:+.0f}% | {r['trades']} | {r['swaps']} |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
