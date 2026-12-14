"""Noise band and the 'do not rush back' rules (2026-11-12).

1. Noise: the live bots re-pick at each month's last close. The same rules re-picked 3, 5, 8, 10, 13 or
   15 trading days later in every month give the spread of results that comes from timing luck alone.
2. Candidates, each run at the same 7 re-pick timings and compared with plain at the same timing:
   no buy-back for 3 months (cooldown), sell in thirds with all sold below rank 30 and no buy-back
   (fade), and both together; on Momentum 10 and Momentum 7. A candidate counts only if it wins at
   most timings on most data sets and by more than the timing spread.
Daily simulator scripts/momentum_exits.sim, six data sets, before and after 25% tax.

Usage: python -m scripts.momentum_timing [--workers 3] -> reports/momentum_timing.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import momentum_checks as mc
from scripts import momentum_exits as mx
from scripts import momentum_study as ms
from scripts import momentum_swings as sw
from scripts import momentum_world as mw

REPORT = ms.REPORT.with_name("momentum_timing.md")
SHIFTS = (0, 3, 5, 8, 10, 13, 15)
FADE = dict(fade=dict(steps=3, floor=30, buyback=False))
BOTS = {"Momentum 10": dict(top=10), "Momentum 7": dict(top=7, keep_rank=7)}
CANDS = {"No buy-back for 3 months": dict(cooldown=3),
         "Sell in thirds, all below rank 30, no buy-back": FADE,
         "Both": dict(cooldown=3, **FADE)}
KEEP = ("total", "drop", "avg_maxw", "max_w", "sales", "years_n")


def repick(cal, d):
    R = mc.repick_days(cal, 1)
    return [R[0]] + [r + d for r in R[1:] if r + d < len(cal) - 1]


def _job(mkt):
    cal, _S, A, live, slip, spread = sw._load(mkt)
    out = {}
    for d in SHIFTS:
        R = repick(cal, d)
        for bot, base in BOTS.items():
            for cand, kw in {"Plain": {}, **CANDS}.items():
                r = mx.sim(cal, A, live, slip=slip, spread=spread, repick=R, **base, **kw)
                out[(d, bot, cand)] = {k: r[k] for k in KEEP}
                out[(d, bot, cand)]["tax"] = mx.sim(cal, A, live, slip=slip, spread=spread, repick=R, tax=mx.TAX,
                                                    **base, **kw)["cashed"]
    return mkt, out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        R = dict(ex.map(_job, mw.ORDER))
    H = "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    sep = "|---|" + "---|" * len(mw.ORDER)
    days = lambda d: "Last close (live)" if d == 0 else f"+{d} trading days"
    get = lambda m, d, bot, cand, k="total": R[m][(d, bot, cand)][k]
    L = ["# Re-pick timing: the noise band, and the 'do not rush back' rules (six data sets)", "",
         "Plain = the live rules. Re-pick at the month's last close (live) or a fixed number of trading days "
         "later in every month. Costs as `reports/world_study.md`.", ""]
    for bot in BOTS:
        L += [f"## 1. Noise: {bot}, plain, by re-pick day (total gain before tax / worst drop)", "", H, sep]
        for d in SHIFTS:
            L.append(f"| {days(d)} | " + " | ".join(
                f"{get(m, d, bot, 'Plain'):+.0f}% / {get(m, d, bot, 'Plain', 'drop'):.0f}%" for m in mw.ORDER) + " |")
        L.append("| **Lowest to highest** | " + " | ".join(
            f"**{min(get(m, d, bot, 'Plain') for d in SHIFTS):+.0f}% to {max(get(m, d, bot, 'Plain') for d in SHIFTS):+.0f}%**"
            for m in mw.ORDER) + " |")
        L.append("| Median | " + " | ".join(
            f"{np.median([get(m, d, bot, 'Plain') for d in SHIFTS]):+.0f}%" for m in mw.ORDER) + " |")
        L += [""]
    for bot in BOTS:
        L += [f"## 2. {bot}: candidates at the same 7 timings", "",
              "Each cell: median total gain before tax over the 7 timings (lowest to highest); timings where it beats "
              "plain at the same timing. Last columns: data sets where it wins at 5+ of 7 timings / where its "
              "median is above plain's best timing.", "",
              H[:-1] + "| Sets won (5+ of 7 timings) | Sets above plain's whole range |", sep + "---|---|"]
        for cand in ["Plain", *CANDS]:
            cells, won, clear = [], 0, 0
            for m in mw.ORDER:
                t = [get(m, d, bot, cand) for d in SHIFTS]
                p = [get(m, d, bot, "Plain") for d in SHIFTS]
                w_ = sum(x > y for x, y in zip(t, p))
                won += w_ >= 5
                clear += np.median(t) > max(p)
                cells.append(f"{np.median(t):+.0f}% ({min(t):+.0f} to {max(t):+.0f})" + ("" if cand == "Plain" else f"; {w_}/7"))
            L.append(f"| {cand} | " + " | ".join(cells) + (" | — | — |" if cand == "Plain" else f" | {won} of 6 | {clear} of 6 |"))
        L += ["", "After tax (25%), cashed out: median over the 7 timings; timings beating plain after tax", "", H, sep]
        for cand in ["Plain", *CANDS]:
            L.append(f"| {cand} | " + " | ".join(
                f"{np.median([get(m, d, bot, cand, 'tax') for d in SHIFTS]):+.0f}%" + ("" if cand == "Plain" else
                f"; {sum(get(m, d, bot, cand, 'tax') > get(m, d, bot, 'Plain', 'tax') for d in SHIFTS)}/7")
                for m in mw.ORDER) + " |")
        L += ["", "Worst drop (median over timings); largest stock, average month (worst month at any timing); sales a year",
              "", H, sep]
        for cand in ["Plain", *CANDS]:
            L.append(f"| {cand} | " + " | ".join(
                f"{np.median([get(m, d, bot, cand, 'drop') for d in SHIFTS]):.0f}%; "
                f"{np.median([get(m, d, bot, cand, 'avg_maxw') for d in SHIFTS]):.0f}% "
                f"({max(get(m, d, bot, cand, 'max_w') for d in SHIFTS):.0f}%); "
                f"{np.median([get(m, d, bot, cand, 'sales') / get(m, d, bot, cand, 'years_n') for d in SHIFTS]):.0f}"
                for m in mw.ORDER) + " |")
        L += [""]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
