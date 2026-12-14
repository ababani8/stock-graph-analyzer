"""Sell in steps, buy back on return (2026-11-11, user idea): a momentum stock that slips out of the
top 10 for a month may still be worth keeping, so it is sold in parts instead of at once.

Each stock in the top 10 is at full level. At each monthly re-pick a holding outside the top 10 drops
one level and that part of its shares is sold (2 levels = half, 3 = a third each month ...); the cash
goes to the newcomers. If it is back in the top 10 at a later re-pick, it is at full level again and
the shares sold are bought back first. Versions: number of levels, a floor (sold at once below rank 30
/ 50), step by rank (ranks 11-20 one level, 21-30 two, below 30 all), and without the buy-back (D: settings near the best row).
Option fade= of scripts/momentum_exits.sim; steps=1 is the live bot. Six data sets, 25% tax version.

Usage: python -m scripts.momentum_fade [--workers 3] -> reports/momentum_fade.md
"""
from __future__ import annotations

import argparse

from scripts import momentum_study as ms
from scripts import momentum_whipsaw as wh
from scripts import momentum_world as mw

REPORT = ms.REPORT.with_name("momentum_fade.md")
M7 = dict(top=7, keep_rank=7)


def fade(steps, floor=None, by_rank=False, buyback=True):
    return dict(fade=dict(steps=steps, floor=floor, by_rank=by_rank, buyback=buyback))


TESTS = {
    "A. Momentum 10: sold in steps, shares bought back when back in the top 10": {
        "Plain (live bot)": {},
        "Check: 1 step (should equal plain)": fade(1),
        "2 steps (half each month)": fade(2),
        "3 steps (a third each month)": fade(3),
        "4 steps (a quarter each month)": fade(4),
        "2 steps, sold at once below rank 30": fade(2, 30),
        "3 steps, sold at once below rank 30": fade(3, 30),
        "3 steps, sold at once below rank 50": fade(3, 50),
        "3 steps by rank (11-20 one step, 21-30 two, below 30 all)": fade(3, by_rank=True),
    },
    "B. Control: the same without the buy-back (only a slower exit)": {
        "Plain (live bot)": {},
        "2 steps, no buy-back": fade(2, buyback=False),
        "3 steps, no buy-back": fade(3, buyback=False),
        "3 steps, below rank 30 at once, no buy-back": fade(3, 30, buyback=False),
    },
    "C. Momentum 7": {
        "Momentum 7 (live bot 2)": M7,
        "2 steps": {**M7, **fade(2)},
        "3 steps": {**M7, **fade(3)},
        "3 steps, sold at once below rank 30": {**M7, **fade(3, 30)},
        "3 steps by rank": {**M7, **fade(3, by_rank=True)},
        "3 steps, below rank 30 at once, no buy-back": {**M7, **fade(3, 30, buyback=False)},
        "3 steps by rank, no buy-back": {**M7, **fade(3, by_rank=True, buyback=False)},
    },
    "D. Check of the best row (3 steps, below rank 30 at once, no buy-back): nearby settings": {
        "Plain (live bot)": {},
        "3 steps, below rank 30 at once, no buy-back": fade(3, 30, buyback=False),
        "2 steps, below rank 30 at once, no buy-back": fade(2, 30, buyback=False),
        "4 steps, below rank 30 at once, no buy-back": fade(4, 30, buyback=False),
        "3 steps, below rank 20 at once, no buy-back": fade(3, 20, buyback=False),
        "3 steps, below rank 40 at once, no buy-back": fade(3, 40, buyback=False),
        "3 steps, below rank 50 at once, no buy-back": fade(3, 50, buyback=False),
        "3 steps by rank, no buy-back": fade(3, by_rank=True, buyback=False),
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    R = wh.run(TESTS, REPORT, "# Momentum: sell in steps, buy back when it returns (six data sets)", a.workers)
    H = "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    L = ["", "## Average number of stocks held", "", H, "|---|" + "---|" * len(mw.ORDER)]
    for test, rows in TESTS.items():
        for name in rows:
            L.append(f"| {test[0]}. {name} | " + " | ".join(f"{R[m][test][name]['names']:.1f}" for m in mw.ORDER) + " |")
    with REPORT.open("a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
