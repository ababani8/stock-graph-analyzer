"""Keep a momentum stock until its trend clearly breaks (2026-11-08, user idea).

A holding that slips out of the top 10 at a re-pick is sold only if its trend is also broken at that
close (under its 50/100/200-day average, 3- or 6-month gain below 0, or 15%/25% under its 1-year high);
otherwise it is kept. With and without a floor (sold anyway below rank 50), on Momentum 10 and 7.
Newcomers still come from the top 10 (top 7). Six data sets, before and after 25% tax.

Usage: python -m scripts.momentum_keep [--workers 3] -> reports/momentum_keep.md
"""
from __future__ import annotations

import argparse

from scripts import momentum_study as ms
from scripts import momentum_whipsaw as wh

REPORT = ms.REPORT.with_name("momentum_keep.md")
RULES = {"under its 200-day average": "sma200", "under its 100-day average": "sma100",
         "under its 50-day average": "sma50", "3-month gain below 0": "ret3", "6-month gain below 0": "ret6",
         "15% under its 1-year high": "dd15", "25% under its 1-year high": "dd25"}
TESTS = {
    "A. Momentum 10: out of the top 10 is sold only if also ...": {
        "Plain (live bot)": {}, **{f"... {k}": dict(broken=v) for k, v in RULES.items()}},
    "B. Momentum 10, same, but sold anyway below rank 50": {
        "Plain (live bot)": {}, **{f"... {k}, floor 50": dict(broken=v, hard=50) for k, v in RULES.items()}},
    "C. Momentum 7: out of the top 7 is sold only if also ...": {
        "Momentum 7 (live bot 2)": dict(top=7, keep_rank=7),
        **{f"... {k}": dict(top=7, keep_rank=7, broken=v) for k, v in RULES.items()}},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    wh.run(TESTS, REPORT, "# Momentum: keep a holding until its trend breaks (six data sets)", ap.parse_args().workers)


if __name__ == "__main__":
    main()
