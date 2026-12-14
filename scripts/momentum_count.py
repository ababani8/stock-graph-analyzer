"""How many momentum stocks to hold (2026-11-12, user idea): instead of a fixed top 10, hold every stock
with a high grade, so the number changes each month (at least 3 or 5, at most 20), equal split.

Grades (9-month gain, at the re-pick close, all live stocks):
  * grade 0-100: 0 = the median stock's gain, 100 = the leader's; hold grade >= 70 / 80 / 90
  * z-score: (gain - average gain) / standard deviation; hold z >= 1.5 / 2 / 2.5 / 3 (outliers)
'Equal, reset monthly' = every holding back to the same share at each re-pick; 'make room' = stayers
kept, each newcomer gets an equal share of the account. Fixed top 3 / 5 / 7 / 10 shown for comparison;
'gain >= X% of the leader's' was in scripts/momentum_more (2026-11-04). Monthly simulator
scripts/momentum_checks.fast, six data sets, before tax.

Usage: python -m scripts.momentum_count [--workers 3] -> reports/momentum_count.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import momentum_checks as mc
from scripts import momentum_costs as mcost
from scripts import momentum_study as ms
from scripts import momentum_world as mw
from scripts import swap_study as ss
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_count.md")
B = dict(look=189, skip=0, every=1)
ROWS = {
    "Top 10, stayers kept (live bot)": dict(top=10),
    "Top 7, stayers kept (live bot 2)": dict(top=7),
    "Top 5, stayers kept": dict(top=5),
    "Top 3, stayers kept": dict(top=3),
    "Top 10, equal, reset monthly": dict(top=10, mode="rebal"),
    **{f"Grade ≥ {g} (3–20), {lab}": dict(top=10, bar=("grade", g, 3, 20), mode=md)
       for g in (70, 80, 90) for lab, md in (("equal, reset monthly", "rebal"), ("make room", "fund"))},
    **{f"Grade ≥ {g} (5–20), equal, reset monthly": dict(top=10, bar=("grade", g, 5, 20), mode="rebal") for g in (70, 80, 90)},
    **{f"z ≥ {z} (3–20), {lab}": dict(top=10, bar=("z", z, 3, 20), mode=md)
       for z in (1.5, 2, 2.5, 3) for lab, md in (("equal, reset monthly", "rebal"), ("make room", "fund"))},
    **{f"z ≥ {z} (5–20), equal, reset monthly": dict(top=10, bar=("z", z, 5, 20), mode="rebal") for z in (1.5, 2, 2.5, 3)},
}


def _job(mkt):
    ms._init(mkt)
    cal, S, _r20 = ms._G["d"]
    A = mc.arrays(S)
    live = np.column_stack([ms._G["live"][t] for t in A[0]])
    slip, spread = (ss.SLIP, 0.02) if mkt in w.US_LIKE else (w.WORLD_SLIP, 0.0)
    nerv = ms._G["F"]["nerv"]
    out = {"bh": mcost.bh(cal, S)}
    out["bh"]["learn"], out["bh"]["test"] = w.halves(mkt, out["bh"]["years"])
    for name, kw in ROWS.items():
        r = mc.fast(cal, A, live, nerv, slip=slip, spread=spread, **B, **kw)
        r["learn"], r["test"] = w.halves(mkt, r["years"])
        out[name] = r
    return mkt, out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        R = dict(ex.map(_job, mw.ORDER))
    ref = list(ROWS)[0]
    H = "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    sep = "|---|" + "---|" * len(mw.ORDER)
    L = ["# How many momentum stocks to hold: fixed top N vs a grade (six data sets)", "",
         "9-month gain, monthly re-pick, costs as `reports/world_study.md`, before tax. See the script header.", "",
         "## Total gain / worst drop", "", "Bold = beats buy & hold; ▲ = beats the live bot (top 10).", "",
         H[:-1] + "| Beats buy & hold | ▲ |", sep + "---|---|",
         "| Buy and hold | " + " | ".join(f"{R[m]['bh']['total']:+.0f}% / {R[m]['bh']['drop']:.0f}%" for m in mw.ORDER) + " | — | — |"]
    for name in ROWS:
        cells, wb, wr = [], 0, 0
        for m in mw.ORDER:
            r, p = R[m][name], R[m][ref]
            b, up = r["total"] > R[m]["bh"]["total"], name != ref and r["total"] > p["total"]
            wb, wr = wb + b, wr + up
            t = f"{r['total']:+.0f}%"
            cells.append(f"{'**' + t + '**' if b else t}{' ▲' if up else ''} / {r['drop']:.0f}%")
        L.append(f"| {name} | " + " | ".join(cells) + f" | {wb} of 6 | {'—' if name == ref else wr} |")
    L += ["", "## Stocks held: average (fewest–most); largest stock, average month (worst month)", "", H, sep]
    for name in ROWS:
        L.append(f"| {name} | " + " | ".join(
            f"{R[m][name]['avg_n']:.1f} ({R[m][name]['min_n']}–{R[m][name]['max_n']}); "
            f"{R[m][name]['avg_maxw']:.0f}% ({R[m][name]['max_w']:.0f}%)" for m in mw.ORDER) + " |")
    L += ["", "## Both halves (2019–23 / 2024–26; 2010–14 / 2015–18)", "", H, sep,
          "| Buy and hold | " + " | ".join(f"{R[m]['bh']['learn']:+.0f}% / {R[m]['bh']['test']:+.0f}%" for m in mw.ORDER) + " |"]
    for name in ROWS:
        L.append(f"| {name} | " + " | ".join(f"{R[m][name]['learn']:+.0f}% / {R[m][name]['test']:+.0f}%" for m in mw.ORDER) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
