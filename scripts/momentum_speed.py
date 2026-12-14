"""Faster momentum (2026-11-08, user idea): shorter look-backs and more frequent re-picks, six data sets.

Top 10 by the gain over the look-back (1, 2, 3, 6 or 9 months = 21/42/63/126/189 trading days),
re-picked at each week's / every second week's / each month's last close, traded at the next open,
stayers kept, newcomers split the cash (as the live Momentum 10, which is 9 months / monthly).
Daily simulator from scripts/momentum_exits (no stops or targets), costs as reports/world_study.md,
25% tax version as scripts/momentum_costs.

Usage: python -m scripts.momentum_speed [--workers 3] -> reports/momentum_speed.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

from scripts import momentum_checks as mc
from scripts import momentum_costs as mcost
from scripts import momentum_exits as mx
from scripts import momentum_study as ms
from scripts import momentum_swings as sw
from scripts import momentum_world as mw
from scripts import verify_independent as v
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_speed.md")
LOOKS = {"1 month": 21, "2 months": 42, "3 months": 63, "6 months": 126, "9 months": 189}
FREQS = ("Weekly", "Every 2 weeks", "Monthly")


def repick(cal, freq):
    if freq == "Monthly":
        return mc.repick_days(cal, 1)
    wk = [i for i in range(v.FIRST_DAY, len(cal) - 1)
          if cal[i + 1].isocalendar()[:2] != cal[i].isocalendar()[:2]]
    return [v.FIRST_DAY - 1] + (wk if freq == "Weekly" else wk[1::2])


def _job(job):
    mkt, freq = job
    cal, S, A, live, slip, spread = sw._load(mkt)
    R = repick(cal, freq)
    out = {}
    for lab, look in LOOKS.items():
        r = mx.sim(cal, A, live, look=look, slip=slip, spread=spread, repick=R)
        r["tax"] = mx.sim(cal, A, live, look=look, slip=slip, spread=spread, repick=R, tax=mx.TAX)["cashed"]
        r["learn"], r["test"] = w.halves(mkt, r["years"])
        out[lab] = r
    bh = mcost.bh(cal, S)
    bh["tax"] = mcost.bh(cal, S, tax=mx.TAX)["cashed"]
    bh["learn"], bh["test"] = w.halves(mkt, bh["years"])
    return mkt, freq, out, bh


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_job, [(m, f) for m in mw.ORDER for f in FREQS]))
    R = {(m, f): out for m, f, out, _ in res}
    BH = {m: bh for m, _f, _o, bh in res}
    names = [(f, lab) for f in FREQS for lab in LOOKS]
    ref = ("Monthly", "9 months")
    H = "| Re-pick | Look-back | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    sep = "|---|---|" + "---|" * len(mw.ORDER)
    L = ["# Faster momentum: shorter look-backs, more frequent re-picks (six data sets)", "",
         "Top 10, stayers kept, no stops. The live bot is 9 months / monthly (marked ★). Costs as "
         "`reports/world_study.md`. Check: 9 months / monthly here " + ", ".join(
             f"{mw.SHORT[m]} {R[(m, 'Monthly')]['9 months']['total']:+.0f}%" for m in mw.ORDER) + ".", "",
         "## Total gain / worst drop, before tax", "",
         "Bold = beats buy & hold; ▲ = beats the live bot (★).", "",
         H[:-1] + "| Beats buy & hold | ▲ |", sep + "---|---|",
         "| Buy and hold | | " + " | ".join(f"{BH[m]['total']:+.0f}% / {BH[m]['drop']:.0f}%" for m in mw.ORDER) + " | — | — |"]
    for f, lab in names:
        cells, wb, wr = [], 0, 0
        for m in mw.ORDER:
            r, p = R[(m, f)][lab], R[(m, ref[0])][ref[1]]
            b, up = r["total"] > BH[m]["total"], (f, lab) != ref and r["total"] > p["total"]
            wb, wr = wb + b, wr + up
            t = f"{r['total']:+.0f}%"
            cells.append(f"{'**' + t + '**' if b else t}{' ▲' if up else ''} / {r['drop']:.0f}%")
        star = " ★" if (f, lab) == ref else ""
        L.append(f"| {f} | {lab}{star} | " + " | ".join(cells) + f" | {wb} of 6 | {'—' if star else wr} |")
    L += ["", "## After tax, cashed out (▲ = beats the live bot after tax)", "", H, sep,
          "| Buy and hold | | " + " | ".join(f"{BH[m]['tax']:+.0f}%" for m in mw.ORDER) + " |"]
    for f, lab in names:
        L.append(f"| {f} | {lab} | " + " | ".join(
            f"{R[(m, f)][lab]['tax']:+.0f}%{' ▲' if (f, lab) != ref and R[(m, f)][lab]['tax'] > R[(m, ref[0])][ref[1]]['tax'] else ''}"
            for m in mw.ORDER) + " |")
    L += ["", "## Sales per year; median holding (months)", "", H, sep]
    for f, lab in names:
        L.append(f"| {f} | {lab} | " + " | ".join(
            f"{R[(m, f)][lab]['sales'] / R[(m, f)][lab]['years_n']:.0f}; {R[(m, f)][lab]['hold']:.1f}" for m in mw.ORDER) + " |")
    L += ["", "## Both halves (2019–23 / 2024–26; 2010–14 / 2015–18), before tax", "", H, sep,
          "| Buy and hold | | " + " | ".join(f"{BH[m]['learn']:+.0f}% / {BH[m]['test']:+.0f}%" for m in mw.ORDER) + " |"]
    for f, lab in names:
        L.append(f"| {f} | {lab} | " + " | ".join(
            f"{R[(m, f)][lab]['learn']:+.0f}% / {R[(m, f)][lab]['test']:+.0f}%" for m in mw.ORDER) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
