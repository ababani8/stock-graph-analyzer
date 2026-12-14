"""Whipsaw fixes (2026-11-08, user observation: AMD and others sold at a loss and bought back soon after).

Base: the live Momentum 10 (top 10 by 9-month gain, monthly re-pick, stayers kept). First measures how
often a sold stock is bought back within ~3 months and at what price, then tests general rules that
should cut that: keep longer (rank buffer, two strikes, minimum hold), buy more carefully (confirmation,
top 5 only, no buy-back for N months), and a smoother score (9-month gain averaged over 2-3 month ends).
Daily simulator from scripts/momentum_exits; six data sets; before and after 25% tax.

Usage: python -m scripts.momentum_whipsaw [--workers 3] -> reports/momentum_whipsaw.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

from scripts import momentum_costs as mcost
from scripts import momentum_exits as mx
from scripts import momentum_study as ms
from scripts import momentum_swings as sw
from scripts import momentum_world as mw
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_whipsaw.md")
TESTS = {
    "A. Keep holdings longer": {
        "Plain (live bot)": {},
        "Kept while in the top 15": dict(keep_rank=15),
        "Kept while in the top 20": dict(keep_rank=20),
        "Two strikes: sold after 2 month-ends in a row below the top 10": dict(strikes=2),
        "Two strikes, but sold at once below rank 20": dict(strikes=2, hard=20),
        "Two strikes, but sold at once below rank 30": dict(strikes=2, hard=30),
        "Held at least 2 months": dict(min_hold=2),
        "Held at least 3 months": dict(min_hold=3),
    },
    "B. Buy more carefully": {
        "Plain (live bot)": {},
        "Newcomer must be in the top 10 two month-ends in a row": dict(confirm=2),
        "Newcomers only from the top 5": dict(entry_rank=5),
        "No buy-back for 2 months after a sale": dict(cooldown=2),
        "No buy-back for 3 months after a sale": dict(cooldown=3),
    },
    "C. Smoother score": {
        "Plain (live bot)": {},
        "9-month gain averaged over the last 2 month-ends": dict(smooth=2),
        "9-month gain averaged over the last 3 month-ends": dict(smooth=3),
        "Averaged over 3, kept while in the top 15": dict(smooth=3, keep_rank=15),
    },
    "D. Check of the no-buy-back rule: other waiting times, Momentum 7, combined with a minimum hold": {
        "Plain (live bot)": {},
        "No buy-back for 1 month": dict(cooldown=1),
        "No buy-back for 2 months": dict(cooldown=2),
        "No buy-back for 3 months": dict(cooldown=3),
        "No buy-back for 4 months": dict(cooldown=4),
        "No buy-back for 6 months": dict(cooldown=6),
        "No buy-back for 12 months": dict(cooldown=12),
        "No buy-back for 3 months, held at least 2 months": dict(cooldown=3, min_hold=2),
        "Momentum 7 (live bot 2)": dict(top=7, keep_rank=7),
        "Momentum 7, no buy-back for 3 months": dict(top=7, keep_rank=7, cooldown=3),
    },
}


def _job(job):
    mkt, tests = job if isinstance(job, tuple) else (job, TESTS)
    cal, S, A, live, slip, spread = sw._load(mkt)
    out = {"bh": mcost.bh(cal, S), "bh_tax": mcost.bh(cal, S, tax=mx.TAX)}
    out["bh"]["learn"], out["bh"]["test"] = w.halves(mkt, out["bh"]["years"])
    for test, rows in tests.items():
        out[test] = {}
        for name, kw in rows.items():
            r = mx.sim(cal, A, live, slip=slip, spread=spread, **kw)
            r["tax"] = mx.sim(cal, A, live, slip=slip, spread=spread, tax=mx.TAX, **kw)["cashed"]
            r["learn"], r["test"] = w.halves(mkt, r["years"])
            out[test][name] = r
    return mkt, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    run(TESTS, REPORT, "# Momentum whipsaw: sold, then bought back soon after (six data sets)", ap.parse_args().workers)


def run(TESTS, REPORT, title, workers=3):
    sys.stdout.reconfigure(encoding="utf-8")
    with ProcessPoolExecutor(workers) as ex:
        R = dict(ex.map(_job, [(m, TESTS) for m in mw.ORDER]))
    H = "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    sep = "|---|" + "---|" * len(mw.ORDER)
    P = {m: R[m][list(TESTS)[0]][list(list(TESTS.values())[0])[0]] for m in mw.ORDER}
    L = [title, "",
         "Base: top 10 by 9-month gain, monthly re-pick, stayers kept. Costs as `reports/world_study.md`.", "",
         "## How often it happens in the live bot's rules", "", H, sep,
         "| Sales per year | " + " | ".join(f"{P[m]['sales'] / P[m]['years_n']:.0f}" for m in mw.ORDER) + " |",
         "| Bought back within 3 months, per year | " + " | ".join(
             f"{P[m]['rebuy_n'] / P[m]['years_n']:.0f} ({P[m]['rebuy_n'] / max(P[m]['sales'], 1) * 100:.0f}% of sales)"
             for m in mw.ORDER) + " |",
         "| ... of those, first sold at a loss | " + " | ".join(
             f"{P[m]['rebuy_loss'] / max(P[m]['rebuy_n'], 1) * 100:.0f}%" for m in mw.ORDER) + " |",
         "| Price change from the sale to the buy-back (average) | " + " | ".join(
             f"{P[m]['rebuy_chg']:+.1f}%" for m in mw.ORDER) + " |"]
    for test, rows in TESTS.items():
        ref = list(rows)[0]
        L += ["", f"## {test}", "", "Total gain / worst drop, before tax. Bold = beats buy & hold; ▲ = beats the first row.", "",
              H[:-1] + "| Beats buy & hold | ▲ |", sep + "---|---|",
              "| Buy and hold | " + " | ".join(f"{R[m]['bh']['total']:+.0f}% / {R[m]['bh']['drop']:.0f}%" for m in mw.ORDER)
              + " | — | — |"]
        for name in rows:
            cells, wb, wr = [], 0, 0
            for m in mw.ORDER:
                r, p = R[m][test][name], R[m][test][ref]
                b, up = r["total"] > R[m]["bh"]["total"], name != ref and r["total"] > p["total"]
                wb, wr = wb + b, wr + up
                t = f"{r['total']:+.0f}%"
                cells.append(f"{'**' + t + '**' if b else t}{' ▲' if up else ''} / {r['drop']:.0f}%")
            L.append(f"| {name} | " + " | ".join(cells) + f" | {wb} of 6 | {'—' if name == ref else wr} |")
        L += ["", "After tax, cashed out (▲ = beats the first row after tax)", "", H, sep,
              "| Buy and hold | " + " | ".join(f"{R[m]['bh_tax']['cashed']:+.0f}%" for m in mw.ORDER) + " |"]
        for name in rows:
            L.append(f"| {name} | " + " | ".join(
                f"{R[m][test][name]['tax']:+.0f}%{' ▲' if name != ref and R[m][test][name]['tax'] > R[m][test][ref]['tax'] else ''}"
                for m in mw.ORDER) + " |")
        L += ["", "Sales per year; bought back within 3 months per year; largest stock (average month, worst month)", "", H, sep]
        for name in rows:
            L.append(f"| {name} | " + " | ".join(
                f"{R[m][test][name]['sales'] / R[m][test][name]['years_n']:.0f}; "
                f"{R[m][test][name]['rebuy_n'] / R[m][test][name]['years_n']:.0f}; {R[m][test][name]['avg_maxw']:.0f}% "
                f"(worst {R[m][test][name]['max_w']:.0f}%)"
                for m in mw.ORDER) + " |")
        L += ["", "Both halves (2019–23 / 2024–26; 2010–14 / 2015–18), before tax", "", H, sep,
              "| Buy and hold | " + " | ".join(f"{R[m]['bh']['learn']:+.0f}% / {R[m]['bh']['test']:+.0f}%" for m in mw.ORDER) + " |"]
        for name in rows:
            L.append(f"| {name} | " + " | ".join(
                f"{R[m][test][name]['learn']:+.0f}% / {R[m][test][name]['test']:+.0f}%" for m in mw.ORDER) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return R


if __name__ == "__main__":
    main()
