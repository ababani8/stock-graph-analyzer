"""Trade-by-trade history of the plain Momentum 10 backtest (top 10 by 9-month gain, monthly re-pick,
stayers kept): the first 10 stocks, then every month's sales and buys, scaled to a $100,000 start.

Usage: python -m scripts.momentum_trades [--market us] -> reports/momentum_trades_<market>.md
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from scripts import momentum_checks as mc
from scripts import momentum_exits as mx
from scripts import momentum_study as ms
from scripts import momentum_swings as sw
from scripts import momentum_world as mw

START = 100_000


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="us")
    a = ap.parse_args()
    cal, S, A, live, slip, spread = sw._load(a.market)
    tks, O, C, _D = A
    ev = []
    r = mx.sim(cal, A, live, slip=slip, spread=spread, events=ev)
    k = START / (1000.0 * len(tks))
    day = lambda i: str(cal[i])[:10]
    gain9 = lambda i, j: (C[i - 1, j] / C[i - 190, j] - 1) * 100       # score at the re-pick close

    by_day = {}
    for e in ev:
        by_day.setdefault(e[1], []).append(e)
    L = [f"# Momentum 10 trade history: {mw.SHORT[a.market]}", "",
         "Top 10 by 9-month gain, re-picked at each month's last close, traded at the next open. Stayers are "
         "kept; the money from stocks sold is split equally among the newcomers. Scaled to a $100,000 start. "
         "Results include costs (before tax). '9m' = the 9-month gain that ranked the stock.", "",
         f"Final: {r['total']:+.0f}% (${START * (1 + r['total'] / 100):,.0f}), worst drop {r['drop']:.0f}%, "
         f"{r['sales']} sales.", ""]
    held, n_change, n_quiet, compact = {}, 0, [], []
    for i in sorted(by_day):
        es = by_day[i]
        rp = [e for e in es if e[0] == "repick"]
        sells = [e for e in es if e[0] == "sell"]
        buys = [e for e in es if e[0] == "buy"]
        new = [e for e in buys if e[2] not in held]
        tops = [e for e in buys if e[2] in held]
        for e in sells:
            held.pop(e[2], None)
        for e in new:
            held[e[2]] = i
        eq = rp[0][3] * k if rp else None
        if not sells and not new:
            n_quiet.append(day(i)[:7])
            continue
        if not held or len(new) == len(held) and not sells:
            L += [f"## {day(i)}: start, account ${eq:,.0f}", "", "| Bought | 9m gain | Amount |", "|---|---|---|"]
            L += [f"| {tks[e[2]]} | {gain9(i, e[2]):+.0f}% | ${e[3] * k:,.0f} |" for e in new]
            L.append("")
            continue
        n_change += 1
        compact.append(f"| {day(i)} | ${eq / 1000:,.0f}K | " + ", ".join(
            f"{tks[e[2]]} {(e[3] / e[4] - 1) * 100:+.0f}%" for e in sells) + " | " + ", ".join(tks[e[2]] for e in new) + " |")
        L.append(f"**{day(i)}** · account ${eq:,.0f}" if eq else f"**{day(i)}**")
        for e in sells:
            L.append(f"- Sold **{tks[e[2]]}**: {(e[3] / e[4] - 1) * 100:+.0f}% (${(e[3] - e[4]) * k:+,.0f}), "
                     f"held {(i - e[5]) / 21:.1f} months")
        for e in new:
            L.append(f"- Bought **{tks[e[2]]}**: ${e[3] * k:,.0f} (9m {gain9(i, e[2]):+.0f}%)")
        if tops:
            L.append(f"- Spare cash spread over the holdings (${sum(e[3] for e in tops) * k:,.0f})")
        L.append(f"- Holding: {', '.join(sorted(tks[j] for j in held))}")
        L.append("")
    T = len(cal)
    L += [f"## End ({day(T - 1)}): still held", "", "| Stock | Since | Months |", "|---|---|---|"]
    L += [f"| {tks[j]} | {day(b)} | {(T - b) / 21:.1f} |" for j, b in sorted(held.items(), key=lambda x: x[1])]
    L += ["", f"Months with no change ({len(n_quiet)}): {', '.join(n_quiet)}."]
    L += ["", "## One line per change", "", "| Trade day | Account | Sold (result) | Bought |", "|---|---|---|---|"] + compact
    out = ms.REPORT.with_name(f"momentum_trades_{a.market}.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
