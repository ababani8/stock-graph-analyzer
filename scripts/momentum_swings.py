"""How far do momentum holdings rise and fall while held? (2026-11-05, user idea), six data sets.

1. Every holding of the plain Momentum 10 (top 10 by 9-month gain, monthly re-pick, stayers kept) from
   its buy to its sale: the highest close and the lowest close vs the buy price (closes only; a stock
   that never closed below its buy price has a max drop of 0%), and the result at the sale.
2. Those numbers used as the sell points: sell at the next open when a close reaches buy price x
   (1 + average max rise) or buy price x (1 - average max drop). A stock sold at its target may be
   bought again at a later re-pick if still in the top 10. Versions: each market's own average and
   median, the six markets pooled, target only, stop only, cash reused at once, and values taken from
   the first half only (an honest check: look at the second half column).

Usage: python -m scripts.momentum_swings [--workers 3] -> reports/momentum_swings.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import momentum_checks as mc
from scripts import momentum_costs as mcost
from scripts import momentum_exits as mx
from scripts import momentum_study as ms
from scripts import momentum_world as mw
from scripts import swap_study as ss
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_swings.md")


def _load(mkt):
    ms._init(mkt)
    cal, S, _r20 = ms._G["d"]
    A = mc.arrays(S)
    live = np.column_stack([ms._G["live"][t] for t in A[0]])
    slip, spread = (ss.SLIP, 0.02) if mkt in w.US_LIKE else (w.WORLD_SLIP, 0.0)
    return cal, S, A, live, slip, spread


def paths(cal, A, log, cut):
    """One row per holding: max rise, max drop, result at the sale (fractions), days held, days to the
    peak, whether the peak came before the low, first-half flag."""
    _t, O, C, _d = A
    T = len(cal)
    rows = []
    for j, b, s, p in log:
        c = C[b:min(s, T), j]
        c = c[c > 0]
        if not len(c) or p <= 0:
            continue
        end = O[s, j] if s < T and O[s, j] > 0 else c[-1]
        rows.append(dict(rise=max(c.max() / p - 1, 0.0), drop=min(c.min() / p - 1, 0.0), res=end / p - 1,
                         days=s - b, to_peak=int(c.argmax()), peak_first=c.argmax() < c.argmin(),
                         first=cal[b].year <= cut))
    return rows


def _measure(mkt):
    cal, S, A, live, slip, spread = _load(mkt)
    log = []
    mx.sim(cal, A, live, slip=slip, spread=spread, log=log)
    return mkt, paths(cal, A, log, w.SPLIT.get(mkt, 2023))


def summary(rows):
    r = np.array([x["rise"] for x in rows]) * 100
    d = np.array([x["drop"] for x in rows]) * 100
    f = np.array([x["res"] for x in rows]) * 100
    return dict(n=len(rows), rise_mean=r.mean(), rise_med=np.median(r), rise_q=np.percentile(r, [25, 75]),
                drop_mean=d.mean(), drop_med=np.median(d), drop_q=np.percentile(d, [25, 75]),
                res_mean=f.mean(), res_med=np.median(f), gave_back=(r - f).mean(),
                months=np.median([x["days"] for x in rows]) / 21,
                peak_first=np.mean([x["peak_first"] for x in rows]) * 100)


def hit_order(rows, up, dn):
    """Share of holdings reaching +up% / -dn% (by the path's max and min)."""
    r = np.array([x["rise"] for x in rows]) * 100
    d = np.array([x["drop"] for x in rows]) * 100
    return (r >= up).mean() * 100, (d <= -dn).mean() * 100


def _retest(job):
    mkt, rows = job
    cal, S, A, live, slip, spread = _load(mkt)
    out = {}
    for name, kw in rows.items():
        r = mx.sim(cal, A, live, slip=slip, spread=spread, **kw)
        r["tax"] = mx.sim(cal, A, live, slip=slip, spread=spread, tax=mx.TAX, **kw)["cashed"]
        r["learn"], r["test"] = w.halves(mkt, r["years"])
        out[name] = r
    bh = mcost.bh(cal, S)
    bh["learn"], bh["test"] = w.halves(mkt, bh["years"])
    return mkt, out, bh


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        P = dict(ex.map(_measure, mw.ORDER))
    S_all = {m: summary(P[m]) for m in mw.ORDER}
    S_first = {m: summary([x for x in P[m] if x["first"]]) for m in mw.ORDER}
    pooled = summary([x for m in mw.ORDER for x in P[m]])
    H = "| | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " | All six |"
    sep = "|---|" + "---|" * (len(mw.ORDER) + 1)
    L = ["# Momentum: how far holdings rise and fall, and those numbers as sell points (six data sets)", "",
         "Plain Momentum 10 (the live bot): top 10 by 9-month gain, re-picked monthly, stayers kept. "
         "Measured on closes from the buy to the sale, vs the buy price.", "",
         "## 1. Every holding, buy to sale", "", H, sep]

    def row(label, f):
        L.append(f"| {label} | " + " | ".join(f(S_all[m]) for m in mw.ORDER) + f" | {f(pooled)} |")
    row("Holdings", lambda s: f"{s['n']}")
    row("Median months held", lambda s: f"{s['months']:.1f}")
    row("**Max rise: average**", lambda s: f"**+{s['rise_mean']:.0f}%**")
    row("Max rise: median (middle half)", lambda s: f"+{s['rise_med']:.0f}% (+{s['rise_q'][0]:.0f}…+{s['rise_q'][1]:.0f}%)")
    row("**Max drop: average**", lambda s: f"**{s['drop_mean']:.0f}%**")
    row("Max drop: median (middle half)", lambda s: f"{s['drop_med']:.0f}% ({s['drop_q'][0]:.0f}…{s['drop_q'][1]:.0f}%)")
    row("Result at the sale: average / median", lambda s: f"{s['res_mean']:+.0f}% / {s['res_med']:+.0f}%")
    row("Given back from the peak by the sale (average, points)", lambda s: f"{s['gave_back']:.0f}")
    row("Peak came before the low", lambda s: f"{s['peak_first']:.0f}%")
    for lab, key_u, key_d in (("average", "rise_mean", "drop_mean"), ("median", "rise_med", "drop_med")):
        L.append(f"| Reached the {lab} rise / the {lab} drop | " + " | ".join(
            "{:.0f}% / {:.0f}%".format(*hit_order(P[m], S_all[m][key_u], -S_all[m][key_d])) for m in mw.ORDER)
            + " | {:.0f}% / {:.0f}% |".format(*hit_order([x for m in mw.ORDER for x in P[m]], pooled[key_u], -pooled[key_d])))
    L += ["", "First half only (2019–23; 2010–14), used for the honest check below:", "", H, sep]
    L.append("| Max rise / max drop, average | " + " | ".join(
        f"+{S_first[m]['rise_mean']:.0f}% / {S_first[m]['drop_mean']:.0f}%" for m in mw.ORDER) + " | — |")

    def kw(s, mean=True):
        u, d = (s["rise_mean"], s["drop_mean"]) if mean else (s["rise_med"], s["drop_med"])
        return dict(target=round(u) / 100, stop=round(-d) / 100)

    jobs = []
    for m in mw.ORDER:
        own, med, pm, pd_, fh = kw(S_all[m]), kw(S_all[m], False), kw(pooled), kw(pooled, False), kw(S_first[m])
        rows = {
            "Plain (live bot)": {},
            f"Own average: target +{own['target']:.0%}, stop −{own['stop']:.0%}": own,
            f"Own median: target +{med['target']:.0%}, stop −{med['stop']:.0%}": med,
            "Own average, cash reused at once": {**own, "refill": True},
            "Own median, cash reused at once": {**med, "refill": True},
            "Own average, target only": dict(target=own["target"]),
            "Own average, stop only": dict(stop=own["stop"]),
            "Own median, target only": dict(target=med["target"]),
            "Own median, stop only": dict(stop=med["stop"]),
            "Six markets' average": pm, "Six markets' median": pd_,
            "First-half average (honest check)": fh,
        }
        jobs.append((m, rows))
    with ProcessPoolExecutor(a.workers) as ex:
        res = {m: (out, bh) for m, out, bh in ex.map(_retest, jobs)}
    names = {m: list(r) for m, r in jobs}
    generic = ["Plain (live bot)", "Own average: target / stop", "Own median: target / stop",
               "Own average, cash reused at once", "Own median, cash reused at once", "Own average, target only",
               "Own average, stop only", "Own median, target only", "Own median, stop only",
               "Six markets' average", "Six markets' median", "First-half average (honest check)"]
    H2 = "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    sep2 = "|---|" + "---|" * len(mw.ORDER)
    L += ["", "## 2. Retest with those numbers as the sell points", "",
          "Sold at the next open after a close at buy price x (1 + target) or x (1 − stop); otherwise the usual "
          "monthly re-pick. A stock sold at a target can be bought back at a later re-pick if still in the top 10.",
          "", "Sell points used (target / stop):", "", H2, sep2]
    for k, g in enumerate(generic[1:3] + generic[9:12], start=0):
        idx = [1, 2, 9, 10, 11][k]
        L.append(f"| {g} | " + " | ".join(
            "+{:.0%} / −{:.0%}".format(jobs[i][1][names[m][idx]]["target"], jobs[i][1][names[m][idx]]["stop"])
            for i, m in enumerate(mw.ORDER)) + " |")
    L += ["", "Total gain / worst drop, before tax. Bold = beats buy & hold; ▲ = beats plain.", "",
          H2[:-1] + "| Beats buy & hold | ▲ |", sep2 + "---|---|",
          "| Buy and hold | " + " | ".join(f"{res[m][1]['total']:+.0f}% / {res[m][1]['drop']:.0f}%" for m in mw.ORDER) + " | — | — |"]
    for k, g in enumerate(generic):
        cells, wb, wr = [], 0, 0
        for m in mw.ORDER:
            r, p, b = res[m][0][names[m][k]], res[m][0][names[m][0]], res[m][1]
            win_b, up = r["total"] > b["total"], k > 0 and r["total"] > p["total"]
            wb, wr = wb + win_b, wr + up
            t = f"{r['total']:+.0f}%"
            cells.append(f"{'**' + t + '**' if win_b else t}{' ▲' if up else ''} / {r['drop']:.0f}%")
        L.append(f"| {g} | " + " | ".join(cells) + f" | {wb} of 6 | {'—' if k == 0 else wr} |")
    for title, key in (("After tax, cashed out", "tax"),):
        L += ["", f"{title} (▲ = beats plain after tax)", "", H2, sep2]
        for k, g in enumerate(generic):
            L.append(f"| {g} | " + " | ".join(
                f"{res[m][0][names[m][k]][key]:+.0f}%{' ▲' if k and res[m][0][names[m][k]][key] > res[m][0][names[m][0]][key] else ''}"
                for m in mw.ORDER) + " |")
    L += ["", "Sales per year; median holding (months)", "", H2, sep2]
    for k, g in enumerate(generic):
        L.append(f"| {g} | " + " | ".join(
            f"{res[m][0][names[m][k]]['sales'] / res[m][0][names[m][k]]['years_n']:.0f}; {res[m][0][names[m][k]]['hold']:.1f}"
            for m in mw.ORDER) + " |")
    L += ["", "Both halves (2019–23 / 2024–26; 2010–14 / 2015–18), before tax. For the first-half row, "
          "only the second number is a fair test.", "", H2, sep2,
          "| Buy and hold | " + " | ".join(f"{res[m][1]['learn']:+.0f}% / {res[m][1]['test']:+.0f}%" for m in mw.ORDER) + " |"]
    for k, g in enumerate(generic):
        L.append(f"| {g} | " + " | ".join(
            f"{res[m][0][names[m][k]]['learn']:+.0f}% / {res[m][0][names[m][k]]['test']:+.0f}%" for m in mw.ORDER) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
