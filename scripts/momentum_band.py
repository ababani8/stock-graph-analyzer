"""User idea (2026-11-04): skip the very top gainers and buy stocks that rose 'only' 50-100%, which
may have more room to go. Six data sets, main version top 10 / 9 months / monthly / stayers kept.

1. Gain brackets: at every monthly re-pick, every stock is put in a bracket by its 9-month gain, and
   its return over the next month (and next 3 months) is measured, minus the average stock that
   month. Answers "does a +400% stock still rise more than a +60% one?" directly, with no trading rules.
2. Trading versions: a cap on the gain (top 10 among stocks under +100% / +150% / +200% / +300%),
   a band (top 10 among stocks between +50% and +100%, and others), the cap for buying only (a held
   stock may stay above it), and skipping the top ranks (ranks 6-15, 11-20, 21-30, 41-50).

Usage: python -m scripts.momentum_band [--workers 3] -> reports/momentum_band.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import momentum_checks as mc
from scripts import momentum_study as ms
from scripts import momentum_world as mw
from scripts import swap_study as ss
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_band.md")
BASE = dict(top=10, look=189, skip=0, every=1)
INF = np.inf
BRACKETS = [(-INF, 0), (0, .25), (.25, .5), (.5, 1), (1, 2), (2, 3), (3, INF)]
TESTS = {
    "A. Cap: top 10 among stocks under a gain ceiling (sold when they rise above it)": {
        "Plain top 10 (main)": {},
        "Under +300%": dict(band=(-INF, 3, False)), "Under +200%": dict(band=(-INF, 2, False)),
        "Under +150%": dict(band=(-INF, 1.5, False)), "Under +100%": dict(band=(-INF, 1, False))},
    "B. Band: top 10 among stocks inside a gain range": {
        "Plain top 10 (main)": {},
        "+50% to +100% (your idea)": dict(band=(.5, 1, False)),
        "+50% to +150%": dict(band=(.5, 1.5, False)), "+30% to +80%": dict(band=(.3, .8, False)),
        "+100% to +200%": dict(band=(1, 2, False))},
    "C. Cap for buying only: a held stock may keep rising past it": {
        "Plain top 10 (main)": {},
        "Buy under +100%, keep winners": dict(band=(-INF, 1, True)),
        "Buy under +200%, keep winners": dict(band=(-INF, 2, True)),
        "Buy +50% to +100%, keep winners": dict(band=(.5, 1, True))},
    "D. Skip the top ranks": {
        "Ranks 1–10 (main)": {}, "Ranks 6–15": dict(offset=5), "Ranks 11–20": dict(offset=10),
        "Ranks 21–30": dict(offset=20), "Ranks 41–50": dict(offset=40)},
    "E. Check of the band + keep winners: each buy capped at 10% of the account, and nearby bands": {
        "Plain top 10 (main)": {},
        "Plain top 10, buys capped at 10%": dict(max_stake=.1),
        "Buy +50% to +100%, keep winners (uncapped, as C)": dict(band=(.5, 1, True)),
        "Buy +50% to +100%, keep winners, cap 10%": dict(band=(.5, 1, True), max_stake=.1),
        "Buy +40% to +100%, keep, cap 10%": dict(band=(.4, 1, True), max_stake=.1),
        "Buy +60% to +100%, keep, cap 10%": dict(band=(.6, 1, True), max_stake=.1),
        "Buy +50% to +80%, keep, cap 10%": dict(band=(.5, .8, True), max_stake=.1),
        "Buy +50% to +120%, keep, cap 10%": dict(band=(.5, 1.2, True), max_stake=.1),
        "Buy +50% to +150%, keep, cap 10%": dict(band=(.5, 1.5, True), max_stake=.1),
        "Buy +30% to +100%, keep, cap 10%": dict(band=(.3, 1, True), max_stake=.1)},
}


def brackets(cal, A, live):
    """Pooled stock-months per bracket: count, mean / median next-month excess return, share of months
    beating the average stock, and mean next-3-month excess return (all in %)."""
    _tks, _O, C, _D = A
    R = mc.repick_days(cal, 1)[1:]
    acc = {b: dict(n=0, x1=[], x3=[]) for b in BRACKETS}
    for k, t in enumerate(R[:-1]):
        sc = mc.scores(C, t, 189, 0)
        sc[~live[t]] = np.nan
        for h, key in ((1, "x1"), (3, "x3")):
            if k + h >= len(R):
                continue
            t2 = R[k + h]
            with np.errstate(invalid="ignore", divide="ignore"):
                f = np.where((C[t] > 0) & (C[t2] > 0), C[t2] / C[t] - 1, np.nan)
            ok = ~np.isnan(sc) & ~np.isnan(f)
            if ok.sum() < 20:
                continue
            ex = f - f[ok].mean()
            for lo, hi in BRACKETS:
                m = ok & (sc >= lo) & (sc < hi)
                acc[(lo, hi)][key] += list(ex[m])
                if h == 1:
                    acc[(lo, hi)]["n"] += int(m.sum())
    out = {}
    for b, d in acc.items():
        x1, x3 = np.array(d["x1"]), np.array(d["x3"])
        out[b] = dict(n=d["n"], mean=x1.mean() * 100 if len(x1) else np.nan,
                      med=np.median(x1) * 100 if len(x1) else np.nan,
                      win=(x1 > 0).mean() * 100 if len(x1) else np.nan,
                      mean3=x3.mean() * 100 if len(x3) else np.nan)
    return out


def _job(mkt):
    ms._init(mkt)
    cal, S, _r20 = ms._G["d"]
    F, live_d = ms._G["F"], ms._G["live"]
    A = mc.arrays(S)
    live = np.column_stack([live_d[t] for t in A[0]])
    slip, spread = (ss.SLIP, 0.02) if mkt in w.US_LIKE else (w.WORLD_SLIP, 0.0)
    out = {"bh": w.buy_hold(cal, S), "brackets": brackets(cal, A, live)}
    for test, rows in TESTS.items():
        out[test] = {name: mc.fast(cal, A, live, F["nerv"], slip=slip, spread=spread, **{**BASE, **kw})
                     for name, kw in rows.items()}
    for r in [out["bh"]] + [r for t in TESTS for r in out[t].values()]:
        r["learn"], r["test"] = w.halves(mkt, r["years"])
    return mkt, out


def _lab(b):
    lo, hi = b
    if lo == -INF:
        return "Fell (below 0%)"
    if hi == INF:
        return f"+{lo:.0%} or more"
    return f"+{lo:.0%} to +{hi:.0%}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    R = dict(ProcessPoolExecutor(a.workers).map(_job, mw.ORDER))
    L = ["# Momentum: very top gainers or the middle? (six data sets)", "",
         "Top 10, 9-month gain, re-picked monthly, stayers kept. Fast simulator, costs as `reports/world_study.md`.",
         "", "## 1. What each gain bracket did next", "",
         "At every month end, each stock's 9-month gain puts it in a bracket. The cell is its return over the "
         "next month minus the average stock's that month (pooled over all months), so +1.0 means it beat the "
         "average stock by 1 percentage point a month. No trading rules or costs. Delisted stocks are missing.", "",
         "**Next month, mean (median)**", "",
         "| 9-month gain | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |", "|---|" + "---|" * len(mw.ORDER)]
    for b in BRACKETS:
        L.append(f"| {_lab(b)} | " + " | ".join(
            f"{R[m]['brackets'][b]['mean']:+.1f} ({R[m]['brackets'][b]['med']:+.1f})" if R[m]['brackets'][b]['n'] else "—"
            for m in mw.ORDER) + " |")
    L += ["", "**Next 3 months, mean; share of months beating the average stock; stock-months**", "",
          "| 9-month gain | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |", "|---|" + "---|" * len(mw.ORDER)]
    for b in BRACKETS:
        L.append(f"| {_lab(b)} | " + " | ".join(
            f"{R[m]['brackets'][b]['mean3']:+.1f}; {R[m]['brackets'][b]['win']:.0f}%; {R[m]['brackets'][b]['n']}"
            if R[m]['brackets'][b]['n'] else "—" for m in mw.ORDER) + " |")
    L += ["", "## 2. Trading versions"]
    for test, rows in TESTS.items():
        ref = [n for n in rows if "main" in n][0]
        L += ["", f"### {test}", "", f"Total gain / worst drop. Bold = beats buy & hold; ▲ = beats '{ref}'.", "",
              "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " | Beats buy & hold | ▲ |",
              "|---|" + "---|" * (len(mw.ORDER) + 2)]
        L.append("| Buy and hold | " + " | ".join(f"{R[m]['bh']['total']:+.0f}% / {R[m]['bh']['drop']:.0f}%"
                                                  for m in mw.ORDER) + " | — | — |")
        for name in rows:
            cells, wb, wr = [], 0, 0
            for m in mw.ORDER:
                r, p = R[m][test][name], R[m][test][ref]
                b, up = r["total"] > R[m]["bh"]["total"], name != ref and r["total"] > p["total"]
                wb, wr = wb + b, wr + up
                t = f"{r['total']:+.0f}%"
                cells.append(f"{'**' + t + '**' if b else t}{' ▲' if up else ''} / {r['drop']:.0f}%")
            L.append(f"| {name} | " + " | ".join(cells) + f" | {wb} of 6 | {'—' if name == ref else wr} |")
        L += ["", "Stocks held: average (fewest–most)", "",
              "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |", "|---|" + "---|" * len(mw.ORDER)]
        for name in rows:
            L.append(f"| {name} | " + " | ".join(f"{R[m][test][name]['avg_n']:.1f} ({R[m][test][name]['min_n']}–"
                                                 f"{R[m][test][name]['max_n']})" for m in mw.ORDER) + " |")
        L += ["", "Largest single stock as a share of the account, right after each re-pick: average month / worst month", "",
              "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |", "|---|" + "---|" * len(mw.ORDER)]
        for name in rows:
            L.append(f"| {name} | " + " | ".join(f"{R[m][test][name]['avg_maxw']:.0f}% / {R[m][test][name]['max_w']:.0f}%"
                                                 for m in mw.ORDER) + " |")
        L += ["", "Both halves (2019–23 / 2024–26; 2010–14 / 2015–18):", "",
              "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |", "|---|" + "---|" * len(mw.ORDER)]
        L.append("| Buy and hold | " + " | ".join(f"{R[m]['bh']['learn']:+.0f}% / {R[m]['bh']['test']:+.0f}%"
                                                  for m in mw.ORDER) + " |")
        for name in rows:
            L.append(f"| {name} | " + " | ".join(f"{R[m][test][name]['learn']:+.0f}% / {R[m][test][name]['test']:+.0f}%"
                                                 for m in mw.ORDER) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
