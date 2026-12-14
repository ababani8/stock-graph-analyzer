"""Low volatility, alone and with momentum (2026-11-05), six data sets. Textbook settings, nothing tuned:

* Low vol N: the N stocks with the lowest daily volatility over the last year, re-picked at each
  month's last close, stayers kept, newcomers split the cash of the stocks sold (as momentum).
* Mix 50/50: half the money in Momentum 10, half in Low vol 30, set back to 50/50 at each year's
  first day (rebalancing costs ignored), or never rebalanced.
* For comparison: half in Momentum 10, half in buy & hold (equal weight), rebalanced yearly.
* Momentum 10 among the calmer half: the top 10 by 9-month gain, picked only from the half of the
  stocks with below-median volatility.

Usage: python -m scripts.lowvol_study [--workers 3] -> reports/lowvol_study.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import momentum_checks as mc
from scripts import momentum_study as ms
from scripts import momentum_world as mw
from scripts import swap_study as ss
from scripts import world_study as w

REPORT = ms.REPORT.with_name("lowvol_study.md")
BASE = dict(skip=0, every=1, return_curve=True)
RUNS = {"Momentum 10 (live bot)": dict(top=10, look=189),
        "Low vol 20": dict(top=20, look=252, rank="lowvol"),
        "Low vol 30": dict(top=30, look=252, rank="lowvol"),
        "Low vol 50": dict(top=50, look=252, rank="lowvol"),
        "Momentum 10 among the calmer half": dict(top=10, look=189, rank="mom_calm")}
MIXES = {"Mix 50/50, rebalanced yearly": ("Momentum 10 (live bot)", "Low vol 30", True),
         "Mix 50/50, never rebalanced": ("Momentum 10 (live bot)", "Low vol 30", False),
         "Mix 50/50 with buy & hold instead, rebalanced yearly": ("Momentum 10 (live bot)", "Buy and hold", True)}


def stats(c: pd.Series, start: float = 1.0) -> dict:
    ye = c.groupby(c.index.year).last()
    span = (c.index[-1] - c.index[0]).days / 365.25
    years = {y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index}
    return dict(total=(c.iloc[-1] / start - 1) * 100, per_year=((c.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, years=years, curve=c)


def bh_curve(cal, S) -> pd.Series:
    """world_study.buy_hold's curve, as a multiple of the starting money."""
    i0 = ms.v.FIRST_DAY
    curve = np.zeros(len(cal) - i0)
    for s in S.values():
        c, d = s["c"][i0:], s["div"][i0:]
        curve += np.cumprod(1 + np.r_[0, d[1:] / c[1:]]) * c / c[0]
    return pd.Series(curve / len(S), index=cal[i0:])


def mix(a: pd.Series, b: pd.Series, yearly: bool) -> pd.Series:
    """a, b: curves as multiples of the starting money."""
    if not yearly:
        return 0.5 * a + 0.5 * b
    out, v = [], 1.0
    for _y, idx in a.groupby(a.index.year).groups.items():
        sa, sb = a.loc[idx], b.loc[idx]
        i0 = a.index.get_loc(idx[0])
        pa, pb = (a.iloc[i0 - 1], b.iloc[i0 - 1]) if i0 else (1.0, 1.0)
        seg = v * (0.5 * sa / pa + 0.5 * sb / pb)
        out.append(seg)
        v = seg.iloc[-1]
    return pd.concat(out)


def _job(mkt):
    ms._init(mkt)
    cal, S, _r20 = ms._G["d"]
    F, live_d = ms._G["F"], ms._G["live"]
    A = mc.arrays(S)
    live = np.column_stack([live_d[t] for t in A[0]])
    slip, spread = (ss.SLIP, 0.02) if mkt in w.US_LIKE else (w.WORLD_SLIP, 0.0)
    out = {"Buy and hold": stats(bh_curve(cal, S))}
    assert abs(out["Buy and hold"]["total"] - w.buy_hold(cal, S)["total"]) < 1e-6
    for name, kw in RUNS.items():
        r = mc.fast(cal, A, live, F["nerv"], slip=slip, spread=spread, **{**BASE, **kw})
        out[name] = {**stats(r["curve"] / (1000.0 * len(A[0]))), "avg_n": r["avg_n"]}
    for name, (x, y, yearly) in MIXES.items():
        out[name] = stats(mix(out[x]["curve"], out[y]["curve"], yearly))
    for name, r in out.items():
        r["learn"], r["test"] = w.halves(mkt, r["years"])
        r["worst_year"] = min(r["years"].values())
        r.pop("curve", None)
    return mkt, out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    R = dict(ProcessPoolExecutor(a.workers).map(_job, mw.ORDER))
    names = ["Buy and hold"] + list(RUNS) + list(MIXES)
    H = "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    sep = "|---|" + "---|" * len(mw.ORDER)
    L = ["# Low volatility, alone and with momentum (six data sets)", "",
         "Re-picked monthly, stayers kept. Fast simulator, costs as `reports/world_study.md`. Before tax.", "",
         "## Total gain / worst drop", "", "Bold = beats buy & hold.", "",
         H + " Beats buy & hold |", sep + "---|"]
    for n in names:
        cells, wins = [], 0
        for m in mw.ORDER:
            r, b = R[m][n], R[m]["Buy and hold"]
            win = n != "Buy and hold" and r["total"] > b["total"]
            wins += win
            t = f"{r['total']:+.0f}%"
            cells.append(f"{'**' + t + '**' if win else t} / {r['drop']:.0f}%")
        L.append(f"| {n} | " + " | ".join(cells) + f" | {'—' if n == 'Buy and hold' else f'{wins} of 6'} |")
    L += ["", "## Per year / worst calendar year", "", H, sep]
    for n in names:
        L.append(f"| {n} | " + " | ".join(f"{R[m][n]['per_year']:+.1f}% / {R[m][n]['worst_year']:+.0f}%"
                                         for m in mw.ORDER) + " |")
    L += ["", "## Both halves (2019–23 / 2024–26; 2010–14 / 2015–18)", "", H, sep]
    for n in names:
        L.append(f"| {n} | " + " | ".join(f"{R[m][n]['learn']:+.0f}% / {R[m][n]['test']:+.0f}%" for m in mw.ORDER) + " |")
    L += ["", "## Every calendar year", ""]
    for m in mw.ORDER:
        ys = list(R[m]["Buy and hold"]["years"])
        L += [f"**{mw.SHORT[m]}**", "", "| Version | " + " | ".join(str(y) for y in ys) + " |",
              "|---|" + "---|" * len(ys)]
        for n in names:
            L.append(f"| {n} | " + " | ".join(f"{R[m][n]['years'][y]:+.0f}%" for y in ys) + " |")
        L.append("")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
