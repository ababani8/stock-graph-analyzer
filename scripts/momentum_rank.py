"""Four ranking improvements for momentum (2026-11-04), each a fixed textbook rule, on the six data sets:

* Steadier winners: look-back return / its daily volatility (risk-adjusted momentum).
* Near the 1-year high: close / highest close of the past 252 days (George & Hwang 2004).
* Sector cap: at most 3 picks from one sector (GICS for US lists, Yahoo sectors abroad).
* Blend 9 + 12 months: mean percentile rank of the 9- and 12-month returns.

Applied to both momentum versions; fast simulator from scripts/momentum_checks (stayers kept).

Usage: python -m scripts.momentum_rank [--workers 3] -> reports/momentum_rank.md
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
from scripts import world_fetch as wf
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_rank.md")
RULES = {"Plain": {}, "Steadier winners": dict(rank="riskadj"), "Near the 1-year high": dict(rank="high52"),
         "Sector cap 3": dict(sector=True), "Blend 9 + 12 months": dict(rank="blend")}


def sector_array(mkt, tks):
    p = wf.OUT / mkt / "sectors.csv"
    s = pd.read_csv(p, index_col=0)["sector"] if p.exists() else pd.Series(dtype=str)
    s.index = s.index.astype(str).str.replace(".", "-", regex=False) if mkt in w.US_LIKE else s.index
    return np.array([s.get(t, "Unknown") if isinstance(s.get(t, "Unknown"), str) else "Unknown" for t in tks])


def _job(mkt):
    ms._init(mkt)
    cal, S, _r20 = ms._G["d"]
    F, live_d = ms._G["F"], ms._G["live"]
    A = mc.arrays(S)
    live = np.column_stack([live_d[t] for t in A[0]])
    us_like = mkt in w.US_LIKE
    slip, spread = (ss.SLIP, 0.02) if us_like else (w.WORLD_SLIP, 0.0)
    sec = sector_array(mkt, A[0])
    out = {"bh": w.buy_hold(cal, S), "unknown": int((sec == "Unknown").sum()), "n": len(sec)}
    out["bh"]["learn"], out["bh"]["test"] = w.halves(mkt, out["bh"]["years"])
    for name, kw in mc.VERS.items():
        res = {}
        for rule, rk in RULES.items():
            r = mc.fast(cal, A, live, F["nerv"], slip=slip, spread=spread, rank=rk.get("rank", "mom"),
                        sectors=sec if rk.get("sector") else None, **kw)
            r["learn"], r["test"] = w.halves(mkt, r["years"])
            res[rule] = r
        out[name] = res
    return mkt, out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    R = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for mkt, out in ex.map(_job, mw.ORDER):
            R[mkt] = out
            print(mkt, {k: f"{r['total']:+.0f}%" for k, r in out["Momentum 10 / 9 months"].items()}, flush=True)
    L = ["# Momentum ranking improvements (six data sets)", "",
         "Fixed rules, nothing tuned. Fast simulator, costs as `reports/world_study.md`. Stocks without a sector "
         "label (not capped): " + ", ".join(f"{mw.SHORT[m]} {R[m]['unknown']}/{R[m]['n']}" for m in mw.ORDER) + "."]
    for n in mc.VERS:
        L += ["", f"## {n}", "", "Total gain / worst drop. Bold = beats buy & hold; ▲ = beats plain momentum.", "",
              "| Rule | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " | Beats buy & hold | Beats plain |",
              "|---|" + "---|" * (len(mw.ORDER) + 2)]
        L.append("| Buy and hold | " + " | ".join(f"{R[m]['bh']['total']:+.0f}% / {R[m]['bh']['drop']:.0f}%"
                                                  for m in mw.ORDER) + " | — | — |")
        for rule in RULES:
            cells, wb, wp = [], 0, 0
            for m in mw.ORDER:
                r, p = R[m][n][rule], R[m][n]["Plain"]
                b = r["total"] > R[m]["bh"]["total"]
                up = rule != "Plain" and r["total"] > p["total"]
                wb += b
                wp += up
                t = f"{r['total']:+.0f}%"
                cells.append(f"{'**' + t + '**' if b else t}{' ▲' if up else ''} / {r['drop']:.0f}%")
            L.append(f"| {rule} | " + " | ".join(cells) + f" | {wb} of 6 | {'—' if rule == 'Plain' else f'{wp} of 6'} |")
        L += ["", "Both halves (2019–23 / 2024–26; 2010–14 / 2015–18):", "",
              "| Rule | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |", "|---|" + "---|" * len(mw.ORDER)]
        L.append("| Buy and hold | " + " | ".join(f"{R[m]['bh']['learn']:+.0f}% / {R[m]['bh']['test']:+.0f}%"
                                                  for m in mw.ORDER) + " |")
        for rule in RULES:
            L.append(f"| {rule} | " + " | ".join(f"{R[m][n][rule]['learn']:+.0f}% / {R[m][n][rule]['test']:+.0f}%"
                                                 for m in mw.ORDER) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
