"""Three-market momentum (2026-11-14, user idea): 60 stocks = top 20 of the S&P 500, top 20 of the US mid
caps and top 20 of Tel Aviv, a third of the money in each. Same live rules inside each part (9-month gain,
monthly re-pick, stayers kept while in the top 20).

Compared with: the live Momentum 10 / 7 on the S&P 500 alone; top 20 of each market alone; the same mix
with top 10 per market (30 stocks: separates 'more stocks' from 'more markets'); buy & hold of the three
lists, a third each. The mix is shown with the thirds left alone and with the thirds reset monthly (no
cost counted for the reset). Tel Aviv in shekels as if currency-hedged (as in world_study). All at the 7
re-pick timings of scripts/momentum_timing; the data sets share 2019-26.

Usage: python -m scripts.momentum_mix [--workers 3] -> reports/momentum_mix.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import momentum_costs as mcost
from scripts import momentum_exits as mx
from scripts import momentum_study as ms
from scripts import momentum_swings as sw
from scripts import momentum_timing as mt

REPORT = ms.REPORT.with_name("momentum_mix.md")
MKTS = ("us", "sp400", "ta")
NAME = {"us": "S&P 500", "sp400": "US mid caps", "ta": "Tel Aviv"}
TOPS = {10: dict(top=10), 20: dict(top=20, keep_rank=20), 7: dict(top=7, keep_rank=7)}


def _job(mkt):
    cal, S, A, live, slip, spread = sw._load(mkt)
    out = {"bh": []}
    mcost.bh(cal, S, curve_out=out["bh"])
    for d in mt.SHIFTS:
        R = mt.repick(cal, d)
        for n, kw in TOPS.items():
            if n == 7 and mkt != "us":
                continue
            cv = []
            r = mx.sim(cal, A, live, slip=slip, spread=spread, repick=R, curve_out=cv, **kw)
            r["tax"] = mx.sim(cal, A, live, slip=slip, spread=spread, repick=R, tax=mx.TAX, **kw)["cashed"]
            out[(d, n)] = dict(curve=cv[0], total=r["total"], drop=r["drop"], tax=r["tax"])
    out["bh"] = out["bh"][0]
    return mkt, out


FX = pd.read_csv(ms.REPORT.parents[1] / "data" / "world" / "fx_usdils.csv", index_col=0, parse_dates=True).iloc[:, 0]
COST = (0.0012, 0.0012, 0.0011)        # per dollar moved, per side: US 0.1% + ~$0.02 a share; Tel Aviv 0.11%


def usd(c):
    """A shekel curve in dollars (FX = shekels per dollar)."""
    f = FX.reindex(c.index.union(FX.index)).ffill().reindex(c.index).bfill()
    return c * f.iloc[0] / f


def mix(curves, freq=None, cost=False):
    """Thirds of the money; freq None = left alone, 'M' / 'Q' / 'Y' = reset to thirds at each period's first
    day (at the prior close); cost = the reset pays COST on both the sold and the bought amounts."""
    df = pd.concat(curves, axis=1).sort_index().ffill().dropna()
    df = df / df.iloc[0]
    if not freq:
        return df.mean(axis=1)
    per = df.index.to_period(freq)
    rate = np.array(COST[:df.shape[1]])
    out, w = [], np.full(df.shape[1], 1 / df.shape[1])        # w = money in each part
    prev = df.iloc[0].to_numpy()
    for i in range(len(df)):
        row = df.iloc[i].to_numpy()
        w = w * row / prev
        prev = row
        if i + 1 < len(df) and per[i + 1] != per[i]:
            tot = w.sum()
            moved = np.abs(w - tot / len(w))
            tot -= (moved * rate * 2).sum() if cost else 0.0
            w = np.full(len(w), tot / len(w))
        out.append(w.sum())
    return pd.Series(out, index=df.index)


def stats(c):
    span = (c.index[-1] - c.index[0]).days / 365.25
    ye = c.groupby(c.index.year).last()
    yrs = {y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else 1.0) - 1) * 100 for y in ye.index}
    g = lambda ys: (np.prod([1 + yrs[y] / 100 for y in ys]) - 1) * 100
    return dict(total=(c.iloc[-1] - 1) * 100, per_year=(c.iloc[-1] ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, learn=g([y for y in yrs if y <= 2023]),
                test=g([y for y in yrs if y > 2023]), years=yrs)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        R = dict(ex.map(_job, MKTS))
    rows = {}                                           # name -> list over timings of (stats, after-tax or None)
    for d in mt.SHIFTS:
        add = lambda k, c, tax=None: rows.setdefault(k, []).append((stats(c), tax))
        add("Momentum 10, S&P 500 only (live bot)", R["us"][(d, 10)]["curve"], R["us"][(d, 10)]["tax"])
        add("Momentum 7, S&P 500 only (live bot 2)", R["us"][(d, 7)]["curve"], R["us"][(d, 7)]["tax"])
        for m in MKTS:
            add(f"Top 20, {NAME[m]} only", R[m][(d, 20)]["curve"], R[m][(d, 20)]["tax"])
        for n in (20, 10):
            cs = [R[m][(d, n)]["curve"] for m in MKTS]
            tx = float(np.mean([R[m][(d, n)]["tax"] for m in MKTS]))
            rows.setdefault(f"Mix {n}+{n}+{n} ({3 * n} stocks), thirds left alone", []).append((stats(mix(cs)), tx))
            rows.setdefault(f"Mix {n}+{n}+{n} ({3 * n} stocks), thirds reset monthly", []).append((stats(mix(cs, "M")), None))
        cs = [R[m][(d, 10)]["curve"] for m in MKTS]
        csd = cs[:2] + [usd(cs[2])]
        for lab, cc in (("shekels", cs), ("**dollars**", csd)):
            for fq, fl in ((None, "left alone"), ("M", "reset monthly"), ("Q", "reset every 3 months"), ("Y", "reset yearly")):
                rows.setdefault(f"Mix 10+10+10, Tel Aviv in {lab}, {fl}, reset cost counted", []).append(
                    (stats(mix(cc, fq, cost=True)), None))
        rows.setdefault("Top 10, Tel Aviv only, in shekels", []).append((stats(cs[2]), None))
        rows.setdefault("Top 10, Tel Aviv only, in dollars", []).append((stats(csd[2]), None))
        if d == 0:
            rows["Buy & hold of the three lists, thirds left alone"] = [(stats(mix([R[m]["bh"] for m in MKTS])), None)]
            rows["Buy & hold, Tel Aviv in dollars"] = [(stats(mix([R["us"]["bh"], R["sp400"]["bh"], usd(R["ta"]["bh"])])), None)]
    ref = rows["Momentum 10, S&P 500 only (live bot)"]
    L = ["# Three-market momentum: top 20 S&P 500 + top 20 US mid caps + top 20 Tel Aviv", "",
         "A third of the money in each market; inside each part the live rules (9-month gain, monthly re-pick, "
         "stayers kept while in the top N). Tel Aviv in shekels as if hedged. 2019–26. Each version run at the 7 "
         "re-pick timings (last close of the month = live, and 3–15 trading days later).", "",
         "## Results", "",
         "Median over the 7 timings (lowest to highest). 'Beats M10' = timings where it beats Momentum 10 on the "
         "S&P 500 at the same timing. After tax = 25% on cashing out (mix: average of the three parts).", "",
         "| Version | Total gain | A year | Worst drop | 2019–23 / 2024–26 | After tax | Beats M10 (of 7) |",
         "|---|---|---|---|---|---|---|"]
    med = lambda xs: float(np.median(xs))
    for k, v in rows.items():
        t = [s["total"] for s, _ in v]
        tax = [x for _, x in v if x is not None]
        beat = "—" if len(v) == 1 or k.startswith("Momentum 10") else str(sum(s["total"] > r[0]["total"] for (s, _), r in zip(v, ref)))
        L.append(f"| {k} | {med(t):+.0f}% ({min(t):+.0f} to {max(t):+.0f}) | {med([s['per_year'] for s, _ in v]):+.1f}% | "
                 f"{med([s['drop'] for s, _ in v]):.0f}% | {med([s['learn'] for s, _ in v]):+.0f}% / {med([s['test'] for s, _ in v]):+.0f}% | "
                 f"{(f'{med(tax):+.0f}%' if tax else '—')} | {beat} |")
    yrs = sorted(ref[0][0]["years"])
    L += ["", "## Year by year (live timing)", "", "| Version | " + " | ".join(map(str, yrs)) + " |",
          "|---|" + "---|" * len(yrs)]
    for k, v in rows.items():
        L.append(f"| {k} | " + " | ".join(f"{v[0][0]['years'].get(y, float('nan')):+.0f}%" for y in yrs) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
