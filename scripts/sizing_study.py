"""Invest less when the market looks dangerous: smaller new positions instead of a pause.

Same three strategies and drop-by-drop check as scripts/brake_study. A 'danger' rule, known at
each close, makes every new buy that day smaller (x0.5 or x0.25); open positions are untouched.
  SPY trend    SPY closes under its 200d avg
  SPY jumpy    SPY ATR % above its own 80th percentile of the past year
  SPY fall     SPY down 4%+ over 10 days (danger for the next 10 days)
  breadth      fewer than 40% of stocks above their 200d avg
  own form     fewer than 40% winners in the bot's last 20 closed trades
  account drop account 10%+ under its high
Adopt only if profit holds (2019-23 AND 2024-26), not just because drops shrink.

Saves data/results_sp2019/sizing_accounts.csv + sizing_curves.parquet; report reports/sizing_study.md.
Usage: python -m scripts.sizing_study [--workers 2] [--report]   (a stopped run resumes)
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import brake_study as bs
from scripts import results_store as rs

ACCOUNTS = rs.OUT / "sizing_accounts.csv"
CURVES = rs.OUT / "sizing_curves.parquet"
PARTS = rs.ROOT / ".cache" / "sizing_runs"
REPORT = rs.ROOT / "reports" / "sizing_study.md"
RULES = ["SPY trend", "SPY jumpy", "SPY fall", "breadth", "own form", "account drop"]
JOBS = [(s, "none", 1.0) for s in bs.STRATS] + [(s, r, m) for s in bs.STRATS for r in RULES for m in (0.5, 0.25)]


def label(rule: str, mult: float) -> str:
    return "full size always" if rule == "none" else f"{rule} → buy at {mult:.0%} size"


def make_size_fn(rule: str, mult: float, mk: dict):
    if rule == "none":
        return None
    st = dict(peak=0.0, until=-1)

    def fn(i, eq, closes):
        st["peak"] = max(st["peak"], eq)
        if rule == "SPY trend":
            bad = mk["spy_under200"][i]
        elif rule == "SPY jumpy":
            bad = mk["spy_jumpy"][i]
        elif rule == "SPY fall":
            if mk["spy_r10"][i] <= -0.04:
                st["until"] = i + 10
            bad = i <= st["until"]
        elif rule == "breadth":
            bad = mk["breadth"][i] < 40
        elif rule == "own form":
            last = [p for _, p in closes[-20:]]
            bad = len(last) == 20 and sum(p > 0 for p in last) < 8
        else:
            bad = eq <= st["peak"] * 0.9
        return mult if bad else 1.0
    return fn


_G = {}


def _init():
    bs._init()
    data, spy = bs._G["data"], None
    spy = pd.read_csv(rs.HIST / "SPY_daily.csv", index_col=0, parse_dates=True)
    c = spy["close"]
    tr = pd.concat([spy["high"] - spy["low"], (spy["high"] - c.shift()).abs(),
                    (spy["low"] - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean() / c
    above = pd.DataFrame({tk: d["close"] > d["close"].rolling(200).mean() for tk, (d, _) in data.items()})
    _G.update(spy_under200=(c < c.rolling(200).mean()).to_numpy(),
              spy_jumpy=(atr > atr.rolling(252).quantile(0.8)).to_numpy(),
              spy_r10=(c / c.shift(10) - 1).fillna(0).to_numpy(),
              breadth=(above.mean(axis=1) * 100).reindex(spy.index).to_numpy())


def _run(job):
    strat, rule, mult = job
    sig, conc = bs.STRATS[strat]
    G = bs._G
    r = rs.pool(G["data"], G["sigs"], G["ranks"]["calm"], sig, rs.RUN, 10, False, {}, G["st"],
                next_open=True, divs=G["divs"], conc=conc, size_fn=make_size_fn(rule, mult, _G))
    return strat, rule, mult, r["curve"], r["n"], r["invested"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if not (args.report and CURVES.exists()):
        PARTS.mkdir(parents=True, exist_ok=True)
        part = lambda j: PARTS / (f"{j[0]}__{j[1]}__{j[2]}".replace(" ", "-") + ".pkl")
        jobs = [j for j in JOBS if not part(j).exists()]
        print(f"{len(jobs)} runs left on {args.workers} workers ...", flush=True)
        if jobs:
            with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
                for r in ex.map(_run, jobs):
                    pd.to_pickle(r, part(r[:3]))
        rows, cols = [], {}
        for j in JOBS:
            strat, rule, mult, c, n, inv = pd.read_pickle(part(j))
            key = f"{strat} | {label(rule, mult)}"
            cols[key] = c
            rows.append(dict(strategy=strat, rule=label(rule, mult), key=key, trades=n, invested=inv * 100,
                             **bs.stats(c, 1000 * 439)))
        pd.DataFrame(cols).to_parquet(CURVES)
        pd.DataFrame(rows).to_csv(ACCOUNTS, index=False)
    write_report(pd.read_csv(ACCOUNTS), pd.read_parquet(CURVES))


def write_report(acc: pd.DataFrame, curves: pd.DataFrame) -> None:
    L = ["# Sizing study — invest less when the market looks dangerous", "",
         "New buys are made smaller on 'danger' days; open positions are untouched. "
         "✅ = drop 2+ points smaller than full size, ❌ = 2+ points bigger. "
         "A rule is only worth adopting if profit holds in 2019–23 AND 2024–26.", ""]
    for strat in bs.STRATS:
        a = acc[acc.strategy == strat]
        base = a[a.rule == "full size always"].iloc[0]
        c0 = curves[base.key]
        eps = bs.episodes(c0)
        L += [f"## {strat}", "", "| Rule | Total | Per year | Worst drop | 2019–23 | 2024–26 | drop 24–26 "
              "| Invested | Drops ✅/❌ |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in a.sort_values("total", ascending=False).iterrows():
            better = sum(bs.depth_in(curves[r.key], pk, rec) > dep + 2 for pk, _b, rec, dep in eps)
            worse = sum(bs.depth_in(curves[r.key], pk, rec) < dep - 2 for pk, _b, rec, dep in eps)
            keep = (r.train >= base.train and r.test >= base.test and r.rule != base.rule)
            L.append(f"| {'**' if keep else ''}{r.rule}{'**' if keep else ''} | {r.total:+.0f}% | {r.per_year:+.1f}% "
                     f"| {r['drop']:.0f}% | {r.train:+.0f}% | {r.test:+.0f}% | {r.test_drop:.0f}% "
                     f"| {r.invested:.0f}% | {better}/{worse} of {len(eps)} |")
        L.append("")
    text = "\n".join(L)
    REPORT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
