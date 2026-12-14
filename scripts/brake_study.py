"""Crash brake: pause new buys after a bad stretch. Does it shrink EVERY drop, not just 2020?

Strategies: Rebound (all B, 10 slots), Rebound Select (current hand grade, max 33% each),
Rebound Fair (grade chosen on 2019-23 by scripts/grade_study, max 33% each).
Brakes (only new buys stop; open positions keep their own stops):
  loss X% / P d   closed losses in the last 5 days >= X% of the account -> no buys for P days
  count K / P d   K or more losing trades closed in the last 5 days -> no buys for P days
  drop D% / P d   account D% under its high -> no buys for P days, then the high resets
  market R% / P d SPY down R% or more over 10 days -> no buys for P days
The brake setting is chosen on 2019-23 (best return per unit of worst drop); 2024-26 is the test.
Every drop of 10%+ of the plain strategy is listed with the braked account's drop in the same window.

Saves data/results_sp2019/brake_accounts.csv + brake_curves.parquet; report reports/brake_study.md.
Usage: python -m scripts.brake_study [--workers 4] [--report]   (a stopped run resumes where it left off)
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import grade_study as gs
from scripts import results_store as rs

ACCOUNTS = rs.OUT / "brake_accounts.csv"
CURVES = rs.OUT / "brake_curves.parquet"
PARTS = rs.ROOT / ".cache" / "brake_runs"           # one file per finished run (resume after a stop)
REPORT = rs.ROOT / "reports" / "brake_study.md"
TRAIN_END = 2023
WINDOW = 5

STRATS = {"Rebound": ("B", None), "Rebound Select": ("B_g3", 1 / 3), "Rebound Fair": ("FAIR", 1 / 3)}
BRAKES = [("none",)]
BRAKES += [("loss", x, p) for x in (3, 5, 8) for p in (5, 10, 20)]
BRAKES += [("count", k, p) for k in (3, 5) for p in (5, 10, 20)]
BRAKES += [("drop", d, p) for d in (10, 15, 20) for p in (10, 20)]
BRAKES += [("market", r, p) for r in (4, 6) for p in (5, 10)]


def label(b) -> str:
    return {"none": lambda: "no brake",
            "loss": lambda: f"losses ≥{b[1]}% in 5d → pause {b[2]}d",
            "count": lambda: f"{b[1]}+ losing trades in 5d → pause {b[2]}d",
            "drop": lambda: f"account -{b[1]}% from high → pause {b[2]}d",
            "market": lambda: f"SPY -{b[1]}% in 10d → pause {b[2]}d"}[b[0]]()


def make_brake(b, spy_r10):
    if b[0] == "none":
        return None
    st = dict(until=-1, peak=0.0)

    def brake(i, eq, closes):
        if i < st["until"]:
            return True
        if b[0] == "drop":
            st["peak"] = max(st["peak"], eq)
            hit = eq <= st["peak"] * (1 - b[1] / 100)
            if hit:
                st["peak"] = 0.0                 # after the pause the high starts again
        elif b[0] == "market":
            hit = spy_r10[i] <= -b[1] / 100
        else:
            recent = [pnl for d, pnl in reversed(closes[-200:]) if d > i - WINDOW]
            hit = (-sum(x for x in recent if x < 0) >= eq * b[1] / 100 if b[0] == "loss"
                   else sum(x < 0 for x in recent) >= b[1])
        if hit:
            st["until"] = i + b[2]
            return True
        return False
    return brake


def fair_flags(n_days: int) -> dict:
    s = pd.read_parquet(gs.CACHE)
    x = s[s.sig == "B rebound (gap up 2% holds, below 200d)"].reset_index(drop=True)
    pts = gs.choose_points(x[x.year <= TRAIN_END])[:3]
    top = np.all([gs.passes(x, p) for p in pts], axis=0)
    return gs.flags_from(x[top], n_days)


_G = {}


def _init():
    data, sigs, ranks, spy = rs.load()
    cal = spy.index
    fair = fair_flags(len(cal))
    for tk in data:
        sigs[tk]["FAIR"] = fair.get(tk, np.zeros(len(cal), bool))
    spy_r10 = (spy["close"] / spy["close"].shift(10) - 1).fillna(0).to_numpy()
    _G.update(data=data, sigs=sigs, ranks=ranks, divs=rs.load_divs(data, cal), st=1000 * len(data),
              spy_r10=spy_r10)


def _run(job):
    strat, b = job
    sig, conc = STRATS[strat]
    r = rs.pool(_G["data"], _G["sigs"], _G["ranks"]["calm"], sig, rs.RUN, 10, False, {}, _G["st"],
                next_open=True, divs=_G["divs"], conc=conc, brake=make_brake(b, _G["spy_r10"]))
    return strat, b, r["curve"], r["n"], r["invested"]


def stats(c: pd.Series, st: float) -> dict:
    ye = c.groupby(c.index.year).last()
    tr = c[c.index.year <= TRAIN_END]
    span = (c.index[-1] - c.index[0]).days / 365.25
    return dict(total=(c.iloc[-1] / st - 1) * 100, per_year=((c.iloc[-1] / st) ** (1 / span) - 1) * 100,
                drop=rs.max_drawdown(list(c)), train=(ye.loc[TRAIN_END] / st - 1) * 100,
                train_drop=rs.max_drawdown(list(tr)), test=(ye.iloc[-1] / ye.loc[TRAIN_END] - 1) * 100,
                test_drop=rs.max_drawdown(list(c[c.index.year > TRAIN_END])))


def episodes(c: pd.Series, min_depth: float = 10.0) -> list[tuple]:
    """(peak day, bottom day, recovered day or None, depth %) for every drop of min_depth%+."""
    out, peak_v, peak_d, low = [], c.iloc[0], c.index[0], None
    for d, v in c.items():
        if v >= peak_v:
            if low is not None and (low[1] / peak_v - 1) * 100 <= -min_depth:
                out.append((peak_d, low[0], d, (low[1] / peak_v - 1) * 100))
            peak_v, peak_d, low = v, d, None
        elif low is None or v < low[1]:
            low = (d, v)
    if low is not None and (low[1] / peak_v - 1) * 100 <= -min_depth:
        out.append((peak_d, low[0], None, (low[1] / peak_v - 1) * 100))
    return out


def depth_in(c: pd.Series, a, b) -> float:
    w = c[a:b] if b is not None else c[a:]
    return float((w / w.cummax() - 1).min() * 100)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report and CURVES.exists():
        curves = pd.read_parquet(CURVES)
        acc = pd.read_csv(ACCOUNTS)
    else:
        PARTS.mkdir(parents=True, exist_ok=True)
        part = lambda s, b: PARTS / (f"{s}__{'_'.join(map(str, b))}".replace(" ", "-") + ".pkl")
        jobs = [(s, b) for s in STRATS for b in BRAKES if not part(s, b).exists()]
        print(f"{len(jobs)} runs left on {args.workers} workers ...", flush=True)
        if jobs:
            with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
                for r in ex.map(_run, jobs):           # each finished run is saved at once
                    pd.to_pickle(r, part(r[0], r[1]))
        res = [pd.read_pickle(part(s, b)) for s in STRATS for b in BRAKES]
        st = 1000 * 439
        rows, cols = [], {}
        for strat, b, c, n, inv in res:
            key = f"{strat} | {label(b)}"
            cols[key] = c
            rows.append(dict(strategy=strat, brake=label(b), key=key, trades=n, invested=inv * 100,
                             **stats(c, st)))
        curves = pd.DataFrame(cols)
        curves.to_parquet(CURVES)
        acc = pd.DataFrame(rows)
        acc.to_csv(ACCOUNTS, index=False)
    write_report(acc, curves)


def write_report(acc: pd.DataFrame, curves: pd.DataFrame) -> None:
    L = ["# Crash brake study — does pausing new buys shrink every drop?", "",
         "Only new buys pause; open positions keep their own stops. Brake settings are judged on "
         "2019–23 (score = 2019–23 return ÷ 2019–23 worst drop); 2024–26 is the test. "
         "Below: every drop of 10%+ in the no-brake account, and the braked account's drop in "
         "the same dates.", ""]
    for strat in STRATS:
        a = acc[acc.strategy == strat].copy()
        a["score"] = a.train / a.train_drop.abs()
        base = a[a.brake == "no brake"].iloc[0]
        best = a[a.brake != "no brake"].sort_values("score", ascending=False)
        pick = best.iloc[0]
        L += [f"## {strat}", "", "| Brake | Total | Worst drop | 2019–23 | drop 19–23 | 2024–26 | drop 24–26 | Trades |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in pd.concat([base.to_frame().T, best.head(8)]).iterrows():
            L.append(f"| {r.brake} | {r.total:+.0f}% | {r['drop']:.0f}% | {r.train:+.0f}% | {r.train_drop:.0f}% "
                     f"| {r.test:+.0f}% | {r.test_drop:.0f}% | {r.trades} |")
        c0 = curves[base.key]
        L += ["", f"Every 10%+ drop without a brake vs. the top 4 brakes (chosen on 2019–23):", ""]
        tops = best.head(4)
        L += ["| Drop (peak → bottom) | No brake | " + " | ".join(tops.brake) + " |",
              "|---|---|" + "---|" * len(tops)]
        for pk, bot, rec, dep in episodes(c0):
            cells = []
            for _, r in tops.iterrows():
                d = depth_in(curves[r.key], pk, rec)
                cells.append(f"{d:.0f}%" + (" ✅" if d > dep + 2 else " ❌" if d < dep - 2 else ""))
            L.append(f"| {pk.date()} → {bot.date()} | {dep:.0f}% | " + " | ".join(cells) + " |")
        all_rows = []
        for _, r in a[a.brake != "no brake"].iterrows():
            better = worse = 0
            for pk, bot, rec, dep in episodes(c0):
                d = depth_in(curves[r.key], pk, rec)
                better += d > dep + 2
                worse += d < dep - 2
            all_rows.append((r.brake, better, worse))
        n_ep = len(episodes(c0))
        L += ["", f"Drops made smaller (✅, by 2+ points) / bigger (❌) out of {n_ep}, every brake: "
              + "; ".join(f"{b}: {x}/{y}" for b, x, y in sorted(all_rows, key=lambda t: t[2] - t[1])), ""]
    text = "\n".join(L)
    REPORT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
