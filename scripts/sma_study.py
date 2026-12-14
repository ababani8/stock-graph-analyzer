"""Which moving-average length works best for the rebound? (default everywhere: 200 days)

Rebound Select (grade 3, cash split over the day's picks, max 33% each), realistic costs
(0.1% per side + $0.02/share), BBT/IR/AIV excluded, same rules as scripts/pair_account.
Three knobs:
  filter  N   the B signal needs close < N-day average        (today: 200)
  depth   M   grade 3 needs close at least X% under the M-day average (today: 200)
  X           the depth level                                   (today: 20%)
Every combination is run on the whole span; the choice is made on 2019-2023 only
("learn") and then read on 2024-2026 ("test"), which is not used for choosing.

Usage: python -m scripts.sma_study [--workers 3] [--quick] -> reports/sma_study.md,
       data/results_sp2019/sma_study.csv
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import swap_study as ss
from scripts import verify_independent as v

REPORT = v.ROOT / "reports" / "sma_study.md"
CSV = v.ROOT / "data" / "results_sp2019" / "sma_study.csv"
LENS = (20, 30, 40, 50, 60, 75, 100, 125, 150, 175, 200, 225, 250)
DEPTHS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
BASE = (200, 200, 0.20)
_G = {}


def prepare(S):
    for s in S.values():
        c, o = s["c"], s["o"]
        pc = np.r_[np.nan, c[:-1]]
        with np.errstate(invalid="ignore"):
            s["bounce"] = (o > pc * 1.02) & (c > o)
        s["sma"] = {n: pd.Series(c).rolling(n).mean().to_numpy() for n in LENS}


def simulate(cal, S, r20, flt: int, dl: int, depth: float, conc: float = 1 / 3, slip: float = ss.SLIP,
             graded: bool = True, log: list | None = None, tax: dict | None = None, trades: list | None = None,
             first: dict | None = None):
    """tax: optional {ticker: (extra cost on buy, extra cost on sell)}, e.g. UK stamp duty (world_study).
    trades: optional list that gets one dict per closed trade (us_gap_study).
    first: optional {ticker: bool array} of extra signals that are also bought and picked first
    (Dip & Rebound: the dip signal A, world_more)."""
    tax = tax or {}
    with np.errstate(invalid="ignore", divide="ignore"):
        B = {tk: s["bounce"] & (s["c"] < s["sma"][flt]) for tk, s in S.items()}
        if first:
            B = {tk: b | first[tk] for tk, b in B.items()}
        D = {tk: s["c"] / s["sma"][dl] - 1 for tk, s in S.items()}
    start = 1000.0 * len(S)
    cash, pos, plan, curve, n, wins, rets = start, [], [], [], 0, 0, []
    last = len(cal) - 1
    for i in range(v.FIRST_DAY, len(cal)):
        for p in pos:
            cash += p["sh"] * S[p["tk"]]["div"][i]
        for q in plan:
            s = S[q["tk"]]
            px = s["o"][i] * (1 + slip + tax.get(q["tk"], (0, 0))[0])
            if log is not None:
                log.append((q["tk"], str(cal[i].date())))
            pos.append(dict(tk=q["tk"], sh=q["size"] / px, cost=q["size"], day=i,
                            stop=s["o"][i] - 2 * s["atr"][q["t"]], hi=s["o"][i]))
        plan = []
        keep = []
        for p in pos:
            s = S[p["tk"]]
            out = None
            if s["l"][i] <= p["stop"]:
                out = min(s["o"][i], p["stop"])
            else:
                p["hi"] = max(p["hi"], s["c"][i])
                p["stop"] = max(p["stop"], p["hi"] - 3 * s["atr"][i])
                if i - p["day"] >= 20:
                    out = s["c"][i]
            if out is None:
                keep.append(p)
            else:
                got = p["sh"] * (out * (1 - slip - tax.get(p["tk"], (0, 0))[1]) - ss.SPREAD)
                cash += got
                n += 1
                rets.append(got / p["cost"] - 1)
                if trades is not None:
                    trades.append(dict(tk=p["tk"], buy=cal[p["day"]], sell=cal[i], cost=p["cost"], got=got))
        pos = keep
        eq = cash + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
        curve.append(eq)
        if i == last:
            break
        held = {p["tk"] for p in pos}
        cands = []
        for tk, s in S.items():
            if tk in held or not B[tk][i]:
                continue
            if graded and not (D[tk][i] <= -depth and s["volr"][i] <= 1.0 and r20[i] < 0.0785):
                continue
            cands.append((-s["atr"][i] / s["c"][i] + (10 if first and first[tk][i] else 0), tk))
        cands.sort(reverse=True)
        if conc:
            each, k = (min(eq * conc, cash / len(cands)) if cands else 0), len(cands)
        else:
            each, k = eq / 10, 10 - len(pos)
        for _sc, tk in cands[:max(k, 0)]:
            size = min(each, cash)
            if size < 50:
                break
            cash -= size
            plan.append(dict(tk=tk, t=i, size=size))
        curve[-1] = cash + sum(q["size"] for q in plan) + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
    c = pd.Series(curve, index=cal[v.FIRST_DAY:v.FIRST_DAY + len(curve)])
    ye = c.groupby(c.index.year).last()
    span = (c.index[-1] - c.index[0]).days / 365.25
    r = np.array(rets) if rets else np.zeros(1)
    return dict(total=(c.iloc[-1] / start - 1) * 100, per_year=((c.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100,
                learn=(ye.get(2023, np.nan) / start - 1) * 100,
                l1=(ye.get(2021, np.nan) / start - 1) * 100, l2=(ye.get(2023, np.nan) / ye.get(2021, np.nan) - 1) * 100,
                test=(ye.iloc[-1] / ye.get(2023, np.nan) - 1) * 100, trades=n,
                years={y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index},
                avg=float(r.mean() * 100), win=float((r > 0).mean() * 100))


def _init():
    cal, S, r20 = v.load(ss.EXCLUDE)
    prepare(S)
    _G["d"] = (cal, S, r20)


def _run(job):
    t0 = time.time()
    r = simulate(*_G["d"], *job)
    r["secs"] = time.time() - t0
    return job, r


def _row(job, r):
    f, d, x = job
    return (f"| {f} | {d} | {x:.0%} | {r['learn']:+.0f}% | {r['l1']:+.0f}% / {r['l2']:+.0f}% | {r['test']:+.0f}% "
            f"| {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% | {r['trades']} | {r['avg']:+.2f}% |")


HEAD = ["| Filter: close < N-day avg | Depth avg | Depth | Learn 2019–23 | 2019–21 / 2022–23 | **Test 2024–26** "
        "| Total | Per year | Worst drop | Trades | Avg trade |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]


def report(res: dict) -> list[str]:
    base = res[BASE]
    jobs = sorted(res, key=lambda j: -res[j]["learn"])
    best = jobs[0]
    L = ["# Moving-average length for the rebound — Rebound Select 33%", "",
         "Grade 3 rules with the average length changed. Filter N = the B signal needs close < N-day avg; "
         "depth = grade 3 needs close at least X% under the M-day avg (volume and SPY rules unchanged). "
         "Realistic costs, BBT/IR/AIV excluded. Choice made on **2019–23 only**; 2024–26 is the untouched test.",
         "", f"Runs: {len(res)}. Today's rule (200 / 200 / 20%): learn {base['learn']:+.0f}%, "
         f"test {base['test']:+.0f}%, total {base['total']:+.0f}%.", "",
         "## Same length for the filter and the depth (best depth per length, chosen on 2019–23)", ""] + HEAD
    for n in LENS:
        cand = [j for j in res if j[0] == n and j[1] == n]
        if cand:
            j = max(cand, key=lambda j: res[j]["learn"])
            L.append(_row(j, res[j]))
    L += ["", "## Every filter length (best depth length and level per filter, chosen on 2019–23)", ""] + HEAD
    for n in LENS:
        cand = [j for j in res if j[0] == n]
        if cand:
            j = max(cand, key=lambda j: res[j]["learn"])
            L.append(_row(j, res[j]))
    L += ["", "## Top 15 of all runs by 2019–23 (learn) — and how they did on 2024–26", ""] + HEAD
    L += [_row(j, res[j]) for j in jobs[:15]]
    test_rank = sorted(res, key=lambda j: -res[j]["test"])
    pct = sum(res[j]["test"] < res[best]["test"] for j in res) / len(res) * 100
    L += ["", f"Pick by learn: **{best[0]} / {best[1]} / {best[2]:.0%}** → test {res[best]['test']:+.0f}% "
          f"(today's rule {base['test']:+.0f}%); it beats {pct:.0f}% of all runs on the test.", "",
          "## For reference only: top 10 by the test period (hindsight — not a fair choice)", ""] + HEAD
    L += [_row(j, res[j]) for j in test_rank[:10]]
    L += ["", "## Depth level vs filter length, same length for both (test 2024–26, %)", "",
          "| N | " + " | ".join(f"{x:.0%}" for x in DEPTHS) + " |", "|---|" + "---|" * len(DEPTHS)]
    for n in LENS:
        L.append(f"| {n} | " + " | ".join(f"{res[(n, n, x)]['test']:+.0f}" if (n, n, x) in res else "–"
                                         for x in DEPTHS) + " |")
    L += ["", "## Same, learn 2019–23 (%)", "",
          "| N | " + " | ".join(f"{x:.0%}" for x in DEPTHS) + " |", "|---|" + "---|" * len(DEPTHS)]
    for n in LENS:
        L.append(f"| {n} | " + " | ".join(f"{res[(n, n, x)]['learn']:+.0f}" if (n, n, x) in res else "–"
                                         for x in DEPTHS) + " |")
    return L


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="only the baseline, to time one run")
    a = ap.parse_args()
    jobs = [BASE] if a.quick else [BASE] + [j for j in itertools.product(LENS, LENS, DEPTHS) if j != BASE]
    done = {}
    if CSV.exists() and not a.quick:
        old = pd.read_csv(CSV)
        for _, r in old.iterrows():
            done[(int(r.flt), int(r.dl), round(float(r.depth), 2))] = r.drop(["flt", "dl", "depth"]).to_dict()
    todo = [j for j in jobs if (j[0], j[1], round(j[2], 2)) not in done]
    print(f"{len(jobs)} runs, {len(todo)} to do", flush=True)
    res = {j: done[(j[0], j[1], round(j[2], 2))] for j in jobs if (j[0], j[1], round(j[2], 2)) in done}
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for k, (job, r) in enumerate(ex.map(_run, todo), 1):
            res[job] = r
            print(f"[{k}/{len(todo)}] {job} learn {r['learn']:+.0f}% test {r['test']:+.0f}% "
                  f"total {r['total']:+.0f}% ({r['secs']:.0f}s)", flush=True)
            if not a.quick and k % 10 == 0:
                _save(res)
    if a.quick:
        return
    _save(res)
    L = report(res)
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def _save(res):
    pd.DataFrame([dict(flt=j[0], dl=j[1], depth=j[2], **{k: x for k, x in r.items() if k != "years"})
                  for j, r in res.items()]).to_csv(CSV, index=False)


if __name__ == "__main__":
    main()
