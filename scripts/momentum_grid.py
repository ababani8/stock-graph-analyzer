"""Momentum settings on the S&P 500 2019 list: chosen on 2019-23 only, read on 2024-26.

Knobs: top N (10/20/30/50), look-back (6/9/12 months), skip the last month or not, re-pick every
1 or 3 months. Everything else as scripts/momentum_study (costs, no trimming, delisted names dropped).
The textbook setting (20 / 12 months / skip / monthly) is the reference.

Usage: python -m scripts.momentum_grid [--workers 3] [--market us] -> reports/momentum_grid[_<mkt>].md
"""
from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import momentum_study as ms
from scripts import world_study as w

TOPS, LOOKS, SKIPS, EVERY = (10, 20, 30, 50), (126, 189, 252), (0, 21), (1, 3)
BASE = (20, 252, 21, 1)
# --combo: idea 3b (momentum + Select 50 rebounds); the grade itself is not touched
C_TOPS, C_LOOKS, C_SKIPS, C_EVERY = (10, 20), (189, 252), (0, 21), (1, 3)
C_WHEN, C_CONC = ("nervous", "always"), (1 / 3, 0.5)
C_BASE = (20, 252, 21, 1, "nervous", 0.5)


def _run(job):
    top, look, skip, every = job[:4]
    extra = dict(overlay="sel", when=job[4], conc=job[5]) if len(job) > 4 else {}
    mkt = ms._G["mkt"]
    cal, S, r20 = ms._G["d"]
    us_like = mkt in w.US_LIKE
    ms.ss.SPREAD = 0.02 if us_like else 0.0
    slip = ms.ss.SLIP if us_like else w.WORLD_SLIP
    r = ms.simulate(cal, S, r20, ms._G["F"], base="mom", top=top, look=look, skip=skip, every=every,
                    slip=slip, live=ms._G["live"], **extra)
    r.pop("curve")
    r["learn"], r["test"] = w.halves(mkt, r["years"])
    return job, r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--market", default="us")
    ap.add_argument("--combo", action="store_true", help="idea 3b: momentum + Select 50 rebounds")
    a = ap.parse_args()
    if a.combo:
        jobs = list(itertools.product(C_TOPS, C_LOOKS, C_SKIPS, C_EVERY, C_WHEN, C_CONC))
        base = C_BASE
        knobs = (("Top N", 0, C_TOPS), ("Look-back", 1, C_LOOKS), ("Skip last month", 2, C_SKIPS),
                 ("Re-pick", 3, C_EVERY), ("Rebounds bought", 4, C_WHEN), ("Max per rebound", 5, C_CONC))
    else:
        jobs = list(itertools.product(TOPS, LOOKS, SKIPS, EVERY))
        base = BASE
        knobs = (("Top N", 0, TOPS), ("Look-back", 1, LOOKS), ("Skip last month", 2, SKIPS), ("Re-pick", 3, EVERY))
    res = {}
    with ProcessPoolExecutor(a.workers, initializer=ms._init, initargs=(a.market,)) as ex:
        for k, (job, r) in enumerate(ex.map(_run, jobs), 1):
            res[job] = r
            print(f"[{k}/{len(jobs)}] {job} learn {r['learn']:+.0f}% test {r['test']:+.0f}% "
                  f"total {r['total']:+.0f}% drop {r['drop']:.0f}%", flush=True)
    a1, a2 = w.labels(a.market)
    extra_h = " Rebounds bought | Max per rebound |" if a.combo else ""
    head = [f"| Top | Look-back | Skip last month | Re-pick |{extra_h} **{a1} (choice)** | **{a2} (test)** | Total "
            "| Per year | Worst drop | Picks |", "|---|---|---|---|" + "---|---|" * bool(a.combo) + "---|---|---|---|---|---|"]

    def row(j):
        r = res[j]
        return (f"| {j[0]} | {j[1] // 21} months | {'yes' if j[2] else 'no'} | every {j[3]} month{'s' if j[3] > 1 else ''} "
                + (f"| {'when nervous' if j[4] == 'nervous' else 'always'} | {j[5]:.0%} " if len(j) > 4 else "")
                + f"| {r['learn']:+.0f}% | {r['test']:+.0f}% | {r['total']:+.0f}% | {r['per_year']:.1f}% "
                f"| {r['drop']:.0f}% | {r['mom_trades']} |")
    by_learn = sorted(res, key=lambda j: -res[j]["learn"])
    best = by_learn[0]
    pct = sum(res[j]["test"] < res[best]["test"] for j in res) / len(res) * 100
    BASE_ = base
    title = "Idea 3b (momentum + Select 50 rebounds) settings" if a.combo else "Momentum settings"
    L = [f"# {title} — {w.MARKETS[a.market]}", "",
         f"{len(res)} runs. Choice made on **{a1} only**; {a2} is the untouched test. Textbook setting: "
         f"{a1} {res[BASE_]['learn']:+.0f}%, {a2} {res[BASE_]['test']:+.0f}%, total {res[BASE_]['total']:+.0f}%.", "",
         f"Pick by {a1}: **top {best[0]}, {best[1] // 21} months, skip {'yes' if best[2] else 'no'}, every {best[3]}"
         + (f", rebounds {best[4]}, max {best[5]:.0%}" if a.combo else "") + "** "
         f"→ {a2} {res[best]['test']:+.0f}%; it beats {pct:.0f}% of the runs on the test.", "",
         f"Runs with {a2} above the textbook setting: {sum(res[j]['test'] > res[BASE_]['test'] for j in res)} of {len(res)}; "
         f"median {a2} of all runs {np.median([r['test'] for r in res.values()]):+.0f}%.", "",
         "## All runs, best first by the choice period", ""] + head + [row(j) for j in by_learn]
    for name, knob, vals in knobs:
        L += ["", f"## {name}: median over the other settings", "", f"| {name} | {a1} | {a2} | Total | Worst drop |",
              "|---|---|---|---|---|"]
        for x in vals:
            rs = [res[j] for j in res if j[knob] == x]
            L.append(f"| {f'{x:.0%}' if isinstance(x, float) else x} | {np.median([r['learn'] for r in rs]):+.0f}% | {np.median([r['test'] for r in rs]):+.0f}% "
                     f"| {np.median([r['total'] for r in rs]):+.0f}% | {np.median([r['drop'] for r in rs]):.0f}% |")
    stem = "momentum_grid_3b" if a.combo else "momentum_grid"
    out = ms.REPORT.with_name(f"{stem}.md" if a.market == "us" else f"{stem}_{a.market}.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12]))
    print("\n".join(L[-40:]))


if __name__ == "__main__":
    main()
