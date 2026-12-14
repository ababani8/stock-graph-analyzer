"""Account test for the pair study: Rebound Select (grade 3, cash split, max 33% / 50% each)
with a wider exit — for every trade, or only when 2+ of the stock's 5 most correlated stocks
also rebounded with grade >= 2 in the last 6 days ("group rebound", from scripts/pair_study).

Realistic costs (0.1% per side + $0.02/share), BBT/IR/AIV excluded, same simulator rules as
scripts/swap_study. Usage: python -m scripts.pair_account [--workers 3] -> reports/pair_account.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from scripts import pair_study as ps
from scripts import swap_study as ss
from scripts import verify_independent as v

REPORT = v.ROOT / "reports" / "pair_account.md"
EXITS = {"normal": (3.0, 20), "4 ATR / 30d": (4.0, 30), "5 ATR / 40d": (5.0, 40)}
_G = {}


def simulate(cal, S, r20, conc, conf: set, wide_exit: str, wide_when: str, only_conf: bool,
             slip: float = ss.SLIP, log: list | None = None):
    """wide_when: 'never' | 'all' | 'confirmed'.  only_conf: buy only confirmed signals."""
    start = 1000.0 * len(S)
    cash, pos, plan, curve, n = start, [], [], [], 0
    last = len(cal) - 1
    for i in range(v.FIRST_DAY, len(cal)):
        for p in pos:
            cash += p["sh"] * S[p["tk"]]["div"][i]
        for q in plan:
            s = S[q["tk"]]
            px = s["o"][i] * (1 + slip)
            if log is not None:
                log.append((q["tk"], str(cal[i].date())))
            wide = wide_when == "all" or (wide_when == "confirmed" and (q["tk"], q["t"]) in conf)
            trail, maxd = EXITS[wide_exit] if wide else EXITS["normal"]
            pos.append(dict(tk=q["tk"], sh=q["size"] / px, day=i, stop=s["o"][i] - 2 * s["atr"][q["t"]],
                            hi=s["o"][i], trail=trail, maxd=maxd))
        plan = []
        keep = []
        for p in pos:
            s = S[p["tk"]]
            out = None
            if s["l"][i] <= p["stop"]:
                out = min(s["o"][i], p["stop"])
            else:
                p["hi"] = max(p["hi"], s["c"][i])
                p["stop"] = max(p["stop"], p["hi"] - p["trail"] * s["atr"][i])
                if i - p["day"] >= p["maxd"]:
                    out = s["c"][i]
            if out is None:
                keep.append(p)
            else:
                cash += p["sh"] * (out * (1 - slip) - ss.SPREAD)
                n += 1
        pos = keep
        eq = cash + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
        curve.append(eq)
        if i == last:
            break
        held = {p["tk"] for p in pos}
        cands = []
        for tk, s in S.items():
            if tk in held or not s["B"][i]:
                continue
            if not (s["deep"][i] <= -0.20 and s["volr"][i] <= 1.0 and r20[i] < 0.0785):
                continue
            if only_conf and (tk, i) not in conf:
                continue
            cands.append((-s["atr"][i] / s["c"][i], tk))
        cands.sort(reverse=True)
        each = min(eq * conc, cash / len(cands)) if cands else 0
        for _sc, tk in cands:
            size = min(each, cash)
            if size < 50:
                break
            cash -= size
            plan.append(dict(tk=tk, t=i, size=size))
        curve[-1] = cash + sum(q["size"] for q in plan) + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
    c = pd.Series(curve, index=cal[v.FIRST_DAY:v.FIRST_DAY + len(curve)])
    ye = c.groupby(c.index.year).last()
    span = (c.index[-1] - c.index[0]).days / 365.25
    return dict(total=(c.iloc[-1] / start - 1) * 100, per_year=((c.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, train=(ye.get(2023, float("nan")) / start - 1) * 100,
                test=(ye.iloc[-1] / ye.get(2023, float("nan")) - 1) * 100, trades=n,
                years={y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index})


def _init():
    _G["d"] = v.load(ss.EXCLUDE)
    sig = pd.read_parquet(ps.CACHE)
    _G["conf"] = set(zip(sig.loc[sig.conf_corr_g2 >= 2, "tk"], sig.loc[sig.conf_corr_g2 >= 2, "t"]))


def _run(job):
    conc, wide_exit, wide_when, only_conf = job
    return job, simulate(*_G["d"], conc, _G["conf"], wide_exit, wide_when, only_conf)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = []
    for conc in (1 / 3, 0.5):
        jobs.append((conc, "normal", "never", False))
        for ex in ("4 ATR / 30d", "5 ATR / 40d"):
            jobs += [(conc, ex, "all", False), (conc, ex, "confirmed", False)]
        jobs += [(conc, "normal", "never", True), (conc, "5 ATR / 40d", "all", True)]
    res = {}
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for job, r in ex.map(_run, jobs):
            res[job] = r
            print(job, {k: round(x, 1) for k, x in r.items()}, flush=True)
    L = ["# Pair study, account test — wider exit after a group rebound", "",
         "Rebound Select (grade 3), realistic costs, BBT/IR/AIV excluded, 2019-01 → 2026-10. "
         "'Group rebound' = 2+ of the stock's 5 most correlated stocks also rebounded with grade ≥ 2 "
         "in the last 6 days. Normal exit = trailing 3 ATR, day 20.", ""]
    for conc in (1 / 3, 0.5):
        L += [f"## Max {conc:.0%} per stock", "",
              "| Buys | Exit | Total | Per year | Worst drop | 2019–23 | 2024–26 | Trades |",
              "|---|---|---|---|---|---|---|---|"]
        for job in [j for j in jobs if j[0] == conc]:
            r = res[job]
            buys = "group rebounds only" if job[3] else "all grade 3"
            exit_ = ("normal" if job[2] == "never" else
                     f"{job[1]} for all" if job[2] == "all" else f"{job[1]} after a group rebound, else normal")
            L.append(f"| {buys} | {exit_} | {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% "
                     f"| {r['train']:+.0f}% | {r['test']:+.0f}% | {r['trades']} |")
        L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
