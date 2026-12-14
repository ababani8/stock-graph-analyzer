"""Shared-pool comparison across the three test periods (current bots vs new signals).

Usage: python -m scripts.compare_periods [--slots 10] [--close]
  default entry = next day's open for the new signals (realistic);
  --close = buy at the signal-day close. The bots always fill at their plan entry.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import scripts.replay as R
from scripts.pool_sim import max_drawdown, pool
from scripts.replay import START, find_trades, load_daily, precompute
from scripts.signal_lab import SIGNALS, features
from scripts.signal_sim import EXITS, SIG1, SIG3, add_sim_features
from scripts.universe_sim import read_universe

ROOT = Path(__file__).resolve().parent.parent
FIXED, RUN, _ = EXITS
MIX = (FIXED, RUN)
PERIODS = [("2022 (bear)", "data/history_2022", "data/universe_2022.txt"),
           ("2023–25 (bull)", "data/history_2023_25", "data/universe_2023_25.txt"),
           ("Last year", "data/history", "data/universe_top100.txt")]
CONFIGS = [("Current bots", "bots", None),
           ("#3, +5% / -3%", "#3", FIXED),
           ("#3, let it run", "#3", RUN),
           ("#3, half +5% / half let it run", "#3", MIX),
           ("#1 or #3, +5% / -3%", "#1 or #3", FIXED),
           ("#1 or #3, let it run", "#1 or #3", RUN),
           ("#1 or #3, half +5% / half let it run", "#1 or #3", MIX),
           ("RANDOM entry, +5% / -3% (avg of 5)", "random", FIXED),
           ("RANDOM entry, let it run (avg of 5)", "random", RUN)]
SEEDS = 5


def load_period(hist: str, uni: str):
    R.HISTORY = ROOT / hist
    data, sigs, rank, bots = {}, {}, {}, {}
    for tk in read_universe(ROOT / uni):
        df = load_daily(tk)
        if len(df) <= START + 20:
            continue
        f = add_sim_features(df, features(df))
        data[tk] = (df, f)
        s1, s3 = SIGNALS[SIG1](df, f).fillna(False), SIGNALS[SIG3](df, f).fillna(False)
        sigs[tk] = {"#3": s3.to_numpy(bool), "#1 or #3": (s1 | s3).to_numpy(bool)}
        rank[tk] = (s3.astype(float) * 10 + (df["volume"] / f["vol20"]).fillna(0)).to_numpy()
        bt = {}
        for tr in find_trades(df, precompute(tk, df), START):
            if tr.fill_day is None:
                continue
            k, px, _ = tr.fixed if tr.fixed else (len(df) - 1, float(df["close"].iloc[-1]), "")
            bt[tr.fill_day] = (tr.fill_day, tr.entry, k, px)
        bots[tk] = bt
    return data, sigs, rank, bots


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=10)
    ap.add_argument("--close", action="store_true")
    args = ap.parse_args()
    nxt = not args.close
    table = {c[0]: [] for c in CONFIGS}
    table["Buy & hold"] = []
    for pname, hist, uni in PERIODS:
        data, sigs, rank, bots = load_period(hist, uni)
        st = 1000 * len(data)
        for name, sname, ex in CONFIGS:
            if sname == "bots":
                r = pool(data, sigs, rank, "#3", None, args.slots, False, {}, st, fixed_trades=bots)
            elif sname == "random":
                # random buy days at the same rate as '#1 or #3' signals
                rate = np.mean([v["#1 or #3"][START:].mean() for v in sigs.values()])
                rs = []
                for seed in range(SEEDS):
                    rng = np.random.default_rng(seed)
                    for tk in sigs:
                        sigs[tk]["random"] = rng.random(len(sigs[tk]["#3"])) < rate
                    rs.append(pool(data, sigs, rank, "random", ex, args.slots, False, {}, st,
                                   next_open=nxt))
                r = dict(final=np.mean([x["final"] for x in rs]), dd=np.mean([x["dd"] for x in rs]))
            else:
                r = pool(data, sigs, rank, sname, ex, args.slots, False, {}, st, next_open=nxt)
            table[name].append((r["final"] / st - 1, r["dd"]))
        bh = sum(1000 * df["close"].iloc[START:] / df["close"].iloc[START] for df, _ in data.values())
        table["Buy & hold"].append((float(bh.iloc[-1]) / st - 1, max_drawdown(list(bh))))
        print(f"done {pname}", flush=True)

    L = [f"# Shared pool ({args.slots} slots) across periods — entry "
         f"{'signal-day close' if args.close else 'next-day open'} for new signals", "",
         "| Strategy | " + " | ".join(p[0] for p in PERIODS) + " | All combined | Worst drawdown |",
         "|---|" + "---|" * (len(PERIODS) + 2)]
    for name, vals in table.items():
        comb = 1.0
        for ret, _ in vals:
            comb *= 1 + ret
        L.append(f"| {name} | " + " | ".join(f"{ret*100:+.1f}%" for ret, _ in vals)
                 + f" | **{(comb-1)*100:+.0f}%** | {min(dd for _, dd in vals):.1f}% |")
    L.append("\nAll combined = the three results compounded (Nov–Dec 2025 appears in two periods).")
    text = "\n".join(L)
    print(text)
    out = ROOT / "reports" / f"compare_periods_{'close' if args.close else 'nextopen'}.md"
    out.write_text(text, encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
