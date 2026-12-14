"""The Original bot (the app's own swing bots) on the six data sets, rules unchanged.

Step 1 (slow, ~0.07 s per stock-day): the app engine on every stock and day of each market, honest
fills, like scripts/bots_sp2019 (the US trades are already saved in data/bots_sp2019_trades_honest.pkl).
Engine output is cached per stock in .cache/plans_world/<market>/ and the trades in
data/world/<market>/original_trades.pkl, so a stopped run picks up where it left off.
Step 2: the account, same as live_bots.step_engine: 10 slots, calmest (previous day) first,
buy at the engine's fill price, sell at its exit price, dividends paid.
Costs as world_study: US lists 0.1% per side + $0.02/share; abroad 0.11% per side.

Quick mode (--since 2025-01-01 --sample 100): only the last part of each period (the 2010 list:
from --since2010) and at most 100 random stocks per market; Rebound, Select 50 and buy & hold are
run on the same stocks and days -> reports/world_original_quick.md.

Usage: python -m scripts.world_original [--workers 4] [--markets ta,kospi,...] [--since D --sample N]
"""
from __future__ import annotations

import argparse
import pickle
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from scripts import sma_study as sm
from scripts import swap_study as ss
from scripts import verify_independent as v
from scripts import world_fetch as wf
from scripts import world_study as w

REPORT = v.ROOT / "reports" / "world_original.md"
US_TRADES = v.ROOT / "data" / "bots_sp2019_trades_honest.pkl"
ORDER = ("us", "ta", "kospi", "europe", "sp400", "sp2010")      # small markets first
SLOTS = 10


def trades_path(mkt, start=None):
    return wf.OUT / mkt / ("original_trades.pkl" if start is None else f"original_trades_from{start}.pkl")


def one(job):
    """Engine trades for one stock: {fill_day: (fill_day, entry, exit_day, exit_px)}."""
    mkt, tk, df, start = job
    warnings.filterwarnings("ignore")
    from scripts import replay
    replay.PLANS = v.ROOT / ".cache" / "plans_world" / mkt         # own cache per market
    bt = {}
    for tr in replay.find_trades(df, replay.precompute(tk, df, start), start,
                                 rules=replay.ExitRules(honest_fills=True)):
        if tr.fill_day is None:
            continue
        k, px, _ = tr.fixed if tr.fixed else (len(df) - 1, float(df["close"].iloc[-1]), "")
        bt[tr.fill_day] = (tr.fill_day, float(tr.entry), int(k), float(px))
    return mkt, tk, bt


def engine_trades(mkt, cal, S, workers, start=None):
    """start: first trading day index (None = the full period). Full-period trades already computed
    are reused for a later start (trades filled from that day on)."""
    s0 = v.FIRST_DAY if start is None else start
    full = {}
    if mkt == "us":
        full = pickle.load(open(US_TRADES, "rb"))
    elif trades_path(mkt).exists():
        full = pickle.load(open(trades_path(mkt), "rb"))
    if start is None and mkt == "us":
        return full
    p = trades_path(mkt, start)
    done = pickle.load(open(p, "rb")) if p.exists() else {}
    for tk in S:
        if tk not in done and tk in full:
            done[tk] = {d: t for d, t in full[tk].items() if t[0] >= s0}
    todo = [t for t in S if t not in done]
    if not todo:
        return done
    print(f"{mkt}: engine on {len(todo)} stocks ({len(done)} already done)", flush=True)
    t0 = time.time()
    jobs = []
    for tk in todo:
        s = S[tk]
        jobs.append((mkt, tk, pd.DataFrame({"open": s["o"], "high": s["h"], "low": s["l"], "close": s["c"],
                                            "volume": s["v"]}, index=cal), s0))
    with ProcessPoolExecutor(workers) as ex:
        for n, f in enumerate(as_completed([ex.submit(one, j) for j in jobs]), 1):
            _m, tk, bt = f.result()
            done[tk] = bt
            pickle.dump(done, open(p, "wb"))
            if n % 10 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"{mkt}: {n}/{len(jobs)} stocks, {el / 60:.0f} min, ~{el / n * (len(jobs) - n) / 60:.0f} min "
                      "left in this market", flush=True)
    return done


def account(cal, S, bots, slip):
    """live_bots.step_engine with costs: dividends, exits, buys (calmest yesterday first), same-day exits."""
    fills, exits = {}, {}
    for tk in S:
        for _d, (fd, entry, k, px) in bots.get(tk, {}).items():
            fills.setdefault(fd, {})[tk] = entry
            exits[(tk, fd)] = (k, px)
    calm = {tk: -np.r_[1.0, (s["atr"] / s["c"])[:-1]] for tk, s in S.items()}
    start = 1000.0 * len(S)
    cash, pos, curve, n, rets = start, [], [], 0, []
    last = len(cal) - 1

    def close_due(i):
        nonlocal cash, pos, n
        keep = []
        for p in pos:
            k, px = exits[(p["tk"], p["fd"])]
            if k == i:
                got = p["sh"] * (px * (1 - slip) - ss.SPREAD)
                cash += got
                n += 1
                rets.append(got / p["cost"] - 1)
            else:
                keep.append(p)
        pos = keep
    for i in range(v.FIRST_DAY, len(cal)):
        for p in pos:
            cash += p["sh"] * S[p["tk"]]["div"][i]
        close_due(i)
        eq = cash + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
        held = {p["tk"] for p in pos}
        today = fills.get(i, {}) if i < last else {}
        cands = sorted((tk for tk in today if tk not in held), key=lambda tk: calm[tk][i], reverse=True)
        for tk in cands[:max(SLOTS - len(pos), 0)]:
            size = min(eq / SLOTS, cash)
            if size < 50:
                break
            cash -= size
            pos.append(dict(tk=tk, fd=i, sh=size / (today[tk] * (1 + slip)), cost=size))
        close_due(i)
        curve.append(cash + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos))
    c = pd.Series(curve, index=cal[v.FIRST_DAY:])
    ye = c.groupby(c.index.year).last()
    span = (c.index[-1] - c.index[0]).days / 365.25
    r = np.array(rets) if rets else np.zeros(1)
    return dict(total=(c.iloc[-1] / start - 1) * 100, per_year=((c.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, trades=n, avg=float(r.mean() * 100),
                win=float((r > 0).mean() * 100),
                years={y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index})


def load(mkt):
    cal, S, r20 = w.load(mkt)
    folder = v.HIST if mkt == "us" else wf.OUT / mkt / "history"
    for tk, s in S.items():                       # volume, for the engine (verify_independent drops it)
        d = pd.read_csv(folder / f"{tk}_daily.csv", index_col=0, parse_dates=True)
        s["v"] = d["volume"].reindex(cal).ffill().to_numpy(float)
    return cal, S


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--markets", default=",".join(ORDER))
    ap.add_argument("--since", default=None, help="quick mode: trade from this day (2019-26 sets)")
    ap.add_argument("--since2010", default="2017-01-01", help="quick mode: same for the 2010 list")
    ap.add_argument("--sample", type=int, default=0, help="quick mode: at most this many stocks per market")
    a = ap.parse_args()
    quick = a.since is not None
    report = REPORT.with_name("world_original_quick.md") if quick else REPORT
    rows = {}
    for mkt in a.markets.split(","):
        cal, S = load(mkt)
        if a.sample and len(S) > a.sample:
            keep = set(random.Random(0).sample(sorted(S), a.sample))
            S = {t: s for t, s in S.items() if t in keep}
        start = None
        if quick:
            start = int(cal.searchsorted(pd.Timestamp(a.since2010 if mkt == "sp2010" else a.since)))
        bots = engine_trades(mkt, cal, S, a.workers, start)
        us_like = mkt in w.US_LIKE
        slip = ss.SLIP if us_like else w.WORLD_SLIP
        v.FIRST_DAY = start or 252                    # all simulators start trading here
        ss.SPREAD = 0.02 if us_like else 0.0
        res = {"Buy and hold": w.buy_hold(cal, S), "Original": account(cal, S, bots, slip)}
        if quick:
            sm.prepare(S)
            r20 = w.load(mkt)[2]
            res["Rebound"] = sm.simulate(cal, S, r20, 200, 200, 0.0, conc=None, slip=slip, graded=False)
            res["Rebound Select 50"] = sm.simulate(cal, S, r20, 200, 200, 0.20, conc=0.5, slip=slip)
        else:
            for r in res.values():
                r["learn"], r["test"] = w.halves(mkt, r["years"])
        ss.SPREAD = 0.02
        r0 = account(cal, S, bots, 0.0)
        v.FIRST_DAY = 252
        rows[mkt] = (res, r0, len(S), cal[start or 252], cal[-1])
        print(mkt, {b: f"{r['total']:+.0f}%" for b, r in res.items()},
              f"Original trades {res['Original']['trades']}, no slippage {r0['total']:+.0f}%", flush=True)
        if quick:
            L = ["# The Original bot, quick test (last ~2 years, up to 100 random stocks per market)", "",
                 "App engine unchanged, honest fills, 10 slots, calmest first. Rebound, Select 50 and buy & hold "
                 "on the same stocks and days. Costs as `reports/world_study.md`.", "",
                 "| Market | Stocks | Days | Buy and hold | Rebound | Rebound Select 50 | Original | Original worst drop "
                 "| Original trades | Original avg trade | Original without slippage |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for m, (res, r0, n, d0, d1) in rows.items():
                o = res["Original"]
                L.append(f"| {w.MARKETS[m]} | {n} | {d0.date()} → {d1.date()} | {res['Buy and hold']['total']:+.0f}% "
                         f"| {res['Rebound']['total']:+.0f}% | {res['Rebound Select 50']['total']:+.0f}% "
                         f"| {o['total']:+.0f}% | {o['drop']:.0f}% | {o['trades']} | {o['avg']:+.2f}% "
                         f"| {r0['total']:+.0f}% |")
        else:
            L = ["# The Original bot (the app's swing bots) on the six data sets", "",
                 "App engine unchanged, honest fills, 10 slots, calmest first. Costs as `reports/world_study.md`. "
                 "Parts: 2019–23 / 2024–26 (2010–14 / 2015–18).", "",
                 "| Market | Original | Per year | Worst drop | 1st part | 2nd part | Trades | Avg trade | Win rate "
                 "| Buy and hold | Original without slippage |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for m, (res, r0, n, d0, d1) in rows.items():
                r, bh = res["Original"], res["Buy and hold"]
                L.append(f"| {w.MARKETS[m]} | {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% "
                         f"| {r['learn']:+.0f}% | {r['test']:+.0f}% | {r['trades']} | {r['avg']:+.2f}% "
                         f"| {r['win']:.0f}% | {bh['total']:+.0f}% | {r0['total']:+.0f}% |")
        report.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
