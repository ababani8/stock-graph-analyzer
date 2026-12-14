"""Swing trades of 2-20 days (2026-11-18, user's option B). Four ideas, one account each:

  1. Momentum dip      the top 20 by 9-month gain (prior close); buy with a limit order at prior close - k x ATR
                       (a dip during the day); sell at the first close above the 5-day average, or after
                       `days` days. Ranked by 9-month gain.
  2. Short-term reversion  above the 200-day average and RSI(2) under a bar (sharp 2-3 day drop): buy at
                       the close; sell at the first close above the 5-day average, or after 10 days. Lowest
                       RSI first.
  3. Quiet breakout    the 20-day range is in the narrowest quarter of the past year, then the close breaks
                       the 20-day high on 2x+ volume: buy at the close; trailing stop k x ATR under the highest
                       close, or after `days` days. Highest volume ratio first.
  4. Earnings-type gap open 5%+ above the prior close on 3x+ volume and closes above its open: buy at the
                       close; sell after `days` days or at a close under the gap day's low. Biggest gap first.

Account: up to 10 positions, 10% of the account each at entry; cash waits. Costs 0.10% per side.
Stocks: the 2019-01-02 S&P 500 list only (no hindsight on later members), daily bars built from the
5-minute bars (data/intraday_5m, 2020 - Nov 2026). Learn 2020-23 picks one setting per idea; test 2024-26.
'At the close' = the last 5-minute bar (15:55-16:00) in practice.

Usage: python -m scripts.swing_study [--workers 3] -> reports/swing_study.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import intraday_fetch as fx

REPORT = fx.ROOT / "reports" / "swing_study.md"
CACHE = fx.ROOT / ".cache" / "daily_from_5m.parquet"
COST = 0.0010
SLOTS = 10


def _daily(path):
    df = pd.read_parquet(path)
    d = df.groupby(df.index.date).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"),
                                      c=("close", "last"), v=("volume", "sum"), n=("close", "size"))
    d = d[d["n"] >= 60].drop(columns="n")
    d.index = pd.to_datetime(d.index)
    d["tk"] = path.stem
    return d


def daily_panel(workers):
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    files = sorted(fx.OUT.glob("*.parquet"))
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_daily, files, chunksize=8))
    df = pd.concat(parts).reset_index(names="day")
    df.to_parquet(CACHE)
    return df


def panels(df):
    P = {k: df.pivot(index="day", columns="tk", values=k) for k in "ohlcv"}
    return P


def rsi2(c):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def simulate(P, entry, score, exit_kw):
    """entry: DataFrame of entry prices (NaN = no signal) for day t; score: higher = first.
    exit_kw: days (max hold), sma5 (sell at a close above the 5-day avg), trail (k x ATR under the highest
    close), floor (DataFrame: sell at a close under this level set at entry)."""
    O, C, L = P["o"], P["c"], P["l"]
    days, tks = C.index, C.columns
    c, atr, sma5 = C.to_numpy(), P["atr"].to_numpy(), P["sma5"].to_numpy()
    E, S = entry.to_numpy(), score.to_numpy()
    F = exit_kw.get("floor")
    F = F.to_numpy() if F is not None else None
    cash, pos, curve, trades = 1.0, {}, [], []
    for t in range(len(days)):
        # exits at this close (positions bought before today)
        for j in list(pos):
            p = pos[j]
            px = c[t, j]
            if np.isnan(px):
                continue
            p["hi"] = max(p["hi"], px)
            held = t - p["t"]
            out = held >= exit_kw.get("days", 10)
            if exit_kw.get("sma5") and px > sma5[t, j]:
                out = True
            if exit_kw.get("trail") and px < p["hi"] - exit_kw["trail"] * p["atr"]:
                out = True
            if F is not None and px < p["floor"]:
                out = True
            if out:
                cash += p["sh"] * px * (1 - COST)
                trades.append((days[p["t"]], px / p["px"] * (1 - COST) / (1 + COST) - 1, held))
                del pos[j]
        # entries at today's signal price
        eq = cash + sum(p["sh"] * (c[t, j] if not np.isnan(c[t, j]) else p["px"]) for j, p in pos.items())
        free = SLOTS - len(pos)
        if free > 0:
            cand = np.flatnonzero(~np.isnan(E[t]))
            cand = [j for j in cand if j not in pos]
            cand.sort(key=lambda j: -S[t, j])
            for j in cand[:free]:
                amt = min(eq / SLOTS, cash)
                if amt <= 0:
                    break
                px = E[t, j]
                pos[j] = dict(t=t, px=px, sh=amt / (px * (1 + COST)), hi=c[t, j], atr=atr[t, j],
                              floor=F[t, j] if F is not None else np.nan)
                cash -= amt
        curve.append(cash + sum(p["sh"] * (c[t, j] if not np.isnan(c[t, j]) else p["px"]) for j, p in pos.items()))
    return pd.Series(curve, index=days), trades


def stats(curve, trades, start):
    c = curve[curve.index >= start]
    c = c / c.iloc[0]
    span = (c.index[-1] - c.index[0]).days / 365.25
    y = c.groupby(c.index.year).last()
    yrs = (y / y.shift(1).fillna(1.0) - 1) * 100
    part = lambda a, b: (c[(c.index.year >= a) & (c.index.year <= b)].iloc[-1] /
                         c[c.index.year < a].iloc[-1] if a > c.index[0].year else
                         c[(c.index.year >= a) & (c.index.year <= b)].iloc[-1]) * 100 - 100
    tr = [x for x in trades if x[0] >= start]
    r = np.array([x[1] for x in tr]) if tr else np.zeros(1)
    return dict(total=(c.iloc[-1] - 1) * 100, cagr=(c.iloc[-1] ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, learn=part(2020, 2023), test=part(2024, 2026),
                n=len(tr), win=(r > 0).mean() * 100, avg=r.mean() * 100,
                hold=float(np.mean([x[2] for x in tr])) if tr else 0, yrs=yrs)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    df = daily_panel(a.workers)
    keep = {x.strip() for x in (fx.ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()
            if x.strip() and not x.startswith("#")}
    spy = df[df["tk"] == "SPY"].set_index("day")["c"]
    df = df[df["tk"].isin(keep)]
    P = panels(df)
    O, H, L, C, V = P["o"], P["h"], P["l"], P["c"], P["v"]
    pc = C.shift(1)
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    P["atr"] = tr.rolling(14).mean()
    atr_prev = P["atr"].shift(1)
    P["sma5"] = C.rolling(5).mean()
    sma200 = C.rolling(200).mean()
    mom = C.shift(1) / C.shift(190) - 1
    vavg = V.shift(1).rolling(20).mean()
    ok = C.notna() & (C > 5)
    start = pd.Timestamp("2020-11-01")                         # after the 200-day warm-up
    NaN = np.nan

    ideas = {}
    # 1. momentum dip
    top20 = mom.rank(axis=1, ascending=False) <= 20
    for k in (0.5, 1.0, 1.5):
        lvl = pc - k * atr_prev
        hit = top20 & ok & (L <= lvl)
        ent = np.minimum(lvl, O).where(hit)
        for d in (5, 10):
            ideas[("1. Momentum dip", f"dip {k} ATR, max {d} days")] = (ent, mom, dict(days=d, sma5=True))
    # 2. short-term reversion
    r2 = rsi2(C)
    for bar in (5, 10, 20):
        sig = ok & (C > sma200) & (r2 < bar)
        for d in (5, 10):
            ideas[("2. Short-term reversion", f"RSI(2) < {bar}, max {d} days")] = (C.where(sig), -r2, dict(days=d, sma5=True))
    # 3. quiet breakout
    rng20 = (H.rolling(20).max() - L.rolling(20).min()) / C
    quiet = rng20.shift(1) <= rng20.shift(1).rolling(250, min_periods=200).quantile(0.25)
    brk = C > H.shift(1).rolling(20).max()
    for m in (1.5, 2.0):
        sig = ok & quiet & brk & (V >= m * vavg)
        for trail, d in ((2.0, 10), (3.0, 20)):
            ideas[("3. Quiet breakout", f"volume {m}x, trail {trail} ATR, max {d} days")] = (
                C.where(sig), V / vavg, dict(days=d, trail=trail))
    # 4. earnings-type gap
    gap = O / pc - 1
    for g, m in ((0.05, 3.0), (0.03, 2.0)):
        sig = ok & (gap >= g) & (V >= m * vavg) & (C > O)
        for d in (10, 20):
            ideas[("4. Gap & go", f"gap {g:.0%}+ on {m}x volume, max {d} days")] = (
                C.where(sig), gap, dict(days=d, floor=L))
    jobs = list(ideas.items())
    res = {}
    for key, (ent, sc, kw) in jobs:
        ent = ent.copy()
        ent.loc[ent.index < start] = np.nan
        curve, trades = simulate(P, ent, sc.fillna(-np.inf), kw)
        res[key] = stats(curve, trades, start)
        print(key, f"{res[key]['total']:+.0f}% learn {res[key]['learn']:+.0f}% test {res[key]['test']:+.0f}%", flush=True)

    sp = spy[spy.index >= start]
    sp = sp / sp.iloc[0]
    eqw = (C.pct_change(fill_method=None).mean(axis=1).fillna(0) + 1).cumprod()
    eqw = eqw[eqw.index >= start]
    bench = {"SPY": sp, "Equal weight, 2019 list": eqw / eqw.iloc[0]}
    L_ = ["# Swing trades, 2–20 days (option B)", "",
          f"2019 S&P 500 list ({C.shape[1]} stocks with data), daily bars from the 5-minute data, Nov 2020 – Nov 2026 "
          "(the first months are warm-up for the 200-day average). Up to 10 positions, 10% each, costs 0.10% per side. "
          "**Learn** = Nov 2020 – 2023 (pick the setting), **test** = 2024–26.", "",
          "| Idea | Setting | Total | A year | Worst drop | Learn | Test | Trades | Win % | Avg per trade | Days held |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    best = {}
    for (idea, setting), s in res.items():
        if idea not in best or s["learn"] > res[(idea, best[idea])]["learn"]:
            best[idea] = setting
    for (idea, setting), s in res.items():
        mark = " ⭐" if best[idea] == setting else ""
        L_.append(f"| {idea} | {setting}{mark} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | "
                  f"{s['learn']:+.0f}% | {s['test']:+.0f}% | {s['n']} | {s['win']:.0f}% | {s['avg']:+.2f}% | {s['hold']:.1f} |")
    for k, c in bench.items():
        s = stats(c, [], start)
        L_.append(f"| *{k}* | buy & hold | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | "
                  f"{s['learn']:+.0f}% | {s['test']:+.0f}% | | | | |")
    L_ += ["", "⭐ = best setting of that idea on the learn period; judge it by its test column.", ""]
    REPORT.write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
