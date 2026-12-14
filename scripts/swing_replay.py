"""Momentum dip replayed on 5-minute bars (2026-11-18): how much of the daily-bar result survives real fills?

Each morning the account places buy-limit orders at prior close - k x ATR on every stock in the top N by
momentum (orders for more stocks than free slots; the rest are cancelled once the slots are full).
Orders fill in the order the prices are reached during the day (5-minute bars; same bar -> higher
momentum first). Only slots free at the open can be filled (sales happen at the close). Fill price =
the limit, or the bar's open if it opens below the limit.

Fill rules:
  daily, touch     the swing_refine rule: day's low <= limit, best momentum first (no time order)
  touch            a 5-minute low <= limit
  1 cent through   a 5-minute low at least $0.01 below the limit (the usual 'trade-through' rule)
  0.1% through     a 5-minute low at least 0.1% below the limit
  0.3% through     at least 0.3% below

2019 S&P 500 list, Nov 2020 - Nov 2026, costs 0.10% per side. Learn 2020-23 / test 2024-26.

Usage: python -m scripts.swing_replay [--workers 3] -> reports/swing_replay.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import swing_refine as sr
from scripts import swing_study as ss

REPORT = ss.REPORT.with_name("swing_replay.md")
KS = (0.3, 0.5)
MODES = {"touch": ("abs", 0.0), "1 cent through": ("abs", 0.01), "0.1% through": ("rel", 0.001),
         "0.3% through": ("rel", 0.003)}
CONFIGS = [("Base: top 20, 9 months, dip 0.5, 10 slots", 20, "9m", 0.5, 10),
           ("Top 50, 6 months, dip 0.3, 10 slots", 50, "6m", 0.3, 10),
           ("Best: top 50, 6 months, dip 0.3, 5 slots", 50, "6m", 0.3, 5)]


def fills(job):
    """first fill bar (index within the day) and fill price per day, for each k and fill mode."""
    tk, lv = job
    df = pd.read_parquet(ss.fx.OUT / f"{tk}.parquet", columns=["open", "low"])
    day = pd.to_datetime(df.index.date)
    pos = df.groupby(day).cumcount().to_numpy()
    o, l = df["open"].to_numpy(), df["low"].to_numpy()
    out = {}
    for k in KS:
        lvl = lv[k].reindex(day).to_numpy()
        for mode, (kind, x) in MODES.items():
            hit = (l <= lvl - x) if kind == "abs" else (l <= lvl * (1 - x))
            hit &= ~np.isnan(lvl)
            idx = np.flatnonzero(hit)
            if not len(idx):
                continue
            first = pd.Series(idx, index=day[idx]).groupby(level=0).first()
            i = first.to_numpy()
            px = np.minimum(lvl[i], o[i])
            out[(k, mode, "t")] = pd.Series(pos[i].astype(float), index=first.index)
            out[(k, mode, "px")] = pd.Series(px, index=first.index)
    return tk, out


def simulate(P, E, T, S, sma, slots):
    """entries during the day in time order, only into slots free at the open; exits at the close."""
    C = P["c"]
    days = C.index
    c, sm = C.to_numpy(), sma.to_numpy()
    E, S = E.to_numpy(), S.to_numpy()
    T = T.to_numpy() if T is not None else np.zeros_like(E)
    cost = sr.COST
    cash, pos, curve, trades = 1.0, {}, [], []
    val = lambda t: sum(p["sh"] * (c[t, j] if not np.isnan(c[t, j]) else p["last"]) for j, p in pos.items())
    prev = 1.0
    for t in range(len(days)):
        free = slots - len(pos)
        if free > 0:
            cand = [j for j in np.flatnonzero(~np.isnan(E[t])) if j not in pos]
            cand.sort(key=lambda j: (T[t, j], -S[t, j]))
            for j in cand[:free]:
                amt = min(prev / slots, cash)
                if amt <= 0:
                    break
                px = E[t, j]
                pos[j] = dict(t=t, px=px, sh=amt / (px * (1 + cost)), last=px)
                cash -= amt
        for j in list(pos):
            p = pos[j]
            px = c[t, j]
            if np.isnan(px):
                continue
            p["last"] = px
            if p["t"] == t:
                continue
            held = t - p["t"]
            if held >= 10 or px > sm[t, j]:
                cash += p["sh"] * px * (1 - cost)
                trades.append((days[p["t"]], px / p["px"] * (1 - cost) / (1 + cost) - 1, held))
                del pos[j]
        prev = cash + val(t)
        curve.append(prev)
    return pd.Series(curve, index=days), trades


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    df = ss.daily_panel(a.workers)
    keep = {x.strip() for x in (ss.fx.ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()
            if x.strip() and not x.startswith("#")}
    P = ss.panels(df[df["tk"].isin(keep)])
    O, H, L, C = P["o"], P["h"], P["l"], P["c"]
    pc = C.shift(1)
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    P["atr"] = tr.rolling(14).mean()
    atr_prev = P["atr"].shift(1)
    sma5 = C.rolling(5).mean()
    ok = C.notna() & (C > 5)
    start = pd.Timestamp("2020-11-01")
    moms = {"9m": C.shift(1) / C.shift(190) - 1, "6m": C.shift(1) / C.shift(127) - 1}
    lvls = {k: pc - k * atr_prev for k in KS}

    jobs = [(tk, {k: lvls[k][tk].dropna() for k in KS}) for tk in C.columns]
    got = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (tk, out) in enumerate(ex.map(fills, jobs, chunksize=4)):
            got[tk] = out
            if i % 100 == 0:
                print("fills", i, flush=True)
    F = {}
    for k in KS:
        for mode in MODES:
            for f in ("t", "px"):
                F[(k, mode, f)] = pd.DataFrame({tk: o[(k, mode, f)] for tk, o in got.items() if (k, mode, f) in o}
                                               ).reindex(index=C.index, columns=C.columns)

    L_ = ["# Momentum dip replayed on 5-minute bars", "",
          "Limit orders on every top-N stock each morning, filled in the order prices are reached; only slots free "
          "at the open can be filled; sales at the close. 2019 S&P 500 list, Nov 2020 – Nov 2026, 0.10% per side. "
          "'Daily, touch' = the earlier daily-bar test.", "",
          "| Version | Fill rule | Total | A year | Worst drop | 2020–23 | 2024–26 | Trades | Win % | Avg per trade |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, top, mk, k, slots in CONFIGS:
        m = moms[mk]
        top_ = (m.rank(axis=1, ascending=False) <= top) & ok
        top_.loc[top_.index < start] = False
        rows = [("daily, touch", np.minimum(lvls[k], O).where(top_ & (L <= lvls[k])), None)]
        rows += [(mode, F[(k, mode, "px")].where(top_), F[(k, mode, "t")].where(top_)) for mode in MODES]
        for mode, E, T in rows:
            cv, trd = simulate(P, E, T, m.fillna(-np.inf), sma5, slots)
            s = ss.stats(cv, trd, start)
            L_.append(f"| {name} | {mode} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | "
                      f"{s['learn']:+.0f}% | {s['test']:+.0f}% | {s['n']} | {s['win']:.0f}% | {s['avg']:+.2f}% |")
            print(L_[-1], flush=True)
    m10 = sr.momentum_monthly(C, moms["9m"])
    spy = df[df["tk"] == "SPY"].set_index("day")["c"].reindex(C.index).ffill()
    for name, c in (("Momentum 10, monthly", m10), ("SPY", spy)):
        s = ss.stats(c, [], start)
        L_.append(f"| *{name}* | | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | "
                  f"{s['learn']:+.0f}% | {s['test']:+.0f}% | | | |")
    REPORT.write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
