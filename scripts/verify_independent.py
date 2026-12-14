"""Independent re-check of the Rebound strategies: a from-scratch day-by-day simulator that
shares NO code with pool_sim / signal_sim / results_store (only the raw CSV files).

Rules (same as the backtests): signal at the close of day t, buy at the next open; stop =
open - 2 x ATR(signal day); trailing stop = highest close - 3 x ATR, only up; sell at the
stop (or the open if it gaps below), else at the close of day 20; $0.02/share on each sale;
dividends paid if held before the ex-date. 10 equal slots, or the cash split over the day's
picks with a max share of the account per stock (conc).

Usage: python -m scripts.verify_independent [--exclude BBT,IR,AIV] [--spread 0.02] [--slip_bps 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HIST, DIVS = ROOT / "data" / "history_sp2019", ROOT / "data" / "dividends_sp2019"
FIRST_DAY = 252


def load(exclude: set[str], hist: Path = HIST, divs: Path = DIVS, names: list[str] | None = None,
         index: str = "SPY", cal: pd.DatetimeIndex | None = None):
    """Defaults = the S&P 2019 study. Other markets (scripts/world_study) pass their own folders,
    stock list, index and trading calendar; the index is then forward-filled onto that calendar."""
    HIST, DIVS = hist, divs
    spy = pd.read_csv(HIST / f"{index}_daily.csv", index_col=0, parse_dates=True)
    if cal is None:
        cal = spy.index
    else:
        spy = spy.reindex(cal).ffill()
    if names is None:
        names = [l.split("#")[0].strip() for l in (ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()]
    S = {}
    for tk in [n for n in names if n and n not in exclude]:
        p = HIST / f"{tk}_daily.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, index_col=0, parse_dates=True)
        if d.index[0] > cal[0] + pd.Timedelta(days=7):
            continue
        d = d.reindex(cal).ffill()
        o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        pc = np.r_[np.nan, c[:-1]]
        tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
        atr = np.empty_like(tr)
        atr[0] = tr[0]
        for i in range(1, len(tr)):                         # Wilder smoothing, alpha 1/14
            atr[i] = atr[i - 1] + (tr[i] - atr[i - 1]) / 14
        sma200 = pd.Series(c).rolling(200).mean().to_numpy()
        vol20 = np.r_[np.nan, pd.Series(v).rolling(20).mean().to_numpy()[:-1]]
        div = np.zeros(len(cal))
        if (DIVS / f"{tk}.csv").exists():
            dv = pd.read_csv(DIVS / f"{tk}.csv", index_col=0, parse_dates=True)["dividend"]
            for day, amt in dv[(dv.index >= cal[0]) & (dv.index <= cal[-1])].items():
                j = cal.searchsorted(day)
                if j < len(cal):
                    div[j] += amt
        with np.errstate(invalid="ignore"):
            B = (o > pc * 1.02) & (c > o) & (c < sma200)
        S[tk] = dict(o=o, h=h, l=l, c=c, atr=atr, B=B, deep=c / sma200 - 1, volr=v / vol20, div=div)
    sc = spy["close"].to_numpy(float)
    spy_r20 = np.r_[np.full(20, np.nan), sc[20:] / sc[:-20] - 1]
    return cal, S, spy_r20


def simulate(cal, S, spy_r20, graded: bool, conc: float | None, spread: float, slip: float):
    start = 1000.0 * len(S)
    cash, pos, plan, curve, n_trades = start, [], [], [], 0
    last = len(cal) - 1
    for i in range(FIRST_DAY, len(cal)):
        for p in pos:                                        # 1. dividends (held before today)
            cash += p["sh"] * S[p["tk"]]["div"][i]
        for q in plan:                                       # 2. yesterday's plan at today's open
            s = S[q["tk"]]
            px = s["o"][i] * (1 + slip)
            pos.append(dict(tk=q["tk"], sh=q["size"] / px, day=i, stop=s["o"][i] - 2 * s["atr"][q["t"]],
                            hi=s["o"][i]))
        plan = []
        keep = []
        for p in pos:                                        # 3. stops, trailing, day 20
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
                cash += p["sh"] * (out * (1 - slip) - spread)
                n_trades += 1
        pos = keep
        eq = cash + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
        curve.append(eq)
        if i == last:
            break
        held = {p["tk"] for p in pos}                        # 4. tonight's signals -> tomorrow's plan
        cands = []
        for tk, s in S.items():
            if tk in held or not s["B"][i]:
                continue
            if graded and not (s["deep"][i] <= -0.20 and s["volr"][i] <= 1.0 and spy_r20[i] < 0.0785):
                continue
            cands.append((-s["atr"][i] / s["c"][i], tk))
        cands.sort(reverse=True)                             # calmest first
        if conc:
            each = min(eq * conc, cash / len(cands)) if cands else 0
            n = len(cands)
        else:
            each, n = eq / 10, 10 - len(pos)
        for _r, tk in cands[:max(n, 0)]:
            size = min(each, cash)
            if size < 50:
                break
            cash -= size
            plan.append(dict(tk=tk, t=i, size=size))
        curve[-1] = cash + sum(q["size"] for q in plan) + sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
    c = pd.Series(curve, index=cal[FIRST_DAY:FIRST_DAY + len(curve)])
    dd = (c / c.cummax() - 1).min() * 100
    ye = c.groupby(c.index.year).last()
    return dict(total=(c.iloc[-1] / start - 1) * 100, drop=dd,
                test=(ye.iloc[-1] / ye.get(2023, np.nan) - 1) * 100, trades=n_trades, stocks=len(S))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default="")
    ap.add_argument("--spread", type=float, default=0.02)
    ap.add_argument("--slip_bps", type=float, default=0.0)
    a = ap.parse_args()
    cal, S, r20 = load({x for x in a.exclude.split(",") if x})
    for name, graded, conc in (("Rebound", False, None), ("Rebound Select", True, 1 / 3),
                               ("Rebound Select 50", True, 0.5)):
        r = simulate(cal, S, r20, graded, conc, a.spread, a.slip_bps / 1e4)
        print(f"{name:18s} total {r['total']:+7.1f}%  worst drop {r['drop']:6.1f}%  2024-26 {r['test']:+6.1f}%  "
              f"trades {r['trades']}  stocks {r['stocks']}", flush=True)


if __name__ == "__main__":
    main()
