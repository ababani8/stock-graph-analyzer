"""Boost ideas (2026-11-18), after swing_books. Target: 2x SPY buy & hold.

  1. Index + leveraged boost: hold SPY (or QQQ) 1x; while a Connors signal is on (RSI(2) < 10 or Double 7s,
     both above the 200-day average, decided at 15:50, traded at the close) hold the 3x fund instead.
     Switching = sell one, buy the other (0.10% per side each). Also a 2x base.
  2a. Momentum 10, new picks bought on a dip: monthly top 10 by 9-month gain as in the live bot; names that
     drop out are sold at the first close of the month, new names are bought at the first close (15:50
     decision) that is k x ATR below the prior close, or after `wait` days anyway. Cash waits meanwhile.
  2b. Momentum 10 + leverage boost: the momentum account at 1x, and at 1.5x / 2x (margin at the short rate
     + 1.5%) while the SPY RSI(2) / Double 7s signal is on.

Leverage funds are synthetic (daily reset, 0.95% fee + (L-1) x short rate). 2019 S&P 500 list,
5-minute data, Nov 2020 - Nov 2026, 0.10% per side. Learn = Nov 2020 - 2023, test = 2024-26.

Usage: python -m scripts.swing_boost -> reports/swing_boost.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import intraday_fetch as fx
from scripts import swing_books as sb
from scripts import swing_lab as sl
from scripts import swing_refine as sr

REPORT = fx.ROOT / "reports" / "swing_boost.md"
COST = sl.COST
START = sl.START
MARGIN = 0.015


def held(entry, exit_):
    """held[t] = position on during day t (bought at an earlier close, sold at this close or later)."""
    e, x = entry.to_numpy(), exit_.to_numpy()
    h, on = np.zeros(len(e), bool), False
    for t in range(len(e)):
        if on:
            h[t] = True
            if x[t]:
                on = False
        elif e[t]:
            on = True
    return pd.Series(h, index=entry.index)


def signals(C, c50):
    sma200 = C.shift(1).rolling(200).mean()
    r2 = sb.rsi2_live(C, c50)
    sma5 = (C.shift(1).rolling(4).sum() + c50) / 5
    lo7, hi7 = C.shift(1).rolling(6).min(), C.shift(1).rolling(6).max()
    rsi = held((c50 > sma200) & (r2 < 10), c50 > sma5)
    d7 = held((c50 > sma200) & (c50 <= lo7), c50 >= hi7)
    return {"RSI(2)": rsi, "Double 7s": d7, "RSI(2) or Double 7s": rsi | d7}


def boosted(r, on, base, top, fund=True):
    """daily returns: leverage `top` while on, else `base`; fund = leveraged ETF costs, else margin."""
    Lv = np.where(on.to_numpy(), top, base).astype(float)
    rate = np.array([sb.RATE.get(y, 0.04) for y in r.index.year])
    extra = (sb.FEE if fund else 0.0) * (Lv > 1) + (Lv - 1) * (rate + (0 if fund else MARGIN))
    d = Lv * r.to_numpy() - extra / 252
    ch = np.abs(np.diff(np.r_[base, Lv]))
    sw = np.where(ch > 0, (2 * COST) if fund else ch * COST, 0.0)   # fund: switch the whole account
    d = (1 + d) * (1 - sw) - 1
    out = pd.Series(d, index=r.index)
    out[out.index < START] = 0
    return out


def mom_dip(D, k, wait, n=10):
    O, H, L, C, c50 = (D[x] for x in ("o", "h", "l", "c", "c50"))
    pc = C.shift(1)
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    atr = tr.rolling(14).mean().shift(1).to_numpy()
    mom = (pc / C.shift(190) - 1).to_numpy()
    c, cc, p = C.to_numpy(), c50.to_numpy(), pc.to_numpy()
    first = np.r_[True, C.index.month[1:] != C.index.month[:-1]]
    sh, cash, pend, t0, curve = {}, 1.0, set(), 0, []
    last = {}
    for t in range(len(C)):
        for j in sh:
            if not np.isnan(c[t, j]):
                last[j] = c[t, j]
        eq = cash + sum(s * last[j] for j, s in sh.items())
        if first[t] and C.index[t] >= START:
            row = np.where(np.isnan(mom[t]) | np.isnan(cc[t]), -np.inf, mom[t])
            target = set(np.argsort(-row)[:n][np.isfinite(row[np.argsort(-row)[:n]])])
            for j in [j for j in sh if j not in target and not np.isnan(c[t, j])]:
                cash += sh.pop(j) * c[t, j] * (1 - COST)
            pend, t0 = target - set(sh), t
        for j in list(pend):
            if np.isnan(c[t, j]):
                continue
            if t - t0 >= wait or cc[t, j] <= p[t, j] - k * atr[t, j]:
                amt = min(eq / n, cash)
                if amt > 0:
                    sh[j] = amt / (c[t, j] * (1 + COST))
                    last[j] = c[t, j]
                    cash -= amt
                pend.discard(j)
        curve.append(cash + sum(s * last[j] for j, s in sh.items()))
    return pd.Series(curve, index=C.index)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    Dall = sl.panel(3)
    keep = {x.strip() for x in (fx.ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()
            if x.strip() and not x.startswith("#")}
    D = {k: v[[c for c in v.columns if c in keep]] for k, v in Dall.items()}
    rows = []
    spy = Dall["c"]["SPY"]
    target = 2 * sl.stats(spy, [], START)["total"]

    def add(idea, setting, daily=None, curve=None, on=None):
        c = curve if curve is not None else (1 + daily).cumprod()
        s = sl.stats(c, [], START)
        s["time_on"] = on[on.index >= START].mean() * 100 if on is not None else float("nan")
        rows.append((idea, setting, s))
        print(idea, setting, f"{s['total']:+.0f}% drop {s['drop']:.0f}% learn {s['learn']:+.0f}% test {s['test']:+.0f}%", flush=True)

    sig_spy = signals(spy, Dall["c50"]["SPY"])
    for tk in ("SPY", "QQQ"):
        C, c50 = Dall["c"][tk], Dall["c50"][tk]
        r = C.pct_change().fillna(0)
        for name, on in signals(C, c50).items():
            for base in (1, 2):
                add("1. Index + 3x boost", f"{tk} {base}x, 3x while {name}", boosted(r, on, base, 3), on=on)

    m10 = sr.momentum_monthly(D["c"], D["c"].shift(1) / D["c"].shift(190) - 1)
    add("Momentum 10 (as the live bot)", "buy on the first day", curve=m10)
    for k in (0.5, 1.0):
        for wait in (5, 10):
            add("2a. Momentum 10, buy new picks on a dip", f"dip {k} ATR, else after {wait} days", curve=mom_dip(D, k, wait))
    rm = m10.pct_change().fillna(0)
    for name in ("RSI(2)", "RSI(2) or Double 7s"):
        for top in (1.5, 2.0):
            add("2b. Momentum 10 + margin boost", f"{top}x while SPY {name}", boosted(rm, sig_spy[name], 1, top, fund=False),
                on=sig_spy[name])
    for top in (1.5, 2.0):
        add("2b. Momentum 10 + margin boost", f"always {top}x (for comparison)",
            boosted(rm, pd.Series(True, index=rm.index), top, top, fund=False))

    L_ = ["# Boost ideas: index + leveraged boost, momentum + short-term timing", "",
          f"2019 S&P 500 list / SPY / QQQ, Nov 2020 – Nov 2026, 0.10% per side. **Target = 2x SPY buy & hold = {target:+.0f}%.** "
          "Signals decided at 15:50, traded at the close. 'Boost on' = share of days the boost is active.", "",
          "| Idea | Setting | Total | A year | Worst drop | Sharpe | Learn | Test | Boost on | ≥ target |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for idea, setting, s in rows:
        on = f"{s['time_on']:.0f}%" if not np.isnan(s["time_on"]) else ""
        L_.append(f"| {idea} | {setting} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                  f"{s['learn']:+.0f}% | {s['test']:+.0f}% | {on} | {'✅' if s['total'] >= target else ''} |")
    for tk in ("SPY", "QQQ"):
        r = Dall["c"][tk].pct_change().fillna(0)
        for Lv in (1, 2, 3):
            s = sl.stats((1 + boosted(r, pd.Series(False, index=r.index), Lv, Lv)).cumprod(), [], START)
            L_.append(f"| *{tk} buy & hold* | {Lv}x | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                      f"{s['learn']:+.0f}% | {s['test']:+.0f}% | | {'✅' if s['total'] >= target else ''} |")
    REPORT.write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
