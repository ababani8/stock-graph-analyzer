"""Intraday 'noise boundary' momentum on SPY / QQQ (2026-11-23), after Zarattini, Aziz & Barbon (2024),
"Beat the Market: An Effective Intraday Momentum Strategy for S&P500 ETF (SPY)".

Rules (5-minute bars, Alpaca SIP, regular hours; bars are stamped with their START time):
  * sigma[k] = average over the last 14 days of |price at time k / that day's open - 1| (k = time of day).
  * upper[k] = max(today's open, yesterday's close) x (1 + m x sigma[k]); lower = min(...) x (1 - m x sigma[k]).
  * Decisions only at :00 / :30 from 10:00, on the price at that moment (close of the bar ending then);
    the order fills at the OPEN of the next bar (honest: no trading on the price that triggered it).
  * Long when price > upper, short when price < lower (or long only: flat instead of short).
  * Exit at a decision time when the price crosses back: long exits below max(upper, VWAP), short above
    min(lower, VWAP). Everything is closed at the day's last bar close (no overnight risk).
  * 1x the account, no leverage (the paper uses up to 4x: excluded, the user said no leverage).
Costs: per side on the amount traded; SPY/QQQ spread is ~0.002%, Alpaca has no commission, so
0.005% / 0.01% / 0.03% are shown.

Period: Nov 2020 - Nov 2026 (as the other short-term tests); learn = 2020-23, test = 2024-26.
Usage: python -m scripts.intraday_noise -> reports/intraday_noise.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import intraday_fetch as fx

REPORT = fx.ROOT / "reports" / "intraday_noise.md"
START = pd.Timestamp("2020-11-02")
LOOK = 14


def load(tk):
    d = pd.read_parquet(fx.OUT / f"{tk}.parquet")
    d = d[(d.index.time >= pd.Timestamp("09:30").time()) & (d.index.time < pd.Timestamp("16:00").time())]
    d["day"] = d.index.tz_localize(None).normalize()
    d["k"] = (d.index.hour - 9) * 12 + (d.index.minute - 30) // 5          # bar number 0..77
    n = d.groupby("day").size()
    d = d[d["day"].isin(n[n == 78].index)]                                 # full days only (no half days)
    return d


def run(d, m=1.0, long_only=False, cost=0.0001, freq=6):
    days = d["day"].unique()
    O = d.pivot(index="day", columns="k", values="open").to_numpy()
    C = d.pivot(index="day", columns="k", values="close").to_numpy()
    pv = (d["vwap"] * d["volume"]).groupby([d["day"], d["k"]]).sum().unstack().to_numpy()
    vol = d.groupby(["day", "k"])["volume"].sum().unstack().to_numpy()
    vwap = np.cumsum(pv, 1) / np.cumsum(vol, 1)                            # session VWAP up to each bar end
    move = np.abs(C / O[:, [0]] - 1)                                       # move from the open at each bar end
    sig = pd.DataFrame(move).rolling(LOOK).mean().shift(1).to_numpy()
    prev_close = np.r_[np.nan, C[:-1, -1]]
    eq, curve, trades, on_days = 1.0, [], [], 0
    for i, day in enumerate(days):
        if np.isnan(sig[i, 0]) or np.isnan(prev_close[i]):
            curve.append(eq); continue
        hi = max(O[i, 0], prev_close[i]) * (1 + m * sig[i])
        lo = min(O[i, 0], prev_close[i]) * (1 - m * sig[i])
        pos, px_in, traded = 0, 0.0, False
        for k in range(5, 77):                                            # bar 5 ends at 10:00; bar 77 = last
            if (k + 1) % freq:                                             # decide at bar ends on :00 / :30
                continue
            p = C[i, k]
            want = pos
            if pos == 0:
                want = 1 if p > hi[k] else (-1 if p < lo[k] and not long_only else 0)
            elif pos == 1 and p < max(hi[k], vwap[i, k]):
                want = 1 if False else 0
                if p < lo[k] and not long_only:
                    want = -1
            elif pos == -1 and p > min(lo[k], vwap[i, k]):
                want = 1 if p > hi[k] else 0
            if want != pos:
                fill = O[i, k + 1]
                if pos != 0:
                    r = pos * (fill / px_in - 1)
                    eq *= (1 + r) * (1 - cost)
                    trades.append(r - 2 * cost)
                if want != 0:
                    eq *= (1 - cost)
                    px_in = fill
                    traded = True
                pos = want
        if pos != 0:                                                       # close at the day's last price
            r = pos * (C[i, -1] / px_in - 1)
            eq *= (1 + r) * (1 - cost)
            trades.append(r - 2 * cost)
        on_days += traded
        curve.append(eq)
    c = pd.Series(curve, index=pd.DatetimeIndex(days))
    return c, np.array(trades), on_days


def stats(c, trades=None):
    c = c[c.index >= START]
    c = c / c.iloc[0]
    r = c.pct_change().dropna()
    yrs = (c.index[-1] - c.index[0]).days / 365.25
    ye = c.groupby(c.index.year).last()
    yr = ye / ye.shift(1).fillna(1.0) - 1
    g = lambda ys: (np.prod([1 + yr[y] for y in ys]) - 1) * 100
    out = dict(total=(c.iloc[-1] - 1) * 100, cagr=(c.iloc[-1] ** (1 / yrs) - 1) * 100,
               drop=(c / c.cummax() - 1).min() * 100, sharpe=r.mean() / r.std() * np.sqrt(252) if r.std() else 0,
               learn=g([y for y in yr.index if y <= 2023]), test=g([y for y in yr.index if y > 2023]),
               years={y: yr[y] * 100 for y in yr.index})
    if trades is not None:
        out.update(n=len(trades), win=(trades > 0).mean() * 100 if len(trades) else 0,
                   avg=trades.mean() * 100 if len(trades) else 0)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows, bh, corr = [], {}, {}
    for tk in ("SPY", "QQQ"):
        d = load(tk)
        daily = d.groupby("day")["close"].last()
        bh[tk] = stats(daily)
        for long_only in (False, True):
            for m in (1.0, 1.5):
                for cost in (0.00005, 0.0001, 0.0003):
                    c, tr, on = run(d, m, long_only, cost)
                    s = stats(c, tr)
                    rows.append((tk, "long only" if long_only else "long + short", m, cost, s, on))
                    print(tk, rows[-1][1], m, cost, f"{s['total']:+.0f}% drop {s['drop']:.0f}% learn {s['learn']:+.0f}% "
                          f"test {s['test']:+.0f}% trades {s['n']} win {s['win']:.0f}% avg {s['avg']:+.3f}%", flush=True)
                    if long_only is False and m == 1.0 and cost == 0.0001:
                        corr[tk] = c[c.index >= START].pct_change().corr(daily[daily.index >= START].pct_change())
    yrs = sorted(rows[0][4]["years"])
    L = ["# Intraday 'noise boundary' momentum on SPY / QQQ", "",
         "After Zarattini, Aziz & Barbon (2024). 5-minute bars, decisions at :00/:30 from 10:00, fills at the next "
         "bar's open, all closed at the day's last bar; 1x, no leverage. Full days only (half days skipped: flat). "
         f"Nov 2020 – Nov 2026. Learn = 2020-23, test = 2024-26. Script `scripts/intraday_noise.py`.", "",
         "| ETF | Sides | Band (x sigma) | Cost per side | Total | A year | Worst drop | Sharpe | Learn | Test | "
         "Trades | Winners | Avg trade | " + " | ".join(str(y) for y in yrs) + " |",
         "|" + "---|" * (13 + len(yrs))]
    for tk, sides, m, cost, s, on in rows:
        L.append(f"| {tk} | {sides} | {m:g} | {cost * 100:.3f}% | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | "
                 f"{s['sharpe']:.2f} | {s['learn']:+.0f}% | {s['test']:+.0f}% | {s['n']} | {s['win']:.0f}% | {s['avg']:+.3f}% | "
                 + " | ".join(f"{s['years'].get(y, 0):+.0f}%" for y in yrs) + " |")
    for tk, s in bh.items():
        L.append(f"| *{tk} buy & hold* | | | | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                 f"{s['learn']:+.0f}% | {s['test']:+.0f}% | | | | " + " | ".join(f"{s['years'].get(y, 0):+.0f}%" for y in yrs) + " |")
    L += ["", "Daily correlation with buy & hold (long + short, band 1, 0.01%): "
          + ", ".join(f"{k} {v:.2f}" for k, v in corr.items())]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-len(bh) - 3:]))


if __name__ == "__main__":
    main()
