"""'Stocks in play' opening-range breakout (2026-11-17), after Zarattini, Barbon & Aziz (2024).

Each day, among our 634 S&P 500 names (5-minute bars, 2020 - Nov 2026), the stocks 'in play' are those
whose first 5-minute bar has the highest volume relative to that bar's 14-day average (relative volume,
at least 1). Filters: price above $5, 14-day average daily volume 1M+ shares, 14-day ATR above $0.50.
Direction from the first 5-minute bar: up bar = buy if the price later trades above its high; down bar =
short if it trades below its low; flat bar = no trade. Stop = 10% of the 14-day ATR from the entry.
Everything closed at the day's close. The money is split equally over the top N slots; a slot whose
breakout never comes stays in cash that day. No leverage.

Costs per side: 0.10% (our standard) and 0.02% (cheap broker). Learn 2020-23, test 2024-26.

Usage: python -m scripts.intraday_inplay [--workers 3] -> reports/intraday_inplay.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import intraday_fetch as fx

REPORT = fx.ROOT / "reports" / "intraday_inplay.md"
COSTS = (0.0010, 0.0006, 0.0004, 0.0003, 0.0002)
TOPS = (5, 10, 20)
STOP_ATR = 0.10
CAREFUL = True                                   # see one(): entry-bar stop assumed hit if touched


def one(path, stop_atr=STOP_ATR, careful=CAREFUL):
    tk = path.stem
    df = pd.read_parquet(path)
    if tk in ("SPY", "QQQ") or len(df) < 1000:
        return tk, None
    day = df.index.normalize()
    rows = []
    g = df.groupby(day)
    dO, dH, dL, dC, dV, first = [], [], [], [], [], []
    keys = []
    for d, x in g:
        keys.append(d)
        dO.append(x["open"].iloc[0]); dH.append(x["high"].max()); dL.append(x["low"].min())
        dC.append(x["close"].iloc[-1]); dV.append(x["volume"].sum())
        first.append(x)
    dC_s = pd.Series(dC)
    tr = np.maximum.reduce([np.array(dH) - np.array(dL), np.abs(np.array(dH) - dC_s.shift(1).to_numpy()),
                            np.abs(np.array(dL) - dC_s.shift(1).to_numpy())])
    atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    avgv = pd.Series(dV).rolling(14).mean().shift(1).to_numpy()
    v1 = np.array([x["volume"].iloc[0] if x.index[0].hour == 9 and x.index[0].minute == 30 else np.nan for x in first])
    v1avg = pd.Series(v1).rolling(14, min_periods=10).mean().shift(1).to_numpy()
    for i, x in enumerate(first):
        if np.isnan(atr[i]) or np.isnan(v1avg[i]) or np.isnan(v1[i]) or v1avg[i] <= 0:
            continue
        o, h, l, c = (x[k].to_numpy() for k in ("open", "high", "low", "close"))
        if o[0] < 5 or avgv[i] < 1e6 or atr[i] < 0.5 or len(c) < 60:
            continue
        side = 1 if c[0] > o[0] else -1 if c[0] < o[0] else 0
        ret = 0.0
        traded = False
        if side:
            lvl = h[0] if side > 0 else l[0]
            for j in range(1, len(c)):
                if (side > 0 and h[j] >= lvl) or (side < 0 and l[j] <= lvl):
                    ent = max(lvl, o[j]) if side > 0 else min(lvl, o[j])
                    stop = ent - side * stop_atr * atr[i]
                    ex = c[-1]
                    # stop hit in the entry bar only if the bar's close is through it (we can't see inside);
                    worst = l[j] if side > 0 else h[j]               # careful: any touch in the entry bar = stopped
                    if (side > 0 and (c[j] <= stop or (careful and worst <= stop))) or                             (side < 0 and (c[j] >= stop or (careful and worst >= stop))):
                        ex = stop
                    else:
                        for k in range(j + 1, len(c)):
                            if (side > 0 and l[k] <= stop) or (side < 0 and h[k] >= stop):
                                ex = min(stop, o[k]) if side > 0 else max(stop, o[k])
                                break
                    ret = side * (ex / ent - 1)
                    traded = True
                    break
        rows.append((keys[i].tz_localize(None), tk, v1[i] / v1avg[i], side, traded, ret))
    return tk, rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--stop", type=float, default=STOP_ATR)
    ap.add_argument("--optimistic", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global REPORT
    if a.out:
        REPORT = REPORT.with_name(a.out)
    files = sorted(fx.OUT.glob("*.parquet"))
    allrows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for tk, rows in ex.map(one, files, [a.stop] * len(files), [not a.optimistic] * len(files), chunksize=8):
            if rows:
                allrows += rows
    df = pd.DataFrame(allrows, columns=["day", "tk", "rvol", "side", "traded", "ret"])
    df = df[(df["rvol"] >= 1) & (df["side"] != 0)]
    df["rank"] = df.groupby("day")["rvol"].rank(ascending=False, method="first")
    days = np.sort(df["day"].unique())
    L = ["# 'Stocks in play' opening-range breakout (5-minute bars, 2020 – Nov 2026)", "",
         "Top N by first-5-minute relative volume each day, long or short in the direction of the first bar, "
         f"stop {a.stop:.0%} of ATR ({'favourable' if a.optimistic else 'worst-case'} order inside the entry bar), out at the close, money split equally over N slots, no leverage. "
         f"{df['tk'].nunique()} stocks, {len(days)} days.", "",
         "| Version | Cost per side | Total | A year | Worst drop | 2020–23 / 2024–26 | Trades | Win % | Avg per trade |",
         "|---|---|---|---|---|---|---|---|---|"]
    yearly = {}
    for n in TOPS:
        sel = df[df["rank"] <= n]
        for cost in COSTS:
            r = sel["ret"] - np.where(sel["traded"], 2 * cost, 0.0)
            daily = (r.groupby(sel["day"]).sum() / n).reindex(days, fill_value=0.0)
            curve = (1 + daily).cumprod()
            span = (pd.Timestamp(days[-1]) - pd.Timestamp(days[0])).days / 365.25
            y = daily.index.year
            g = lambda m: ((1 + daily[m]).prod() - 1) * 100
            t = sel[sel["traded"]]
            rt = t["ret"] - 2 * cost
            L.append(f"| Top {n} | {cost * 100:.2f}% | {(curve.iloc[-1] - 1) * 100:+.0f}% | "
                     f"{(curve.iloc[-1] ** (1 / span) - 1) * 100:+.1f}% | {(curve / curve.cummax() - 1).min() * 100:.0f}% | "
                     f"{g(y <= 2023):+.0f}% / {g(y >= 2024):+.0f}% | {len(t)} | {(rt > 0).mean() * 100:.0f}% | "
                     f"{rt.mean() * 100:+.3f}% |")
            yearly[(n, cost)] = daily.groupby(y).apply(lambda s: ((1 + s).prod() - 1) * 100)
    ys = sorted(yearly[(TOPS[0], COSTS[0])].index)
    L += ["", "## Year by year", "", "| Version | " + " | ".join(map(str, ys)) + " |", "|---|" + "---|" * len(ys)]
    for (n, cost), s in yearly.items():
        L.append(f"| Top {n}, {cost * 100:.2f}% | " + " | ".join(f"{s.get(y, 0):+.0f}%" for y in ys) + " |")
    L += ["", "Buy & hold SPY over the span: about +129%."]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
