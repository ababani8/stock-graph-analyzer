"""First intraday tests on a few stocks (2026-11-17), 5-minute bars from scripts/intraday_fetch.

Every trade is opened and closed the same day (no overnight). Ideas:
  open->close     buy at the open, sell at the close (the baseline: what 'being in during the day' pays)
  close->open     the opposite: hold only overnight (for comparison; not a day trade)
  ORB n (long)    opening-range breakout: after the first n minutes, buy when a 5-min bar closes above the
                  range high (at that close); stop = range low; else sell at the close. Short = mirror.
  Gap go / fade   open >= +1% (or <= -1%) above the prior close: buy (go) or short (fade) at the open,
                  sell at the close.
  Intraday mom.   'market intraday momentum' (Gao et al. 2018): the move from the prior close to 10:00
                  sets the side for the last 30 minutes (15:30 -> 16:00).
  VWAP pullback   day up >= 0.5% at 11:00 and above VWAP; buy the first 5-min close back at/below VWAP
                  after 11:00; stop 0.5% below; sell at the close.

Costs per side: 0.02% (cheap broker + spread, e.g. Alpaca/IBKR on liquid stocks) and 0.10% (the cost
used in the earlier studies). Learn = 2020-23, test = 2024-26.

Usage: python -m scripts.intraday_play [SPY QQQ AAPL NVDA] -> reports/intraday_play.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "intraday_5m"
REPORT = ROOT / "reports" / "intraday_play.md"
COSTS = (0.0002, 0.0010)


def days(tk: str):
    df = pd.read_parquet(DATA / f"{tk}.parquet")
    df = df[df["volume"] > 0]
    g = df.groupby(df.index.date)
    out = []
    for d, x in g:
        if len(x) < 70:                                   # half days / gaps in data
            continue
        t = (x.index.hour * 60 + x.index.minute).to_numpy()
        out.append(dict(day=pd.Timestamp(d), t=t, o=x["open"].to_numpy(), h=x["high"].to_numpy(),
                        l=x["low"].to_numpy(), c=x["close"].to_numpy(), v=x["volume"].to_numpy(),
                        vw=x["vwap"].to_numpy()))
    return out


def trades(D):
    """Return {strategy: list of (day, gross return, side)}."""
    R = {k: [] for k in ("open->close", "close->open", "ORB 15 long", "ORB 15 short", "ORB 30 long",
                         "ORB 30 short", "Gap go (up)", "Gap fade (up)", "Gap go (down)", "Gap fade (down)",
                         "Intraday mom.", "VWAP pullback")}
    prev = None
    for x in D:
        day, t, o, h, l, c = x["day"], x["t"], x["o"], x["h"], x["l"], x["c"]
        op, cl = o[0], c[-1]
        R["open->close"].append((day, cl / op - 1))
        if prev is not None:
            R["close->open"].append((day, op / prev - 1))
        for n in (15, 30):
            k = n // 5
            hi, lo = h[:k].max(), l[:k].min()
            for side in ("long", "short"):
                for i in range(k, len(c) - 1):
                    if side == "long" and c[i] > hi:
                        ent, stop = c[i], lo
                        hit = np.flatnonzero(l[i + 1:] <= stop)
                        ex = stop if len(hit) else cl
                        R[f"ORB {n} long"].append((day, ex / ent - 1))
                        break
                    if side == "short" and c[i] < lo:
                        ent, stop = c[i], hi
                        hit = np.flatnonzero(h[i + 1:] >= stop)
                        ex = stop if len(hit) else cl
                        R[f"ORB {n} short"].append((day, ent / ex - 1))
                        break
        if prev is not None:
            gap = op / prev - 1
            if gap >= 0.01:
                R["Gap go (up)"].append((day, cl / op - 1))
                R["Gap fade (up)"].append((day, op / cl - 1))
            elif gap <= -0.01:
                R["Gap go (down)"].append((day, op / cl - 1))
                R["Gap fade (down)"].append((day, cl / op - 1))
            i10 = np.searchsorted(t, 600) - 1              # bar ending 10:00 = the one starting 9:55
            i1530 = np.searchsorted(t, 930)               # bar starting 15:30
            if 0 <= i10 < len(c) and i1530 < len(c):
                first = c[i10] / prev - 1
                p0 = o[i1530]
                r = cl / p0 - 1
                R["Intraday mom."].append((day, r if first > 0 else -r))
        i11 = np.searchsorted(t, 660)
        if i11 < len(c) - 1 and c[i11 - 1] / op - 1 >= 0.005 and c[i11 - 1] > x["vw"][: i11].mean():
            cumv = np.cumsum(x["vw"] * x["v"]) / np.cumsum(x["v"])
            for i in range(i11, len(c) - 1):
                if c[i] <= cumv[i]:
                    ent = c[i]
                    stop = ent * 0.995
                    hit = np.flatnonzero(l[i + 1:] <= stop)
                    ex = stop if len(hit) else cl
                    R["VWAP pullback"].append((day, ex / ent - 1))
                    break
        prev = cl
    return R


def summary(rows, cost):
    if not rows:
        return None
    r = np.array([x[1] for x in rows]) - 2 * cost
    yrs = np.array([x[0].year for x in rows])
    grow = lambda m: (np.prod(1 + r[m]) - 1) * 100 if m.any() else float("nan")
    return dict(n=len(r), win=(r > 0).mean() * 100, avg=r.mean() * 100, total=grow(np.ones(len(r), bool)),
                learn=grow(yrs <= 2023), test=grow(yrs >= 2024))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tks = sys.argv[1:] or ["SPY", "QQQ", "AAPL", "NVDA"]
    L = ["# First intraday tests (5-minute bars, 2020 – Nov 2026)", "",
         "Each trade opens and closes the same day, all money in the one stock. 'Avg' = average result per "
         "trade; 'Total' = all trades one after another (compounded). Learn 2020–23 / test 2024–26. Costs per "
         "side: cheap = 0.02%, earlier studies = 0.10%. Buy & hold over the same span for reference.", ""]
    for tk in tks:
        D = days(tk)
        bh = (D[-1]["c"][-1] / D[0]["o"][0] - 1) * 100
        R = trades(D)
        L += [f"## {tk} ({len(D)} days; buy & hold {bh:+.0f}%)", "",
              "| Idea | Trades | Win % | Avg, before cost | Total, cheap cost | 2020–23 / 2024–26 (cheap) | "
              "Total, 0.10% cost |", "|---|---|---|---|---|---|---|"]
        for k, rows in R.items():
            g, a, b = summary(rows, 0.0), summary(rows, COSTS[0]), summary(rows, COSTS[1])
            if g is None:
                continue
            L.append(f"| {k} | {g['n']} | {g['win']:.0f}% | {g['avg']:+.3f}% | {a['total']:+.0f}% | "
                     f"{a['learn']:+.0f}% / {a['test']:+.0f}% | {b['total']:+.0f}% |")
        L.append("")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
