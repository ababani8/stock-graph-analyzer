"""Risk control over 2019–2026 (2020 crash, 2022 bear): year-by-year returns and worst drops.

Strategies (stocks with data since 2018; $1,000 each = starting pot):
  * Buy & hold.
  * Trend hold: own a stock only while it closes above its 200-day average
    (switch at the next open).
  * Shared pool (10 slots, buy next open) on the combined signals from combo_study,
    plus #3 for reference and a random-entry pool at the same signal rate.
Signals were chosen on 2019–2023, so only 2024–2026 is a fair out-of-sample check.

Usage: python -m scripts.risk_study   -> reports/risk_study.md
       python -m scripts.risk_study --hist data/history_sp2019 \
           --universe data/universe_sp500_2019.txt --label sp500_2019
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.pool_sim import max_drawdown, pool
from scripts.replay import SPREAD, START
from scripts.signal_lab import SIGNALS, features
from scripts.signal_sim import EXITS, SIG3, Exit, add_sim_features
from scripts.universe_sim import read_universe

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history_long"
FIXED, RUN, _ = EXITS
WIDE = Exit("+10% / -5%, max 20d", target=10, stop=5, max_days=20)
SEEDS = 5


def trend_hold(df: pd.DataFrame, stake=1000.0) -> pd.Series:
    """Hold while close > 200-day average; decide at the close, trade at the next open."""
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    want = (df["close"] > df["close"].rolling(200).mean()).to_numpy()
    val, shares, cash = [], 0.0, stake
    for t in range(START, len(df)):
        if t > START:
            if want[t - 1] and shares == 0:          # buy at today's open
                shares = cash / o[t]
                cash = -SPREAD * shares
                cash, shares = 0.0 + cash, shares
            elif not want[t - 1] and shares > 0:     # sell at today's open
                cash += shares * (o[t] - SPREAD)
                shares = 0.0
        val.append(cash + shares * c[t])
    return pd.Series(val, index=df.index[START:])


def yearly(curve: pd.Series, start_val: float) -> dict:
    out, prev = {}, start_val
    for y, v in curve.groupby(curve.index.year).last().items():
        out[y] = v / prev - 1
        prev = v
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", default=str(HIST))
    ap.add_argument("--universe", default=str(ROOT / "data" / "universe_top100.txt"))
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    hist = Path(args.hist)
    spy = pd.read_csv(hist / "SPY_daily.csv", index_col=0, parse_dates=True)
    spy_ok = (spy["close"] > spy["close"].rolling(200).mean())
    data = {}
    for tk in read_universe(Path(args.universe)):
        p = hist / f"{tk}_daily.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        if df.index[0] > spy.index[0] + pd.Timedelta(days=7):    # needs the full history
            continue
        df = df.reindex(spy.index).ffill()
        data[tk] = (df, add_sim_features(df, features(df)))
    stake = 1000 * len(data)
    cal = spy.index[START:]

    sigs, rank = {}, {}
    for tk, (df, f) in data.items():
        c, lo, o = df["close"], df["low"], df["open"]
        sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
        mid, sd = c.rolling(20).mean(), c.rolling(20).std()
        bb_lo = mid - 2 * sd
        bounce = (c.shift(1) < bb_lo.shift(1)) & (c > bb_lo)
        uptrend = (c > sma200) & (sma50 > sma200)
        mkt = spy_ok.reindex(df.index).fillna(False).astype(bool)
        gap = (o > c.shift(1) * 1.02) & (c > o) & (c < sma200)
        a = (bounce & uptrend & mkt).fillna(False)
        b = gap.fillna(False)
        sigs[tk] = {"A": a.to_numpy(bool), "B": b.to_numpy(bool), "A|B": (a | b).to_numpy(bool),
                    "#3": SIGNALS[SIG3](df, f).fillna(False).to_numpy(bool)}
        rank[tk] = (df["volume"] / f["vol20"]).fillna(0).to_numpy()

    curves = {}
    bh = sum(1000 * d["close"].iloc[START:] / d["close"].iloc[START] for d, _ in data.values())
    curves["Buy & hold"] = bh
    curves["Trend hold (own only above 200d avg)"] = sum(trend_hold(d) for d, _ in data.values())
    plan = [("A: BB bounce, uptrend, market OK — +10%/-5% 20d", "A", WIDE),
            ("A: BB bounce, uptrend, market OK — +5%/-3% 10d", "A", FIXED),
            ("A: BB bounce, uptrend, market OK — let it run", "A", RUN),
            ("B: gap up 2% below 200d — +10%/-5% 20d", "B", WIDE),
            ("A or B — +10%/-5% 20d", "A|B", WIDE),
            ("A or B — let it run", "A|B", RUN),
            ("#3 volume breakout — +5%/-3% 10d", "#3", FIXED)]
    invested = {}
    for name, s, ex in plan:
        r = pool(data, sigs, rank, s, ex, 10, False, {}, stake, next_open=True)
        curves[name] = r["curve"]
        invested[name] = r["invested"]
    for s, ex, label in (("A|B", WIDE, "RANDOM entry (rate of A or B) — +10%/-5% 20d"),
                         ("A|B", RUN, "RANDOM entry (rate of A or B) — let it run")):
        rate = np.mean([v[s][START:].mean() for v in sigs.values()])
        cs, inv = [], []
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            for tk in sigs:
                sigs[tk]["rnd"] = rng.random(len(sigs[tk][s])) < rate
            r = pool(data, sigs, rank, "rnd", ex, 10, False, {}, stake, next_open=True)
            cs.append(r["curve"])
            inv.append(r["invested"])
        curves[label] = sum(cs) / len(cs)
        invested[label] = float(np.mean(inv))

    from scripts.combo_study import outcome
    per_trade = {k: {"train": [], "test": []} for k in ("A", "B", "random day")}
    for tk, (df, _) in data.items():
        res = outcome(df)
        for p_, (lo_, hi_) in (("train", ("2019-01-01", "2023-12-31")), ("test", ("2024-01-01", "2100"))):
            m = (df.index >= lo_) & (df.index <= hi_) & ~np.isnan(res)
            per_trade["random day"][p_].append(res[m])
            for k in ("A", "B"):
                per_trade[k][p_].append(res[m & sigs[tk][k]])
    years = sorted({y for c in curves.values() for y in c.index.year})
    L = [f"# Risk control 2019–2026 — {len(data)} stocks, ${stake:,} start, 10-slot pool, buy next open", "",
         "A and B were picked on 2019–2023 data → **only 2024–2026 is out-of-sample**. "
         "Random = same number of buy days, chosen at random (avg of 5 runs).", "",
         "| Strategy | " + " | ".join(str(y) for y in years)
         + " | Total | Per year | Worst drop | 2024–26 | % invested |",
         "|---|" + "---|" * (len(years) + 5)]
    for name, c in curves.items():
        c = c.reindex(cal).ffill()
        yr = yearly(c, stake)
        tot = c.iloc[-1] / stake
        cagr = tot ** (252 / len(c)) - 1
        oos = np.prod([1 + yr[y] for y in (2024, 2025, 2026) if y in yr]) - 1
        inv = f"{invested[name]*100:.0f}%" if name in invested else "100%" if name == "Buy & hold" else ""
        L.append(f"| {name} | " + " | ".join(f"{yr.get(y, 0)*100:+.0f}%" for y in years)
                 + f" | **{(tot-1)*100:+.0f}%** | {cagr*100:+.1f}% | {max_drawdown(list(c)):.0f}% "
                 f"| {oos*100:+.0f}% | {inv} |")
    L += ["", "Per trade (buy next open, +10% / -5%, else day-20 close):", "",
          "| Signal | 2019–23 trades | 2019–23 avg | 2024–26 trades | 2024–26 avg |", "|---|---|---|---|---|"]
    for k, d in per_trade.items():
        tr_, te_ = np.concatenate(d["train"]), np.concatenate(d["test"])
        L.append(f"| {k} | {len(tr_)} | {tr_.mean()*100:+.2f}% | {len(te_)} | {te_.mean()*100:+.2f}% |")
    L.append(f"\n2026 = Jan 1 → Oct 23. Stock list: {args.universe}.")
    text = "\n".join(L)
    print(text)
    name = f"risk_study_{args.label}.md" if args.label else "risk_study.md"
    (ROOT / "reports" / name).write_text(text, encoding="utf-8")
    print(f"\nwritten: reports/{name}")


if __name__ == "__main__":
    main()
