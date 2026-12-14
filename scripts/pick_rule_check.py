"""Which stock to buy when more stocks signal than there are free slots?

A|B signals on the 2019 S&P 500 list (2019–2026), 10-slot pool, buy next open,
+10% / -5% / 20 days. Each pick rule is a plain, explainable ordering.

Usage: python -m scripts.pick_rule_check   -> reports/pick_rule_check.md
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.pool_sim import pool
from scripts.replay import START
from scripts.signal_lab import features
from scripts.signal_sim import Exit, add_sim_features
from scripts.universe_sim import read_universe

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history_sp2019"
WIDE = Exit("+10% / -5%, max 20d", target=10, stop=5, max_days=20)


def load():
    spy = pd.read_csv(HIST / "SPY_daily.csv", index_col=0, parse_dates=True)
    spy_ok = spy["close"] > spy["close"].rolling(200).mean()
    data, sigs, ranks = {}, {}, {}
    names = ["Volume spike (old rule)", "Calmest stock first (lowest ATR %)",
             "Most volatile first (highest ATR %)", "Strongest 6-month trend first",
             "Weakest 6-month trend first", "Most traded ($ volume) first",
             "A before B, then calmest", "Alphabetical"]
    tickers = read_universe(ROOT / "data" / "universe_sp500_2019.txt")
    for tk in tickers:
        p = HIST / f"{tk}_daily.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        if df.index[0] > spy.index[0] + pd.Timedelta(days=7):
            continue
        df = df.reindex(spy.index).ffill()
        f = add_sim_features(df, features(df))
        c, o, v = df["close"], df["open"], df["volume"]
        s200, s50 = c.rolling(200).mean(), c.rolling(50).mean()
        mid, sd = c.rolling(20).mean(), c.rolling(20).std()
        bl = mid - 2 * sd
        A = ((c.shift(1) < bl.shift(1)) & (c > bl) & (c > s200) & (s50 > s200)
             & spy_ok.reindex(df.index).fillna(False).astype(bool)).fillna(False)
        B = ((o > c.shift(1) * 1.02) & (c > o) & (c < s200)).fillna(False)
        data[tk] = (df, f)
        sigs[tk] = {"A|B": (A | B).to_numpy(bool)}
        atr_pct = (f["atr"] / c).fillna(1)
        ret126 = (c / c.shift(126) - 1).fillna(0)
        dollar = (c * v).rolling(20).mean().fillna(0)
        alpha = -tickers.index(tk) / 1000
        r = [(v / f["vol20"]).fillna(0), -atr_pct, atr_pct, ret126, -ret126, dollar,
             A.astype(float) * 10 - atr_pct, pd.Series(alpha, index=c.index)]
        for n, x in zip(names, r):
            ranks.setdefault(n, {})[tk] = np.asarray(x, float)
    return data, sigs, ranks, spy


def yearly(curve, st):
    ye, prev, out = curve.groupby(curve.index.year).last(), st, {}
    for y, v in ye.items():
        out[y] = v / prev - 1
        prev = v
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    data, sigs, ranks, spy = load()
    st = 1000 * len(data)
    rows = {}
    for slots in (10, 20):
        for n, rk in ranks.items():
            r = pool(data, sigs, rk, "A|B", WIDE, slots, False, {}, st, next_open=True)
            rows[(n, slots)] = r
            print(f"{slots} {n}: {(r['final']/st-1)*100:+.0f}%", flush=True)
        outs = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            rr = {tk: rng.random(len(v)) for tk, v in next(iter(ranks.values())).items()}
            outs.append(pool(data, sigs, rr, "A|B", WIDE, slots, False, {}, st, next_open=True))
        rows[("Random pick (avg of 5)", slots)] = dict(
            final=np.mean([x["final"] for x in outs]), dd=np.mean([x["dd"] for x in outs]),
            n=np.mean([x["n"] for x in outs]), win=np.mean([x["win"] for x in outs]),
            curve=sum(x["curve"] for x in outs) / 5)
    years = sorted(set(next(iter(rows.values()))["curve"].index.year))
    L = [f"# Pick rule check — A or B, {len(data)} stocks (S&P 500 as of 2019), buy next open, "
         "+10% / -5% / 20 days", "",
         "The rule only matters when more stocks signal than there are free slots.", ""]
    for slots in (10, 20):
        L += [f"## {slots} slots", "",
              "| Pick rule | " + " | ".join(str(y) for y in years)
              + " | Total | Worst drop | 2024–26 | Trades | Win % |",
              "|---|" + "---|" * (len(years) + 5)]
        for (n, s), r in rows.items():
            if s != slots:
                continue
            yr = yearly(r["curve"], st)
            oos = np.prod([1 + yr[y] for y in (2024, 2025, 2026) if y in yr]) - 1
            L.append(f"| {n} | " + " | ".join(f"{yr[y]*100:+.0f}%" for y in years)
                     + f" | **{(r['final']/st-1)*100:+.0f}%** | {r['dd']:.0f}% | {oos*100:+.0f}% "
                     f"| {r['n']:.0f} | {r['win']*100:.0f}% |")
        L.append("")
    text = "\n".join(L)
    print(text)
    (ROOT / "reports" / "pick_rule_check.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
