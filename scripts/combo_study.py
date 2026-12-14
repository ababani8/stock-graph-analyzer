"""Combined signals: trigger x trend context x confirmation filter.

Each combo is scored by the average trade (buy next open, +10% / -5%, else sell at
the day-20 close) on 2019–2023 (train). The best are then judged on 2024–2026 (test),
which the search never saw. Random day = the bar to beat.

Usage: python -m scripts.combo_study   -> reports/combo_study.md, data/combo_results.csv
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.rally_study import GAP, HIST, TEST, TRAIN, rsi, cross_up
from scripts.universe_sim import read_universe

ROOT = Path(__file__).resolve().parent.parent
UP, DOWN, WIN = 0.10, 0.05, 20
MIN_TRADES = 150       # min trades in train (all stocks together) for a combo to count


def outcome(df) -> np.ndarray:
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n, res = len(df), np.full(len(df), np.nan)
    for t in range(n - WIN - 1):
        e, r = o[t + 1], None
        for k in range(t + 1, t + 1 + WIN):
            if lo[k] <= e * (1 - DOWN):
                r = -DOWN
                break
            if h[k] >= e * (1 + UP):
                r = UP
                break
        res[t] = (c[t + WIN] / e - 1) if r is None else r
    return res


def parts(df: pd.DataFrame, spy_ok: pd.Series):
    o, h, lo, c, v = (df[k] for k in ("open", "high", "low", "close", "volume"))
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    ema20, ema50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    bb_lo = mid - 2 * sd
    r2, r14 = rsi(c, 2), rsi(c, 14)
    k = 100 * (c - lo.rolling(14).min()) / (h.rolling(14).max() - lo.rolling(14).min())
    tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    upm, dnm = h.diff(), -lo.diff()
    pdi = 100 * upm.where((upm > dnm) & (upm > 0), 0).ewm(alpha=1 / 14, adjust=False).mean() / atr
    mdi = 100 * dnm.where((dnm > upm) & (dnm > 0), 0).ewm(alpha=1 / 14, adjust=False).mean() / atr
    adx = (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1 / 14, adjust=False).mean()
    vol20 = v.rolling(20).mean().shift(1)
    zero = pd.Series(0, index=c.index)
    triggers = {
        "BB lower-band bounce": (c.shift(1) < bb_lo.shift(1)) & (c > bb_lo),
        "Gap up 2% that holds": (o > c.shift(1) * 1.02) & (c > o),
        "MACD crosses above zero": cross_up(macd, zero),
        "MACD crosses signal line": cross_up(macd, macd_sig),
        "EMA20 crosses EMA50": cross_up(ema20, ema50),
        "+DI crosses -DI": cross_up(pdi, mdi),
        "RSI2 < 10": r2 < 10,
        "RSI14 crosses up 30": cross_up(r14, pd.Series(30, index=c.index)),
        "Stochastic cross up < 20": cross_up(k, k.rolling(3).mean()) & (k.shift(1) < 20),
        "Volume spike up day": (v > 2 * vol20) & (c > c.shift(1) * 1.02),
    }
    contexts = {
        "any trend": pd.Series(True, index=c.index),
        "above 200d avg": c > sma200,
        "uptrend (50d > 200d, price > 200d)": (c > sma200) & (sma50 > sma200),
        "below 200d avg": c < sma200,
        "MACD > 0": macd > 0,
        "ADX > 20, +DI > -DI": (adx > 20) & (pdi > mdi),
    }
    rng = (h - lo).replace(0, np.nan)
    filters = {
        "no filter": pd.Series(True, index=c.index),
        "volume >= 1.5x avg": v >= 1.5 * vol20,
        "close in top 30% of day range": (c - lo) / rng >= 0.7,
        "market (SPY) above 200d": spy_ok.reindex(c.index).fillna(False).astype(bool),
        "green day (close > open)": c > o,
    }
    return triggers, contexts, filters


def dedupe_idx(mask: np.ndarray) -> np.ndarray:
    out, last = [], -10**9
    for i in np.flatnonzero(mask):
        if i > last + GAP:
            out.append(i)
            last = i
    return np.array(out, dtype=int)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    spy = pd.read_csv(HIST / "SPY_daily.csv", index_col=0, parse_dates=True)
    spy_ok = spy["close"] > spy["close"].rolling(200).mean()
    tickers = [t for t in read_universe(ROOT / "data" / "universe_top100.txt")
               if (HIST / f"{t}_daily.csv").exists()]
    acc: dict[tuple, dict[str, list]] = {}
    rand = {"train": [], "test": []}
    for tk in tickers:
        df = pd.read_csv(HIST / f"{tk}_daily.csv", index_col=0, parse_dates=True)
        res = outcome(df)
        valid = ~np.isnan(res)
        per = {p: (df.index >= a) & (df.index <= b) & valid
               for p, (a, b) in (("train", TRAIN), ("test", TEST))}
        for p in per:
            rand[p].append(res[per[p]])
        trig, ctx, flt = parts(df, spy_ok)
        ctx = {k: v.fillna(False).to_numpy(bool) for k, v in ctx.items()}
        flt = {k: v.fillna(False).to_numpy(bool) for k, v in flt.items()}
        for (tn, ts), (cn, cs), (fn, fs) in product(trig.items(), ctx.items(), flt.items()):
            idx = dedupe_idx(ts.fillna(False).to_numpy(bool) & cs & fs)
            d = acc.setdefault((tn, cn, fn), {"train": [], "test": []})
            for p, m in per.items():
                sel = idx[m[idx]] if len(idx) else idx
                d[p].append(res[sel])
    base = {p: float(np.mean(np.concatenate(v))) for p, v in rand.items()}
    rows = []
    for (tn, cn, fn), d in acc.items():
        r = {}
        for p in ("train", "test"):
            x = np.concatenate(d[p]) if d[p] else np.array([])
            r[p] = (len(x), float(np.mean(x)) if len(x) else np.nan,
                    float(np.mean(x >= UP - 1e-9)) if len(x) else np.nan)
        rows.append(dict(trigger=tn, context=cn, filter=fn,
                         train_n=r["train"][0], train_avg=r["train"][1], train_win=r["train"][2],
                         test_n=r["test"][0], test_avg=r["test"][1], test_win=r["test"][2]))
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "data" / "combo_results.csv", index=False)

    ok = R[R.train_n >= MIN_TRADES].copy()
    ok["train_edge"] = ok.train_avg - base["train"]
    ok["test_edge"] = ok.test_avg - base["test"]
    top = ok.sort_values("train_edge", ascending=False).head(15)
    single = ok[(ok.context == "any trend") & (ok["filter"] == "no filter")]
    corr = ok["train_edge"].corr(ok["test_edge"], method="spearman")
    q = ok["train_edge"].quantile([0.2, 0.8])

    L = ["# Combined signals — picked on 2019–2023, judged on 2024–2026", "",
         f"Rule: buy next open, sell at +{UP*100:.0f}% / -{DOWN*100:.0f}%, else at the day-{WIN} close. "
         f"{len(R)} combos = {R.trigger.nunique()} triggers × {R.context.nunique()} trend contexts × "
         f"{R["filter"].nunique()} filters; {len(ok)} have ≥ {MIN_TRADES} trades in train.", "",
         f"Random day: **{base['train']*100:+.2f}%** per trade (train), **{base['test']*100:+.2f}%** (test). "
         "Edge = combo minus random day.", "",
         f"Does a good train edge carry over? Rank correlation train edge vs test edge: **{corr:.2f}**. "
         f"Top 20% on train → avg test edge {ok[ok.train_edge >= q[0.8]].test_edge.mean()*100:+.2f}%; "
         f"bottom 20% → {ok[ok.train_edge <= q[0.2]].test_edge.mean()*100:+.2f}%; "
         f"single signals (no context/filter) → {single.test_edge.mean()*100:+.2f}%.", "",
         "## Top 15 combos by train edge, and how they did on the unseen years", "",
         "| # | Trigger | Context | Filter | Train trades | Train avg | Train edge | Test trades "
         "| Test avg | **Test edge** | Test win |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(top.itertuples(), 1):
        L.append(f"| {i} | {r.trigger} | {r.context} | {r.filter} | {r.train_n} | {r.train_avg*100:+.2f}% "
                 f"| {r.train_edge*100:+.2f}% | {r.test_n} | {r.test_avg*100:+.2f}% "
                 f"| **{r.test_edge*100:+.2f}%** | {r.test_win*100:.0f}% |")
    both = ok[(ok.train_edge > 0.004) & (ok.test_edge > 0.004) & (ok.test_n >= 80)]
    L += ["", f"## Combos with edge > +0.4% in BOTH periods (≥ 80 test trades): {len(both)}", "",
          "| Trigger | Context | Filter | Train trades | Train edge | Test trades | Test edge |",
          "|---|---|---|---|---|---|---|"]
    for r in both.sort_values("test_edge", ascending=False).head(20).itertuples():
        L.append(f"| {r.trigger} | {r.context} | {r.filter} | {r.train_n} | {r.train_edge*100:+.2f}% "
                 f"| {r.test_n} | {r.test_edge*100:+.2f}% |")
    L += ["", "## What each piece adds on average (test edge, across all combos)", ""]
    for col in ("context", "filter"):
        g = ok.groupby(col)["test_edge"].mean().sort_values(ascending=False)
        L.append(f"**{col.capitalize()}:** " + "; ".join(f"{k} {v*100:+.2f}%" for k, v in g.items()))
        L.append("")
    text = "\n".join(L)
    print(text)
    (ROOT / "reports" / "combo_study.md").write_text(text, encoding="utf-8")
    print("\nwritten: reports/combo_study.md, data/combo_results.csv")


if __name__ == "__main__":
    main()
