"""Which signals come before a stock's rallies — per stock, learned on the past, tested on the future.

Definitions
  Good entry day t: buying at the next day's open, the price reaches +10% within
  20 trading days WITHOUT first dropping 5% (if both happen the same day = fail).
  Rally = a run of consecutive good-entry days.
  Hit rate (precision) = share of a signal's days that were good entries.
  Base rate = share of ALL days that were good entries (= a random day).
  Lift = hit rate / base rate (1.0 = no better than random).
  Recall = share of rallies that had the signal on a rally day or up to 3 days before it.

Train = 2019-01-01 .. 2023-12-31, Test = 2024-01-01 .. end (minus the 20-day window).

Usage: python -m scripts.rally_study
Writes reports/rally_study.md and data/stock_signal_profile.csv (per stock x signal x period).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history_long"
UP, DOWN, WIN = 0.10, 0.05, 20
TRAIN = ("2019-01-01", "2023-12-31")
TEST = ("2024-01-01", "2100-01-01")
MIN_SIG = 8          # min signals in train for a per-stock pick
GAP = 5              # count a repeating signal again only after 5 days


# ------------------------------------------------------------ indicators -- #
def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def cross_up(a, b):
    return (a > b) & (a.shift(1) <= b.shift(1))


def signals(df: pd.DataFrame) -> dict[str, pd.Series]:
    o, h, lo, c, v = (df[k] for k in ("open", "high", "low", "close", "volume"))
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    ema20, ema50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    r14, r2 = rsi(c, 14), rsi(c, 2)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    bb_up, bb_lo = mid + 2 * sd, mid - 2 * sd
    bw = (bb_up - bb_lo) / mid
    k = 100 * (c - lo.rolling(14).min()) / (h.rolling(14).max() - lo.rolling(14).min())
    d = k.rolling(3).mean()
    tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    upm, dnm = h.diff(), -lo.diff()
    pdi = 100 * upm.where((upm > dnm) & (upm > 0), 0).ewm(alpha=1 / 14, adjust=False).mean() / atr
    mdi = 100 * dnm.where((dnm > upm) & (dnm > 0), 0).ewm(alpha=1 / 14, adjust=False).mean() / atr
    adx = (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1 / 14, adjust=False).mean()
    vol20 = v.rolling(20).mean().shift(1)
    rng = h - lo
    nr7 = rng == rng.rolling(7).min()
    uptrend = (c > sma200) & (sma50 > sma200)
    return {
        "RSI14 crosses up 30 (oversold bounce)": cross_up(r14, pd.Series(30, index=c.index)),
        "RSI2 < 10 above 200d avg (#1 pullback)": (c > sma200) & (r2 < 10),
        "3 down days in uptrend (#2)": uptrend & (c.diff() < 0) & (c.diff().shift(1) < 0)
        & (c.diff().shift(2) < 0),
        "20d high breakout on 1.5x volume (#3)": (c > h.rolling(20).max().shift(1)) & (v > 1.5 * vol20),
        "EMA20 crosses above EMA50 (#4)": cross_up(ema20, ema50),
        "MACD crosses above signal line": cross_up(macd, macd_sig),
        "MACD crosses above zero": cross_up(macd, pd.Series(0, index=c.index)),
        "Golden cross (50d x 200d)": cross_up(sma50, sma200),
        "Close crosses above 50d avg": cross_up(c, sma50),
        "Bollinger squeeze breakout": (bw <= bw.rolling(120).min() * 1.1).rolling(5).max().astype(bool)
        & (c > bb_up),
        "Bollinger lower-band bounce": (c.shift(1) < bb_lo.shift(1)) & (c > bb_lo),
        "Stochastic cross up below 20": cross_up(k, d) & (k.shift(1) < 20),
        "New 52-week high": c > h.rolling(252).max().shift(1),
        "Donchian 55-day breakout": c > h.rolling(55).max().shift(1),
        "Volume spike up day (2x vol, +2%)": (v > 2 * vol20) & (c > c.shift(1) * 1.02),
        "Gap up 2% that holds": (o > c.shift(1) * 1.02) & (c > o),
        "NR7 breakout (narrow day, then break high)": nr7.shift(1).fillna(False).astype(bool)
        & (c > h.shift(1)),
        "+DI crosses above -DI, ADX > 20": cross_up(pdi, mdi) & (adx > 20),
        "Pullback to EMA20 in uptrend": uptrend & (ema20 > ema50) & (lo <= ema20) & (c > ema20)
        & (c.shift(1) > ema20.shift(1)),
        "Bullish engulfing candle": (c.shift(1) < o.shift(1)) & (c > o) & (o <= c.shift(1))
        & (c >= o.shift(1)),
    }


# ----------------------------------------------------------------- labels -- #
def good_entries(df: pd.DataFrame) -> pd.Series:
    """True on day t if buying at the next open reaches +10% within 20 days before -5%."""
    o, h, lo = (df[k].to_numpy(float) for k in ("open", "high", "low"))
    n = len(df)
    out = np.full(n, np.nan)
    for t in range(n - WIN - 1):
        e = o[t + 1]
        up, dn = e * (1 + UP), e * (1 - DOWN)
        res = 0.0
        for k in range(t + 1, t + 1 + WIN):
            if lo[k] <= dn:
                break
            if h[k] >= up:
                res = 1.0
                break
        out[t] = res
    return pd.Series(out, index=df.index)


def dedupe(s: pd.Series) -> pd.Series:
    vals, last, out = s.to_numpy(bool), -10**9, np.zeros(len(s), bool)
    for i, x in enumerate(vals):
        if x and i > last + GAP:
            out[i], last = True, i
    return pd.Series(out, index=s.index)


def rallies(good: pd.Series) -> list[tuple[int, int]]:
    g = good.fillna(0).to_numpy() > 0
    out, i = [], 0
    while i < len(g):
        if g[i]:
            j = i
            while j + 1 < len(g) and g[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def stats(sig: pd.Series, good: pd.Series, lo: str, hi: str) -> dict:
    m = (good.index >= lo) & (good.index <= hi) & good.notna().to_numpy()
    g, s = good[m], sig[m]
    base = g.mean() if len(g) else np.nan
    n = int(s.sum())
    hit = g[s].mean() if n else np.nan
    rl = rallies(g)
    sv = s.to_numpy()
    rec = (np.mean([sv[max(0, a - 3):b + 1].any() for a, b in rl]) if rl else np.nan)
    return dict(n=n, hits=int(g[s].sum()) if n else 0, hit_rate=hit, base=base,
                lift=hit / base if n and base else np.nan, recall=rec, rallies=len(rl), days=len(g))


# ------------------------------------------------------------------- main -- #
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from scripts.universe_sim import read_universe
    tickers = [t for t in read_universe(ROOT / "data" / "universe_top100.txt")
               if (HIST / f"{t}_daily.csv").exists()]
    rows = []
    for tk in tickers:
        df = pd.read_csv(HIST / f"{tk}_daily.csv", index_col=0, parse_dates=True)
        good = good_entries(df)
        for name, s in signals(df).items():
            s = dedupe(s.fillna(False).astype(bool))
            for period, (lo, hi) in (("train", TRAIN), ("test", TEST)):
                rows.append(dict(ticker=tk, signal=name, period=period, **stats(s, good, lo, hi)))
    prof = pd.DataFrame(rows)
    prof.to_csv(ROOT / "data" / "stock_signal_profile.csv", index=False)

    L = ["# Signals before rallies — per stock, learned on 2019–2023, tested on 2024–2026", "",
         f"Good entry = buy next open, reach +{UP*100:.0f}% within {WIN} days before -{DOWN*100:.0f}%. "
         "Lift = how much more often than a random day on the same stock (1.0 = random).", ""]

    # 1) all stocks pooled, per signal
    L += ["## 1. Each signal on all stocks together", "",
          "| Signal | Train: signals | Train hit rate | Train lift | Test: signals | Test hit rate "
          "| **Test lift** | Recall (test) |", "|---|---|---|---|---|---|---|---|"]
    agg = []
    for name in prof["signal"].unique():
        r = {}
        for period in ("train", "test"):
            p = prof[(prof.signal == name) & (prof.period == period)]
            n, hits = p["n"].sum(), p["hits"].sum()
            base = (p["base"] * p["days"]).sum() / p["days"].sum()
            r[period] = (n, hits / n if n else np.nan, (hits / n) / base if n else np.nan,
                         (p["recall"] * p["rallies"]).sum() / p["rallies"].sum())
        agg.append((name, r))
    for name, r in sorted(agg, key=lambda x: -np.nan_to_num(x[1]["test"][2])):
        tr, te = r["train"], r["test"]
        L.append(f"| {name} | {tr[0]} | {tr[1]*100:.0f}% | {tr[2]:.2f} | {te[0]} | {te[1]*100:.0f}% "
                 f"| **{te[2]:.2f}** | {te[3]*100:.0f}% |")
    for period in ("train", "test"):
        p = prof[(prof.period == period)].drop_duplicates("ticker")
        L.append(f"\nBase rate ({period}, any day): "
                 f"{(p['base']*p['days']).sum()/p['days'].sum()*100:.0f}% of days were good entries; "
                 f"avg {p['rallies'].mean():.0f} rallies per stock.")

    # 2) per-stock best signal: chosen on train, judged on test
    L += ["", "## 2. Per-stock best signal (picked on 2019–2023, judged on 2024–2026)", ""]
    tr = prof[(prof.period == "train") & (prof.n >= MIN_SIG)]
    te = prof[prof.period == "test"].set_index(["ticker", "signal"])
    picks = tr.loc[tr.groupby("ticker")["lift"].idxmax()]
    out, rng = [], np.random.default_rng(0)
    for _, p in picks.iterrows():
        t = te.loc[(p.ticker, p.signal)]
        cand = tr[tr.ticker == p.ticker]
        rnd = cand.iloc[rng.integers(len(cand))]
        tr_r = te.loc[(p.ticker, rnd.signal)]
        out.append(dict(ticker=p.ticker, signal=p.signal, train_n=p.n, train_lift=p.lift,
                        test_n=t.n, test_hit=t.hit_rate, test_base=t.base, test_lift=t.lift,
                        rnd_lift=tr_r.lift))
    o = pd.DataFrame(out)
    ok = o[o.test_n > 0]
    L += [f"Stocks with a pick: {len(o)}. Avg train lift of the picks: **{o.train_lift.mean():.2f}**. "
          f"Same picks on the unseen test years: avg lift **{ok.test_lift.mean():.2f}** "
          f"(median {ok.test_lift.median():.2f}); better than random (lift > 1) on "
          f"{(ok.test_lift > 1).mean()*100:.0f}% of stocks.",
          f"Control — a randomly chosen signal per stock: test lift {o.rnd_lift.mean():.2f}.", "",
          "| Stock | Best signal (train) | Train signals | Train lift | Test signals | Test hit rate "
          "| Test base | Test lift |", "|---|---|---|---|---|---|---|---|"]
    for _, r in o.sort_values("train_lift", ascending=False).iterrows():
        L.append(f"| {r.ticker} | {r.signal} | {r.train_n} | {r.train_lift:.2f} | {r.test_n} "
                 f"| {r.test_hit*100:.0f}% | {r.test_base*100:.0f}% | {r.test_lift:.2f} |"
                 if r.test_n else f"| {r.ticker} | {r.signal} | {r.train_n} | {r.train_lift:.2f} | 0 | | | |")

    # 3) does a stock's train lift for a signal predict its test lift? (all stock x signal pairs)
    both = prof.pivot_table(index=["ticker", "signal"], columns="period", values="lift").dropna()
    both = both[(prof[prof.period == "train"].set_index(["ticker", "signal"]).loc[both.index, "n"]
                 >= MIN_SIG).to_numpy()]
    corr = both["train"].corr(both["test"], method="spearman")
    top = both[both["train"] >= both["train"].quantile(0.8)]["test"].mean()
    bot = both[both["train"] <= both["train"].quantile(0.2)]["test"].mean()
    L += ["", "## 3. Do per-stock patterns repeat?", "",
          f"Across {len(both)} stock × signal pairs: rank correlation between train lift and test "
          f"lift = **{corr:.2f}** (0 = no memory, 1 = perfect repeat).",
          f"Pairs in the top 20% on train → test lift {top:.2f}; bottom 20% on train → test lift {bot:.2f}."]

    text = "\n".join(L)
    print("\n".join(L[:40]))
    print("...")
    print("\n".join(L[-5:]))
    (ROOT / "reports" / "rally_study.md").write_text(text, encoding="utf-8")
    print("\nwritten: reports/rally_study.md, data/stock_signal_profile.csv")


if __name__ == "__main__":
    main()
