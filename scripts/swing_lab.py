"""Honest short-term test bench (2026-11-18), built after the momentum-dip timing bug.

Rules the engine enforces (see RESEARCH_SUMMARY 5f):
  * Every trade happens at the open or the close (no intraday limit fills to guess).
  * A decision taken 'at the close' sees only the 15:50 price (c50, and the day's high/low up to 15:50);
    the order is a market-on-close order filled at the real close. Exit decisions follow the same rule.
  * Open entries are decided on the prior close and filled at the open.
  * A buy can only use the cash and slots that exist at that moment (sales at the same close are done
    first, which is possible with MOC orders; nothing bought earlier in a day is paid for later).
  * Costs 0.10% per side.
  * Random check: the same number of entries on the same days, but random stocks from the eligible list
    (20 runs). An idea counts only if it beats nearly all random runs.

Stocks: 2019 S&P 500 list, daily bars built from the 5-minute data, Nov 2020 - Nov 2026.
Learn = Nov 2020 - 2023 picks the setting; test = 2024-26.

Ideas:
  A. Momentum, close dip    top 50 by 6-month gain; at 15:50 down k x ATR from the prior close -> buy at the
                            close; sell at the first close above the 5-day average, or after 10 days.
  B. Overnight momentum     top N by 6-month gain: buy at the close, sell at the next open (optionally only
                            when the stock fell during the day).
  C. Turn of the month      top 10 by 9-month gain (or SPY): buy at the close k days before the month ends,
                            sell at the close of the 3rd trading day of the new month.
  D. 52-week-high breakout  top 50 by 6-month gain and the 15:50 price above the prior 250-day high -> buy at
                            the close; sell at a close under the 10-day low, or after `days`.
  E. Weekly loser rebound   every Friday close: the 10 biggest 5-day losers above their 200-day average;
                            sell 5 days later at the close.
  F. Weak close (IBS)       above the 200-day average and the 15:50 price in the bottom 20% of the day's
                            range -> buy at the close; sell at a close above the prior day's high, or after
                            5 days. Lowest IBS first. Also on SPY / QQQ alone (all the money).

Usage: python -m scripts.swing_lab [--workers 3] -> reports/swing_lab.md
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import intraday_fetch as fx

REPORT = fx.ROOT / "reports" / "swing_lab.md"  # suffixed below when SWING_COST is set
CACHE = fx.ROOT / ".cache" / "daily_from_5m_v2.parquet"
COST = float(os.environ.get("SWING_COST", "0.0010"))     # per side; SWING_COST=0.0003 for close-auction cost
SUFFIX = "" if COST == 0.0010 else f"_cost{COST * 100:g}"
START = pd.Timestamp("2020-11-01")
RANDOM_RUNS = 20


# ---------- data ----------
def _daily(path):
    df = pd.read_parquet(path, columns=["open", "high", "low", "close", "volume"])
    day = pd.to_datetime(df.index.date)
    g = df.groupby(day)
    back = g.cumcount(ascending=False).to_numpy()            # 0 = last bar (15:55-16:00)
    early = df[back >= 2]                                    # bars that end by 15:50
    ge = early.groupby(pd.to_datetime(early.index.date))
    d = pd.DataFrame({"o": g["open"].first(), "h": g["high"].max(), "l": g["low"].min(),
                      "c": g["close"].last(), "v": g["volume"].sum(), "n": g["close"].size(),
                      "c50": ge["close"].last(), "h50": ge["high"].max(), "l50": ge["low"].min()})
    d = d[d["n"] >= 60].drop(columns="n")
    d["tk"] = path.stem
    return d


def panel(workers):
    if CACHE.exists():
        df = pd.read_parquet(CACHE)
    else:
        files = sorted(fx.OUT.glob("*.parquet"))
        with ProcessPoolExecutor(workers) as ex:
            df = pd.concat(list(ex.map(_daily, files, chunksize=8))).reset_index(names="day")
        df.to_parquet(CACHE)
    return {k: df.pivot(index="day", columns="tk", values=k) for k in ("o", "h", "l", "c", "v", "c50", "h50", "l50")}


# ---------- engine ----------
def simulate(D, sig, score, slots=10, entry="close", exit_close=None, exit_open_after=None, max_days=10):
    """sig[t, j]: True = buy j (at the close of t, or at the open of t+1 if entry == 'open').
    exit_close(t, j, p) -> bool, decided at 15:50 of day t, filled at the close; exit_open_after = sell at
    the open once held this many nights. max_days: sell at the close once held this many days."""
    O, C = D["o"].to_numpy(), D["c"].to_numpy()
    days = D["c"].index
    sg, sc = sig.to_numpy(), score.to_numpy()
    cash, pos, curve, trades = 1.0, {}, [], []
    last = {}

    def px_or_last(a, t, j):
        x = a[t, j]
        return x if not np.isnan(x) else last.get(j, np.nan)

    def equity(a, t):
        return cash + sum(p["sh"] * px_or_last(a, t, j) for j, p in pos.items())

    def buy(t, j, px, amt):
        nonlocal cash
        pos[j] = dict(t=t, px=px, sh=amt / (px * (1 + COST)))
        cash -= amt

    def sell(t, j, px):
        nonlocal cash
        p = pos.pop(j)
        cash += p["sh"] * px * (1 - COST)
        trades.append((days[p["t"]], px / p["px"] * (1 - COST) / (1 + COST) - 1, t - p["t"]))

    def enter(t, row, prices, eq):
        free = slots - len(pos)
        if free <= 0:
            return
        cand = [j for j in np.flatnonzero(row) if j not in pos and not np.isnan(prices[t, j])]
        cand.sort(key=lambda j: -sc_row[j])
        for j in cand[:free]:
            amt = min(eq / slots, cash)
            if amt <= 0:
                break
            buy(t, j, prices[t, j], amt)

    for t in range(len(days)):
        # at the open
        if exit_open_after:
            for j in [j for j, p in pos.items() if t - p["t"] >= exit_open_after and not np.isnan(O[t, j])]:
                sell(t, j, O[t, j])
        if entry == "open" and t:
            sc_row = sc[t - 1]
            enter(t, sg[t - 1], O, equity(O, t))
        # at the close
        for j in list(pos):
            p = pos[j]
            if t == p["t"] or np.isnan(C[t, j]):
                continue
            if (t - p["t"] >= max_days) or (exit_close is not None and exit_close(t, j, p)):
                sell(t, j, C[t, j])
        if entry == "close":
            sc_row = sc[t]
            enter(t, sg[t], C, equity(C, t))
        for j in pos:
            if not np.isnan(C[t, j]):
                last[j] = C[t, j]
        curve.append(equity(C, t))
    return pd.Series(curve, index=days), trades


def stats(curve, trades, start=None):
    start = START if start is None else start
    c = curve[curve.index >= start]
    c = c / c.iloc[0]
    span = (c.index[-1] - c.index[0]).days / 365.25
    a = c[c.index.year <= 2023]
    r = c.pct_change().dropna()
    tr = [x for x in trades if x[0] >= start]
    rr = np.array([x[1] for x in tr]) if tr else np.zeros(1)
    return dict(total=(c.iloc[-1] - 1) * 100, cagr=(c.iloc[-1] ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, sharpe=r.mean() / r.std() * np.sqrt(252) if r.std() else 0,
                learn=(a.iloc[-1] - 1) * 100, test=(c.iloc[-1] / a.iloc[-1] - 1) * 100, n=len(tr),
                win=(rr > 0).mean() * 100, avg=rr.mean() * 100,
                hold=float(np.mean([x[2] for x in tr])) if tr else 0.0)


def random_check(D, sig, eligible, kw, runs=RANDOM_RUNS, seed=0):
    """same number of entries per day, random eligible stocks. Returns the list of totals."""
    rng = np.random.default_rng(seed)
    cnt = sig.sum(axis=1).to_numpy()
    el = eligible.to_numpy()
    out = []
    for _ in range(runs):
        R = np.where(el, rng.random(el.shape), -1.0)
        order = np.argsort(-R, axis=1)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(el.shape[1])[None, :].repeat(el.shape[0], 0), axis=1)
        rs = pd.DataFrame((rank < cnt[:, None]) & el, index=sig.index, columns=sig.columns)
        cv, tr = simulate(D, rs, pd.DataFrame(R, index=sig.index, columns=sig.columns), **kw)
        out.append(stats(cv, tr)["total"])
    return out


# ---------- ideas ----------
def build(D):
    O, H, L, C, c50, h50, l50 = (D[k] for k in ("o", "h", "l", "c", "c50", "h50", "l50"))
    pc = C.shift(1)
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    atr_prev = tr.rolling(14).mean().shift(1)
    ok = C.notna() & c50.notna() & (pc > 5)
    mom6 = pc / C.shift(127) - 1
    mom9 = pc / C.shift(190) - 1
    sum4 = C.shift(1).rolling(4).sum()
    sma5_50 = (sum4 + c50) / 5                               # 5-day average with today's 15:50 price
    sma200 = C.shift(1).rolling(200).mean()
    top = lambda m, n: (m.rank(axis=1, ascending=False) <= n) & ok
    later = lambda s: s & (s.index >= START)[:, None]
    c50a, sma5a, H_a = c50.to_numpy(), sma5_50.to_numpy(), H.to_numpy()
    above_sma5 = lambda t, j, p: c50a[t, j] > sma5a[t, j]
    ideas = []
    elig_mom50 = top(mom6, 50)

    # A. momentum close dip
    for k in (0.3, 0.5, 1.0):
        s = later(elig_mom50 & (c50 <= pc - k * atr_prev))
        ideas.append(("A. Momentum, close dip", f"dip {k} ATR", s, mom6, elig_mom50,
                      dict(slots=10, exit_close=above_sma5, max_days=10)))
    # B. overnight momentum
    for n in (10, 20):
        for down in (False, True):
            s = top(mom6, n)
            if down:
                s = s & (c50 < O)
            ideas.append(("B. Overnight momentum", f"top {n}" + (", down day only" if down else ""), later(s),
                          mom6, top(mom6, n) if not down else elig_mom50,
                          dict(slots=n, exit_open_after=1, max_days=99)))
    # C. turn of the month
    idx = C.index
    mon = pd.Series(idx.month, index=idx)
    pos_end = mon.groupby((mon != mon.shift()).cumsum()).cumcount(ascending=False).to_numpy()  # 0 = last day
    for k in (0, 1):
        s = later(top(mom9, 10) & (pos_end == k)[:, None])
        ideas.append(("C. Turn of the month", f"top 10, buy {k + 1} day(s) before month end", s, mom9,
                      top(mom9, 10), dict(slots=10, max_days=3 + k)))
    # D. 52-week-high breakout
    hi250 = H.shift(1).rolling(250, min_periods=200).max()
    lo10 = C.shift(1).rolling(10).min().to_numpy()
    under_lo10 = lambda t, j, p: c50a[t, j] < lo10[t, j]
    for d in (20, 40):
        s = later(elig_mom50 & (c50 > hi250))
        ideas.append(("D. 52-week-high breakout", f"top 50, max {d} days", s, mom6, elig_mom50,
                      dict(slots=10, exit_close=under_lo10, max_days=d)))
    # E. weekly loser rebound
    wk = pd.Series(idx.isocalendar().week.to_numpy(), index=idx)
    last_of_week = (wk != wk.shift(-1)).to_numpy()
    r5 = c50 / C.shift(5) - 1
    up = ok & (c50 > sma200)
    for n in (10, 20):
        s = later((r5.where(up).rank(axis=1) <= n) & last_of_week[:, None])
        ideas.append(("E. Weekly loser rebound", f"{n} biggest 5-day losers above 200-day avg", s, -r5, up,
                      dict(slots=n, max_days=5)))
    # F. weak close (IBS)
    ibs = (c50 - l50) / (h50 - l50).replace(0, np.nan)
    above_prior_high = lambda t, j, p: c50a[t, j] > H_a[t - 1, j]
    for b in (0.1, 0.2):
        s = later(up & (ibs < b))
        ideas.append(("F. Weak close (IBS)", f"IBS < {b}, 10 slots", s, -ibs, up,
                      dict(slots=10, exit_close=above_prior_high, max_days=5)))
    return ideas


def single(D, tk):
    """F on one fund with all the money, and buy & hold."""
    sub = {k: v[[tk]] for k, v in D.items()}
    C, c50, h50, l50, H = sub["c"], sub["c50"], sub["h50"], sub["l50"], sub["h"]
    ibs = (c50 - l50) / (h50 - l50).replace(0, np.nan)
    s = (ibs < 0.2) & (c50 > C.shift(1).rolling(200).mean())
    s &= (s.index >= START)[:, None]
    c50a, Ha = c50.to_numpy(), H.to_numpy()
    cv, tr = simulate(sub, s, -ibs.fillna(0), slots=1, exit_close=lambda t, j, p: c50a[t, j] > Ha[t - 1, j], max_days=5)
    return stats(cv, tr), stats(C[tk] / C[tk].dropna().iloc[0], [])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    D = panel(a.workers)
    keep = {x.strip() for x in (fx.ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()
            if x.strip() and not x.startswith("#")}
    funds = {k: v[["SPY", "QQQ"]] for k, v in D.items()}
    D = {k: v[[c for c in v.columns if c in keep]] for k, v in D.items()}
    res = []
    for idea, setting, sig, score, elig, kw in build(D):
        cv, tr = simulate(D, sig, score.fillna(-np.inf), **kw)
        s = stats(cv, tr)
        res.append((idea, setting, s, sig, elig, kw))
        print(idea, setting, f"{s['total']:+.0f}% learn {s['learn']:+.0f}% test {s['test']:+.0f}%", flush=True)
    best = {}
    for i, (idea, setting, s, *_rest) in enumerate(res):
        if idea not in best or s["learn"] > res[best[idea]][2]["learn"]:
            best[idea] = i
    rnd = {}
    for idea, i in best.items():
        _, setting, s, sig, elig, kw = res[i]
        r = random_check(D, sig, elig, kw)
        rnd[i] = (np.mean(np.array(r) < s["total"]) * 100, np.median(r))
        print("random", idea, f"beats {rnd[i][0]:.0f}% (random median {rnd[i][1]:+.0f}%)", flush=True)
    C = D["c"]
    spy = funds["c"]["SPY"]
    ew = (C.pct_change(fill_method=None).mean(axis=1).fillna(0) + 1).cumprod()
    L_ = ["# Short-term ideas on the honest test bench", "",
          f"2019 S&P 500 list, Nov 2020 – Nov 2026, {COST * 100:.2f}% per side. Decisions at the close use the 15:50 price, "
          "trades only at the open or the close, buys only with cash/slots available at that moment. "
          "Learn = Nov 2020 – 2023, test = 2024–26. **Random** = share of 20 runs with the same number of entries on "
          "the same days but random eligible stocks that the idea beats (median random run in brackets); run for the "
          "best learn setting of each idea.", "",
          "| Idea | Setting | Total | A year | Worst drop | Sharpe | Learn | Test | Trades | Win % | Avg per trade | Days | Random |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (idea, setting, s, *_rest) in enumerate(res):
        rr = f"{rnd[i][0]:.0f}% ({rnd[i][1]:+.0f}%)" if i in rnd else ""
        mark = " ⭐" if i in rnd else ""
        L_.append(f"| {idea} | {setting}{mark} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | "
                  f"{s['sharpe']:.2f} | {s['learn']:+.0f}% | {s['test']:+.0f}% | {s['n']} | {s['win']:.0f}% | "
                  f"{s['avg']:+.2f}% | {s['hold']:.1f} | {rr} |")
    for tk in ("SPY", "QQQ"):
        s, bh = single(funds, tk)
        L_.append(f"| F. Weak close (IBS) | {tk} alone, IBS < 0.2 | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | "
                  f"{s['sharpe']:.2f} | {s['learn']:+.0f}% | {s['test']:+.0f}% | {s['n']} | {s['win']:.0f}% | {s['avg']:+.2f}% | {s['hold']:.1f} | |")
        L_.append(f"| *{tk} buy & hold* | | {bh['total']:+.0f}% | {bh['cagr']:+.1f}% | {bh['drop']:.0f}% | {bh['sharpe']:.2f} | "
                  f"{bh['learn']:+.0f}% | {bh['test']:+.0f}% | | | | | |")
    s = stats(ew, [])
    L_.append(f"| *Equal weight, 2019 list* | | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
              f"{s['learn']:+.0f}% | {s['test']:+.0f}% | | | | | |")
    L_ += ["", "⭐ = best learn setting of the idea (the one the random check is run on)."]
    REPORT.with_name(REPORT.stem + SUFFIX + '.md').write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
