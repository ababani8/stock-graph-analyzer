"""Short-term strategies from the trading books, on the honest bench (2026-11-18). Target: 2x SPY buy & hold.

  1. Double 7s (Connors & Alvarez, 'Short Term Trading Strategies That Work'): above the 200-day average,
     close at a 7-day low -> buy at the close; sell at a close at a 7-day high. SPY / QQQ, and on stocks.
  2. RSI(2) (same book): above the 200-day average, RSI(2) under 5 / 10 -> buy at the close; sell at a close
     above the 5-day average. SPY / QQQ.
  3. Volatility breakout (Larry Williams, 'Long-Term Secrets to Short-Term Trading'): buy-stop at the open +
     k x yesterday's range, out at the close. SPY / QQQ, filled on 5-minute bars (fill = level or the bar's
     open if it jumps over: stop orders fill at the level or worse).
  4. Buy-on-gap (Ernest Chan, 'Algorithmic Trading'): stocks that open below yesterday's low by more than
     one 90-day standard deviation, but above their 20-day average: buy the 10 biggest gaps, sell at the close.
     Bought at the close of the first 5-minute bar (9:35), after seeing the open; also 'at the open' for show.
  5. Stocks on the Move (Andreas Clenow): weekly (Wednesday) ranking by 90-day exponential slope x R^2;
     must be above the 100-day average, no 15%+ one-day move in 90 days; size = 0.1% of the account per
     ATR (risk parity); new buys only when SPY is above its 200-day average; sell when out of the top 20% or
     under the 100-day average. Decided on Tuesday's close, traded at Wednesday's close.
  6. Holy Grail (Linda Raschke, 'Street Smarts'): ADX(14) > 30 with +DI > -DI, the low touches the 20-day
     EMA; next day a close above that bar's high -> buy at the close; sell at a close at a 20-day high, or
     after 10 days. Stocks.

Index-fund ideas also with synthetic 2x / 3x leverage (daily reset: L x the day's return, minus 0.95% a year
fee and (L-1) x the short-term interest rate), like SSO / UPRO / QLD / TQQQ.
Rules as in swing_lab: decisions at the close see the 15:50 price, costs 0.10% per side, buys only with the
cash/slots available then, random-stock check for the stock ideas. 2019 S&P 500 list, Nov 2020 - Nov 2026.

Usage: python -m scripts.swing_books [--workers 3] -> reports/swing_books.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import intraday_fetch as fx
from scripts import swing_lab as sl

REPORT = fx.ROOT / "reports" / "swing_books.md"
FIRST = fx.ROOT / ".cache" / "first_bar_close.parquet"
COST = sl.COST
START = sl.START
RATE = {2020: 0.001, 2021: 0.001, 2022: 0.017, 2023: 0.050, 2024: 0.051, 2025: 0.042, 2026: 0.039}
FEE = 0.0095


def _first(path):
    df = pd.read_parquet(path, columns=["close"])
    day = pd.to_datetime(df.index.date)
    return path.stem, df["close"].groupby(day).first()


def first_bar(workers, tks):
    if FIRST.exists():
        return pd.read_parquet(FIRST)
    files = [fx.OUT / f"{t}.parquet" for t in tks if (fx.OUT / f"{t}.parquet").exists()]
    with ProcessPoolExecutor(workers) as ex:
        out = dict(ex.map(_first, files, chunksize=8))
    df = pd.DataFrame(out)
    df.to_parquet(FIRST)
    return df


def lev_ret(r, L):
    """daily return of an L x daily-reset fund on underlying return r."""
    if L == 1:
        return r
    rate = np.array([RATE.get(y, 0.04) for y in r.index.year])
    return L * r - (FEE + (L - 1) * rate) / 252


def curve_stats(daily, n=0, rets=None):
    daily = daily[daily.index >= START]
    c = (1 + daily).cumprod()
    s = sl.stats(c, [], START)
    s["n"] = n
    if rets is not None and len(rets):
        s["win"], s["avg"] = (rets > 0).mean() * 100, rets.mean() * 100
    return s


def etf_swing(C, c50, entry, exit_, L):
    """all-in on one fund: buy at the close when entry[t], sell at the close when exit_[t]."""
    r = C.pct_change().fillna(0)
    rl = lev_ret(r, L).to_numpy()
    e, x = entry.to_numpy(), exit_.to_numpy()
    out, hold, n, rets, val = np.zeros(len(C)), False, 0, [], 1.0
    for t in range(len(C)):
        if hold:
            out[t] = rl[t]
            val *= 1 + rl[t]
            if x[t]:
                out[t] = (1 + out[t]) * (1 - COST) - 1
                rets.append(val * (1 - COST) / (1 + COST) - 1)
                hold = False
        elif e[t] and C.index[t] >= START:
            out[t] = -COST
            hold, n, val = True, n + 1, 1.0
    return pd.Series(out, index=C.index), n, np.array(rets)


def rsi2_live(C, c50):
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean().shift(1)
    dn = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean().shift(1)
    dd = c50 - C.shift(1)
    u, w = (up + dd.clip(lower=0)) / 2, (dn + (-dd).clip(lower=0)) / 2
    return 100 - 100 / (1 + u / w.replace(0, np.nan))


def williams(tk, k, trend, C_daily):
    """day trade: buy-stop at open + k x prior range, out at the close; fills on 5-minute bars."""
    df = pd.read_parquet(fx.OUT / f"{tk}.parquet", columns=["open", "high", "low", "close"])
    day = pd.to_datetime(df.index.date)
    g = df.groupby(day)
    D = pd.DataFrame({"o": g["open"].first(), "h": g["high"].max(), "l": g["low"].min(), "c": g["close"].last()})
    lvl = D["o"] + k * (D["h"] - D["l"]).shift(1)
    lv = lvl.reindex(day).to_numpy()
    hit = df["high"].to_numpy() >= lv
    idx = np.flatnonzero(hit)
    first = pd.Series(idx, index=day[idx]).groupby(level=0).first()
    fill = np.maximum(lv[first.to_numpy()], df["open"].to_numpy()[first.to_numpy()])
    r = pd.Series(D["c"].reindex(first.index).to_numpy() / fill - 1, index=first.index)
    if trend:
        sma = D["c"].rolling(200).mean().shift(1)
        r = r[(D["c"].shift(1) > sma).reindex(r.index).fillna(False).to_numpy()]
    return r.reindex(D.index).fillna(np.nan)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    Dall = sl.panel(a.workers)
    keep = {x.strip() for x in (fx.ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()
            if x.strip() and not x.startswith("#")}
    funds = {k: v[["SPY", "QQQ"]] for k, v in Dall.items()}
    D = {k: v[[c for c in v.columns if c in keep]] for k, v in Dall.items()}
    rows = []                                                   # (idea, setting, stats, random)
    spy_c = funds["c"]["SPY"]
    bh = {tk: curve_stats(funds["c"][tk].pct_change().fillna(0)) for tk in ("SPY", "QQQ")}
    target = 2 * bh["SPY"]["total"]

    def add(idea, setting, s, rnd=""):
        rows.append((idea, setting, s, rnd))
        print(idea, setting, f"{s['total']:+.0f}% learn {s['learn']:+.0f}% test {s['test']:+.0f}% {rnd}", flush=True)

    # ---- 1/2 index funds
    for tk in ("SPY", "QQQ"):
        C, c50 = funds["c"][tk], funds["c50"][tk]
        sma200 = C.shift(1).rolling(200).mean()
        lo7, hi7 = C.shift(1).rolling(6).min(), C.shift(1).rolling(6).max()
        d7_in, d7_out = (c50 > sma200) & (c50 <= lo7), c50 >= hi7
        r2 = rsi2_live(C, c50)
        sma5 = (C.shift(1).rolling(4).sum() + c50) / 5
        for L in (1, 3):
            dly, n, rets = etf_swing(C, c50, d7_in, d7_out, L)
            add("1. Double 7s", f"{tk}, {L}x", curve_stats(dly, n, rets))
            for b in (5, 10):
                dly, n, rets = etf_swing(C, c50, (c50 > sma200) & (r2 < b), c50 > sma5, L)
                add("2. RSI(2)", f"{tk}, RSI < {b}, {L}x", curve_stats(dly, n, rets))
        # 3. Williams
        for k in (0.3, 0.5):
            for trend in (False, True):
                r = williams(tk, k, trend, C).reindex(C.index)
                for L in (1, 3):
                    dly = (L * r - 2 * COST).fillna(0)
                    dly[dly.index < START] = 0
                    rr = (L * r - 2 * COST).dropna()
                    rr = rr[rr.index >= START]
                    add("3. Volatility breakout", f"{tk}, k {k}{', above 200-day' if trend else ''}, {L}x",
                        curve_stats(dly, len(rr), rr.to_numpy()))

    # ---- stocks
    O, H, L_, C, c50, h50, l50 = (D[k] for k in ("o", "h", "l", "c", "c50", "h50", "l50"))
    pc = C.shift(1)
    ok = C.notna() & c50.notna() & (pc > 5)
    sma200 = pc.rolling(200).mean()
    up = ok & (c50 > sma200)
    c50a = c50.to_numpy()
    # 1. Double 7s on stocks
    lo7, hi7 = pc.rolling(6).min(), pc.rolling(6).max().to_numpy()
    s7 = up & (c50 <= lo7)
    s7 &= (s7.index >= START)[:, None]
    r5 = -(c50 / C.shift(5) - 1)
    kw = dict(slots=10, exit_close=lambda t, j, p: c50a[t, j] >= hi7[t, j], max_days=20)
    cv, tr = sl.simulate(D, s7, r5.fillna(-np.inf), **kw)
    s = sl.stats(cv, tr)
    rr = sl.random_check(D, s7, up, kw)
    add("1. Double 7s", "stocks, 10 slots, biggest 5-day drop first", s,
        f"{np.mean(np.array(rr) < s['total']) * 100:.0f}% ({np.median(rr):+.0f}%)")

    # 4. Chan buy-on-gap
    F1 = first_bar(a.workers, list(C.columns)).reindex(index=C.index, columns=C.columns)
    sd90 = C.pct_change(fill_method=None).rolling(90).std().shift(1)
    gap = O / L_.shift(1) - 1
    elig = ok & (O > pc.rolling(20).mean())
    sig = elig & (gap < -sd90)
    rk = gap.where(sig).rank(axis=1)
    rng = np.random.default_rng(0)
    for n in (10, 5):
        pick = (rk <= n) & (C.index >= START)[:, None]
        for name, ent in (("at 9:35", F1), ("at the open (not really possible)", O)):
            ret = (C / ent - 1 - 2 * COST).where(pick)
            dly = ret.sum(axis=1) / n
            rnd = ""
            if name == "at 9:35":
                cnt = pick.sum(axis=1).to_numpy()
                el = elig.to_numpy() & (C.index >= START)[:, None]
                tot = []
                for _ in range(20):
                    R = np.where(el, rng.random(el.shape), -1)
                    thr = -np.sort(-R, axis=1)
                    kth = np.array([thr[i, c - 1] if c else 2 for i, c in enumerate(cnt)])
                    pr = (R >= kth[:, None]) & el
                    rd = (C / ent - 1 - 2 * COST).where(pr).sum(axis=1) / n
                    tot.append(curve_stats(rd)["total"])
                s = curve_stats(dly, int(pick.sum().sum()), ret.stack().to_numpy())
                rnd = f"{np.mean(np.array(tot) < s['total']) * 100:.0f}% ({np.median(tot):+.0f}%)"
            else:
                s = curve_stats(dly, int(pick.sum().sum()), ret.stack().to_numpy())
            add("4. Buy-on-gap", f"{n} biggest gaps, bought {name}", s, rnd)

    # 5. Clenow
    lp = np.log(C)
    T = pd.Series(np.arange(len(C)), index=C.index, dtype=float)
    W = 90
    my = lp.rolling(W).mean()
    mty = lp.mul(T, axis=0).rolling(W).mean()
    mt = T.rolling(W).mean()
    vt = (W * W - 1) / 12
    slope = (mty.sub(my.mul(mt, axis=0))) / vt
    vy = lp.rolling(W).var(ddof=0)
    r2 = (slope ** 2 * vt / vy).clip(upper=1)
    score = ((np.exp(slope * 252) - 1) * r2).shift(1)
    tr_ = np.maximum(H - L_, np.maximum((H - pc).abs(), (L_ - pc).abs()))
    atr20 = tr_.rolling(20).mean().shift(1)
    gap90 = C.pct_change(fill_method=None).abs().rolling(90).max().shift(1)
    sma100 = C.rolling(100).mean().shift(1)
    okc = ok & (pc > sma100) & (gap90 < 0.15) & score.notna()
    spy_ok = (spy_c.shift(1) > spy_c.shift(1).rolling(200).mean()).reindex(C.index).fillna(False).to_numpy()
    wed = (C.index.dayofweek == 2)
    rC = C.pct_change(fill_method=None).fillna(0).to_numpy()

    def clenow(score_df, risk=0.001):
        sc_, okk = score_df.to_numpy(), okc.to_numpy()
        at, pr = atr20.to_numpy(), pc.to_numpy()
        h = np.zeros(C.shape[1]); cash = 1.0; out = []
        for t in range(len(C)):
            h *= 1 + rC[t]
            v = cash + h.sum()
            if wed[t] and C.index[t] >= START:
                row = np.where(okk[t], sc_[t], -np.inf)
                order = np.argsort(-row)
                nfin = int(np.isfinite(row).sum())
                top = [j for j in order[: max(1, int(0.2 * nfin))] if np.isfinite(row[j])]
                w = h / v
                new = np.zeros_like(w)
                new[top] = w[top]                                   # keep holdings still in the top 20%
                room = 1 - new.sum()
                if spy_ok[t]:
                    for j in order:
                        if not np.isfinite(row[j]) or room <= 1e-9:
                            break
                        if new[j] > 0 or not at[t, j] > 0:
                            continue
                        tw = min(risk * pr[t, j] / at[t, j], room)
                        new[j] = tw
                        room -= tw
                v *= 1 - COST * np.abs(new - w).sum()
                h = new * v
                cash = v - h.sum()
            out.append(cash + h.sum())
        return pd.Series(out, index=C.index)

    s = sl.stats(clenow(score), [])
    tot = [sl.stats(clenow(pd.DataFrame(np.random.default_rng(i).random(C.shape), index=C.index, columns=C.columns)), [])["total"]
           for i in range(10)]
    add("5. Stocks on the Move", "weekly, risk parity, SPY filter", s,
        f"{np.mean(np.array(tot) < s['total']) * 100:.0f}% of 10 ({np.median(tot):+.0f}%)")

    # 6. Holy Grail
    upm, dnm = H - H.shift(1), L_.shift(1) - L_
    pdm = upm.where((upm > dnm) & (upm > 0), 0.0)
    mdm = dnm.where((dnm > upm) & (dnm > 0), 0.0)
    atrw = tr_.ewm(alpha=1 / 14, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atrw
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atrw
    adx = (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1 / 14, adjust=False).mean()
    ema20 = C.ewm(span=20, adjust=False).mean()
    setup = (L_ <= ema20.shift(1)) & (adx.shift(1) > 30) & (pdi.shift(1) > mdi.shift(1))
    sig = ok & setup.shift(1, fill_value=False) & (c50 > H.shift(1))
    sig &= (sig.index >= START)[:, None]
    hi20 = H.shift(1).rolling(20).max().to_numpy()
    kw = dict(slots=10, exit_close=lambda t, j, p: c50a[t, j] >= hi20[t, j], max_days=10)
    cv, tr = sl.simulate(D, sig, adx.shift(1).fillna(-np.inf), **kw)
    s = sl.stats(cv, tr)
    rr = sl.random_check(D, sig, ok, kw)
    add("6. Holy Grail", "stocks, 10 slots", s, f"{np.mean(np.array(rr) < s['total']) * 100:.0f}% ({np.median(rr):+.0f}%)")

    # ---- report
    L = ["# Short-term strategies from the books (honest bench)", "",
         f"2019 S&P 500 list and SPY / QQQ, Nov 2020 – Nov 2026, {COST * 100:.2f}% per side. **Target = 2x SPY buy & hold = "
         f"{target:+.0f}%.** Leverage = synthetic daily-reset fund (fee 0.95% a year + (L-1) x short rate). "
         "Random = share of random-stock runs the idea beats (median random run in brackets).", "",
         "| Idea | Setting | Total | A year | Worst drop | Sharpe | Learn | Test | Trades | Win % | Avg per trade | Random | ≥ target |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for idea, setting, s, rnd in rows:
        L.append(f"| {idea} | {setting} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                 f"{s['learn']:+.0f}% | {s['test']:+.0f}% | {s.get('n', '')} | {s.get('win', float('nan')):.0f}% | "
                 f"{s.get('avg', float('nan')):+.2f}% | {rnd} | {'✅' if s['total'] >= target else ''} |")
    for tk in ("SPY", "QQQ"):
        r = funds["c"][tk].pct_change().fillna(0)
        for Lv in (1, 3):
            s = curve_stats(lev_ret(r, Lv))
            L.append(f"| *{tk} buy & hold* | {Lv}x | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                     f"{s['learn']:+.0f}% | {s['test']:+.0f}% | | | | | {'✅' if s['total'] >= target else ''} |")
    REPORT.with_name(REPORT.stem + sl.SUFFIX + '.md').write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
