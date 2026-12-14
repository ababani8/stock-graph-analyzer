"""Momentum dip, round 2 (2026-11-18): apply what worked on the long-term momentum research.

Base = swing_study idea 1 (top 20 by 9-month gain, limit buy at prior close - 0.5 ATR, sell at the first
close above the 5-day average or after 10 days, 10 slots x 10%, 0.10% per side).
Variants, one change at a time:
  universe size (top 10 / 30 / 50), momentum look-back (6 months, 12 months skipping the last one),
  slots (5 = 20% each, 20 = 5% each), dip depth, exit (10-day average, fixed 5 days, trailing stop),
  market filter (SPY above its 200-day average), idle cash parked in SPY, and a 50/50 monthly mix with
  plain Momentum 10 (the 'mix' idea that raised the long-term Sharpe).
Learn = Nov 2020 - 2023, test = 2024-26. 'In market' = average share of the account in stocks.

Usage: python -m scripts.swing_refine -> reports/swing_refine.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import swing_study as ss

REPORT = ss.REPORT.with_name("swing_refine.md")
COST = ss.COST


def simulate(P, E, S, days_max=10, sma=None, slots=10, park=None, trail=None):
    C = P["c"]
    days = C.index
    c, atr = C.to_numpy(), P["atr"].to_numpy()
    sm = sma.to_numpy() if sma is not None else None
    E, S = E.to_numpy(), S.to_numpy()
    cash, pos, curve, trades, expo = 1.0, {}, [], [], []
    val = lambda t: sum(p["sh"] * (c[t, j] if not np.isnan(c[t, j]) else p["last"]) for j, p in pos.items())
    for t in range(len(days)):
        if park is not None and t:
            cash *= 1 + park[t]
        for j in list(pos):
            p = pos[j]
            px = c[t, j]
            if np.isnan(px):
                continue
            p["last"] = px
            p["hi"] = max(p["hi"], px)
            held = t - p["t"]
            out = held >= days_max
            if sm is not None and px > sm[t, j]:
                out = True
            if trail and px < p["hi"] - trail * p["atr"]:
                out = True
            if out:
                cash += p["sh"] * px * (1 - COST) * (1 - (COST if park is not None else 0))
                trades.append((days[p["t"]], px / p["px"] * (1 - COST) / (1 + COST) - 1, held))
                del pos[j]
        eq = cash + val(t)
        free = slots - len(pos)
        if free > 0:
            cand = [j for j in np.flatnonzero(~np.isnan(E[t])) if j not in pos]
            cand.sort(key=lambda j: -S[t, j])
            for j in cand[:free]:
                amt = min(eq / slots, cash)
                if amt <= 0:
                    break
                px = E[t, j]
                k = amt * (1 - (COST if park is not None else 0))
                pos[j] = dict(t=t, px=px, sh=k / (px * (1 + COST)), hi=c[t, j], atr=atr[t, j], last=px)
                cash -= amt
        v = val(t)
        curve.append(cash + v)
        expo.append(v / (cash + v))
    return pd.Series(curve, index=days), trades, pd.Series(expo, index=days)


def momentum_monthly(C, mom, n=10):
    """Plain momentum: top n by 9-month gain, equal weight, re-picked on the first day of each month."""
    r = C.pct_change(fill_method=None).fillna(0).to_numpy()
    m = mom.to_numpy()
    first = ~pd.Series(C.index.month, index=C.index).diff().fillna(0).eq(0).to_numpy()
    first[0] = True
    w = np.zeros(C.shape[1])
    v, out = 1.0, []
    for t in range(len(C)):
        if t:
            g = w * (1 + r[t])
            v *= g.sum() / w.sum() if w.sum() else 1
            w = g / g.sum() if g.sum() else w
        if first[t]:
            row = np.where(np.isnan(m[t]), -np.inf, m[t])
            new = np.zeros_like(w)
            top = np.argsort(-row)[:n]
            new[top[np.isfinite(row[top])]] = 1
            if new.sum():
                new /= new.sum()
                v *= 1 - COST * np.abs(new - w).sum()
                w = new
        out.append(v)
    return pd.Series(out, index=C.index)


def mix(a, b, start):
    a, b = a[a.index >= start], b[b.index >= start]
    a, b = a / a.iloc[0], b / b.iloc[0]
    out, v, a0, b0 = [], 1.0, a.iloc[0], b.iloc[0]
    month = a.index[0].month
    for d in a.index:
        if d.month != month:
            v = out[-1]
            a0, b0, month = prev_a, prev_b, d.month
        out.append(v * (0.5 * a[d] / a0 + 0.5 * b[d] / b0))
        prev_a, prev_b = a[d], b[d]
    return pd.Series(out, index=a.index)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = ss.daily_panel(3)
    keep = {x.strip() for x in (ss.fx.ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()
            if x.strip() and not x.startswith("#")}
    spy = df[df["tk"] == "SPY"].set_index("day")["c"]
    P = ss.panels(df[df["tk"].isin(keep)])
    O, H, L, C = P["o"], P["h"], P["l"], P["c"]
    spy = spy.reindex(C.index).ffill()
    pc = C.shift(1)
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    P["atr"] = tr.rolling(14).mean()
    atr_prev = P["atr"].shift(1)
    sma5, sma10 = C.rolling(5).mean(), C.rolling(10).mean()
    ok = C.notna() & (C > 5)
    start = pd.Timestamp("2020-11-01")
    mom9 = C.shift(1) / C.shift(190) - 1
    moms = {"9m": mom9, "6m": C.shift(1) / C.shift(127) - 1, "12-1m": C.shift(22) / C.shift(253) - 1}
    trend = (spy.shift(1) > spy.shift(1).rolling(200).mean()).to_numpy()
    park = spy.pct_change().fillna(0).to_numpy()

    def entries(top=20, mom="9m", k=0.5, filt=False):
        m = moms[mom]
        lvl = pc - k * atr_prev
        hit = (m.rank(axis=1, ascending=False) <= top) & ok & (L <= lvl)
        e = np.minimum(lvl, O).where(hit)
        if filt:
            e.loc[~trend] = np.nan
        e.loc[e.index < start] = np.nan
        return e, m.fillna(-np.inf)

    V = {}
    base = dict(top=20, mom="9m", k=0.5)
    runs = [
        ("Base: top 20, 9 months, dip 0.5 ATR, 10 slots", base, {}),
        ("Top 10", dict(base, top=10), {}),
        ("Top 30", dict(base, top=30), {}),
        ("Top 50", dict(base, top=50), {}),
        ("Look-back 6 months", dict(base, mom="6m"), {}),
        ("Look-back 12 months, skip last", dict(base, mom="12-1m"), {}),
        ("Dip 0.3 ATR", dict(base, k=0.3), {}),
        ("Dip 0.75 ATR", dict(base, k=0.75), {}),
        ("5 slots (20% each)", base, dict(slots=5)),
        ("20 slots (5% each)", base, dict(slots=20)),
        ("Exit: close above 10-day avg, max 15", base, dict(sma="10", days_max=15)),
        ("Exit: fixed 5 days", base, dict(sma=None, days_max=5)),
        ("Exit: trail 2 ATR, max 20", base, dict(sma=None, days_max=20, trail=2.0)),
        ("Market filter: SPY above 200-day", dict(base, filt=True), {}),
        ("Idle cash in SPY", base, dict(park=True)),
        ("Top 50 + 20 slots", dict(base, top=50), dict(slots=20)),
        ("Top 50 + 20 slots + idle cash in SPY", dict(base, top=50), dict(slots=20, park=True)),
        ("Top 30 + idle cash in SPY", dict(base, top=30), dict(park=True)),
    ]
    curves = {}
    for name, ek, sk in runs:
        e, s = entries(**ek)
        sk = dict(sk)
        smk = sk.pop("sma", "5")
        sk["sma"] = {"5": sma5, "10": sma10, None: None}[smk]
        sk["park"] = park if sk.get("park") else None
        cv, trd, ex = simulate(P, e, s, **sk)
        st = ss.stats(cv, trd, start)
        st["expo"] = ex[ex.index >= start].mean() * 100
        V[name], curves[name] = st, cv
        print(f"{name}: {st['total']:+.0f}% learn {st['learn']:+.0f}% test {st['test']:+.0f}% drop {st['drop']:.0f}% "
              f"in market {st['expo']:.0f}%", flush=True)

    m10 = momentum_monthly(C, mom9)
    bench = {"Momentum 10, monthly (same stocks)": m10, "SPY": spy}
    best = max(V, key=lambda k: V[k]["learn"])
    mixes = {"Mix 50/50: Base + Momentum 10": mix(curves[runs[0][0]], m10, start),
             f"Mix 50/50: {best} + Momentum 10": mix(curves[best], m10, start)}

    def sharpe(c):
        c = c[c.index >= start]
        r = c.pct_change().dropna()
        return r.mean() / r.std() * np.sqrt(252)

    L_ = ["# Momentum dip, round 2: ideas from the long-term research", "",
          "2019 S&P 500 list, Nov 2020 – Nov 2026, 0.10% per side. One change at a time from the base. "
          "Learn = Nov 2020 – 2023, test = 2024–26 (~2.9 years). In market = average share of the account in stocks.", "",
          "| Version | Total | A year | Worst drop | Sharpe | Learn | Test | Trades | Win % | Avg per trade | In market |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in V.items():
        mark = " ⭐" if name == best else ""
        L_.append(f"| {name}{mark} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {sharpe(curves[name]):.2f} | "
                  f"{s['learn']:+.0f}% | {s['test']:+.0f}% | {s['n']} | {s['win']:.0f}% | {s['avg']:+.2f}% | {s['expo']:.0f}% |")
    for name, c in {**mixes, **bench}.items():
        s = ss.stats(c, [], start)
        L_.append(f"| *{name}* | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {sharpe(c):.2f} | "
                  f"{s['learn']:+.0f}% | {s['test']:+.0f}% | | | | |")
    L_ += ["", "⭐ = best learn result; judge it by its test column."]
    REPORT.write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
