"""Combining the best short-term ideas (2026-11-23, user request), on the honest bench of swing_lab.

Four ideas, each as tested before (2019 S&P 500 list, decisions on the 15:50 price, trades at the close):
  dip   momentum close dip: top 50 by 6-month gain, down 0.5 ATR at 15:50 -> buy; out at a close above the
        5-day average or after 10 days                                        (swing_lab idea A)
  d7    Double 7s on stocks: above the 200-day average, at a 7-day low -> buy; out at a 7-day high, max 20 days
                                                                               (swing_books 1)
  grail Holy Grail: ADX > 30, +DI > -DI, pullback to the 20-day EMA, then a close above that bar's high;
        out at a 20-day high or after 10 days                                  (swing_books 6)
  rev   sector-adjusted weekly reversal: Friday's 20 stocks furthest below their sector's 5-day return;
        out after 5 days                                                        (swing_lab2 A)

Ways to combine them:
  1. Split the money: each idea its own account (equal parts, 10 slots each), parts reset monthly.
  2. Shared 10 slots, priority by idea: when a slot is free, fill it from the idea with the best average
     trade in the LEARN years (2020-23) first; inside an idea, its own ranking.
  3. Shared 10 slots, 'agreement first': stocks flagged by 2+ ideas first, then by priority.
  4. Shared pool, all-in on the strongest: 1 / 3 / 5 slots (each slot = 1/n of the account).
  5. Shared 20 slots of 5% each (fewer idle days).
  6. Only stocks flagged by 2+ ideas (filter).
Each idea alone (10 slots) is shown too. 'Invested' = average share of the money in stocks.
Learn = Nov 2020 - 2023, test = 2024-26. Costs: SWING_COST (default 0.03% per side; 0.10% also run).

Usage: python -m scripts.swing_combo -> reports/swing_combo.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import intraday_fetch as fx
from scripts import swing_lab as sl

REPORT = fx.ROOT / "reports" / "swing_combo.md"
START = sl.START
MIN_PX = 5
LEARN_END = pd.Timestamp("2023-12-31")


def ideas(D, sec=None):
    O, H, L, C, c50 = (D[k] for k in ("o", "h", "l", "c", "c50"))
    pc = C.shift(1)
    ok = C.notna() & c50.notna() & (pc > MIN_PX)
    later = lambda s: (s & ok & (s.index >= START)[:, None]).to_numpy()   # START: module value at call time
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    atr = tr.rolling(14).mean().shift(1)
    sma200 = pc.rolling(200).mean()
    out = {}
    # dip
    mom6 = pc / C.shift(127) - 1
    top50 = (mom6.rank(axis=1, ascending=False) <= 50) & ok
    sma5 = ((C.shift(1).rolling(4).sum() + c50) / 5).to_numpy()
    c50a = c50.to_numpy()
    out["dip"] = dict(sig=later(top50 & (c50 <= pc - 0.5 * atr)), score=mom6.fillna(-np.inf).to_numpy(),
                      exit=lambda t, j: c50a[t, j] > sma5[t, j], max_days=10)
    # d7
    lo7, hi7 = pc.rolling(6).min(), pc.rolling(6).max().to_numpy()
    out["d7"] = dict(sig=later((c50 > sma200) & (c50 <= lo7)), score=(-(c50 / C.shift(5) - 1)).fillna(-np.inf).to_numpy(),
                     exit=lambda t, j: c50a[t, j] >= hi7[t, j], max_days=20)
    # grail
    upm, dnm = H - H.shift(1), L.shift(1) - L
    pdm = upm.where((upm > dnm) & (upm > 0), 0.0)
    mdm = dnm.where((dnm > upm) & (dnm > 0), 0.0)
    atrw = tr.ewm(alpha=1 / 14, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atrw
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atrw
    adx = (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1 / 14, adjust=False).mean()
    ema20 = C.ewm(span=20, adjust=False).mean()
    setup = (L <= ema20.shift(1)) & (adx.shift(1) > 30) & (pdi.shift(1) > mdi.shift(1))
    hi20 = H.shift(1).rolling(20).max().to_numpy()
    out["grail"] = dict(sig=later(setup.shift(1, fill_value=False) & (c50 > H.shift(1))),
                        score=adx.shift(1).fillna(-np.inf).to_numpy(),
                        exit=lambda t, j: c50a[t, j] >= hi20[t, j], max_days=10)
    # rev
    if sec is None:
        sec = pd.read_csv(fx.ROOT / "data" / "world" / "us" / "sectors.csv").set_index("Symbol")["sector"]
    sec = sec.reindex(C.columns).fillna("Other")
    r5 = c50 / C.shift(5) - 1
    resid = r5 - r5.T.groupby(sec).transform("mean").T
    wk = pd.Series(C.index.isocalendar().week.to_numpy(), index=C.index)
    fri = (wk != wk.shift(-1)).to_numpy()[:, None]
    out["rev"] = dict(sig=later((resid.where(ok).rank(axis=1) <= 20) & fri), score=(-resid).fillna(-np.inf).to_numpy(),
                      exit=None, max_days=5)
    return out


def engine(D, I, names, slots=10, order="priority", prio=None, min_agree=1):
    """One account, shared slots. A stock flagged by several ideas is bought once, under the idea that
    comes first in `prio`, and keeps that idea's exit rule."""
    C = D["c"].to_numpy()
    days = D["c"].index
    cost = sl.COST
    prio = prio or names
    nflag = sum(I[n]["sig"].astype(int) for n in names)
    cash, pos, last, curve, trades, inv = 1.0, {}, {}, [], [], []

    def px(t, j):
        x = C[t, j]
        return x if not np.isnan(x) else last.get(j, np.nan)

    for t in range(len(days)):
        for j in list(pos):
            p = pos[j]
            if t == p["t"] or np.isnan(C[t, j]):
                continue
            ex = I[p["idea"]]["exit"]
            if t - p["t"] >= I[p["idea"]]["max_days"] or (ex is not None and ex(t, j)):
                pos.pop(j)
                cash += p["sh"] * C[t, j] * (1 - cost)
                trades.append((days[p["t"]], C[t, j] / p["px"] * (1 - cost) / (1 + cost) - 1, t - p["t"], p["idea"]))
        eq = cash + sum(p["sh"] * px(t, j) for j, p in pos.items())
        free = slots - len(pos)
        if free > 0:
            cand = []
            for r, n in enumerate(prio):
                for j in np.flatnonzero(I[n]["sig"][t]):
                    if j in pos or np.isnan(C[t, j]) or nflag[t, j] < min_agree:
                        continue
                    agree = nflag[t, j] if order == "agree" else 0
                    cand.append((-agree, r, -I[n]["score"][t, j], j, n))
            cand.sort()
            seen = set()
            for _a, _r, _s, j, n in cand:
                if free <= 0:
                    break
                if j in seen:
                    continue
                seen.add(j)
                amt = min(eq / slots, cash)
                if amt <= 1e-9:
                    break
                pos[j] = dict(t=t, px=C[t, j], sh=amt / (C[t, j] * (1 + cost)), idea=n)
                cash -= amt
                free -= 1
        for j in pos:
            if not np.isnan(C[t, j]):
                last[j] = C[t, j]
        e = cash + sum(p["sh"] * px(t, j) for j, p in pos.items())
        curve.append(e)
        inv.append(1 - cash / e if e > 0 else 0)
    return pd.Series(curve, index=days), trades, pd.Series(inv, index=days)


def split(curves):
    df = pd.concat(curves, axis=1).ffill()
    df = df[df.index >= START]
    df = df / df.iloc[0]
    per = df.index.to_period("M")
    w, prev, out = np.full(df.shape[1], 1 / df.shape[1]), df.iloc[0].to_numpy(), []
    for i in range(len(df)):
        row = df.iloc[i].to_numpy()
        w = w * row / prev
        prev = row
        if i + 1 < len(df) and per[i + 1] != per[i]:
            w = np.full(len(w), w.sum() / len(w))
        out.append(w.sum())
    return pd.Series(out, index=df.index)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    Dall = sl.panel(3)
    keep = {x.strip() for x in (fx.ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()
            if x.strip() and not x.startswith("#")}
    D = {k: v[[c for c in v.columns if c in keep]] for k, v in Dall.items()}
    I = ideas(D)
    names = list(I)
    spy = sl.stats(Dall["c"]["SPY"], [], START)
    sections = []
    for cost in (0.0003, 0.0010):
        sl.COST = cost
        rows, alone = [], {}

        def add(way, setting, cv, tr, inv):
            s = sl.stats(cv, [x[:3] for x in tr], START)
            s["inv"] = inv[inv.index >= START].mean() * 100 if inv is not None else float("nan")
            s["mixr"] = ", ".join(f"{n} {sum(1 for x in tr if x[3] == n and x[0] >= START)}" for n in names) if tr else ""
            rows.append((way, setting, s))
            print(f"{cost * 100:.2f}%", way, setting, f"{s['total']:+.0f}% drop {s['drop']:.0f}% learn {s['learn']:+.0f}% "
                  f"test {s['test']:+.0f}% inv {s['inv']:.0f}%", flush=True)

        for n in names:
            cv, tr, inv = engine(D, I, [n])
            alone[n] = (cv, tr)
            add("0. One idea alone", n, cv, tr, inv)
        learn_avg = {n: np.mean([x[1] for x in alone[n][1] if START <= x[0] <= LEARN_END] or [0]) for n in names}
        prio = sorted(names, key=lambda n: -learn_avg[n])
        ptxt = " > ".join(f"{n} ({learn_avg[n] * 100:+.2f}%)" for n in prio)
        print("priority by learn-years average trade:", ptxt)
        cv = split([alone[n][0] for n in names])
        add("1. Split the money", "4 equal accounts, reset monthly", cv, [], None)
        cv = split([alone[n][0] for n in prio[:2]])
        add("1. Split the money", f"2 best ideas ({' + '.join(prio[:2])})", cv, [], None)
        add("2. Shared 10 slots, priority", ptxt.split(" (")[0] + " first", *engine(D, I, names, 10, "priority", prio))
        add("3. Shared 10 slots, agreement first", "2+ ideas first, then priority", *engine(D, I, names, 10, "agree", prio))
        for n_s in (1, 3, 5):
            add("4. All-in on the strongest", f"{n_s} slot(s), priority", *engine(D, I, names, n_s, "priority", prio))
        add("5. Shared 20 slots of 5%", "priority", *engine(D, I, names, 20, "priority", prio))
        add("6. Only stocks flagged by 2+ ideas", "10 slots", *engine(D, I, names, 10, "agree", prio, min_agree=2))
        add("2b. Shared 10 slots, 2 best ideas", " + ".join(prio[:2]), *engine(D, I, prio[:2], 10, "priority", prio[:2]))
        sections.append((cost, ptxt, rows))

    L = ["# Combining the best short-term ideas", "",
         "2019 S&P 500 list, Nov 2020 – Nov 2026, decisions on the 15:50 price, all trades at the close, no "
         "leverage. Ideas: **dip** = momentum close dip, **d7** = Double 7s, **grail** = Holy Grail, **rev** = "
         "sector-adjusted weekly reversal. Priority = the idea with the best average trade in the learn years "
         f"(2020-23) first. SPY buy & hold: **{spy['total']:+.0f}%**, drop {spy['drop']:.0f}%, Sharpe {spy['sharpe']:.2f}. "
         "Script `scripts/swing_combo.py`.", ""]
    for cost, ptxt, rows in sections:
        L += [f"## Cost {cost * 100:.2f}% per side", "", f"Priority: {ptxt}", "",
              "| Way | Setting | Total | A year | Worst drop | Sharpe | Learn | Test | Trades | Winners | Avg trade | Invested | Trades by idea |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for way, setting, s in rows:
            inv = f"{s['inv']:.0f}%" if s["inv"] == s["inv"] else ""
            nt = f"{s['n']}" if s["n"] else ""
            L.append(f"| {way} | {setting} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                     f"{s['learn']:+.0f}% | {s['test']:+.0f}% | {nt} | {s['win']:.0f}% | {s['avg']:+.2f}% | {inv} | {s['mixr']} |")
        L.append("")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
