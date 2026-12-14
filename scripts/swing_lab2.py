"""Short-term ideas from academic research, round 2 of the honest bench (2026-11-18). No leverage.

  A. Sector-adjusted weekly reversal (Da, Liu & Schaumburg 2014): every Friday close, the 20 stocks whose
     5-day return is furthest BELOW their sector's average; hold one week. Variants: only stocks above the
     200-day average; only the top 100 by 9-month gain.
  B. High-volume return premium (Gervais, Kaniel & Mingelgrin 2001): every Friday, the 20 stocks whose last
     week's volume is highest vs their prior 10 weeks; hold 1 or 4 weeks (4 overlapping quarter-tranches).
     Decided on Thursday's data, traded at Friday's close.
  C. Short-term sector momentum (Moskowitz & Grinblatt 1999): every Friday, the 2 sectors with the best
     1-month (or 3-month) equal-weight return; hold all their stocks for 1 week (or 4 overlapping weeks).
  D. Earnings-type gap drift: open 4%+ above the prior close on 3x+ volume and still above the open at 15:50
     -> buy at the close, hold 20 or 40 days, no stop. 10 slots.
  E. Calendar on SPY: pre-Fed-meeting drift (Lucca & Moench 2015: buy at the prior close, sell at 14:00 on
     announcement day, from the 5-minute bars), pre-holiday day, turn of the month (buy 2 closes before month
     end, sell at the 3rd close of the new month), and all three together. Cash in between.

Same rules as swing_lab: decisions on the 15:50 price unless said otherwise, 0.10% per side, random-stock
check (20 runs) for the stock ideas. 2019 S&P 500 list, Nov 2020 - Nov 2026. Learn 2020-23 / test 2024-26.

Usage: python -m scripts.swing_lab2 -> reports/swing_lab2.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import intraday_fetch as fx
from scripts import swing_lab as sl

REPORT = fx.ROOT / "reports" / "swing_lab2.md"
COST = sl.COST
START = sl.START
FOMC = """2020-11-05 2020-12-16 2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03
2021-12-15 2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14 2023-02-01
2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13 2024-01-31 2024-03-20 2024-05-01
2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18 2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30
2025-09-17 2025-10-29 2025-12-10 2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28""".split()


def tranche(C, picks, K):
    """every row of `picks` with any True starts a new tranche (1/K of the account, equal weight over the
    picks, bought at that close) that replaces the oldest one; tranches live K rebalances."""
    r = C.pct_change(fill_method=None).fillna(0).to_numpy()
    P = picks.to_numpy()
    n = C.shape[1]
    H = [np.zeros(n) for _ in range(K)]
    cash = [1.0 / K] * K
    k, out = 0, []
    for t in range(len(C)):
        for i in range(K):
            H[i] *= 1 + r[t]
        if P[t].any() and C.index[t] >= START:
            v = cash[k] + H[k].sum()
            old = H[k] / v if v else H[k]
            new = P[t] / P[t].sum()
            v *= 1 - COST * np.abs(new - old).sum()
            H[k], cash[k] = new * v, 0.0
            k = (k + 1) % K
        out.append(sum(cash) + sum(h.sum() for h in H))
    return pd.Series(out, index=C.index)


def rand_like(picks, elig, rng):
    cnt = picks.sum(axis=1).to_numpy()
    el = elig.to_numpy()
    R = np.where(el, rng.random(el.shape), -1.0)
    srt = -np.sort(-R, axis=1)
    kth = np.array([srt[i, c - 1] if c else 2.0 for i, c in enumerate(cnt)])
    return pd.DataFrame((R >= kth[:, None]) & el & (cnt[:, None] > 0), index=picks.index, columns=picks.columns)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    Dall = sl.panel(3)
    keep = {x.strip() for x in (fx.ROOT / "data" / "universe_sp500_2019.txt").read_text().splitlines()
            if x.strip() and not x.startswith("#")}
    D = {k: v[[c for c in v.columns if c in keep]] for k, v in Dall.items()}
    O, H, L, C, V, c50 = (D[k] for k in ("o", "h", "l", "c", "v", "c50"))
    sec = pd.read_csv(fx.ROOT / "data" / "world" / "us" / "sectors.csv").set_index("Symbol")["sector"]
    sec = sec.reindex(C.columns).fillna("Other")
    pc = C.shift(1)
    ok = C.notna() & c50.notna() & (pc > 5)
    idx = C.index
    wk = pd.Series(idx.isocalendar().week.to_numpy(), index=idx)
    fri = (wk != wk.shift(-1)).to_numpy()[:, None] & (idx >= START)[:, None]
    rng = np.random.default_rng(0)
    rows = []

    def add(idea, setting, curve, rnd="", trades=None):
        s = sl.stats(curve, trades or [], START)
        rows.append((idea, setting, s, rnd, trades is not None))
        print(idea, setting, f"{s['total']:+.0f}% learn {s['learn']:+.0f}% test {s['test']:+.0f}% {rnd}", flush=True)

    def with_random(idea, setting, picks, elig, K, runs=20):
        cv = tranche(C, picks, K)
        tot = [sl.stats(tranche(C, rand_like(picks, elig, rng), K), [], START)["total"] for _ in range(runs)]
        s = sl.stats(cv, [], START)
        add(idea, setting, cv, f"{np.mean(np.array(tot) < s['total']) * 100:.0f}% ({np.median(tot):+.0f}%)")

    # A. sector-adjusted weekly reversal
    r5 = c50 / C.shift(5) - 1
    resid = r5 - r5.T.groupby(sec).transform("mean").T
    sma200 = pc.rolling(200).mean()
    mom9 = pc / C.shift(190) - 1
    for name, el in (("all stocks", ok), ("above 200-day avg", ok & (c50 > sma200)),
                     ("top 100 by 9-month gain", ok & (mom9.rank(axis=1, ascending=False) <= 100))):
        picks = (resid.where(el).rank(axis=1) <= 20) & fri
        with_random("A. Sector-adjusted weekly reversal", f"20 stocks, {name}", picks, el & fri, 1)

    # B. high-volume premium (Thursday's data, Friday's close)
    vw = V.shift(1).rolling(5).sum()
    vbase = V.shift(6).rolling(50).sum() / 10
    vr = vw / vbase
    for K in (1, 4):
        picks = (vr.where(ok).rank(axis=1, ascending=False) <= 20) & fri
        with_random("B. High-volume premium", f"20 stocks, hold {K} week(s)", picks, ok & fri, K)

    # C. sector momentum
    rC = C.pct_change(fill_method=None)
    secs = sorted(sec.unique())
    for lb in (21, 63):
        sret = pd.DataFrame({s: (1 + rC.loc[:, sec == s].mean(axis=1)).rolling(lb).apply(np.prod, raw=True) for s in secs})
        sret = sret.shift(1)
        top2 = sret.rank(axis=1, ascending=False) <= 2
        member = pd.DataFrame({tk: top2[sec[tk]] for tk in C.columns})[C.columns]
        for K in (1, 4):
            picks = member & ok & fri
            cv = tranche(C, picks, K)
            tot = []
            for _ in range(20):
                rs = pd.DataFrame(np.argsort(rng.random((len(idx), len(secs))), axis=1) < 2, index=idx, columns=secs)
                mem = pd.DataFrame({tk: rs[sec[tk]] for tk in C.columns})[C.columns]
                tot.append(sl.stats(tranche(C, mem & ok & fri, K), [], START)["total"])
            s = sl.stats(cv, [], START)
            add("C. Sector momentum", f"top 2 sectors by {lb}-day return, hold {K} week(s)", cv,
                f"{np.mean(np.array(tot) < s['total']) * 100:.0f}% ({np.median(tot):+.0f}%) random sectors")

    # D. earnings-type gap drift
    vavg = V.shift(1).rolling(20).mean()
    gap = O / pc - 1
    sig = ok & (gap >= 0.04) & (V >= 3 * vavg) & (c50 > O)
    sig &= (idx >= START)[:, None]
    for d in (20, 40):
        kw = dict(slots=10, max_days=d)
        cv, tr = sl.simulate(D, sig, gap.fillna(-np.inf), **kw)
        s = sl.stats(cv, tr)
        rr = sl.random_check(D, sig, ok, kw)
        add("D. Earnings-type gap drift", f"gap 4%+ on 3x volume, hold {d} days", cv,
            f"{np.mean(np.array(rr) < s['total']) * 100:.0f}% ({np.median(rr):+.0f}%)", tr)

    # E. calendar on SPY
    spy = Dall["c"]["SPY"]
    m5 = pd.read_parquet(fx.OUT / "SPY.parquet", columns=["close"])
    at14 = m5[(m5.index.hour == 13) & (m5.index.minute == 55)]["close"]
    at14.index = pd.to_datetime(at14.index.date)
    r = spy.pct_change().fillna(0)
    days = spy.index
    fomc = pd.DatetimeIndex(pd.to_datetime(FOMC)).intersection(days)
    bdays = pd.bdate_range(days[0], days[-1])
    hol = bdays.difference(days)
    pre_hol = pd.DatetimeIndex([days[days < h][-1] for h in hol if (days < h).any()])
    mon = pd.Series(days.month, index=days)
    pos_end = mon.groupby((mon != mon.shift()).cumsum()).cumcount(ascending=False)
    pos_start = mon.groupby((mon != mon.shift()).cumsum()).cumcount()

    def legs():
        """list of (name, daily-return Series) each for one calendar rule."""
        out = {}
        f = pd.Series(0.0, index=days)
        for d in fomc:
            i = days.get_loc(d)
            if d in at14.index and i:
                f[d] = at14[d] / spy.iloc[i - 1] * (1 - COST) / (1 + COST) - 1
        out["Pre-Fed meeting (prior close -> 14:00)"] = f
        h = pd.Series(0.0, index=days)
        for d in pre_hol:
            h[d] = (1 + r[d]) * (1 - COST) / (1 + COST) - 1
        out["Pre-holiday day"] = h
        on = (pos_end == 0) | (pos_start <= 2)                  # held during these days
        enter = on & ~on.shift(1, fill_value=False)
        last = on & ~on.shift(-1, fill_value=False)
        tm = (1 + r.where(on, 0.0)) * np.where(enter, 1 - COST, 1) * np.where(last, 1 - COST, 1) - 1
        out["Turn of the month"] = pd.Series(tm, index=days)
        return out, on

    lg, tom_on = legs()
    comb = pd.Series(0.0, index=days)
    for name, d in lg.items():
        d = d.copy()
        d[d.index < START] = 0
        n_on = int((d[d.index >= START] != 0).sum())
        add("E. Calendar on SPY", f"{name} (days in market: {n_on})", (1 + d).cumprod())
        comb = comb.where(comb != 0, d)
    add("E. Calendar on SPY", "all three together", (1 + comb).cumprod())

    ew = (C.pct_change(fill_method=None).mean(axis=1).fillna(0) + 1).cumprod()
    L_ = ["# Short-term ideas from research, round 2 (honest bench, no leverage)", "",
          f"2019 S&P 500 list / SPY, Nov 2020 – Nov 2026, {COST * 100:.2f}% per side. **Random** = share of 20 random runs (same "
          "number of stocks on the same days, random eligible stocks or random sectors) that the idea beats; "
          "median random run in brackets. An idea is promising only if it beats nearly all random runs AND both "
          "halves are positive.", "",
          "| Idea | Setting | Total | A year | Worst drop | Sharpe | Learn | Test | Random |",
          "|---|---|---|---|---|---|---|---|---|"]
    for idea, setting, s, rnd, _ in rows:
        L_.append(f"| {idea} | {setting} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                  f"{s['learn']:+.0f}% | {s['test']:+.0f}% | {rnd} |")
    for name, c in (("SPY buy & hold", spy), ("Equal weight, 2019 list", ew)):
        s = sl.stats(c, [], START)
        L_.append(f"| *{name}* | | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | {s['sharpe']:.2f} | "
                  f"{s['learn']:+.0f}% | {s['test']:+.0f}% | |")
    REPORT.with_name(REPORT.stem + sl.SUFFIX + '.md').write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
