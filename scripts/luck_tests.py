"""Was momentum luck? (2026-11-15, user request) Four checks on Momentum 10 and the 3-market mix:

1. Random pickers: the same rules and costs, but the ranking is random. 'Random, same rules' = a new random
   ranking each month (stayers kept while in its top 10, like momentum); 'random, held' = 10 random stocks
   kept until they stop trading. 1,000 runs each. Where does momentum rank among them?
2. Without the biggest winners: the 1 / 3 / 5 / 10 stocks that made Momentum 10 the most money (live timing)
   can never be bought; buy & hold also loses them.
3. Rolling start dates: start at every month start, hold 2 / 3 years; share of starts that beat the index
   fund, and the worst start.
4. Just more risk? The index fund borrowed up to momentum's daily swing size (4% a year on the borrowed part),
   plus a regression of monthly returns on the index: extra return a year (alpha) and how sure (t value;
   above 2 = unlikely to be luck).

Momentum 10 at the 7 re-pick timings of scripts/momentum_timing (medians); the mix = top 10 of S&P 500,
mid caps and Tel Aviv, thirds reset monthly with the reset cost (as scripts/momentum_mix).

Usage: python -m scripts.luck_tests [--runs 1000] [--workers 3] -> reports/luck_tests.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import momentum_checks as mc
from scripts import momentum_costs as mcost
from scripts import momentum_exits as mx
from scripts import momentum_mix as mm
from scripts import momentum_study as ms
from scripts import momentum_swings as sw
from scripts import momentum_timing as mt

REPORT = ms.REPORT.with_name("luck_tests.md")
MKTS = ("us", "sp400", "sp2010", "ta", "kospi", "europe")
NAME = {"us": "S&P 500 2019–26", "sp400": "US mid caps", "sp2010": "S&P 500 2010–18", "ta": "Tel Aviv",
        "kospi": "Seoul", "europe": "Europe"}
DROP = (1, 3, 5, 10)
BORROW = 0.04
_D = {}


def _data(mkt):
    if _D.get("mkt") != mkt:
        cal, S, A, live, slip, spread = sw._load(mkt)
        _D.clear()
        _D.update(mkt=mkt, cal=cal, S=S, A=A, live=live, slip=slip, spread=spread, F=ms._G["F"])
    return _D


def fund_curve(cal, F, start):
    """Index fund with dividends reinvested, from cal[start]."""
    c, div = F["c"], F["div"]
    r = np.nan_to_num(np.r_[0.0, (c[1:] + div[1:]) / c[:-1] - 1])
    r[start] = 0.0
    return pd.Series(np.cumprod(1 + r[start:]), index=cal[start:])


def stock_profit(d, ev):
    """Money made per stock from sim events (sold proceeds - money put in + value still held at the end)."""
    A, slip = d["A"], d["slip"]
    O, C = A[1], A[2]
    N = O.shape[1]
    prof, sh = np.zeros(N), np.zeros(N)
    for kind, day, j, x, y, _ in ev:
        if kind == "buy":
            prof[j] -= x
            sh[j] += x / (O[day, j] * (1 + slip))
        elif kind == "sell":
            prof[j] += x
            sh[j] = 0
    return prof + sh * C[-1]


def _base(mkt):
    d = _data(mkt)
    cal, A, live, slip, spread = d["cal"], d["A"], d["live"], d["slip"], d["spread"]
    out = {"curves": {}, "drop": {}}
    for s in mt.SHIFTS:
        cv, ev = [], []
        mx.sim(cal, A, live, slip=slip, spread=spread, repick=mt.repick(cal, s), curve_out=cv,
               events=ev if s == 0 else None)
        out["curves"][s] = cv[0]
        if s == 0:
            prof = stock_profit(d, ev)
    order = np.argsort(-prof)
    out["winners"] = [(d["A"][0][j], float(prof[j] / (1000.0 * len(d["A"][0])) * 100)) for j in order[:10]]
    bh = []
    mcost.bh(cal, d["S"], curve_out=bh)
    out["bh"] = bh[0]
    for k in DROP:
        gone = order[:k]
        lv = live.copy()
        lv[:, gone] = False
        cs = {}
        for s in mt.SHIFTS:
            cv = []
            mx.sim(cal, A, lv, slip=slip, spread=spread, repick=mt.repick(cal, s), curve_out=cv)
            cs[s] = cv[0]
        names = {d["A"][0][j] for j in gone}
        b = []
        mcost.bh(cal, {t: v for t, v in d["S"].items() if t not in names}, curve_out=b)
        out["drop"][k] = dict(curves=cs, bh=b[0])
    out["fund"] = fund_curve(cal, d["F"], cal.get_loc(out["curves"][0].index[0]))
    return mkt, out


def _random(job):
    mkt, kind, seed, n = job
    d = _data(mkt)
    cal, A, live, slip, spread = d["cal"], d["A"], d["live"], d["slip"], d["spread"]
    rng = np.random.default_rng(seed)
    real = mc.scores
    res = []
    try:
        for _ in range(n):
            fixed = rng.random(A[2].shape[1])

            def fake(C, t, look, skip):
                x = real(C, t, look, skip)
                ok = ~np.isnan(x)
                y = np.full(len(x), np.nan)
                y[ok] = rng.random(ok.sum()) if kind == "same" else fixed[ok]
                return y

            mc.scores = fake
            cv = []
            mx.sim(cal, A, live, slip=slip, spread=spread, curve_out=cv,
                   keep_rank=10 if kind == "same" else None)
            res.append(cv[0].to_numpy(np.float32))
    finally:
        mc.scores = real
    return mkt, kind, res


def total(c):
    return (c.iloc[-1] - 1) * 100                         # all curves start at 1 = the start money


def rolling(c, ref, months):
    """Gain of c and ref over every window of `months` starting at a month's first day."""
    c, ref = c.align(ref, join="inner")
    starts = np.flatnonzero(np.r_[True, c.index.month[1:] != c.index.month[:-1]])
    rows = []
    for i in starts:
        end = c.index[i] + pd.DateOffset(months=months)
        j = c.index.searchsorted(end)
        if j >= len(c):
            break
        rows.append(((c.iloc[j] / c.iloc[i] - 1) * 100, (ref.iloc[j] / ref.iloc[i] - 1) * 100))
    return np.array(rows)


def risk(c, fund):
    c, fund = c.align(fund, join="inner")
    rc, rf = c.pct_change().dropna(), fund.pct_change().dropna()
    vol_c, vol_f = rc.std() * np.sqrt(252), rf.std() * np.sqrt(252)
    lev = vol_c / vol_f
    rl = lev * rf - (lev - 1) * BORROW / 252
    lc = (1 + rl).cumprod()
    m_c, m_f = c.resample("ME").last().pct_change().dropna(), fund.resample("ME").last().pct_change().dropna()
    m_c, m_f = m_c.align(m_f, join="inner")
    X = np.column_stack([np.ones(len(m_f)), m_f.to_numpy()])
    beta, res = np.linalg.lstsq(X, m_c.to_numpy(), rcond=None)[:2]
    resid = m_c.to_numpy() - X @ beta
    se = np.sqrt(resid.var(ddof=2) * np.linalg.inv(X.T @ X)[0, 0])
    sharpe = lambda r: r.mean() / r.std() * np.sqrt(252)
    return dict(vol_c=vol_c * 100, vol_f=vol_f * 100, lev=lev, lev_total=(lc.iloc[-1] - 1) * 100,
                lev_drop=(lc / lc.cummax() - 1).min() * 100, fund_total=total(fund), mom_total=total(c),
                sh_c=sharpe(rc), sh_f=sharpe(rf), alpha=((1 + beta[0]) ** 12 - 1) * 100, t=beta[0] / se,
                beta=beta[1])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    chunk = 100
    jobs = [(m, k, 1000 * i + j, chunk) for i, m in enumerate(MKTS) for j, k in enumerate(("same", "held"))
            for _ in range(a.runs // chunk)]
    jobs = [(m, k, s * 7919 + n, c) for n, (m, k, s, c) in enumerate(jobs)]
    with ProcessPoolExecutor(a.workers) as ex:
        B = dict(ex.map(_base, MKTS))
        RND = {}
        for m, k, res in ex.map(_random, jobs):
            RND.setdefault((m, k), []).extend(res)
    med = lambda xs: float(np.median(xs))
    L = ["# Was momentum luck? Four checks", "",
         "Momentum 10 (top 10 by 9-month gain, monthly re-pick, costs counted) on the six data sets, and the "
         "3-market mix (top 10 of S&P 500 + mid caps + Tel Aviv, thirds reset monthly, reset cost counted). "
         "Momentum figures are the median of the 7 re-pick timings unless marked 'live timing'.", ""]

    # 1. random pickers
    L += ["## 1. Momentum vs 1,000 random pickers", "",
          "Random pickers use the same costs and the same cash rules; only the choice of stocks is random. "
          "'Beats' = share of random runs momentum beats (median timing / worst of the 7 timings).", "",
          "| Data set | Momentum 10 (worst–best timing) | Random, same rules: median (best 1%) | beats | "
          "Random, held: median (best 1%) | beats | Buy & hold |", "|---|---|---|---|---|---|---|"]
    for m in MKTS:
        t = [total(c) for c in B[m]["curves"].values()]
        row = f"| {NAME[m]} | {med(t):+.0f}% ({min(t):+.0f} to {max(t):+.0f}) |"
        for k in ("same", "held"):
            r = np.array([(c[-1] - 1) * 100 for c in RND[(m, k)]])
            row += (f" {np.median(r):+.0f}% ({np.percentile(r, 99):+.0f}%) | {(r < med(t)).mean() * 100:.1f}% / "
                    f"{(r < min(t)).mean() * 100:.1f}% |")
        L.append(row + f" {total(B[m]['bh']):+.0f}% |")
    mixes = {s: mm.mix([B[m]["curves"][s] for m in mm.MKTS], "M", cost=True) for s in mt.SHIFTS}
    tm = [total(c) for c in mixes.values()]
    rmix = []
    for k in ("same", "held"):
        n = min(len(RND[(m, k)]) for m in mm.MKTS)
        rr = []
        for i in range(n):
            cs = [pd.Series(RND[(m, k)][i], index=B[m]["curves"][0].index) for m in mm.MKTS]
            rr.append(total(mm.mix(cs, "M", cost=True)))
        rmix.append(np.array(rr))
    L.append(f"| **3-market mix** | {med(tm):+.0f}% ({min(tm):+.0f} to {max(tm):+.0f}) | "
             + " | ".join(f"{np.median(r):+.0f}% ({np.percentile(r, 99):+.0f}%) | {(r < med(tm)).mean() * 100:.1f}% / "
                          f"{(r < min(tm)).mean() * 100:.1f}%" for r in rmix)
             + f" | {total(mm.mix([B[m]['bh'] for m in mm.MKTS])):+.0f}% |")

    # 2. without the biggest winners
    L += ["", "## 2. Without the biggest winners", "",
          "The stocks that made Momentum 10 the most money (live timing) are removed from the list, for momentum "
          "and for buy & hold alike. Momentum median of 7 timings vs buy & hold of what is left.", "",
          "| Data set | Top winners (profit, % of start money) | All | −1 | −3 | −5 | −10 |", "|---|---|---|---|---|---|---|"]
    for m in MKTS:
        w = ", ".join(f"{t.replace('.TA', '').replace('.KS', '')} {p:+.0f}%" for t, p in B[m]["winners"][:5])
        cells = [f"{med([total(c) for c in B[m]['curves'].values()]):+.0f}% vs {total(B[m]['bh']):+.0f}%"]
        for k in DROP:
            dd = B[m]["drop"][k]
            cells.append(f"{med([total(c) for c in dd['curves'].values()]):+.0f}% vs {total(dd['bh']):+.0f}%")
        L.append(f"| {NAME[m]} | {w} | " + " | ".join(cells) + " |")
    cells = [f"{med(tm):+.0f}%"]
    for k in DROP:
        cells.append(f"{med([total(mm.mix([B[m]['drop'][k]['curves'][s] for m in mm.MKTS], 'M', cost=True)) for s in mt.SHIFTS]):+.0f}%")
    L.append("| **3-market mix** (each part loses its own top winners) | — | " + " | ".join(cells) + " |")

    # 3. rolling start dates
    L += ["", "## 3. Rolling start dates", "",
          "Start at every month's first day (all 7 timings pooled), hold 2 or 3 years; compared with the index fund "
          "over the same window.", "",
          "| Data set | Hold | Starts | Beat the index | Median gain (index) | Worst start (index then) | Starts that lost money |",
          "|---|---|---|---|---|---|---|"]
    for m in list(MKTS) + ["mix"]:
        if m == "mix":
            cur, fund = mixes, mm.mix([B[x]["fund"] for x in mm.MKTS], "M")
        else:
            cur, fund = B[m]["curves"], B[m]["fund"]
        for months in (24, 36):
            R = np.vstack([rolling(c, fund, months) for c in cur.values()])
            wst = R[np.argmin(R[:, 0])]
            L.append(f"| {NAME.get(m, '**3-market mix** (index = thirds of the 3 index funds)')} | {months // 12} years | {len(R)} | "
                     f"{(R[:, 0] > R[:, 1]).mean() * 100:.0f}% | {np.median(R[:, 0]):+.0f}% ({np.median(R[:, 1]):+.0f}%) | "
                     f"{wst[0]:+.0f}% ({wst[1]:+.0f}%) | {(R[:, 0] < 0).mean() * 100:.0f}% |")

    # 4. risk
    L += ["", "## 4. Just more risk?", "",
          f"Live timing. Borrowed index fund = the index with borrowed money up to momentum's daily swing size "
          f"({BORROW * 100:.0f}% a year interest on the borrowed part). Alpha = extra return a year after allowing "
          "for how much momentum moves with the index (beta); t above 2 = unlikely to be luck. Sharpe = return per "
          "unit of swing (higher is better).", "",
          "| Data set | Momentum 10 | Index fund | Borrowed index (×) | Its worst drop | Swing a year: mom / index | "
          "Sharpe: mom / index | Beta | Alpha a year (t) |", "|---|---|---|---|---|---|---|---|---|"]
    for m in list(MKTS) + ["mix"]:
        if m == "mix":
            r = risk(mixes[0], mm.mix([B[x]["fund"] for x in mm.MKTS], "M"))
        else:
            r = risk(B[m]["curves"][0], B[m]["fund"])
        L.append(f"| {NAME.get(m, '**3-market mix**')} | {r['mom_total']:+.0f}% | {r['fund_total']:+.0f}% | "
                 f"{r['lev_total']:+.0f}% ({r['lev']:.2f}×) | {r['lev_drop']:.0f}% | {r['vol_c']:.0f}% / {r['vol_f']:.0f}% | "
                 f"{r['sh_c']:.2f} / {r['sh_f']:.2f} | {r['beta']:.2f} | {r['alpha']:+.1f}% ({r['t']:.1f}) |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
