"""Checks on momentum (2026-11-04), all six data sets, versions fixed in scripts/momentum_world:

1. Luck: momentum against 200 runs that pick the same number of random stocks (among the stocks that
   traded) on the same days, with the same trading rules and costs.
2. Drop control, each a fixed textbook rule (nothing tuned), on both momentum versions:
   * trend: at each re-pick, if the index closed below its 200-day average, sell everything and hold
     cash until the next re-pick;
   * positive only: buy only stocks whose own look-back return is above 0 (empty slots stay cash);
   * volatility target: full monthly rebalance; invested share = min(1, 20% / the picked basket's
     annualised volatility over the last 6 months); the rest is cash (no interest).
   The volatility rule changes the bookkeeping (every holding reset to equal weight), so it is
   compared with plain momentum under the same full rebalance.

A fast month-by-month simulator (`fast`) is used; with mode='keep' it follows
momentum_study.simulate (stayers kept, leavers sold, cash split over newcomers) and is checked
against it in main.

Usage: python -m scripts.momentum_checks [--workers 3] [--runs 200] -> reports/momentum_checks.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import momentum_study as ms
from scripts import momentum_world as mw
from scripts import swap_study as ss
from scripts import verify_independent as v
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_checks.md")
VOL_TARGET = 0.20
VERS = {"Momentum 10 / 9 months": dict(top=10, look=189, skip=0, every=1),
        "Momentum textbook": dict(top=20, look=252, skip=21, every=1)}


def arrays(S):
    tks = list(S)
    st = lambda k: np.nan_to_num(np.column_stack([S[t][k] for t in tks]))
    return tks, st("o"), st("c"), st("div")


def repick_days(cal, every):
    return [v.FIRST_DAY - 1] + [i for i in range(v.FIRST_DAY, len(cal) - 1)
                                if cal[i + 1].month != cal[i].month and cal[i + 1].month % every == 1 % every]


def scores(C, t, look, skip):
    a, b = C[max(t - skip, 0)], C[max(t - look, 0)]
    with np.errstate(invalid="ignore", divide="ignore"):
        x = a / b - 1
    x[~((a > 0) & (b > 0))] = np.nan
    return x


def rank_score(C, rets, t, look, skip, rank):
    """'mom': look-back return; 'riskadj': that return / its daily volatility over the look-back;
    'high52': close / highest close of the last year (ties by return); 'blend': mean percentile
    rank of the 9- and 12-month returns; 'lowvol': minus the daily volatility over the last year
    (calmest first; needs a year of prices); 'mom_calm': momentum, but only the calmer half of the
    live stocks (filtered in fast)."""
    if rank in ("mom", "mom_calm"):
        return scores(C, t, look, skip)
    if rank == "lowvol":
        vol = np.nanstd(rets[max(t - 251, 1):t + 1], axis=0)
        return np.where(np.isnan(scores(C, t, 252, 0)) | ~(vol > 0), np.nan, -vol)
    if rank == "riskadj":
        x = scores(C, t, look, skip)
        vol = np.nanstd(rets[max(t - look + 1, 1):t + 1], axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(vol > 0, x / vol, np.nan)
    if rank == "high52":
        hi = C[max(t - 251, 0):t + 1].max(axis=0)
        x = scores(C, t, look, skip)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(hi > 0, C[t] / hi, np.nan) + 1e-4 * np.clip(x, -1, 10)
    if rank == "blend":
        a, b = scores(C, t, 189, skip), scores(C, t, 252, skip)
        ra, rb = pd.Series(a).rank(pct=True).to_numpy(), pd.Series(b).rank(pct=True).to_numpy()
        return (ra + rb) / 2
    raise ValueError(rank)


def fast(cal, A, live, nerv, *, top, look, skip, every, slip, spread, mode="keep", rule=None, rng=None,
         rank="mom", sectors=None, cap=3, weight="equal", bar=None, band=None, offset=0,
         max_stake=None, return_curve=False):
    """A = (tks, O, C, DIV); live: T x N bool. rule: None | 'trend' | 'positive' | 'vol'.
    rng: random picks instead of momentum (luck test). rank: see rank_score.
    sectors: optional array of sector names per stock -> at most `cap` picks per sector.
    weight: 'equal' | 'rank' (10, 9 ... 1 parts by rank; with mode='keep' only the newcomers are sized
    this way, from the cash of the stocks sold) | 'score' (by the gain; full rebalance only).
    bar: optional (kind, level, lo, hi) -> hold every stock over a bar instead of a fixed top N, at
    least lo and at most hi: kind 'gain' = look-back gain >= level; 'lead' = gain >= level x the
    leader's gain; 'z' = (gain - average gain) / its standard deviation >= level; 'grade' = a 0-100
    grade (0 = the median stock's gain, 100 = the leader's) >= level. mode 'fund': stayers kept, but every newcomer gets an equal share of the account,
    paid by the cash of the stocks sold and, if short, by trimming the stayers pro rata.
    band: optional (lo, hi, keep_high) -> only stocks with lo <= look-back gain <= hi can be picked
    (top N by gain inside the band); keep_high=True lets a held stock stay above hi (the cap is
    for buying only). offset: skip the first `offset` ranks (offset=10 -> ranks 11-20).
    max_stake: mode 'keep' only, a buy (newcomer or top-up) is capped so the stock is at most this
    share of the account; the rest stays in cash."""
    tks, O, C, DIV = A
    N = len(tks)
    T = len(cal)
    start = 1000.0 * N
    cash, sh = start, np.zeros(N)
    curve = np.empty(T - v.FIRST_DAY)
    R = repick_days(cal, every)
    rets = np.vstack([np.zeros(N), C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1])
    counts, maxw = [], []
    for k, t in enumerate(R):
        a = t + 1
        b = R[k + 1] + 1 if k + 1 < len(R) else T
        ok = live[t]
        if rng is not None:
            pool = np.flatnonzero(ok)
            pick = rng.choice(pool, size=min(top, len(pool)), replace=False)
        else:
            sc = rank_score(C, rets, t, look, skip, rank)
            sc[~ok] = np.nan
            if rank == "mom_calm":
                vol = np.nanstd(rets[max(t - 251, 1):t + 1], axis=0)
                vol[~ok | ~(vol > 0)] = np.nan
                sc[~(vol <= np.nanmedian(vol))] = np.nan
            if rule == "positive":
                sc[sc <= 0] = np.nan
            if band is not None:
                lo_g, hi_g, keep_high = band
                elig = (sc >= lo_g) & ((sc <= hi_g) | (keep_high & (sh > 0)))
                sc[~elig] = np.nan
            order = np.argsort(-np.nan_to_num(sc, nan=-np.inf))
            if bar is not None:
                kind, level, lo, hi = bar
                valid = [j for j in order if not np.isnan(sc[j])]
                g = sc[valid]
                if kind == "gain":
                    n = int(np.sum(g >= level))
                elif kind == "z":                           # (gain - average) / spread of all stocks
                    sd = g.std() if len(g) > 1 else 0
                    n = int(np.sum((g - g.mean()) / sd >= level)) if sd > 0 else lo
                elif kind == "grade":                       # 0 = median stock, 100 = the leader
                    med = np.median(g) if len(g) else 0
                    n = int(np.sum((g - med) >= level / 100 * (g[0] - med))) if len(g) and g[0] > med else lo
                else:
                    best = sc[valid[0]] if valid else 0
                    n = int(np.sum(sc[valid] >= level * best)) if best > 0 else lo
                pick = valid[:min(max(n, lo), hi)]
            elif sectors is None:
                pick = [j for j in order[offset:offset + top] if not np.isnan(sc[j])]
            else:
                pick, used = [], {}
                for j in order:
                    if len(pick) == top or np.isnan(sc[j]):
                        break
                    g = sectors[j]
                    if g != "Unknown" and used.get(g, 0) >= cap:
                        continue
                    used[g] = used.get(g, 0) + 1
                    pick.append(j)
        if rule == "trend" and nerv[t]:
            pick = []
        pick = np.array(pick, int)
        counts.append(len(pick))
        o = O[a]
        eq = cash + sh @ o
        if mode == "fund":
            want = np.zeros(N, bool)
            want[pick] = True
            out = (sh > 0) & ~want
            cash += (sh[out] * (o[out] * (1 - slip) - spread)).sum()
            sh[out] = 0
            new = np.flatnonzero(want & (sh == 0))
            stay = np.flatnonzero(sh > 0)
            need = eq / max(len(pick), 1) * len(new)
            if need > cash and len(stay):
                val = (sh[stay] * o[stay]).sum()
                f = min(1.0, (need - cash) / (val * (1 - slip)))
                cut = sh[stay] * f
                cash += (cut * (o[stay] * (1 - slip) - spread)).sum()
                sh[stay] -= cut
            if len(new):
                each = min(cash, need) / len(new)
                sh[new] += each / (o[new] * (1 + slip))
                cash -= each * len(new)
            held = np.flatnonzero(sh > 0)
            if cash > 0.01 * eq and len(held):
                sh[held] += cash / len(held) / (o[held] * (1 + slip))
                cash = 0.0
        elif mode == "keep":
            want = np.zeros(N, bool)
            want[pick] = True
            out = (sh > 0) & ~want
            cash += (sh[out] * (o[out] * (1 - slip) - spread)).sum()
            sh[out] = 0
            new = want & (sh == 0)
            got = np.flatnonzero(new) if new.any() else (np.flatnonzero(sh > 0) if cash > 0.01 * eq else [])
            if len(got):
                each = cash / len(got)
                if rule == "positive":
                    each = min(each, eq / top)
                if max_stake is not None:
                    each = np.clip(max_stake * eq - sh[got] * o[got], 0, each)
                if weight == "rank" and new.any():           # newcomers split the cash by rank
                    pos_ = {j: k for k, j in enumerate(pick)}
                    wt = np.array([top - pos_[j] for j in got], float)
                    each = cash * wt / wt.sum()
                sh[got] += each / (o[got] * (1 + slip))
                cash -= np.sum(each) if np.ndim(each) else each * len(got)
        else:                                               # full rebalance to equal weight
            f = 1.0
            if rule == "vol" and len(pick):
                r = np.nan_to_num(rets[max(t - 125, 1):t + 1][:, pick]).mean(axis=1)
                vol = r.std() * np.sqrt(252)
                f = min(1.0, VOL_TARGET / vol) if vol > 0 else 1.0
            tgt = np.zeros(N)
            if len(pick):
                wt = np.ones(len(pick))
                if weight == "rank":
                    wt = np.arange(len(pick), 0, -1, dtype=float)
                elif weight == "score" and rng is None:
                    x = np.clip(np.nan_to_num(sc[pick]), 0, None)
                    wt = x if x.sum() > 0 else wt
                tgt[pick] = f * eq * (wt / wt.sum()) / o[pick]
            d = tgt - sh
            sell, buy = d < 0, d > 0
            cash += (-d[sell] * (o[sell] * (1 - slip) - spread)).sum()
            cash -= (d[buy] * o[buy] * (1 + slip)).sum()
            sh = tgt
        eq2 = cash + sh @ o
        maxw.append(float((sh * o).max() / eq2) if eq2 > 0 and sh.any() else 0.0)
        divs = np.cumsum(DIV[a:b] @ sh)
        curve[a - v.FIRST_DAY:b - v.FIRST_DAY] = cash + C[a:b] @ sh + divs
        cash += divs[-1] if len(divs) else 0
    curve[0] = curve[0] if curve[0] > 0 else start
    c = pd.Series(curve, index=cal[v.FIRST_DAY:])
    ye = c.groupby(c.index.year).last()
    span = (c.index[-1] - c.index[0]).days / 365.25
    return dict(curve=c if return_curve else None,
                total=(c.iloc[-1] / start - 1) * 100, per_year=((c.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, avg_n=float(np.mean(counts)),
                min_n=int(np.min(counts)), max_n=int(np.max(counts)),
                max_w=float(np.max(maxw)) * 100, avg_maxw=float(np.mean(maxw)) * 100,
                years={y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index})


def _job(job):
    mkt, runs = job
    ms._init(mkt)
    cal, S, r20 = ms._G["d"]
    F, live_d = ms._G["F"], ms._G["live"]
    A = arrays(S)
    live = np.column_stack([live_d[t] for t in A[0]])
    us_like = mkt in w.US_LIKE
    spread = 0.02 if us_like else 0.0
    slip = ss.SLIP if us_like else w.WORLD_SLIP
    ss.SPREAD = spread
    out = {"bh": w.buy_hold(cal, S)}
    out["bh"]["learn"], out["bh"]["test"] = w.halves(mkt, out["bh"]["years"])
    # check the fast simulator against momentum_study.simulate
    out["check"] = {}
    for name, kw in VERS.items():
        ref = ms.simulate(cal, S, r20, F, base="mom", slip=slip, live=live_d, **kw)["total"]
        out["check"][name] = (fast(cal, A, live, F["nerv"], slip=slip, spread=spread, **kw)["total"], ref)
    rng = np.random.default_rng(mw.ORDER.index(mkt))
    for name, kw in VERS.items():
        base = dict(cal=cal, A=A, live=live, nerv=F["nerv"], slip=slip, spread=spread, **kw)
        res = {"Plain": fast(**base),
               "Trend (index < 200d → cash)": fast(**base, rule="trend"),
               "Positive only": fast(**base, rule="positive"),
               "Plain, full monthly rebalance": fast(**base, mode="rebal"),
               "Volatility target 20% (full rebalance)": fast(**base, mode="rebal", rule="vol")}
        for r in res.values():
            r["learn"], r["test"] = w.halves(mkt, r["years"])
        rand = np.array([fast(**base, rng=rng)["total"] for _ in range(runs)])
        out[name] = dict(res=res, rand=rand)
    return mkt, out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    R = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for mkt, out in ex.map(_job, [(m, a.runs) for m in mw.ORDER]):
            R[mkt] = out
            print(mkt, {k: f"fast {x:+.0f}% / full {y:+.0f}%" for k, (x, y) in out["check"].items()}, flush=True)
    L = ["# Momentum checks: luck and drop control (six data sets)", "",
         f"Versions as `reports/momentum_world.md`. Fast month-by-month simulator; its plain runs vs the full "
         f"simulator: " + "; ".join(f"{mw.SHORT[m]} " + ", ".join(f"{x:+.0f}% vs {y:+.0f}%" for x, y in R[m]["check"].values())
                                     for m in mw.ORDER) + ".", "",
         f"## 1. Better than random picks? ({a.runs} runs each)", "",
         "Random = the same number of random stocks (that traded) on the same re-pick days, same rules and costs.", "",
         "| Data set | Buy and hold | " + " | ".join(f"{n} | random median | beats" for n in VERS) + " |",
         "|---|---|" + "---|---|---|" * len(VERS)]
    for m in mw.ORDER:
        cells = []
        for n in VERS:
            x = R[m][n]
            real = x["res"]["Plain"]["total"]
            cells.append(f"{real:+.0f}% | {np.median(x['rand']):+.0f}% | {(x['rand'] < real).mean() * 100:.0f}%")
        L.append(f"| {mw.SHORT[m]} | {R[m]['bh']['total']:+.0f}% | " + " | ".join(cells) + " |")
    for n in VERS:
        rules = list(R[mw.ORDER[0]][n]["res"])
        L += ["", f"## 2. Drop control — {n}", "", "Total gain / worst drop. Bold = beats buy & hold.", "",
              "| Rule | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " | Beats buy & hold |",
              "|---|" + "---|" * (len(mw.ORDER) + 1)]
        L.append("| Buy and hold | " + " | ".join(f"{R[m]['bh']['total']:+.0f}% / {R[m]['bh']['drop']:.0f}%"
                                                  for m in mw.ORDER) + " | — |")
        for rule in rules:
            cells, wins = [], 0
            for m in mw.ORDER:
                r = R[m][n]["res"][rule]
                win = r["total"] > R[m]["bh"]["total"]
                wins += win
                t = f"{r['total']:+.0f}%"
                cells.append(f"{'**' + t + '**' if win else t} / {r['drop']:.0f}%")
            L.append(f"| {rule} | " + " | ".join(cells) + f" | {wins} of 6 |")
        L += ["", f"Both halves ({'2019–23 / 2024–26; 2010–14 / 2015–18'}):", "",
              "| Rule | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |", "|---|" + "---|" * len(mw.ORDER)]
        L.append("| Buy and hold | " + " | ".join(f"{R[m]['bh']['learn']:+.0f}% / {R[m]['bh']['test']:+.0f}%"
                                                  for m in mw.ORDER) + " |")
        for rule in rules:
            L.append(f"| {rule} | " + " | ".join(f"{R[m][n]['res'][rule]['learn']:+.0f}% / "
                                                 f"{R[m][n]['res'][rule]['test']:+.0f}%" for m in mw.ORDER) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
