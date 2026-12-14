"""Two checks on the six data sets (after world_study), rules and costs unchanged.

1. Luck: Rebound and Rebound Select 50 against 200 random runs each. A random run buys random
   stocks (any stock that traded that day) with the same stops, exits, sizing and costs:
   * "same days": on every day the bot had k signals, k random stocks instead (tests stock choice);
   * "random days": the same signal counts moved to random days, random stocks (tests timing too).
   Reported: where the bot ranks among the random runs (share of random runs it beats).
2. Nervous markets: every rebound signal traded on its own (no cash limit), its result split by
   two fixed definitions of a nervous market at the signal close, chosen before looking:
   * the local index below its 200-day average;
   * the index's 20-day volatility above its median of the past year.
   Then both bots trade only on nervous days (each definition) as an account test.

Usage: python -m scripts.luck_regime_study -> reports/luck_regime_study.md
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import sma_study as sm
from scripts import swap_study as ss
from scripts import verify_independent as v
from scripts import world_fetch as wf
from scripts import world_study as w

REPORT = v.ROOT / "reports" / "luck_regime_study.md"
ORDER = ("us", "sp400", "sp2010", "ta", "kospi", "europe")
SHORT = {"us": "S&P 500 2019–26", "sp400": "US mid caps 2019–26", "sp2010": "S&P 500 2010–18",
         "ta": "Tel Aviv", "kospi": "Seoul", "europe": "Europe"}
RUNS = 200


def index_close(mkt, cal):
    folder = v.HIST if mkt == "us" else wf.OUT / mkt / "history"
    x = pd.read_csv(folder / f"{wf.INDEX.get(mkt, 'SPY')}_daily.csv", index_col=0, parse_dates=True)["close"]
    return x.reindex(cal).ffill() if mkt not in w.US_LIKE else x.reindex(cal)


def nervous(mkt, cal):
    x = index_close(mkt, cal)
    below = (x < x.rolling(200).mean()).to_numpy(bool)
    vol = x.pct_change().rolling(20).std()
    high = (vol > vol.rolling(252).median()).to_numpy(bool)
    return {"index below its 200d avg": below, "volatility above its 1-year median": high}


def run(cal, S, r20, bot, slip, masks=None):
    """bot: 'reb' | 'sel'. masks: optional {tk: bool array} that replaces the signal (random runs)."""
    if masks is not None:
        S = {tk: dict(s, bounce=masks[tk], sma={**s["sma"], 0: np.full(len(cal), np.inf)}) for tk, s in S.items()}
        return sm.simulate(cal, S, r20, 0, 200, 0.0, conc=0.5 if bot == "sel" else None, slip=slip, graded=False)
    if bot == "sel":
        return sm.simulate(cal, S, r20, 200, 200, 0.20, conc=0.5, slip=slip)
    return sm.simulate(cal, S, r20, 200, 200, 0.0, conc=None, slip=slip, graded=False)


def signals(S, r20):
    with np.errstate(invalid="ignore"):
        B = {tk: s["bounce"] & (s["c"] < s["sma"][200]) for tk, s in S.items()}
        G = {tk: B[tk] & (s["c"] / s["sma"][200] - 1 <= -0.20) & (s["volr"] <= 1.0) & (r20 < 0.0785)
             for tk, s in S.items()}
    return B, G


def random_masks(rng, counts, traded, tks, days):
    """counts[i] random stocks on day days[i] (only stocks that traded that day)."""
    T = traded.shape[0]
    M = np.zeros((T, len(tks)), bool)
    for d, k in zip(days, counts):
        ok = np.flatnonzero(traded[d])
        if len(ok):
            M[d, rng.choice(ok, size=min(k, len(ok)), replace=False)] = True
    return {tk: M[:, j] for j, tk in enumerate(tks)}


def single_trades(cal, S, sig, slip):
    """Every signal traded alone: buy next open, stop open - 2 ATR, trail 3 ATR, 20 days (as sm.simulate)."""
    out = []
    last = len(cal) - 1
    for tk, s in S.items():
        o, l, c, atr = s["o"], s["l"], s["c"], s["atr"]
        for t in np.flatnonzero(sig[tk]):
            if t < v.FIRST_DAY or t >= last:
                continue
            b = t + 1
            stop, hi, px = o[b] - 2 * atr[t], o[b], None
            for j in range(b, last + 1):
                if l[j] <= stop:
                    px = min(o[j], stop)
                    break
                hi = max(hi, c[j])
                stop = max(stop, hi - 3 * atr[j])
                if j - b >= 20:
                    px = c[j]
                    break
            if px is None:
                px = c[last]
            out.append((t, (px * (1 - slip) - ss.SPREAD) / (o[b] * (1 + slip)) - 1))
    return out


def _job(mkt):
    cal, S, r20 = w.load(mkt)
    sm.prepare(S)
    us_like = mkt in w.US_LIKE
    ss.SPREAD = 0.02 if us_like else 0.0
    slip = ss.SLIP if us_like else w.WORLD_SLIP
    tks = list(S)
    C = np.column_stack([S[t]["c"] for t in tks])
    H = np.column_stack([S[t]["h"] for t in tks])
    L = np.column_stack([S[t]["l"] for t in tks])
    traded = (H != L) | (C != np.vstack([C[:1], C[:-1]]))
    B, G = signals(S, r20)
    rng = np.random.default_rng(ORDER.index(mkt))
    res = {"bh": w.buy_hold(cal, S)["total"]}
    window = np.arange(v.FIRST_DAY, len(cal) - 1)
    for bot, sig in (("reb", B), ("sel", G)):
        counts = np.column_stack([sig[t] for t in tks]).sum(axis=1)
        k = counts[window]
        real = run(cal, S, r20, bot, slip)["total"]
        same, rand = [], []
        for _ in range(RUNS):
            same.append(run(cal, S, r20, bot, slip, random_masks(rng, k[k > 0], traded, tks, window[k > 0]))["total"])
            perm = rng.permutation(k)
            rand.append(run(cal, S, r20, bot, slip, random_masks(rng, perm[perm > 0], traded, tks,
                                                                 window[perm > 0]))["total"])
        res[bot] = dict(real=real, same=np.array(same), rand=np.array(rand))
    # nervous markets
    nv = nervous(mkt, cal)
    res["single"] = {}
    for name, sig in (("all", B), ("grade 3", G)):
        tr = single_trades(cal, S, sig, slip)
        t_idx = np.array([t for t, _ in tr], int)
        r = np.array([x for _, x in tr])
        res["single"][name] = {reg: (r[m[t_idx]].mean() * 100 if m[t_idx].sum() else np.nan, int(m[t_idx].sum()),
                                     r[~m[t_idx]].mean() * 100 if (~m[t_idx]).sum() else np.nan,
                                     int((~m[t_idx]).sum())) for reg, m in nv.items()}
    res["acct"] = {}
    for reg, m in nv.items():
        S2 = {tk: dict(s, bounce=s["bounce"] & m) for tk, s in S.items()}
        res["acct"][reg] = {bot: run(cal, S2, r20, bot, slip)["total"] for bot in ("reb", "sel")}
    return mkt, res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with ProcessPoolExecutor(3) as ex:
        R = dict(ex.map(_job, ORDER))
    names = {"reb": "Rebound", "sel": "Rebound Select 50"}
    L = ["# Luck and nervous-market checks on the six data sets", "",
         f"Rules and costs as `reports/world_study.md`. {RUNS} random runs per bot and market.", "",
         "## 1. Better than random buying?", "",
         "Beats = share of the random runs the bot did better than (95%+ = unlikely to be luck). "
         "Median = the middle random run.", ""]
    for bot in ("reb", "sel"):
        L += [f"### {names[bot]}", "",
              "| Data set | Bot | Random, same days: median | Beats | Random days: median | Beats | Buy and hold |",
              "|---|---|---|---|---|---|---|"]
        for m in ORDER:
            x = R[m][bot]
            L.append(f"| {SHORT[m]} | {x['real']:+.0f}% | {np.median(x['same']):+.0f}% | "
                     f"{(x['same'] < x['real']).mean() * 100:.0f}% | {np.median(x['rand']):+.0f}% | "
                     f"{(x['rand'] < x['real']).mean() * 100:.0f}% | {R[m]['bh']:+.0f}% |")
        L.append("")
    L += ["## 2. Do rebounds pay more in nervous markets?", "",
          "Every signal traded alone, after costs: average trade in a nervous market vs a calm one "
          "(number of signals in brackets).", ""]
    for reg in ("index below its 200d avg", "volatility above its 1-year median"):
        L += [f"### Nervous = {reg}", "", "| Data set | All signals: nervous | calm | Grade 3: nervous | calm |",
              "|---|---|---|---|---|"]
        for m in ORDER:
            a, g = R[m]["single"]["all"][reg], R[m]["single"]["grade 3"][reg]
            f = lambda x, n: "—" if n == 0 else f"{x:+.2f}% ({n})"
            L.append(f"| {SHORT[m]} | {f(a[0], a[1])} | {f(a[2], a[3])} | {f(g[0], g[1])} | {f(g[2], g[3])} |")
        L.append("")
    L += ["### Account test: trade only in nervous markets", "",
          "| Data set | Buy and hold | Rebound | only below 200d | only high volatility | Select 50 "
          "| only below 200d | only high volatility |", "|---|---|---|---|---|---|---|---|"]
    for m in ORDER:
        a = R[m]["acct"]
        b1, b2 = a["index below its 200d avg"], a["volatility above its 1-year median"]
        L.append(f"| {SHORT[m]} | {R[m]['bh']:+.0f}% | {R[m]['reb']['real']:+.0f}% | {b1['reb']:+.0f}% "
                 f"| {b2['reb']:+.0f}% | {R[m]['sel']['real']:+.0f}% | {b1['sel']:+.0f}% | {b2['sel']:+.0f}% |")
    L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
