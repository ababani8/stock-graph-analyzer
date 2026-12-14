"""Out-of-sample test: the rebound bots, rules unchanged, on Tel Aviv, Seoul, Europe, US mid caps
(S&P 400, 2018 list) and the US before our data (S&P 500 2010 list, trading 2010-2018).

Nothing is re-tuned: same signal, grade 3 (20% under the 200-day average, volume <= its 20-day
average, the local index up < 7.85% in 20 days), same stops, 20-day hold, same sizing.
Data: scripts/world_fetch (stock lists from 2017-19, Yahoo prices). Trading calendar = days on which
at least half the stocks traded; the market filter uses the local index (TA-125, KOSPI, STOXX 600).
Costs: 0.11% per side (the US 0.1% plus about what the $0.02/share fee costs there). "With local
taxes" adds the transaction taxes: Korea 0.20% on sells, UK 0.5% stamp duty on buys, France 0.3%,
Spain 0.2%, Italy 0.1% on buys, Switzerland 0.075% and Belgium 0.35% per side.
Prices stay in each stock's own currency (as if currency-hedged).

Usage: python -m scripts.world_study [--workers 3] -> reports/world_study.md
"""
from __future__ import annotations

import argparse
import collections
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import sma_study as sm
from scripts import swap_study as ss
from scripts import verify_independent as v
from scripts import world_fetch as wf

REPORT = v.ROOT / "reports" / "world_study.md"
MARKETS = {"us": "United States (S&P 500, 2019 list)", "ta": "Tel Aviv (TA-125, July 2019 list)",
           "kospi": "Seoul (110 largest KOSPI 200, 2017 list)",
           "europe": "Europe (DAX, CAC 40, FTSE 100, AEX, IBEX 35, FTSE MIB, SMI, 2018 lists)",
           "sp400": "US mid caps (S&P 400, Dec 2018 list)",
           "sp2010": "US before our data (S&P 500, Jan 2010 list, trading 2010–2018)"}
US_LIKE = {"us", "sp400", "sp2010"}                          # US costs: 0.1% per side + $0.02/share
SPLIT = {"sp2010": 2014}                                    # first part ends here; others 2023
# broken Yahoo data: unit changes / unadjusted splits or break-ups (like BBT/IR/AIV in the US)
EXCLUDE = {"ta": {"ISRA.TA", "RATI.TA"}, "kospi": set(),
           "europe": {"LIN.DE", "ATO.PA", "DIA.MC", "VIV.PA", "SPM.MI"}, "sp400": set(),
           "sp2010": {"KDP", "WY"}}                         # merger payout / special dividend shown as a crash
WORLD_SLIP = 0.0011
TAX_BY_SUFFIX = {".KS": (0.0, 0.0020), ".L": (0.005, 0.0), ".PA": (0.003, 0.0), ".MC": (0.002, 0.0),
                 ".MI": (0.001, 0.0), ".SW": (0.00075, 0.00075), ".BR": (0.0035, 0.0035)}
BOTS = ("Rebound", "Rebound Select", "Rebound Select 50", "Rebound Select 100", "Rebound Select 50 75d",
        "Rebound Select 50 Swap")
TAXED = ("Rebound", "Rebound Select 50")
_G = {}


def calendar(mkt: str, names: list[str]) -> pd.DatetimeIndex:
    hist = wf.OUT / mkt / "history"
    cnt, n = collections.Counter(), 0
    for t in names:
        p = hist / f"{t}_daily.csv"
        if p.exists():
            cnt.update(pd.read_csv(p, index_col=0, parse_dates=True).index)
            n += 1
    s = pd.Series(cnt).sort_index()
    return pd.DatetimeIndex(s[s >= n * 0.5].index)


def load(mkt: str):
    if mkt == "us":
        return v.load(ss.EXCLUDE)
    names = [t for t in wf.universe(mkt) if t not in EXCLUDE[mkt]]
    return v.load(set(), hist=wf.OUT / mkt / "history", divs=wf.OUT / mkt / "dividends", names=names,
                  index=wf.INDEX[mkt], cal=None if mkt in US_LIKE else calendar(mkt, names))


def buy_hold(cal, S):
    i0 = v.FIRST_DAY
    curve = np.zeros(len(cal) - i0)
    for s in S.values():
        c, d = s["c"][i0:], s["div"][i0:]
        sh = np.cumprod(1 + np.r_[0, d[1:] / c[1:]])          # dividends reinvested at the close
        curve += 1000 * sh * c / c[0]
    x = pd.Series(curve, index=cal[i0:])
    ye = x.groupby(x.index.year).last()
    start = 1000 * len(S)
    span = (x.index[-1] - x.index[0]).days / 365.25
    return dict(total=(x.iloc[-1] / start - 1) * 100, per_year=((x.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(x / x.cummax() - 1).min() * 100, trades=0, avg=float("nan"), win=float("nan"),
                years={y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index})


def halves(mkt: str, years: dict) -> tuple[float, float]:
    cut = SPLIT.get(mkt, 2023)
    g = lambda ys: (np.prod([1 + years[y] / 100 for y in ys]) - 1) * 100
    return g([y for y in years if y <= cut]), g([y for y in years if y > cut])


def labels(mkt: str) -> tuple[str, str]:
    return ("2010–14", "2015–18") if mkt == "sp2010" else ("2019–23", "2024–26")


def _init():
    for m in MARKETS:
        cal, S, r20 = load(m)
        sm.prepare(S)
        _G[m] = (cal, S, r20)


def _run(job):
    mkt, bot, taxed = job
    cal, S, r20 = _G[mkt]
    world = mkt not in US_LIKE
    ss.SPREAD = 0.0 if world else 0.02
    slip = WORLD_SLIP if world else ss.SLIP
    tax = {tk: TAX_BY_SUFFIX.get("." + tk.rsplit(".", 1)[-1], (0, 0)) for tk in S} if taxed else None
    if bot == "Buy and hold":
        r = buy_hold(cal, S)
    elif bot == "Rebound":
        r = sm.simulate(cal, S, r20, 200, 200, 0.0, conc=None, slip=slip, graded=False, tax=tax)
    elif bot == "Rebound Select 50 75d":
        r = sm.simulate(cal, S, r20, 75, 200, 0.20, conc=0.5, slip=slip, tax=tax)
    elif bot == "Rebound Select 50 Swap":
        r = ss.simulate(cal, S, r20, 0.5, "deep", "score_loser", slip=slip)
    else:
        conc = {"Rebound Select": 1 / 3, "Rebound Select 50": 0.5, "Rebound Select 100": 1.0}[bot]
        r = sm.simulate(cal, S, r20, 200, 200, 0.20, conc=conc, slip=slip, tax=tax)
    r["stocks"], r["span"] = len(S), (cal[-1] - cal[v.FIRST_DAY]).days / 365.25
    r["learn"], r["test"] = halves(mkt, r["years"])
    return job, r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = [(m, b, False) for m in MARKETS for b in ("Buy and hold",) + BOTS]
    jobs += [(m, b, True) for m in MARKETS if m not in US_LIKE for b in TAXED]
    res = {}
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for job, r in ex.map(_run, jobs):
            res[job] = r
            print(job, f"total {r['total']:+.0f}% drop {r['drop']:.0f}% learn {r['learn']:+.0f}% "
                       f"test {r['test']:+.0f}% trades {r['trades']}", flush=True)
    L = ["# The rebound bots on other markets (rules unchanged)", "",
         "Same rules as the US, nothing re-tuned. Stock lists from before the test (2017–19); Yahoo daily "
         "prices; trading from Jan 2019 to Oct 2026 (the 2010 list: Jan 2010 to Dec 2018). Costs 0.11% per "
         "side abroad, the US model (0.1% + $0.02/share) for US lists; \"+ local taxes\" adds each country's "
         "transaction tax. Returns in each stock's own currency. Parts: 2019–23 / 2024–26 (2010–14 / 2015–18).", "",
         "## Rebound Select 50 (main) in every market", "",
         "| Market | Stocks | Select 50 | Per year | Worst drop | 1st part | 2nd part | Trades | Win rate "
         "| Buy and hold | + local taxes |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, title in MARKETS.items():
        r, bh = res[(m, "Rebound Select 50", False)], res[(m, "Buy and hold", False)]
        t = res.get((m, "Rebound Select 50", True))
        L.append(f"| {title} | {r['stocks']} | {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% "
                 f"| {r['learn']:+.0f}% | {r['test']:+.0f}% | {r['trades']} | {r['win']:.0f}% | {bh['total']:+.0f}% "
                 f"| {'—' if t is None else format(t['total'], '+.0f') + '%'} |")
    for m, title in MARKETS.items():
        a1, a2 = labels(m)
        L += ["", f"## {title}", "", f"| Strategy | Total | Per year | Worst drop | {a1} | {a2} | Trades "
              "| Avg trade | Win rate |", "|---|---|---|---|---|---|---|---|---|"]
        for b in ("Buy and hold",) + BOTS:
            for taxed in (False, True):
                r = res.get((m, b, taxed))
                if r is None:
                    continue
                name = b + (" + local taxes" if taxed else "")
                avg = "—" if b == "Buy and hold" or np.isnan(r.get("avg", np.nan)) else f"{r['avg']:+.2f}%"
                win = "—" if b == "Buy and hold" or np.isnan(r.get("win", np.nan)) else f"{r['win']:.0f}%"
                L.append(f"| {name} | {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% "
                         f"| {r['learn']:+.0f}% | {r['test']:+.0f}% | {r['trades'] or '—'} | {avg} | {win} |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
