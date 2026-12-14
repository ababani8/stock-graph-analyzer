"""Why does the rebound work on the S&P 500 in 2019-26 and not elsewhere? (after world_study)

1. Year by year: Rebound Select 50 vs buy & hold in every market.
2. The plain rebound signal's edge (average trade of the 10-slot Rebound) per year and market.
3. S&P 500 2019-26: profit by GICS sector, and the plain signal's edge per sector in the three
   US sets (2019 large caps, 2018 mid caps, 2010 large caps).
4. S&P 500 2019-26: the top 10 trades, and Select 50 rerun without its 10 best stocks, without
   Information Technology, without buys in 2020, and without both.
Same rules and costs as world_study. Usage: python -m scripts.us_gap_study -> reports/us_gap_study.md
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import sma_study as sm
from scripts import swap_study as ss
from scripts import world_fetch as wf
from scripts import world_study as w

REPORT = w.v.ROOT / "reports" / "us_gap_study.md"
ORDER = ("us", "sp400", "sp2010", "ta", "kospi", "europe")
SHORT = {"us": "S&P 500 2019–26", "sp400": "US mid caps 2019–26", "sp2010": "S&P 500 2010–18",
         "ta": "Tel Aviv", "kospi": "Seoul", "europe": "Europe"}


def _costs(mkt):
    ss.SPREAD = 0.02 if mkt in w.US_LIKE else 0.0
    return ss.SLIP if mkt in w.US_LIKE else w.WORLD_SLIP


def _sel50(cal, S, r20, slip, trades=None):
    return sm.simulate(cal, S, r20, 200, 200, 0.20, conc=0.5, slip=slip, trades=trades)


def _frame(T, sec=None):
    d = pd.DataFrame(T)
    d["ret"] = d.got / d.cost - 1
    d["pnl"] = d.got - d.cost
    d["year"] = pd.DatetimeIndex(d.sell).year
    if sec is not None:
        d["sector"] = d.tk.str.replace(".", "-", regex=False).map(sec).fillna("Unknown")
    return d


def _run(mkt):
    cal, S, r20 = w.load(mkt)
    sm.prepare(S)
    slip = _costs(mkt)
    sec = wf.sectors(mkt) if mkt in w.US_LIKE else None
    out = dict(bh=w.buy_hold(cal, S)["years"])
    T = []
    out["sel"] = _sel50(cal, S, r20, slip, T)
    out["sel_tr"] = _frame(T, sec)
    T = []
    out["reb"] = sm.simulate(cal, S, r20, 200, 200, 0.0, conc=None, slip=slip, graded=False, trades=T)
    out["reb_tr"] = _frame(T, sec)
    if mkt == "us":
        d = out["sel_tr"]
        top = d.groupby("tk").pnl.sum().sort_values(ascending=False).index[:10].tolist()
        tech = {t for t in S if sec.get(t.replace(".", "-")) == "Information Technology"}
        y2020 = np.asarray(cal.year == 2020)

        def drop(tks=(), no2020=False):
            S2 = {}
            for t, s in S.items():
                if t in tks:
                    continue
                s2 = dict(s)
                if no2020:
                    s2["bounce"] = s["bounce"] & ~y2020
                S2[t] = s2
            return _sel50(cal, S2, r20, slip)
        out["cuts"] = {"Without its 10 best stocks (" + ", ".join(top) + ")": drop(top),
                       "Without Information Technology": drop(tech),
                       "No buys in 2020": drop(no2020=True),
                       "No buys in 2020 and no Information Technology": drop(tech, no2020=True)}
    return mkt, out


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.0f}%"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with ProcessPoolExecutor(3) as ex:
        R = dict(ex.map(_run, ORDER))
    L = ["# Where does the S&P 500 rebound profit come from?", "",
         "Rebound Select 50 and the plain Rebound, rules and costs unchanged (see `reports/world_study.md`).", ""]

    # 1. year by year
    L += ["## 1. Year by year: Select 50 / buy & hold", ""]
    for grp in (("us", "sp400", "ta", "kospi", "europe"), ("sp2010",)):
        years = sorted({y for m in grp for y in R[m]["sel"]["years"] if R[m]["sel"]["years"]})
        years = [y for y in years if not (grp == ("sp2010",) and y == 2019)]
        L += ["| Year | " + " | ".join(SHORT[m] for m in grp) + " |", "|---|" + "---|" * len(grp)]
        for y in years:
            cells = []
            for m in grp:
                a, b = R[m]["sel"]["years"].get(y), R[m]["bh"].get(y)
                cells.append("—" if a is None else f"{pct(a)} / {pct(b)}")
            L.append(f"| {y} | " + " | ".join(cells) + " |")
        L.append("")

    # 2. signal edge per year
    L += ["## 2. The plain rebound signal: average trade by year (10-slot Rebound, after costs)", "",
          "| Year | " + " | ".join(SHORT[m] for m in ORDER) + " |", "|---|" + "---|" * len(ORDER)]
    ys = sorted({y for m in ORDER for y in R[m]["reb_tr"].year.unique()})
    for y in ys:
        cells = []
        for m in ORDER:
            g = R[m]["reb_tr"][R[m]["reb_tr"].year == y]
            cells.append(f"{g.ret.mean() * 100:+.2f}% ({len(g)})" if len(g) >= 5 else "—")
        L.append(f"| {y} | " + " | ".join(cells) + " |")
    L.append("| All | " + " | ".join(f"{R[m]['reb_tr'].ret.mean() * 100:+.2f}% ({len(R[m]['reb_tr'])})"
                                     for m in ORDER) + " |")
    L += ["", "(number of trades in brackets)", ""]

    # 3. sectors
    d = R["us"]["sel_tr"]
    tot = d.pnl.sum()
    g = d.groupby("sector").agg(trades=("ret", "size"), avg=("ret", "mean"), win=("ret", lambda x: (x > 0).mean()),
                                pnl=("pnl", "sum")).sort_values("pnl", ascending=False)
    L += ["## 3. S&P 500 2019–26, Select 50 profit by sector", "",
          "| Sector | Trades | Avg trade | Win rate | Share of the dollar profit |", "|---|---|---|---|---|"]
    for s, r in g.iterrows():
        L.append(f"| {s} | {int(r.trades)} | {r.avg * 100:+.1f}% | {r.win * 100:.0f}% | {r.pnl / tot * 100:+.0f}% |")
    L += ["", "The plain signal's average trade by sector, in the three US sets:", "",
          "| Sector | S&P 500 2019–26 | US mid caps 2019–26 | S&P 500 2010–18 |", "|---|---|---|---|"]
    secs = sorted(set(R["us"]["reb_tr"].sector) | set(R["sp400"]["reb_tr"].sector))
    for s in secs:
        cells = []
        for m in ("us", "sp400", "sp2010"):
            x = R[m]["reb_tr"][R[m]["reb_tr"].sector == s]
            cells.append(f"{x.ret.mean() * 100:+.2f}% ({len(x)})" if len(x) >= 10 else "—")
        if any(c != "—" for c in cells):
            L.append(f"| {s} | " + " | ".join(cells) + " |")
    L += ["", "Unknown = a 2010 ticker with no sector in the 2010 Wikipedia list.", ""]

    # 4. concentration and cuts
    top = d.sort_values("pnl", ascending=False).head(10)
    L += ["## 4. S&P 500 2019–26: the 10 most profitable trades", "",
          "| Stock | Sector | Bought | Sold | Trade | Share of the dollar profit |", "|---|---|---|---|---|---|"]
    for _, r in top.iterrows():
        L.append(f"| {r.tk} | {r.sector} | {r.buy.date()} | {r.sell.date()} | {r.ret * 100:+.0f}% "
                 f"| {r.pnl / tot * 100:.0f}% |")
    L += ["", f"Together: {top.pnl.sum() / tot * 100:.0f}% of the dollar profit, from {len(top)} of {len(d)} trades "
          "(late trades weigh more in dollars because the account has grown by then).", "",
          "Select 50 rerun with parts removed:", "",
          "| Run | Total | 2019–23 | 2024–26 | Worst drop | Trades |", "|---|---|---|---|---|---|"]
    base = R["us"]["sel"]
    L.append(f"| All (today's rule) | {pct(base['total'])} | {pct(base['learn'])} | {pct(base['test'])} "
             f"| {base['drop']:.0f}% | {base['trades']} |")
    for name, r in R["us"]["cuts"].items():
        L.append(f"| {name} | {pct(r['total'])} | {pct(r['learn'])} | {pct(r['test'])} | {r['drop']:.0f}% "
                 f"| {r['trades']} |")
    L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
