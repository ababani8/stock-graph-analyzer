"""The short-term combination (scripts/swing_combo.py) on the six daily data sets (2026-11-23).

Daily bars only, so decisions use the final close instead of the 15:50 price (a small optimism; the
5-minute US result is in reports/swing_combo.md). Each market from its 201st day; part 1 / part 2 split as in
world_study (2023, or 2014 for the 2010-18 set). The priority order is fixed from the US learn years
(d7 > grail > dip > rev) - not re-fitted per market. Random = 10 runs of the 20-slot combo with random
stocks on the same days (same counts per idea). Costs 0.03% and 0.10% (US) / 0.11% (others) per side.
Tel Aviv has no sector data (all 'Unknown'), so its 'rev' is a plain weekly reversal.

Usage: python -m scripts.swing_combo_world -> reports/swing_combo_world.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scripts import swing_combo as sc
from scripts import swing_lab as sl
from scripts import swing_refine as sr
from scripts import world_study as w

REPORT = sc.REPORT.with_name("swing_combo_world.md")
PRIO = ["d7", "grail", "dip", "rev"]


def parts(c, start, cut):
    a = c[c.index >= start]
    a = a / a.iloc[0]
    p1 = a[a.index.year <= cut]
    return (p1.iloc[-1] - 1) * 100, (a.iloc[-1] / p1.iloc[-1] - 1) * 100


def rand_ideas(I, ok, rng):
    R = {}
    for n, x in I.items():
        cnt = x["sig"].sum(1)
        rnd = np.where(ok, rng.random(ok.shape), -1)
        order = np.argsort(-rnd, 1)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(ok.shape[1])[None].repeat(ok.shape[0], 0), 1)
        R[n] = dict(x, sig=(rank < cnt[:, None]) & ok, score=rnd)
    return R


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    L = ["# Short-term combination on six markets", "",
         "Ideas: dip (momentum close dip), d7 (Double 7s), grail (Holy Grail), rev (sector weekly reversal). "
         "Priority fixed from the US learn years: d7 > grail > dip > rev. Daily data: decisions on the final close. "
         "Random = share of 10 random-stock runs of the 20-slot combo beaten (median in brackets). "
         "Script `scripts/swing_combo_world.py`.", ""]
    for cost_name in ("0.03%", "full"):
        L += [f"## Cost {cost_name if cost_name != 'full' else '0.10% (US) / 0.11% (others)'} per side", "",
              "| Market | Version | Total | A year | Worst drop | Sharpe | Part 1 | Part 2 | Invested | Random |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for mkt, title in w.MARKETS.items():
            cal, S, _ = w.load(mkt)
            D = {x: pd.DataFrame({t: s[x] for t, s in S.items()}, index=cal) for x in "ohlc"}
            D = {x: v.where(D["c"] > 0) for x, v in D.items()}
            D["c50"], D["h50"], D["l50"] = D["c"], D["h"], D["l"]
            sec = pd.read_csv(sc.fx.ROOT / "data" / "world" / mkt / "sectors.csv")
            sec = sec.set_index(sec.columns[0])["sector"]
            sl.COST = 0.0003 if cost_name == "0.03%" else (0.0010 if mkt in w.US_LIKE else 0.0011)
            sr.COST = sl.COST
            start, cut = cal[200], w.SPLIT.get(mkt, 2023)
            sc.START = sl.START = start
            sc.MIN_PX = 0
            I = sc.ideas(D, sec)
            names = list(I)

            def row(name, cv, inv=None, rnd=""):
                s = sl.stats(cv, [], start)
                p1, p2 = parts(cv, start, cut)
                iv = f"{inv[inv.index >= start].mean() * 100:.0f}%" if inv is not None else ""
                L.append(f"| {title.split(' (')[0]} | {name} | {s['total']:+.0f}% | {s['cagr']:+.1f}% | {s['drop']:.0f}% | "
                         f"{s['sharpe']:.2f} | {p1:+.0f}% | {p2:+.0f}% | {iv} | {rnd} |")
                print(cost_name, L[-1], flush=True)
                return s

            alone = {}
            for n in names:
                cv, _, inv = sc.engine(D, I, [n])
                alone[n] = cv
                row(f"{n} alone", cv, inv)
            row("split 4 ways", sc.split(list(alone.values())))
            cv, _, inv = sc.engine(D, I, names, 10, "agree", PRIO)
            row("shared 10 slots, agreement first", cv, inv)
            cv, _, inv = sc.engine(D, I, names, 20, "priority", PRIO)
            s = sl.stats(cv, [], start)
            ok = (D["c"].notna() & (D["c"].shift(1) > 0)).to_numpy()
            rng = np.random.default_rng(1)
            tots = [sl.stats(sc.engine(D, rand_ideas(I, ok, rng), names, 20, "priority", PRIO)[0], [], start)["total"]
                    for _ in range(10)]
            row("**shared 20 slots of 5%**", cv, inv, f"{np.mean(np.array(tots) < s['total']) * 100:.0f}% ({np.median(tots):+.0f}%)")
            C = D["c"]
            row("*Momentum 10, monthly*", sr.momentum_monthly(C, C.shift(1) / C.shift(190) - 1))
            row("*Equal-weight buy & hold*", (C.pct_change(fill_method=None).mean(axis=1).fillna(0) + 1).cumprod())
        L.append("")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
