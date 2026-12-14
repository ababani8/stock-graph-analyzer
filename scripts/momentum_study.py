"""New ideas after the six-market test (2026-11-03): stay invested, use effects known worldwide.

1. Momentum: hold the top N stocks by the 12-month return skipping the last month (close 21 days
   ago / close 252 days ago), re-picked at the last close of each month, traded at the next open.
   Stocks that stay in the top N are kept as they are (no trimming); leavers are sold and the cash
   is split over the newcomers.
2. Index fund + rebounds: the account sits in the index fund (SPY here); when the index closed below
   its 200-day average, rebound signals are bought, paid for by selling fund shares; sale proceeds
   go back into the fund at the next open.
3. Momentum + rebounds: the same, with the momentum basket instead of the fund (sold pro rata).

Rebound rules, stops and costs are the ones in scripts/sma_study (0.1% per side + $0.02/share on
sells); the fund costs 0.02% per side. With base='cash' and when='always' this reproduces
sma_study.simulate exactly (checked in main).

Usage: python -m scripts.momentum_study [--workers 3] -> reports/momentum_study.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import sma_study as sm
from scripts import swap_study as ss
from scripts import verify_independent as v
from scripts import world_fetch as wf
from scripts import world_study as w

REPORT = v.ROOT / "reports" / "momentum_study.md"
FUND_SLIP = 0.0002
_G = {}


def fund_asset(mkt, cal):
    """The index as a buyable fund: open, close, dividends (where saved), on the market calendar."""
    if mkt == "us":
        folder, divs, tk = v.HIST, v.DIVS, "SPY"
    else:
        folder, divs, tk = wf.OUT / mkt / "history", wf.OUT / mkt / "dividends", wf.INDEX[mkt]
    d = pd.read_csv(folder / f"{tk}_daily.csv", index_col=0, parse_dates=True).reindex(cal).ffill()
    div = np.zeros(len(cal))
    if (divs / f"{tk}.csv").exists():
        dv = pd.read_csv(divs / f"{tk}.csv", index_col=0, parse_dates=True)["dividend"]
        for day, amt in dv[(dv.index >= cal[0]) & (dv.index <= cal[-1])].items():
            j = cal.searchsorted(day)
            if j < len(cal):
                div[j] += amt
    c = d["close"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        nerv = c < pd.Series(c).rolling(200).mean().to_numpy()
    return dict(o=d["open"].to_numpy(float), c=c, div=div, nerv=nerv)


def alive(S):
    """True where the stock traded in the last 5 days (acquired / delisted names are frozen by ffill)."""
    out = {}
    for tk, s in S.items():
        t = (s["h"] != s["l"]) | (s["c"] != np.r_[np.nan, s["c"][:-1]])
        out[tk] = pd.Series(t).rolling(5, min_periods=1).max().to_numpy(bool)
    return out


def mom_pick(S, live, t, top, look, skip):
    sc = []
    for tk, s in S.items():
        if not live[tk][t]:
            continue
        a, b = s["c"][max(t - skip, 0)], s["c"][max(t - look, 0)]
        if a > 0 and b > 0:
            sc.append((a / b - 1, tk))
    sc.sort(reverse=True)
    return [tk for _x, tk in sc[:top]]


def simulate(cal, S, r20, F, *, base="mom", overlay=None, when="nervous", top=20, look=252, skip=21,
             slip=ss.SLIP, fund_slip=FUND_SLIP, conc=0.5, live=None, every=1):
    """base: 'mom' | 'fund' | 'cash'. overlay: None | 'reb' (10 slots) | 'sel' (grade 3, max conc each).
    when: 'nervous' (index closed below its 200d avg on the signal day) | 'always'."""
    live = live if live is not None else alive(S)
    with np.errstate(invalid="ignore"):
        B = {tk: s["bounce"] & (s["c"] < s["sma"][200]) for tk, s in S.items()}
        D = {tk: s["c"] / s["sma"][200] - 1 for tk, s in S.items()}
    start = 1000.0 * len(S)
    cash, fsh, mom, pos, plan, curve = start, 0.0, {}, [], [], []
    n, rets, mtrades = 0, [], 0
    target = mom_pick(S, live, v.FIRST_DAY - 1, top, look, skip) if base == "mom" else None
    last = len(cal) - 1

    def sell_mom(tk, sh, i):
        nonlocal cash, mtrades
        cash += sh * (S[tk]["o"][i] * (1 - slip) - ss.SPREAD)
        mtrades += 1

    for i in range(v.FIRST_DAY, len(cal)):
        cash += fsh * F["div"][i] + sum(sh * S[tk]["div"][i] for tk, sh in mom.items())
        cash += sum(p["sh"] * S[p["tk"]]["div"][i] for p in pos)
        # --- at the open: momentum leavers, then pay for the rebound buys, then park the rest
        new = []
        if target is not None:
            for tk in [t for t in mom if t not in target]:
                sell_mom(tk, mom.pop(tk), i)
            new = [t for t in target if t not in mom]
            target = None
        need = sum(q["size"] for q in plan)
        if need > cash and base == "fund" and fsh > 0:
            sh = min(fsh, (need - cash) / (F["o"][i] * (1 - fund_slip)))
            fsh -= sh
            cash += sh * F["o"][i] * (1 - fund_slip)
        elif need > cash and base == "mom" and mom:
            val = sum(sh * S[tk]["o"][i] for tk, sh in mom.items())
        if need > cash and base == "mom" and mom and val > 0:
            f = min(1.0, (need - cash) / (val * (1 - slip)))
            for tk in list(mom):
                sh = mom[tk] * f
                cash += sh * (S[tk]["o"][i] * (1 - slip) - ss.SPREAD)
                mom[tk] -= sh
                if f >= 1.0:
                    del mom[tk]
        k = min(1.0, cash / need) if need > 0 else 1.0
        for q in plan:
            s = S[q["tk"]]
            size = q["size"] * k
            cash -= size
            pos.append(dict(tk=q["tk"], sh=size / (s["o"][i] * (1 + slip)), cost=size, day=i,
                            stop=s["o"][i] - 2 * s["atr"][q["t"]], hi=s["o"][i]))
        plan = []
        eq0 = cash + fsh * F["o"][i] + sum(sh * S[tk]["o"][i] for tk, sh in mom.items()) \
            + sum(p["sh"] * S[p["tk"]]["o"][i] for p in pos)
        if base == "fund" and cash > 0.01 * eq0:
            fsh += cash / (F["o"][i] * (1 + fund_slip))
            cash = 0.0
        elif base == "mom" and (new or cash > 0.01 * eq0):
            got = new or list(mom)
            each = cash / len(got) if got else 0
            for tk in got:
                mom[tk] = mom.get(tk, 0.0) + each / (S[tk]["o"][i] * (1 + slip))
                mtrades += tk in new
            cash = 0.0 if got else cash
        mom = {tk: sh for tk, sh in mom.items() if sh > 0}   # a newcomer left without cash is picked again
        # --- during the day: rebound stops, trailing stops, day 20
        keep = []
        for p in pos:
            s = S[p["tk"]]
            out = None
            if s["l"][i] <= p["stop"]:
                out = min(s["o"][i], p["stop"])
            else:
                p["hi"] = max(p["hi"], s["c"][i])
                p["stop"] = max(p["stop"], p["hi"] - 3 * s["atr"][i])
                if i - p["day"] >= 20:
                    out = s["c"][i]
            if out is None:
                keep.append(p)
            else:
                got = p["sh"] * (out * (1 - slip) - ss.SPREAD)
                cash += got
                n += 1
                rets.append(got / p["cost"] - 1)
        pos = keep
        inv = sum(p["sh"] * S[p["tk"]]["c"][i] for p in pos)
        eq = cash + fsh * F["c"][i] + sum(sh * S[tk]["c"][i] for tk, sh in mom.items()) + inv
        curve.append(eq)
        if i == last:
            break
        # --- tonight: next month's momentum list, tomorrow's rebound buys
        if base == "mom" and cal[i + 1].month != cal[i].month and cal[i + 1].month % every == 1 % every:
            target = set(mom_pick(S, live, i, top, look, skip))
        if overlay and (when == "always" or F["nerv"][i]):
            held = {p["tk"] for p in pos}
            cands = []
            for tk, s in S.items():
                if tk in held or not B[tk][i]:
                    continue
                if overlay == "sel" and not (D[tk][i] <= -0.20 and s["volr"][i] <= 1.0 and r20[i] < 0.0785):
                    continue
                cands.append((-s["atr"][i] / s["c"][i], tk))
            cands.sort(reverse=True)
            free = eq - inv                                    # cash + fund / momentum basket
            if overlay == "sel":
                each, kk = (min(eq * conc, free / len(cands)) if cands else 0), len(cands)
            else:
                each, kk = eq / 10, 10 - len(pos)
            for _sc, tk in cands[:max(kk, 0)]:
                size = min(each, free)
                if size < 50:
                    break
                free -= size
                plan.append(dict(tk=tk, t=i, size=size))
            if base == "cash":                                 # same bookkeeping as sma_study
                cash_left = cash - sum(q["size"] for q in plan)
                assert cash_left > -1e-6
    c = pd.Series(curve, index=cal[v.FIRST_DAY:v.FIRST_DAY + len(curve)])
    ye = c.groupby(c.index.year).last()
    span = (c.index[-1] - c.index[0]).days / 365.25
    r = np.array(rets) if rets else np.zeros(1)
    return dict(total=(c.iloc[-1] / start - 1) * 100, per_year=((c.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, trades=n, mom_trades=mtrades,
                avg=float(r.mean() * 100) if rets else float("nan"),
                win=float((r > 0).mean() * 100) if rets else float("nan"),
                years={y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index},
                curve=c)


def fund_hold(cal, F, n_stocks):
    """The index fund bought at the first open, dividends reinvested at the close."""
    i0 = v.FIRST_DAY
    c, d = F["c"][i0:], F["div"][i0:]
    sh = np.cumprod(1 + np.r_[0, d[1:] / c[1:]]) / (F["o"][i0] * (1 + FUND_SLIP))
    x = pd.Series(1000.0 * n_stocks * sh * c, index=cal[i0:])
    start = 1000.0 * n_stocks
    ye = x.groupby(x.index.year).last()
    span = (x.index[-1] - x.index[0]).days / 365.25
    return dict(total=(x.iloc[-1] / start - 1) * 100, per_year=((x.iloc[-1] / start) ** (1 / span) - 1) * 100,
                drop=(x / x.cummax() - 1).min() * 100, trades=0, mom_trades=0, avg=float("nan"), win=float("nan"),
                years={y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index},
                curve=x)


RUNS = {                                                     # name: simulate kwargs (None = special)
    "Index fund (SPY), buy and hold": None,
    "Equal weight, buy and hold (all stocks)": None,
    "Rebound (today's bot)": dict(base="cash", overlay="reb", when="always"),
    "Rebound Select 50 (today's bot)": dict(base="cash", overlay="sel", when="always"),
    "1. Momentum top 20": dict(base="mom"),
    "2a. Fund + Rebound when nervous": dict(base="fund", overlay="reb"),
    "2b. Fund + Select 50 when nervous": dict(base="fund", overlay="sel"),
    "3a. Momentum + Rebound when nervous": dict(base="mom", overlay="reb"),
    "3b. Momentum + Select 50 when nervous": dict(base="mom", overlay="sel"),
    "check: Fund + Rebound always": dict(base="fund", overlay="reb", when="always"),
    "check: Fund + Select 50 always": dict(base="fund", overlay="sel", when="always"),
    "check: Momentum + Select 50 always": dict(base="mom", overlay="sel", when="always"),
}


def _init(mkt):
    cal, S, r20 = w.load(mkt)
    sm.prepare(S)
    _G.update(mkt=mkt, d=(cal, S, r20), F=fund_asset(mkt, cal), live=alive(S))


def _run(name):
    mkt = _G["mkt"]
    cal, S, r20 = _G["d"]
    us_like = mkt in w.US_LIKE
    ss.SPREAD = 0.02 if us_like else 0.0
    slip = ss.SLIP if us_like else w.WORLD_SLIP
    kw = RUNS[name]
    if name.startswith("Index fund"):
        r = fund_hold(cal, _G["F"], len(S))
    elif name.startswith("Equal weight"):
        r = w.buy_hold(cal, S)
    else:
        r = simulate(cal, S, r20, _G["F"], slip=slip, live=_G["live"], **kw)
    r["learn"], r["test"] = w.halves(mkt, r["years"])
    if kw and kw["base"] == "cash":                          # must equal today's simulator
        ref = sm.simulate(cal, S, r20, 200, 200, 0.20 if kw["overlay"] == "sel" else 0.0,
                          conc=0.5 if kw["overlay"] == "sel" else None, slip=slip, graded=kw["overlay"] == "sel")
        r["check"] = ref["total"]
    r.pop("curve", None)
    return name, r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--market", default="us")
    a = ap.parse_args()
    res = {}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.market,)) as ex:
        for name, r in ex.map(_run, RUNS):
            res[name] = r
            print(f"{name}: total {r['total']:+.0f}% drop {r['drop']:.0f}% learn {r['learn']:+.0f}% "
                  f"test {r['test']:+.0f}%" + (f" (sma_study: {r['check']:+.1f}%)" if "check" in r else ""),
                  flush=True)
    for name, r in res.items():
        if "check" in r:
            assert abs(r["total"] - r["check"]) < 0.05, (name, r["total"], r["check"])
    a1, a2 = w.labels(a.market)
    years = sorted(next(iter(res.values()))["years"])
    L = [f"# Momentum and fund + rebound ideas — {w.MARKETS[a.market]}", "",
         "Fixed textbook settings, nothing tuned yet. Momentum = top 20 by the 12-month return skipping the "
         "last month, re-picked monthly. Nervous = the index closed below its 200-day average. Costs as "
         "`reports/world_study.md`; the fund costs 0.02% per side. Rebound rows reproduce today's simulator.",
         "", f"| Strategy | Total | Per year | Worst drop | {a1} | {a2} | Rebound trades | Avg rebound trade |",
         "|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        avg = "—" if np.isnan(r["avg"]) else f"{r['avg']:+.2f}%"
        L.append(f"| {name} | {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% | {r['learn']:+.0f}% "
                 f"| {r['test']:+.0f}% | {r['trades'] or '—'} | {avg} |")
    L += ["", "## Year by year (%)", "", "| Strategy | " + " | ".join(map(str, years)) + " |",
          "|---|" + "---|" * len(years)]
    for name, r in res.items():
        L.append(f"| {name} | " + " | ".join(f"{r['years'].get(y, np.nan):+.0f}" for y in years) + " |")
    out = REPORT if a.market == "us" else REPORT.with_name(f"momentum_study_{a.market}.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
