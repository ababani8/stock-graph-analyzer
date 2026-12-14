"""Momentum after Israeli tax and with the missing companies put back (2026-11-04), six data sets,
the two live versions (top 10 and top 7, 9-month gain, monthly, stayers kept).

Tax (an Israeli resident, 25% on capital gains and dividends):
  * dividends are paid net of 25%;
  * realized gains and losses are netted per calendar year; a net gain is taxed 25% at the first
    trade of the next year (from the cash of that day's sales, trimming all holdings if short); a net
    loss is carried forward to later years;
  * "cashed out" = everything is sold at the last close and the rest of the tax is paid.
  Buy & hold pays only the dividend tax until it cashes out. Ignored: inflation adjustment of the
  gain (lowers the tax a little), currency effects, sell costs on the final cash-out.

Missing companies: our stock lists lack names with no Yahoo data (mostly bought out, some failed).
A failure would have hurt whoever held it. Stress tests, 200 random runs each, applied to momentum
AND buy & hold (whose lists lack the same names):
  * known failures: the companies on each list that went bust in the test period (KNOWN), each
    hitting a random stock at a random month; a momentum holding is assumed 2x as likely to be hit
    as an average stock (top-10 stocks fall 30%+ in a month 0.76% of months vs 0.40% for all);
  * every missing company went to zero: same, with the number of missing names (very pessimistic:
    most were bought out at a premium);
  * worst case for momentum: every known failure was a momentum holding at its full stake.
  A hit stock is worth 0 from the start of that month; the loss counts against taxable gains.

Usage: python -m scripts.momentum_costs [--workers 3] [--runs 200] -> reports/momentum_costs.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import momentum_checks as mc
from scripts import momentum_study as ms
from scripts import momentum_world as mw
from scripts import swap_study as ss
from scripts import verify_independent as v
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_costs.md")
TAX = 0.25
CRASH_RATIO = 2.0
VERSIONS = {"Momentum 10": 10, "Momentum 7": 7}
LIST_N = {"us": 505, "sp400": 401, "sp2010": 500, "ta": 126, "kospi": 110, "europe": 284}
KNOWN = {"us": ["SVB Financial", "First Republic"],
         "sp400": ["Akorn", "Chesapeake", "Diamond Offshore", "Ensco/Valaris", "McDermott", "Oasis Petroleum",
                   "Superior Energy", "Mallinckrodt", "Tupperware", "Big Lots"],
         "sp2010": ["Eastman Kodak", "Dynegy", "RadioShack", "Peabody Energy", "Sears Holdings"],
         "ta": ["B Communications"], "kospi": [],
         "europe": ["Wirecard", "NMC Health", "Credit Suisse", "Evraz"]}


def sim(cal, A, live, *, top, look=189, slip, spread, tax=0.0, p_death=0.0, n_kill=0, rng=None):
    """momentum_checks.fast (mode 'keep', equal stakes) plus yearly tax and random deaths."""
    tks, O, C, DIV = A
    N, T = len(tks), len(cal)
    start = 1000.0 * N
    cash, sh, basis = start, np.zeros(N), np.zeros(N)
    R = mc.repick_days(cal, 1)
    curve = np.empty(T - v.FIRST_DAY)
    gain = carry = paid = 0.0
    year, deaths = cal[R[0] + 1].year, 0
    kill = set(rng.choice(len(R), min(n_kill, len(R)), replace=False).tolist()) if n_kill else set()
    for k, t in enumerate(R):
        a = t + 1
        b = R[k + 1] + 1 if k + 1 < len(R) else T
        sc = mc.scores(C, t, look, 0)
        sc[~live[t]] = np.nan
        order = np.argsort(-np.nan_to_num(sc, nan=-np.inf))
        pick = np.array([j for j in order[:top] if not np.isnan(sc[j])], int)
        o = O[a]
        eq = cash + sh @ o
        due = 0.0
        if tax and cal[a].year != year:                      # last year's tax, due at the first trade
            net = gain + carry
            due, carry, gain, year = tax * max(net, 0.0), min(net, 0.0), 0.0, cal[a].year
        want = np.zeros(N, bool)
        want[pick] = True
        out = (sh > 0) & ~want
        pr = sh[out] * (o[out] * (1 - slip) - spread)
        cash += pr.sum()
        gain += (pr - basis[out]).sum()
        sh[out], basis[out] = 0, 0
        if due:
            if due > cash:
                held = sh > 0
                f = min(1.0, (due - cash) / (sh[held] * o[held] * (1 - slip)).sum())
                pr = sh[held] * f * (o[held] * (1 - slip) - spread)
                cash += pr.sum()
                gain += (pr - basis[held] * f).sum()
                sh[held] *= 1 - f
                basis[held] *= 1 - f
            cash -= due
            paid += due
        new = want & (sh == 0)
        got = np.flatnonzero(new) if new.any() else (np.flatnonzero(sh > 0) if cash > 0.01 * eq else [])
        if len(got):
            each = cash / len(got)
            sh[got] += each / (o[got] * (1 + slip))
            basis[got] += each
            cash -= each * len(got)
        held = np.flatnonzero(sh > 0)
        if len(held) and (p_death or k in kill):
            dead = set(held[rng.random(len(held)) < p_death].tolist()) if p_death else set()
            if k in kill:
                dead.add(int(rng.choice(held)))
            for j in dead:
                gain -= basis[j]
                sh[j] = basis[j] = 0
            deaths += len(dead)
        divs = np.cumsum(DIV[a:b] @ sh) * (1 - tax)
        curve[a - v.FIRST_DAY:b - v.FIRST_DAY] = cash + C[a:b] @ sh + divs
        cash += divs[-1] if len(divs) else 0
    curve[0] = curve[0] if curve[0] > 0 else start
    final_tax = tax * max(gain + carry + (sh @ C[-1] - basis.sum()), 0.0)
    return _stats(pd.Series(curve, index=cal[v.FIRST_DAY:]), start, final_tax, paid, deaths)


def bh(cal, S, *, tax=0.0, p_total=0.0, rng=None, curve_out=None):
    """world_study.buy_hold plus dividend tax, random deaths and the tax on cashing out."""
    i0 = v.FIRST_DAY
    n = len(cal) - i0
    curve, basis, deaths = np.zeros(n), 0.0, 0
    for s in S.values():
        c, d = s["c"][i0:], s["div"][i0:] * (1 - tax)
        g = np.r_[0, d[1:] / c[1:]]
        sh = np.cumprod(1 + g)
        val = 1000 * sh * c / c[0]
        reinv = 1000 / c[0] * np.r_[0, sh[:-1]] * d                # value of the dividends reinvested
        end = n
        if p_total and rng.random() < p_total:
            end = int(rng.integers(0, n))
            val[end:] = 0
            deaths += 1
        curve += val
        basis += 1000 + reinv[1:end].sum()
    start = 1000.0 * len(S)
    final_tax = tax * max(curve[-1] - basis, 0.0)
    if curve_out is not None:
        curve_out.append(pd.Series(curve / start, index=cal[i0:]))
    return _stats(pd.Series(curve, index=cal[i0:]), start, final_tax, 0.0, deaths)


def _stats(c, start, final_tax, paid, deaths):
    ye = c.groupby(c.index.year).last()
    span = (c.index[-1] - c.index[0]).days / 365.25
    out_mult = (c.iloc[-1] - final_tax) / start
    return dict(total=(c.iloc[-1] / start - 1) * 100, per_year=((c.iloc[-1] / start) ** (1 / span) - 1) * 100,
                cashed=(out_mult - 1) * 100, cashed_year=(out_mult ** (1 / span) - 1) * 100,
                drop=(c / c.cummax() - 1).min() * 100, paid=paid / start * 100, deaths=deaths,
                years={y: (ye.loc[y] / (ye.loc[y - 1] if y > ye.index[0] else start) - 1) * 100 for y in ye.index})


def _job(args):
    mkt, runs = args
    ms._init(mkt)
    cal, S, _r20 = ms._G["d"]
    A = mc.arrays(S)
    live = np.column_stack([ms._G["live"][t] for t in A[0]])
    slip, spread = (ss.SLIP, 0.02) if mkt in w.US_LIKE else (w.WORLD_SLIP, 0.0)
    n_months = len(mc.repick_days(cal, 1))
    n_data = len(S)
    known, missing = len(KNOWN[mkt]), LIST_N[mkt] - n_data
    out = dict(n_data=n_data, known=known, missing=missing, check={})
    for name, top in VERSIONS.items():
        ref = mc.fast(cal, A, live, ms._G["F"]["nerv"], top=top, look=189, skip=0, every=1, slip=slip, spread=spread)
        base = sim(cal, A, live, top=top, slip=slip, spread=spread)
        out["check"][name] = (ref["total"], base["total"])
        out[name] = dict(pre=base, tax=sim(cal, A, live, top=top, slip=slip, spread=spread, tax=TAX))
    out["Buy and hold"] = dict(pre=bh(cal, S), tax=bh(cal, S, tax=TAX))
    out["check"]["Buy and hold"] = (w.buy_hold(cal, S)["total"], out["Buy and hold"]["pre"]["total"])
    for scen, k in (("known", known), ("all", missing)):
        p_stock = k / LIST_N[mkt]                                    # chance a listed stock vanished
        for name, top in VERSIONS.items():
            rng = np.random.default_rng(7)
            p_m = CRASH_RATIO * p_stock / n_months
            out[name][scen] = [sim(cal, A, live, top=top, slip=slip, spread=spread, p_death=p_m, rng=rng)
                               for _ in range(runs if k else 1)]
            out[name][scen + "_tax"] = [sim(cal, A, live, top=top, slip=slip, spread=spread, tax=TAX, p_death=p_m,
                                            rng=rng) for _ in range(runs if k else 1)]
        rng = np.random.default_rng(7)
        out["Buy and hold"][scen] = [bh(cal, S, p_total=p_stock, rng=rng) for _ in range(runs if k else 1)]
        out["Buy and hold"][scen + "_tax"] = [bh(cal, S, tax=TAX, p_total=p_stock, rng=rng)
                                              for _ in range(runs if k else 1)]
    for name, top in VERSIONS.items():
        rng = np.random.default_rng(7)
        out[name]["worst"] = [sim(cal, A, live, top=top, slip=slip, spread=spread, n_kill=known, rng=rng)
                              for _ in range(runs if known else 1)]
        out[name]["worst_tax"] = [sim(cal, A, live, top=top, slip=slip, spread=spread, tax=TAX, n_kill=known,
                                      rng=rng) for _ in range(runs if known else 1)]
    for name in list(VERSIONS) + ["Buy and hold"]:
        for key in ("pre", "tax"):
            r = out[name][key]
            r["learn"], r["test"] = w.halves(mkt, r["years"])
    return mkt, out


def med(rs, key):
    return float(np.median([r[key] for r in rs]))


def p10(rs, key):
    return float(np.percentile([r[key] for r in rs], 10))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    R = dict(ProcessPoolExecutor(a.workers).map(_job, [(m, a.runs) for m in mw.ORDER]))
    H = "| | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    sep = "|---|" + "---|" * len(mw.ORDER)
    names = list(VERSIONS) + ["Buy and hold"]
    L = ["# Momentum after tax and with the missing companies (six data sets)", "",
         "Momentum 10 and Momentum 7 = the live bots (9-month gain, monthly, stayers kept). Costs as "
         "`reports/world_study.md`. Tax: Israeli 25% on yearly net gains and on dividends; see the script header.",
         "", "Check, no tax (study simulator / this one): " + "; ".join(
             f"{mw.SHORT[m]} " + ", ".join(f"{n} {x:+.1f}/{y:+.1f}%" for n, (x, y) in R[m]["check"].items())
             for m in mw.ORDER), "",
         "## 1. Tax", "", "Total gain. 'Cashed out' = sold everything at the end and paid all the tax.", "", H, sep]
    for n in names:
        L.append(f"| {n}, before tax | " + " | ".join(f"{R[m][n]['pre']['total']:+.0f}%" for m in mw.ORDER) + " |")
        L.append(f"| {n}, after tax, still holding | " + " | ".join(f"{R[m][n]['tax']['total']:+.0f}%" for m in mw.ORDER) + " |")
        L.append(f"| **{n}, after tax, cashed out** | " + " | ".join(
            f"**{R[m][n]['tax']['cashed']:+.0f}%**" for m in mw.ORDER) + " |")
    L += ["", "Per year, cashed out after tax (before tax in brackets)", "", H, sep]
    for n in names:
        L.append(f"| {n} | " + " | ".join(f"{R[m][n]['tax']['cashed_year']:+.1f}% ({R[m][n]['pre']['per_year']:+.1f}%)"
                                         for m in mw.ORDER) + " |")
    L += ["", "Momentum's lead over buy & hold (both cashed out after tax), and tax paid along the way "
          "(% of the starting money)", "", H, sep]
    for n in VERSIONS:
        L.append(f"| {n}: lead | " + " | ".join(
            f"{R[m][n]['tax']['cashed'] - R[m]['Buy and hold']['tax']['cashed']:+.0f} pts (before tax "
            f"{R[m][n]['pre']['total'] - R[m]['Buy and hold']['pre']['total']:+.0f})" for m in mw.ORDER) + " |")
        L.append(f"| {n}: tax paid yearly | " + " | ".join(f"{R[m][n]['tax']['paid']:.0f}%" for m in mw.ORDER) + " |")
    L += ["", "Worst drop after tax / both halves after tax (2019–23 / 2024–26; 2010–14 / 2015–18), still holding", "", H, sep]
    for n in names:
        L.append(f"| {n} | " + " | ".join(f"{R[m][n]['tax']['drop']:.0f}%; {R[m][n]['tax']['learn']:+.0f}% / "
                                         f"{R[m][n]['tax']['test']:+.0f}%" for m in mw.ORDER) + " |")
    L += ["", "## 2. Missing companies", "",
          "Stocks on each list, with data, missing (no data or dropped from the list source), and the known "
          "failures among the missing:", "", H, sep,
          "| On the list | " + " | ".join(f"{LIST_N[m]}" for m in mw.ORDER) + " |",
          "| With data (used) | " + " | ".join(f"{R[m]['n_data']}" for m in mw.ORDER) + " |",
          "| Missing | " + " | ".join(f"{R[m]['missing']}" for m in mw.ORDER) + " |",
          "| Known failures | " + " | ".join(f"{R[m]['known']}" for m in mw.ORDER) + " |", "",
          "Known failures: " + "; ".join(f"{mw.SHORT[m]}: {', '.join(KNOWN[m]) or 'none'}" for m in mw.ORDER) + ".",
          "", f"Total gain, no tax, median of {a.runs} runs (10th percentile = an unlucky run). Each failure wipes "
          f"out the stock that holds it; a momentum holding is {CRASH_RATIO:.0f}x as likely to be hit.", "", H, sep]
    for n in names:
        L.append(f"| {n}, as tested | " + " | ".join(f"{R[m][n]['pre']['total']:+.0f}%" for m in mw.ORDER) + " |")
        for scen, lab in (("known", "known failures"), ("all", "every missing company went to zero")):
            L.append(f"| {n}, {lab} | " + " | ".join(
                f"{med(R[m][n][scen], 'total'):+.0f}% ({p10(R[m][n][scen], 'total'):+.0f}%)" for m in mw.ORDER) + " |")
        if n in VERSIONS:
            L.append(f"| {n}, worst case: every failure was a holding | " + " | ".join(
                f"{med(R[m][n]['worst'], 'total'):+.0f}% ({p10(R[m][n]['worst'], 'total'):+.0f}%)" for m in mw.ORDER) + " |")
    L += ["", "## 3. Both: after tax, cashed out, with the missing companies", "",
          "Median (10th percentile). Bold = beats buy & hold under the same assumption (median).", "", H, sep]
    for scen, lab in (("known", "known failures"), ("all", "every missing company went to zero"),
                      ("worst", "worst case for momentum")):
        bkey = "known" if scen == "worst" else scen
        L.append(f"| Buy and hold, {lab if scen != 'worst' else 'known failures'} | " + " | ".join(
            f"{med(R[m]['Buy and hold'][bkey + '_tax'], 'cashed'):+.0f}%" for m in mw.ORDER) + " |")
        for n in VERSIONS:
            cells = []
            for m in mw.ORDER:
                x, b = med(R[m][n][scen + "_tax"], "cashed"), med(R[m]["Buy and hold"][bkey + "_tax"], "cashed")
                t = f"{x:+.0f}%"
                cells.append(f"{'**' + t + '**' if x > b else t} ({p10(R[m][n][scen + '_tax'], 'cashed'):+.0f}%)")
            L.append(f"| {n}, {lab} | " + " | ".join(cells) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
