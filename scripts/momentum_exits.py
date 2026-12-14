"""Momentum with its own exits (2026-11-05, user ideas), six data sets. Base: top 10 by 9-month gain,
re-picked at each month's last close, stayers kept, newcomers split the cash (the live Momentum 10).

Exit rules, checked at every close; a triggered stock is sold at the next open:
  * stop: close <= average buy price x (1 - X)
  * trail: close <= highest close since the buy x (1 - X)
  * target: close >= average buy price x (1 + X); the stock may be bought again at a later re-pick
  * keep_rank: at the re-pick a holding is kept while it ranks within this many (10 = plain
    momentum; 30 = it may slip to rank 30; None = never sold for its rank, only by the rules above)
A stock sold by a rule cannot be bought back at the same open. Its cash waits for the next re-pick,
or with refill=True buys the best-ranked stock not held at that same open.
Empty slots are filled at the re-pick with the best-ranked stocks not held (equal split of the cash).

Tax (optional, 25% as scripts/momentum_costs): yearly net gains taxed at the first re-pick of the
next year, losses carried forward, dividends net of tax, and the rest paid when cashed out at the end.

Usage: python -m scripts.momentum_exits [--workers 3] -> reports/momentum_exits.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import momentum_checks as mc
from scripts import momentum_costs as mcost
from scripts import momentum_study as ms
from scripts import momentum_world as mw
from scripts import swap_study as ss
from scripts import verify_independent as v
from scripts import world_study as w

REPORT = ms.REPORT.with_name("momentum_exits.md")
TAX = 0.25
TESTS = {
    "A. Stop-loss below the buy price (plus the usual monthly re-pick)": {
        "Plain (live bot)": {}, **{f"Stop {x:.0%} below the buy price": dict(stop=x) for x in (.1, .15, .2, .25, .3)}},
    "B. Trailing stop below the highest close since the buy (plus the usual re-pick)": {
        "Plain (live bot)": {}, **{f"Trail {x:.0%} from the peak": dict(trail=x) for x in (.1, .15, .2, .25, .3)},
        "Trail 20%, cash reused at once": dict(trail=.2, refill=True)},
    "C. Let winners run: sold only when they slip far down the ranking": {
        "Plain (live bot): sold below rank 10": {}, "Kept while in the top 20": dict(keep_rank=20),
        "Kept while in the top 30": dict(keep_rank=30), "Kept while in the top 50": dict(keep_rank=50),
        "Top 30, trail 20%": dict(keep_rank=30, trail=.2), "Top 30, trail 30%": dict(keep_rank=30, trail=.3),
        "Never sold for rank, trail 25%": dict(keep_rank=None, trail=.25),
        "Never sold for rank, trail 35%": dict(keep_rank=None, trail=.35)},
    "D. Profit target: sell at a gain, buy back at a later re-pick if still in the top 10": {
        "Plain (live bot)": {}, **{f"Target +{x:.0%}": dict(target=x) for x in (.3, .5, 1.0)},
        "Target +50%, trail 20%": dict(target=.5, trail=.2)},
}


def sim(cal, A, live, *, top=10, look=189, slip, spread, stop=None, trail=None, target=None, keep_rank=10,
        refill=False, tax=0.0, log=None, repick=None, events=None, strikes=1, hard=None, min_hold=0,
        cooldown=0, entry_rank=None, confirm=1, smooth=1, broken=None, rb=None, fade=None, curve_out=None):
    """Whipsaw options (2026-11-08): strikes = sold only after ranking below keep_rank at this many re-picks
    in a row (hard = sold at once below this rank anyway); min_hold = months a new holding is kept whatever
    its rank; cooldown = months a sold stock cannot be bought back (the next eligible stock is bought);
    entry_rank = newcomers only from this many top ranks; confirm = newcomer must rank in the top `top` at
    this many re-picks in a row; smooth = score is the mean 9-month gain at the last this-many month ends;
    broken = a holding below keep_rank is sold only if its trend is also broken at the re-pick close:
    'sma200' / 'sma100' / 'sma50' (close under that average), 'ret3' / 'ret6' (3- / 6-month gain below 0),
    'dd15' / 'dd25' (close 15% / 25% under its 1-year high closing price). Use hard= as a floor.

    Momentum + rebound (2026-11-11): rb = dict(mode, kind, watch, recent, max_rank, better, hold), with
    kind as in bounces(). watch = only stocks this bot sold in the last this-many months (None = any
    stock); max_rank = the stock must rank within this (None = any rank).
      mode 'pick': at the re-pick, such a stock with a bounce in the last `recent` days gets a free slot
        before the usual top-10 newcomers. It is then judged like any holding at the next re-pick.
      mode 'daily': bought at the next open after the bounce day, paid for by selling the weakest
        holding (lowest 9-month gain at that close; with better=True only if that holding ranks below
        the bouncing stock). Not sold for its rank during the next `hold` days (default 21).
      mode 'keep': a holding below keep_rank is not sold if it bounced in the last `recent` days and
        still ranks within max_rank.

    Sell in steps (2026-11-11): fade = dict(steps, floor, by_rank, buyback). A stock in the top `top` is at
    full level (steps). At each re-pick a holding outside it drops one level (by_rank: ranks 11-20 one,
    21-30 two, below 30 all) and that part of its shares is sold; at level 0, or below rank `floor`, it is
    sold. Back in the top 10 it is at full level again and, with buyback (default), the shares sold
    are bought back first. The cash left goes to the newcomers (equal split), else to the top-10
    holdings. steps=1 = plain."""
    tks, O, C, DIV = A
    N, T = len(tks), len(cal)
    start = 1000.0 * N
    cash, sh, basis, peak = start, np.zeros(N), np.zeros(N), np.zeros(N)
    R = mc.repick_days(cal, 1) if repick is None else repick
    trade_day = {t + 1: t for t in R}
    curve = np.empty(T - v.FIRST_DAY)
    pending = np.zeros(N, bool)
    gains, taxed, carry, paid, sales, hold_days = {}, set(), 0.0, 0.0, 0, []
    bought_at = np.zeros(N, int)
    miss, streak = np.zeros(N, int), np.zeros(N, int)
    sold_day, sold_px, sold_res = np.full(N, -10**6), np.zeros(N), np.zeros(N)
    rebuys = []
    maxw = []
    SIG = bounces(O, C, rb["kind"]) if rb else None
    prot, swap, rb_n = np.zeros(N, int), [], 0
    level, full_sh, names = np.zeros(N, int), np.zeros(N), []
    first_year = cal[v.FIRST_DAY].year

    def sell(idx, o, day):
        nonlocal cash, sales
        pr = sh[idx] * (o[idx] * (1 - slip) - spread)
        cash += pr.sum()
        y = cal[day].year
        gains[y] = gains.get(y, 0.0) + (pr - basis[idx]).sum()
        sales += len(idx)
        if events is not None:
            for j, x in zip(idx, pr):
                events.append(("sell", int(day), int(j), float(x), float(basis[j]), int(bought_at[j])))
        if log is not None:
            for j in idx:
                log.append((int(j), int(bought_at[j]), int(day), float(basis[j] / sh[j] / (1 + slip))))
        hold_days.extend((day - bought_at[idx]).tolist())
        sold_day[idx], sold_px[idx] = day, o[idx]
        sold_res[idx] = pr / np.where(basis[idx] > 0, basis[idx], 1) - 1
        miss[idx] = 0
        sh[idx] = basis[idx] = peak[idx] = 0

    def trim(j, f, o, day):
        nonlocal cash, sales
        pr = sh[j] * f * (o[j] * (1 - slip) - spread)
        cash += pr
        y = cal[day].year
        gains[y] = gains.get(y, 0.0) + pr - basis[j] * f
        sales += 1
        if events is not None:
            events.append(("trim", int(day), int(j), float(pr), float(basis[j] * f), int(bought_at[j])))
        sh[j] *= 1 - f
        basis[j] *= 1 - f

    def ranking(t):
        sc = mc.scores(C, t, look, 0)
        if smooth > 1:
            sc = np.mean([mc.scores(C, t - 21 * k, look, 0) for k in range(smooth)], axis=0)
        sc[~live[t]] = np.nan
        order = np.argsort(-np.nan_to_num(sc, nan=-np.inf))
        n_ok = int((~np.isnan(sc)).sum())
        return order[:n_ok]

    def trend_broken(t, mask, kind):
        m = np.zeros(N, bool)
        for j in np.flatnonzero(mask):
            c = C[t, j]
            if c <= 0:
                m[j] = True
            elif kind.startswith("sma"):
                seg = C[t - int(kind[3:]) + 1:t + 1, j]
                m[j] = c < seg[seg > 0].mean()
            elif kind.startswith("ret"):
                b = C[t - 21 * int(kind[3:]), j]
                m[j] = b <= 0 or c < b
            elif kind.startswith("dd"):
                m[j] = c < C[t - 251:t + 1, j].max() * (1 - int(kind[2:]) / 100)
        return m

    def buy(idx, amount_each, o, day):
        nonlocal cash
        amt = np.broadcast_to(np.asarray(amount_each, float), idx.shape)
        sh[idx] += amt / (o[idx] * (1 + slip))
        basis[idx] += amt
        fresh = peak[idx] == 0
        bought_at[idx[fresh]] = day
        for j in idx[fresh]:
            if day - sold_day[j] <= 66:                       # bought back within ~3 months of a sale
                rebuys.append((o[j] / sold_px[j] - 1, sold_res[j]))
        peak[idx] = np.maximum(peak[idx], o[idx])
        cash -= amt.sum()
        if events is not None:
            for j, a in zip(idx, amt):
                events.append(("buy", int(day), int(j), float(a), float(o[j]), 0))

    for i in range(R[0] + 1, T):
        o = O[i]
        blocked = np.zeros(N, bool)
        for j, k in swap:                                   # mid-month rebound buys at this open
            if sh[k] > 0 and sh[j] == 0 and o[j] > 0 and o[k] > 0:
                c0 = cash
                sell(np.array([k]), o, i)
                buy(np.array([j]), cash - c0, o, i)
                prot[j] = i + rb.get("hold", 21)
                rb_n += 1
        swap = []
        if pending.any():                                   # rule exits at this open
            idx = np.flatnonzero(pending & (sh > 0))
            sell(idx, o, i)
            blocked[idx] = True
            pending[:] = False
            if refill and i not in trade_day and len(idx):
                order = ranking(i - 1)
                cand = [j for j in order[:top + len(idx) + 10] if sh[j] == 0 and not blocked[j]]
                take = np.array(cand[:len(idx)], int)
                if len(take):
                    buy(take, cash / len(take), o, i)
        if i in trade_day:                                  # monthly re-pick at this open
            t = trade_day[i]
            order = ranking(t)
            eq = cash + sh @ o
            if events is not None:
                events.append(("repick", int(i), -1, float(eq), float(cash), 0))
            if tax:
                for y in sorted(gains):
                    if y < cal[i].year and y not in taxed:
                        net = gains[y] + carry
                        due, carry = TAX * max(net, 0.0), min(net, 0.0)
                        taxed.add(y)
                        if due:
                            if due > cash:
                                held = np.flatnonzero(sh > 0)
                                f = min(1.0, (due - cash) / (sh[held] * o[held] * (1 - slip)).sum())
                                pr = sh[held] * f * (o[held] * (1 - slip) - spread)
                                cash += pr.sum()
                                gains[cal[i].year] = gains.get(cal[i].year, 0.0) + (pr - basis[held] * f).sum()
                                sh[held] *= 1 - f
                                basis[held] *= 1 - f
                            cash -= due
                            paid += due
            rank_of = np.full(N, 10**9)
            rank_of[order] = np.arange(len(order))
            held = sh > 0
            streak = np.where(rank_of < top, streak + 1, 0)
            if fade:
                n_lv = fade["steps"]
                step = np.where(rank_of < 20, 1, np.where(rank_of < 30, 2, n_lv)) if fade.get("by_rank") else 1
                lv = np.where(rank_of < top, n_lv, np.maximum(level - step, 0))
                if fade.get("floor"):
                    lv[rank_of >= fade["floor"]] = 0
                lv[(rank_of >= 10**9) | (~held & (rank_of >= top))] = 0
                sell(np.flatnonzero(held & (lv == 0)), o, i)
                for j in np.flatnonzero(held & (lv > 0) & (lv < level)):
                    trim(j, 1 - lv[j] / level[j], o, i)
                back = np.flatnonzero(held & (lv == n_lv) & (level < n_lv) & (full_sh > sh))
                if fade.get("buyback", True) and len(back):
                    cost = (full_sh[back] - sh[back]) * o[back] * (1 + slip)
                    f = min(1.0, max(cash, 0.0) / cost.sum())
                    if f > 0:
                        buy(back, cost * f, o, i)
                n_new = sum(1 for j in order[:top] if sh[j] == 0 and not blocked[j])
                new = np.array([j for j in order if sh[j] == 0 and not blocked[j]
                                and i - sold_day[j] > cooldown * 21 - 5][:n_new], int)   # cooldown: next-ranked instead
                if len(new):
                    buy(new, cash / len(new), o, i)
                elif cash > 0.01 * eq:
                    tops = np.flatnonzero((sh > 0) & (rank_of < top))
                    if len(tops):
                        buy(tops, cash / len(tops), o, i)
                level = np.where(sh > 0, lv, 0)
                level[new] = n_lv
                full_sh = np.where(level == n_lv, sh, full_sh)
                out = np.zeros(N, bool)
            elif keep_rank is None:
                out = held & (rank_of >= 10**9)                 # only stocks that stopped trading
            else:
                low = held & (rank_of >= keep_rank)
                if broken:
                    low &= trend_broken(t, low, broken)
                miss = np.where(low, miss + 1, 0)
                out = low & (miss >= strikes)
                if hard is not None:
                    out |= held & (rank_of >= hard)
                if min_hold:
                    out &= ~((i - bought_at < min_hold * 21 - 5) & (rank_of < 10**9))
            first = set()
            if rb:
                rec = SIG[t - rb.get("recent", 21) + 1:t + 1]
                last = t - np.argmax(rec[::-1], axis=0)         # day of the latest bounce in the window
                ok = rec.any(axis=0) & (rank_of < (rb.get("max_rank") or 10**9))
                out &= ~((i < prot) & (rank_of < 10**9))
                if rb["mode"] == "keep":
                    out &= ~ok
                elif rb["mode"] == "pick":
                    ok &= (sold_day != i) & ~out
                    if rb.get("watch"):
                        ok &= (i - sold_day <= rb["watch"] * 21 + 5) & (last >= sold_day)
                    first = {int(j) for j in order if ok[j] and sh[j] == 0}
            sell(np.flatnonzero(out), o, i)
            n_free = -1 if fade else top - int((sh > 0).sum())
            pool = order[:entry_rank or (len(order) if (cooldown or confirm > 1) else top)]
            if first:
                pool = [j for j in order if j in first] + [j for j in pool if j not in first]
                rb_n += sum(1 for j in pool[:max(n_free, 0)] if j in first and rank_of[j] >= top)
            new = np.array([j for j in pool if sh[j] == 0 and not blocked[j] and (streak[j] >= confirm or j in first)
                            and i - sold_day[j] > cooldown * 21 - 5][:max(n_free, 0)], int)
            if len(new):                                    # newcomers come from the top 10 only
                buy(new, cash / len(new), o, i)
            elif not fade and (n_free <= 0 or entry_rank) and cash > 0.01 * eq and (sh > 0).any():
                buy(np.flatnonzero(sh > 0), cash / int((sh > 0).sum()), o, i)
            eq2 = cash + sh @ o
            names.append(int((sh > 0).sum()))
            maxw.append(float((sh * o).max() / eq2) if eq2 > 0 else 0.0)
        d = DIV[i] @ sh * (1 - tax)
        cash += d
        c = C[i]
        if i >= v.FIRST_DAY:
            curve[i - v.FIRST_DAY] = cash + c @ sh
        held = sh > 0
        peak[held] = np.maximum(peak[held], c[held])
        if held.any() and (stop or trail or target):
            avg = np.where(held, basis / np.where(sh > 0, sh, 1) / (1 + slip), 0)
            hit = np.zeros(N, bool)
            if stop:
                hit |= held & (c <= avg * (1 - stop)) & (c > 0)
            if trail:
                hit |= held & (c <= peak * (1 - trail)) & (c > 0)
            if target:
                hit |= held & (c >= avg * (1 + target))
            if i + 1 < T:
                pending = hit
        if rb and rb["mode"] == "daily" and i + 1 < T and i + 1 not in trade_day:
            cand = SIG[i] & (sh == 0) & (c > 0)
            if rb.get("watch"):
                cand &= i - sold_day <= rb["watch"] * 21
            if cand.any():
                order = ranking(i)
                rank_of = np.full(N, 10**9)
                rank_of[order] = np.arange(len(order))
                free = sorted(np.flatnonzero(held & (i + 1 >= prot)), key=lambda k: -rank_of[k])
                for j in order[:rb.get("max_rank") or len(order)]:
                    if cand[j] and free and not (rb.get("better") and rank_of[free[0]] < rank_of[j]):
                        swap.append((int(j), int(free.pop(0))))
    if log is not None:
        for j in np.flatnonzero(sh > 0):                    # still held at the end
            log.append((int(j), int(bought_at[j]), T, float(basis[j] / sh[j] / (1 + slip))))
    curve[0] = curve[0] if curve[0] > 0 else start
    c = pd.Series(curve, index=cal[v.FIRST_DAY:])
    if curve_out is not None:
        curve_out.append(c / start)
    net = sum(g for y, g in gains.items() if y not in taxed) + carry
    final_tax = tax * max(net + (sh @ C[-1] - basis.sum()), 0.0)
    r = mcost._stats(c, start, final_tax, paid, 0)
    r.update(max_w=max(maxw) * 100, avg_maxw=float(np.mean(maxw)) * 100, sales=sales, hold=float(np.median(hold_days)) / 21 if hold_days else 0.0,
             years_n=(c.index[-1] - c.index[0]).days / 365.25, rebuy_n=len(rebuys),
             rebuy_chg=float(np.mean([x[0] for x in rebuys]) * 100) if rebuys else 0.0,
             rebuy_loss=sum(1 for x in rebuys if x[1] < 0), rb_n=rb_n,
             names=float(np.mean(names)) if names else 0.0)
    return r


def bounces(O, C, kind):
    """Rebound-style days, known at that day's close: the stock opens 2%+ above the prior close and
    closes above its open. 'gap' = just that; 'dip' = also the prior close was 10%+ under the highest
    close of the last 3 months; 'b200' = also the close is under its 200-day average (the Rebound
    bot's signal, without the grade)."""
    prev = np.vstack([np.zeros((1, C.shape[1])), C[:-1]])
    sig = (prev > 0) & (O >= prev * 1.02) & (C > O)
    P = pd.DataFrame(C).where(C > 0)
    with np.errstate(invalid="ignore"):
        if kind == "dip":
            sig &= prev <= P.rolling(63, min_periods=20).max().shift(1).to_numpy() * 0.9
        elif kind == "b200":
            sig &= C < P.rolling(200, min_periods=200).mean().to_numpy()
    return sig


def _job(mkt):
    ms._init(mkt)
    cal, S, _r20 = ms._G["d"]
    A = mc.arrays(S)
    live = np.column_stack([ms._G["live"][t] for t in A[0]])
    slip, spread = (ss.SLIP, 0.02) if mkt in w.US_LIKE else (w.WORLD_SLIP, 0.0)
    ref = mc.fast(cal, A, live, ms._G["F"]["nerv"], top=10, look=189, skip=0, every=1, slip=slip, spread=spread)
    out = {"bh": mcost.bh(cal, S), "bh_tax": mcost.bh(cal, S, tax=TAX), "check": ref["total"]}
    for test, rows in TESTS.items():
        out[test] = {}
        for name, kw in rows.items():
            r = sim(cal, A, live, slip=slip, spread=spread, **kw)
            r["tax"] = sim(cal, A, live, slip=slip, spread=spread, tax=TAX, **kw)["cashed"]
            r["learn"], r["test"] = w.halves(mkt, r["years"])
            out[test][name] = r
    out["bh"]["learn"], out["bh"]["test"] = w.halves(mkt, out["bh"]["years"])
    return mkt, out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    R = dict(ProcessPoolExecutor(a.workers).map(_job, mw.ORDER))
    H = "| Version | " + " | ".join(mw.SHORT[m] for m in mw.ORDER) + " |"
    sep = "|---|" + "---|" * len(mw.ORDER)
    L = ["# Momentum with stops, targets and looser exits (six data sets)", "",
         "Top 10 by 9-month gain, monthly re-pick, costs as `reports/world_study.md`. Rules checked at every "
         "close, sold at the next open. See the script header.", "",
         "Check, no rules: this daily simulator " + ", ".join(
             f"{mw.SHORT[m]} {R[m][list(TESTS)[0]]['Plain (live bot)']['total']:+.1f}% (monthly simulator "
             f"{R[m]['check']:+.1f}%)" for m in mw.ORDER) + "."]
    for test, rows in TESTS.items():
        ref = list(rows)[0]
        L += ["", f"## {test}", "", f"Total gain / worst drop, before tax. Bold = beats buy & hold; ▲ = beats '{ref}'.",
              "", H[:-1] + "| Beats buy & hold | ▲ |", sep + "---|---|",
              "| Buy and hold | " + " | ".join(f"{R[m]['bh']['total']:+.0f}% / {R[m]['bh']['drop']:.0f}%" for m in mw.ORDER)
              + " | — | — |"]
        for name in rows:
            cells, wb, wr = [], 0, 0
            for m in mw.ORDER:
                r, p = R[m][test][name], R[m][test][ref]
                b, up = r["total"] > R[m]["bh"]["total"], name != ref and r["total"] > p["total"]
                wb, wr = wb + b, wr + up
                t = f"{r['total']:+.0f}%"
                cells.append(f"{'**' + t + '**' if b else t}{' ▲' if up else ''} / {r['drop']:.0f}%")
            L.append(f"| {name} | " + " | ".join(cells) + f" | {wb} of 6 | {'—' if name == ref else wr} |")
        L += ["", "After tax, cashed out (▲ = beats the first row after tax)", "", H,
              sep, "| Buy and hold | " + " | ".join(f"{R[m]['bh_tax']['cashed']:+.0f}%" for m in mw.ORDER) + " |"]
        for name in rows:
            L.append(f"| {name} | " + " | ".join(
                f"{R[m][test][name]['tax']:+.0f}%{' ▲' if name != ref and R[m][test][name]['tax'] > R[m][test][ref]['tax'] else ''}"
                for m in mw.ORDER) + " |")
        L += ["", "Sales per year; median holding (months)", "", H, sep]
        for name in rows:
            L.append(f"| {name} | " + " | ".join(
                f"{R[m][test][name]['sales'] / R[m][test][name]['years_n']:.0f}; {R[m][test][name]['hold']:.1f}"
                for m in mw.ORDER) + " |")
        L += ["", "Both halves (2019–23 / 2024–26; 2010–14 / 2015–18), before tax", "", H, sep,
              "| Buy and hold | " + " | ".join(f"{R[m]['bh']['learn']:+.0f}% / {R[m]['bh']['test']:+.0f}%" for m in mw.ORDER) + " |"]
        for name in rows:
            L.append(f"| {name} | " + " | ".join(f"{R[m][test][name]['learn']:+.0f}% / {R[m][test][name]['test']:+.0f}%"
                                                 for m in mw.ORDER) + " |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
