"""Live paper accounts for three strategies, run side by side on the current S&P 500.

  Rebound        B only, let it run, pick calmest           (backtest 2019-26: +287%)
  Dip & Rebound  A or B, let it run, pick A first, calmest  (backtest: +200%)
  Original       the app's swing bots (GO / 70 / BRK)       (backtest, honest fills: +77%)

Signals (known at a close):
  B (rebound): the stock is below its 200-day average, opened 2%+ above the prior close
    and closed above that open.
  A (dip): closed back above its lower Bollinger band (20d, 2 sd) after closing under it
    the day before, in an uptrend (above the 200d avg, 50d avg above the 200d) while SPY
    is above its own 200d avg.
Rebound and Dip & Rebound buy at the next open: 10 slots of 1/10 of the account, calmest
(lowest ATR % of price) first, A before B. Sell: stop at buy - 2 x ATR, raised after each
close to highest close - 3 x ATR (never lowered); sold at the stop (or the open if it opens
below), else at the close of the 20th trading day.
Original runs the app's engine on every stock every day (scripts/replay.py, honest fills):
an 'immediate' plan buys at that close, a 'breakout' plan waits for a break above the
trigger and a dip back to the entry. Fixed stop and target, sold after 15 days. 10 slots,
calmest (as of the prior close) first. $0.02/share cost on sales, dividends paid in cash.

Everything runs on finished daily bars, exactly like the backtests; a missed run (computer
off) is caught up day by day by the next one.

Files: data/live/<bot>/state.json (+ trades.csv, equity.csv), reports/live/<date>_<kind>.md
       and reports/live/latest.md, prices in data/history_live/, engine output cached in
       .cache/live_plans/.

Usage:
  python -m scripts.live_bots init <bot> [--cash 100000] [--day YYYY-MM-DD]
  python -m scripts.live_bots close | premarket      run every bot, write one report
Stopped on 2026-11-17 at the user's choice (BOTS[..]["stopped"]; state kept, no longer run): Rebound, Dip & Rebound,
Rebound Select, Select 100, Select 50 Swap / Wide / 75d. Still running: Select 50, Original, Momentum 10 / 7 (+ Momentum 3 Markets).

  python -m scripts.live_bots selftest               replay 2019-26, compare with the backtests
  python -m scripts.live_bots selftest_momentum      the same for the momentum bots only

close/premarket also run Momentum 3 Markets (scripts/live_mix.py: S&P 500 + S&P 400 + Tel Aviv).
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history_live"
UNIVERSE = ROOT / "data" / "universe_sp500_live.csv"
LIVE = ROOT / "data" / "live"
REPORTS = ROOT / "reports" / "live"
PLAN_CACHE = ROOT / ".cache" / "live_plans"
ET = "America/New_York"

SLOTS, STOP_ATR, TRAIL_ATR, MAX_DAYS, SPREAD, MIN_SIZE = 10, 2.0, 3.0, 20, 0.02, 50.0
WIDE_TRAIL, WIDE_DAYS = 5.0, 40             # wide bot: exit after a group rebound
GROUP_PEERS, GROUP_WINDOW, GROUP_LOOKBACK, GROUP_REPICK = 5, 5, 252, 21
GROUP_ANCHOR = pd.Timestamp("2019-01-03")    # peers re-picked every 21 trading days from here
SWAP_LACK = 0.5                              # swap bot: a pick 'lacks cash' below half its full share
SOLD_ROWS = 10                               # sold trades listed per bot in each report
GAP, BAR_DONE = 1.02, dtime(16, 20)          # daily bar treated as final 20 min after the close

BOTS = {
    "rebound": dict(stopped="2026-11-17", name="Rebound", kind="signal", sig="B", rank="calm",
                    about="B only, let it run, calmest first (backtest +287%)"),
    "dip_rebound": dict(stopped="2026-11-17", name="Dip & Rebound", kind="signal", sig="AB", rank="a_then_calm",
                        about="A or B, let it run, A first then calmest (backtest +200%)"),
    "rebound_select": dict(stopped="2026-11-17", name="Rebound Select", kind="signal", sig="B_g3", rank="calm", conc=1 / 3,
                           about="B with grade 3 only, cash split over the day's picks, max 33% each "
                                 "(backtest +569%)"),
    "rebound_select_50": dict(name="Rebound Select 50", kind="signal", sig="B_g3", rank="calm", conc=0.5,
                              about="B with grade 3 only, cash split over the day's picks, max 50% each "
                                    "(backtest +756%)"),
    "rebound_select_100": dict(stopped="2026-11-17", name="Rebound Select 100", kind="signal", sig="B_g3", rank="calm", conc=1.0,
                               about="B with grade 3 only, the whole account may go into one pick "
                                     "(backtest +881%, worst drop about -50%)"),
    "rebound_select_50_swap": dict(stopped="2026-11-17", name="Rebound Select 50 Swap", kind="signal", sig="B_g3", rank="deep",
                                   conc=0.5, swap=True,
                                   about="Rebound Select 50, deepest under the 200d avg first; when the cash "
                                         "is used up, a losing holding that was less deep is sold for the new "
                                         "pick (backtest +888% with realistic costs, worst drop -38%)"),
    "rebound_select_50_wide": dict(stopped="2026-11-17", name="Rebound Select 50 Wide", kind="signal", sig="B_g3", rank="calm",
                                   conc=0.5, wide=True,
                                   about="Rebound Select 50, but after a group rebound (🔗) it holds longer: "
                                         "trailing stop 5 ATR instead of 3, up to 40 days instead of 20 "
                                         "(backtest +806% with realistic costs, worst drop -32%)"),
    "rebound_select_50_75d": dict(stopped="2026-11-17", name="Rebound Select 50 75d", kind="signal", sig="B75_g3", rank="calm",
                                  conc=0.5,
                                  about="Rebound Select 50, but the bounce must also close under the stock's "
                                        "75-day average, i.e. it hasn't climbed back yet (backtest +725% with "
                                        "realistic costs, worst drop -28%; found with hindsight, on trial)"),
    "original": dict(name="Original", kind="engine",
                     about="the app's swing bots, honest fills (backtest +77%)"),
    "momentum_10": dict(name="Momentum 10", kind="momentum", top=10, look=189,
                        about="the 10 stocks with the biggest 9-month gain, re-picked at each month's last "
                              "close; stayers kept, leavers sold, their cash split over the newcomers "
                              "(backtest 2019-26 +739%; beat buy & hold on all 6 data sets)"),
    "momentum_7": dict(name="Momentum 7", kind="momentum", top=7, look=189,
                       about="the same with the top 7 (backtest 2019-26 +883%; beat Momentum 10 on 4 of 6 "
                             "data sets, same drops)"),
}
MOM_CASH = 0.01                              # momentum: idle cash above 1% of the account is reinvested


# ----------------------------------------------------------------------------- indicators
def indicators(df: pd.DataFrame, spy_ok: pd.Series, spy_r20: pd.Series | None = None) -> pd.DataFrame:
    """Same formulas as scripts/results_store.load (backtests).
    Grade (Rebound Select), 1 point each: closed 20%+ under its 200d avg; volume at most its
    prior 20-day average; SPY rose less than 7.85% over the last 20 days."""
    c, o = df["close"], df["open"]
    tr = pd.concat([df["high"] - df["low"], (df["high"] - c.shift()).abs(),
                    (df["low"] - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    s200, s50, s75 = c.rolling(200).mean(), c.rolling(50).mean(), c.rolling(75).mean()
    bl = c.rolling(20).mean() - 2 * c.rolling(20).std()
    df["sma200"], df["sma75"], df["bl"] = s200, s75, bl
    df["B"] = ((o > c.shift(1) * GAP) & (c > o) & (c < s200)).fillna(False)
    df["A"] = ((c.shift(1) < bl.shift(1)) & (c > bl) & (c > s200) & (s50 > s200)
               & spy_ok.reindex(df.index).fillna(False).astype(bool)).fillna(False)
    df["AB"] = df["A"] | df["B"]
    df["below200"] = c / s200 - 1
    df["vol_ratio"] = df["volume"] / df["volume"].rolling(20).mean().shift(1)
    r20 = (spy_r20.reindex(df.index).fillna(0) if spy_r20 is not None else pd.Series(0.0, index=df.index))
    df["spy_r20"] = r20
    df["grade"] = ((df["below200"] <= -0.20).astype(int) + (df["vol_ratio"] <= 1.0).astype(int)
                   + (r20 < 0.0785).astype(int))
    df["B_g3"] = df["B"] & (df["grade"] >= 3)
    df["B75_g3"] = (df["B_g3"] & (c < s75)).fillna(False)   # 75d bot: still under its 75-day avg
    atr_pct = (df["atr"] / c).fillna(1)
    df["calm"] = -atr_pct
    df["deep"] = -df["below200"]                 # swap bot: deeper under the 200d avg = better
    df["a_then_calm"] = df["A"].astype(float) * 10 - atr_pct
    df["prev_calm"] = -atr_pct.shift(1).fillna(1)
    return df


# ----------------------------------------------------------------------------- signal bots
def step_day(st: dict, day: str, bar, div) -> list[dict]:
    """Rebound / Dip & Rebound: process one finished day. bar(tk) -> dict(open, high, low,
    close, atr); div(tk) -> cash dividend per share going ex today. Returns events."""
    ev = []
    for p in st["positions"]:                         # dividends: held from before today
        d = div(p["tk"])
        if d:
            st["cash"] += p["shares"] * d
            ev.append(dict(kind="dividend", tk=p["tk"], amount=p["shares"] * d))
    swaps = {x["tk"]: x["for_tk"] for x in st.get("sell_plan", [])}
    keep = []
    for p in st["positions"]:                         # swap bot: planned sales at today's open
        b = bar(p["tk"]) if p["tk"] in swaps else None
        if b and b["open"] > 0:
            p["last"] = b["open"]
            _sell(st, p, day, b["open"], f"swapped out for {swaps[p['tk']]} (sold at the open)", ev)
        else:
            keep.append(p)
    st["positions"], st["sell_plan"] = keep, []
    for q in st["plan"]:                              # buys at today's open
        b = bar(q["tk"])
        entry = b["open"] if b else float("nan")
        size = q["size"]
        if q.get("target") is not None:               # swap buy: paid from the cash after the sale
            size = min(q["target"], st["cash"])
            if not entry > 0 or size < MIN_SIZE:
                ev.append(dict(kind="skip", tk=q["tk"], why="no opening price or no cash"))
                continue
            st["cash"] -= size
        elif not entry > 0:                           # no price today: give the cash back
            st["cash"] += q["size"]
            ev.append(dict(kind="skip", tk=q["tk"], why="no opening price"))
            continue
        stop = entry - STOP_ATR * q["atr"]
        st["positions"].append(dict(tk=q["tk"], signal_day=q["signal_day"], buy_day=day,
                                    entry=entry, shares=size / entry, size=size,
                                    stop=stop, init_stop=stop, hi_close=entry, days=-1,
                                    score=q.get("rank"), why_in=q.get("why", ""), group=q.get("group", 0),
                                    trail=WIDE_TRAIL if q.get("wide") else TRAIL_ATR,
                                    max_days=WIDE_DAYS if q.get("wide") else MAX_DAYS))
        ev.append(dict(kind="buy", tk=q["tk"], price=entry, size=size, stop=stop))
    st["plan"] = []
    keep = []
    for p in st["positions"]:                         # stops, trailing stop, time limit
        b = bar(p["tk"])
        p["days"] += 1
        px = why = None
        if b["low"] <= p["stop"]:
            px = min(b["open"], p["stop"])
            why = ("opened below the stop" if b["open"] < p["stop"] else
                   "initial stop hit" if p["stop"] <= p["init_stop"] else "trailing stop hit")
        else:
            p["hi_close"] = max(p["hi_close"], b["close"])
            new = max(p["stop"], p["hi_close"] - p.get("trail", TRAIL_ATR) * b["atr"])
            if new > p["stop"] + 1e-9:
                ev.append(dict(kind="stop_up", tk=p["tk"], old=p["stop"], new=new))
            p["stop"] = new
            if p["days"] >= p.get("max_days", MAX_DAYS):
                px, why = b["close"], f"{p.get('max_days', MAX_DAYS)}-day limit (sold at the close)"
        p["last"] = b["close"]
        if px is None:
            keep.append(p)
            continue
        _sell(st, p, day, px, why, ev)
    st["positions"] = keep
    return ev


def _sell(st, p, day, px, why, ev):
    st["cash"] += p["shares"] * (px - SPREAD)
    t = dict(tk=p["tk"], signal_day=p["signal_day"], buy_day=p["buy_day"], buy_px=p["entry"],
             sell_day=day, sell_px=px, size=p["size"], why=why,
             pct=(px / p["entry"] - 1) * 100, pnl=p["shares"] * (px - SPREAD) - p["size"])
    st.setdefault("closed", []).append(t)
    ev.append(dict(kind="sell", **t))


def equity(st: dict) -> float:
    """Cash + money set aside for tomorrow's buys + holdings at the last close."""
    return st["cash"] + sum(q["size"] for q in st["plan"]) + sum(
        p["shares"] * p.get("last", p["entry"]) for p in st["positions"])


def make_plan(st: dict, day: str, cands: list[dict], conc: float | None = None, swap: bool = False,
              wide: bool = False) -> None:
    """cands: today's signals as dicts with tk, rank, atr (any order). Fills st['plan'].
    conc: no slot limit; the free cash is split evenly over today's signals, max equity x conc each.
    swap: a pick that lacks cash replaces a losing holding with a lower rank (sold at the next open).
    wide: picks after a group rebound get the wide exit (WIDE_TRAIL, WIDE_DAYS)."""
    if wide:
        cands = [dict(c, wide=c.get("group", 0) >= 2) for c in cands]
    eq = equity(st)
    held = {p["tk"] for p in st["positions"]}
    cands = sorted((c for c in cands if c["tk"] not in held), key=lambda c: c["rank"], reverse=True)
    if swap:
        _plan_swap(st, day, cands, eq * conc)
        return
    free = len(cands) if conc else max(SLOTS - len(st["positions"]), 0)
    each = min(eq * conc, st["cash"] / len(cands)) if conc and cands else eq / SLOTS
    st["plan"], st["skipped"] = [], [c["tk"] for c in cands[free:]]
    for j, c in enumerate(cands[:free]):
        size = min(each, st["cash"])
        if size < MIN_SIZE:
            st["skipped"] = [x["tk"] for x in cands[j:]]
            break
        st["cash"] -= size
        st["plan"].append(dict(c, signal_day=day, size=size))


def _plan_swap(st: dict, day: str, cands: list[dict], full: float) -> None:
    """Same as scripts/swap_study (deep score, sell only a losing holding with a lower score)."""
    each = min(full, st["cash"] / len(cands)) if cands else 0
    st["plan"], st["skipped"], st["sell_plan"] = [], [], []
    selling = set()
    for c in cands:
        size = min(each, st["cash"])
        if size < SWAP_LACK * full:
            losing = [p for p in st["positions"] if p["tk"] not in selling
                      and p.get("last", p["entry"]) < p["entry"] and p.get("score") is not None]
            pick = min(losing, key=lambda p: p["score"]) if losing else None
            if pick is not None and pick["score"] < c["rank"]:
                selling.add(pick["tk"])
                st["sell_plan"].append(dict(tk=pick["tk"], for_tk=c["tk"]))
                st["plan"].append(dict(c, signal_day=day, size=0.0, target=full, swap_for=pick["tk"]))
                continue
        if size < MIN_SIZE:
            st["skipped"].append(c["tk"])
            continue
        st["cash"] -= size
        st["plan"].append(dict(c, signal_day=day, size=size))


# ----------------------------------------------------------------------------- original bot
def step_engine(st: dict, day: str, bar, div, fills: dict, exits: dict, rank) -> list[dict]:
    """Original: one finished day. fills {tk: trade filled today}; exits {(tk, fill_day):
    (price, why)} for engine trades that ended today; rank(tk) -> pick order (higher first).
    Same order as pool(): dividends, exits, buys, same-day exits."""
    ev = []
    for p in st["positions"]:
        d = div(p["tk"])
        if d:
            st["cash"] += p["shares"] * d
            ev.append(dict(kind="dividend", tk=p["tk"], amount=p["shares"] * d))

    def close_due():
        keep = []
        for p in st["positions"]:
            x = exits.get((p["tk"], p["buy_day"]))
            if x is None:
                keep.append(p)
            else:
                _sell(st, p, day, x[0], x[1], ev)
        st["positions"] = keep
    for p in st["positions"]:
        p["last"] = bar(p["tk"])["close"]
    close_due()
    eq = equity(st)
    held = {p["tk"] for p in st["positions"]}
    cands = sorted((tk for tk in fills if tk not in held), key=rank, reverse=True)
    free = max(SLOTS - len(st["positions"]), 0)
    st["skipped"] = cands[free:]
    for j, tk in enumerate(cands[:free]):
        size = min(eq / SLOTS, st["cash"])
        if size < MIN_SIZE:
            st["skipped"] = cands[j:]
            break
        f = fills[tk]
        st["cash"] -= size
        st["positions"].append(dict(tk=tk, signal_day=f["signal_day"], buy_day=day, entry=f["entry"],
                                    shares=size / f["entry"], size=size, stop=f["stop"],
                                    init_stop=f["stop"], target=f["target"], last=bar(tk)["close"],
                                    days=0, why_in=f["bot"]))
        ev.append(dict(kind="buy", tk=tk, price=f["entry"], size=size, stop=f["stop"],
                       target=f["target"], bot=f["bot"]))
    close_due()                                       # bought and stopped the same day
    for p in st["positions"]:
        if p["buy_day"] != day:
            p["days"] += 1
    return ev


# ----------------------------------------------------------------------------- momentum bots
def step_momentum(st: dict, day: str, bar, div) -> list[dict]:
    """Momentum: one finished day, same order as scripts/momentum_study.simulate: dividends, then at
    the open the planned sales (leavers), the cash split evenly over the newcomers (or, on any day,
    idle cash above 1% of the account spread over all holdings), then the closes."""
    ev = []
    for p in st["positions"]:
        d = div(p["tk"])
        if d:
            st["cash"] += p["shares"] * d
            ev.append(dict(kind="dividend", tk=p["tk"], amount=p["shares"] * d))
    mp = st.get("mom_plan")
    new = []
    if mp:
        keep = []
        for p in st["positions"]:
            if p["tk"] in mp["sell"]:
                b = bar(p["tk"])
                _sell(st, p, day, b["open"], "dropped out of the top list (sold at the open)", ev)
            else:
                keep.append(p)
        st["positions"] = keep
        held = {p["tk"] for p in st["positions"]}
        new = [tk for tk in mp["buy"] if tk not in held and bar(tk)["open"] > 0]
        st["mom_plan"] = None
    eq0 = st["cash"] + sum(p["shares"] * bar(p["tk"])["open"] for p in st["positions"])
    if new or (st["positions"] and st["cash"] > MOM_CASH * eq0):
        got = new or [p["tk"] for p in st["positions"]]
        each = st["cash"] / len(got)
        for tk in got:
            px = bar(tk)["open"]
            p = next((p for p in st["positions"] if p["tk"] == tk), None)
            if p is None:
                info = (mp or {}).get("why", {}).get(tk, "")
                st["positions"].append(dict(tk=tk, signal_day=(mp or {}).get("day", ""), buy_day=day, entry=px,
                                            shares=each / px, size=each, last=px, days=0, why_in=info))
                ev.append(dict(kind="buy", tk=tk, price=px, size=each, why=info))
            else:                                     # top-up: average the entry price
                p["entry"] = (p["shares"] * p["entry"] + each) / (p["shares"] + each / px)
                p["shares"] += each / px
                p["size"] += each
                ev.append(dict(kind="topup", tk=tk, price=px, size=each))
        st["cash"] -= each * len(got)
    for p in st["positions"]:
        p["last"] = bar(p["tk"])["close"]
        p["days"] = p.get("days", 0) + (p["buy_day"] != day)
    return ev


def momentum_scores(frames: dict, day, look: int) -> list[tuple[float, str]]:
    """(gain over `look` trading days, ticker), biggest first; only stocks that traded in the
    last 5 days and have the full look-back (as momentum_study.mom_pick)."""
    out = []
    for tk, df in frames.items():
        if tk == "SPY" or day not in df.index:
            continue
        j = df.index.get_loc(day)
        c = df["close"].to_numpy(float)
        if j < look or not (c[j] > 0 and c[j - look] > 0):
            continue
        h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
        lo = max(j - 4, 1)
        if not ((h[lo:j + 1] != l[lo:j + 1]) | (c[lo:j + 1] != c[lo - 1:j])).any():
            continue
        out.append((c[j] / c[j - look] - 1, tk))
    return sorted(out, reverse=True)


def plan_momentum(st: dict, day: str, ranked: list[tuple[float, str]], top: int) -> None:
    """At a re-pick close: tomorrow's sales (holdings out of the top list) and buys (newcomers)."""
    pick = [tk for _x, tk in ranked[:top]]
    held = [p["tk"] for p in st["positions"]]
    gain = {tk: x for x, tk in ranked}
    st["mom_plan"] = dict(day=day, sell=[tk for tk in held if tk not in pick],
                          buy=[tk for tk in pick if tk not in held],
                          why={tk: f"#{k + 1}: {gain[tk] * 100:+.0f}% in 9 months" for k, tk in enumerate(pick)})
    st["last_pick"] = day
    st["ranking"] = [dict(tk=tk, gain=x * 100) for x, tk in ranked[:top + 10]]


def is_month_end(day: pd.Timestamp) -> bool:
    return (day + pd.offsets.BDay(1)).month != day.month


def catch_up_momentum(bot: str, st: dict, cal, frames) -> list[str]:
    """Re-pick at the last close of each month (or the first close after a missed month end,
    or the first close after the start if the start plan could not be made in time)."""
    cfg, done = BOTS[bot], []
    for day in finished_days(cal):
        if day <= pd.Timestamp(st["last_day"]):
            continue
        ds = day.strftime("%Y-%m-%d")
        ev = step_momentum(st, ds, _bar(frames, day), _div(frames, day))
        month = day.to_period("M")
        missed = pd.Period(st["pick_for"], "M") < month - 1
        if st.get("need_pick") or is_month_end(day) or missed:
            plan_momentum(st, ds, momentum_scores(frames, day, cfg["look"]), cfg["top"])
            st["pick_for"] = str(month if is_month_end(day) else month - 1)
            st["need_pick"] = False
        else:                                         # today's ranking, for the report
            st["ranking"] = [dict(tk=tk, gain=x * 100)
                             for x, tk in momentum_scores(frames, day, cfg["look"])[:cfg["top"] + 10]]
        _record(st, ds, frames, day, ev)
        done.append(ds)
    return done


def engine_trades(tk: str, start_day: str, cutoff: str) -> tuple[str, list[dict]]:
    """The app engine on one stock from start_day to cutoff (finished days only), one trade
    at a time, honest fills. Daily engine output is cached in .cache/live_plans/<tk>.pkl."""
    warnings.filterwarnings("ignore")
    from scripts.replay import EXPIRY, ExitRules, Trade, follow, plan_for, which_bot
    p = HIST / f"{tk}_daily.csv"
    if not p.exists():
        return tk, []
    spy = pd.read_csv(HIST / "SPY_daily.csv", index_col=0, parse_dates=True)
    cal = spy.index[spy.index <= pd.Timestamp(cutoff)]
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    df = df[["open", "high", "low", "close", "volume"]].reindex(cal).ffill()
    if df["close"].isna().any() or len(df) < 260:
        return tk, []
    PLAN_CACHE.mkdir(parents=True, exist_ok=True)
    cp = PLAN_CACHE / f"{tk}.pkl"
    cache = pickle.load(open(cp, "rb")) if cp.exists() else {}
    from scripts.replay import DayView
    from stockanalyzer.data.schema import Timeframe
    from stockanalyzer.analysis.signals import Direction
    s = int(cal.searchsorted(pd.Timestamp(start_day)))
    pre, changed = {}, False
    for t in range(s, len(df)):
        key = str(cal[t].date())
        if key not in cache:
            plan, reports = plan_for(df, t)
            m1 = reports.get(Timeframe.M1)
            atr = ema8 = flip = None
            if m1 is not None:
                atr, ema8 = float(m1.df["atr"].iloc[-1]), float(m1.df["ema8"].iloc[-1])
                tc = m1.trend_change
                if tc.likely and tc.direction == Direction.BEAR:
                    flip = float(tc.score)
            cache[key] = DayView(plan, 50, atr, ema8, flip)
            changed = True
        pre[t] = cache[key]
    if changed:
        pickle.dump(cache, open(cp, "wb"))
    rules = ExitRules(honest_fills=True)
    out, t, n = [], s, len(df)
    day = lambda k: str(cal[k].date())
    while t < n:                       # like replay.find_trades, but also the last finished day
        v = pre.get(t)
        bot = which_bot(v.plan if v else None)
        if not bot:
            t += 1
            continue
        plan = v.plan
        tr = Trade(bot, t, plan, plan.entry, plan.stop, plan.target1)
        follow(df, tr, pre, rules=rules)
        pending = tr.fill_day is None and t + EXPIRY > n - 1 and tr.status != "cancelled"
        out.append(dict(tk=tk, bot=bot, signal_day=day(t), kind=plan.kind,
                        trigger=float(getattr(plan, "trigger", 0) or 0), entry=float(tr.entry),
                        stop=float(tr.init_stop), target=float(tr.target),
                        fill_day=day(tr.fill_day) if tr.fill_day is not None else None,
                        exit_day=day(tr.fixed[0]) if tr.fixed else None,
                        exit_px=float(tr.fixed[1]) if tr.fixed else None,
                        why=tr.fixed[2] if tr.fixed else None, pending=pending))
        if pending:
            break
        if tr.fill_day is None:         # cancelled / expired: next signal after it ended
            t += 1
            while t < n and day(t) <= tr.events[-1][0]:
                t += 1
            continue
        if tr.fixed is None:            # still open
            break
        t = tr.fixed[0] + 1
    return tk, out


def all_engine_trades(tickers: list[str], start_day: str, cutoff: str, workers: int = 6) -> dict:
    with ProcessPoolExecutor(workers) as ex:
        res = ex.map(engine_trades, tickers, [start_day] * len(tickers), [cutoff] * len(tickers),
                     chunksize=8)
        return {tk: trs for tk, trs in res}


# ----------------------------------------------------------------------------- data
def universe() -> pd.DataFrame:
    if not UNIVERSE.exists():
        import requests
        h = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
        t = pd.read_html(io.StringIO(h))[0][["Symbol", "Security", "GICS Sector"]]
        t.columns = ["ticker", "name", "sector"]
        t["ticker"] = t["ticker"].str.strip().str.replace(".", "-", regex=False)
        t.sort_values("ticker").to_csv(UNIVERSE, index=False)
    return pd.read_csv(UNIVERSE)


def _download(tickers: list[str], period: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        raw = yf.download(chunk, period=period, interval="1d", auto_adjust=False, actions=True,
                          group_by="ticker", progress=False, threads=True)
        for tk in chunk:
            try:
                d = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            d = d.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                                  "Volume": "volume", "Dividends": "dividend"})
            d = d[[c for c in ("open", "high", "low", "close", "volume", "dividend") if c in d]]
            d = d.dropna(subset=["close"])
            if "dividend" not in d:
                d["dividend"] = 0.0
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            d.index.name = "Date"
            if len(d):
                out[tk] = d
    return out


def refresh(tickers: list[str], hist: Path | None = None) -> dict[str, float]:
    """Bring data/history_live up to date. New tickers get 2 years; others get the last
    month merged in. A ticker whose old prices changed (a split) is re-downloaded in full.
    Returns {ticker: split ratio} for re-downloaded tickers (new shares per old share)."""
    hist = hist or HIST
    hist.mkdir(parents=True, exist_ok=True)
    path = lambda tk: hist / f"{tk}_daily.csv"
    new = [tk for tk in tickers if not path(tk).exists()]
    for tk, d in _download(new, "2y").items():
        d.to_csv(path(tk))
    have = [tk for tk in tickers if tk not in new and path(tk).exists()]
    ratios, redo = {}, []
    for tk, d in _download(have, "1mo").items():
        old = pd.read_csv(path(tk), index_col=0, parse_dates=True)
        both = old.index.intersection(d.index)
        if len(both):
            r = float(old.loc[both[0], "close"] / d.loc[both[0], "close"])
            if abs(r - 1) > 0.02:                       # history was re-adjusted
                ratios[tk] = r
                redo.append(tk)
                continue
        pd.concat([old[old.index < d.index[0]], d]).to_csv(path(tk))
    for tk, d in _download(redo, "2y").items():
        d.to_csv(path(tk))
    if ratios:                                          # engine output on old prices is stale
        for tk in ratios:
            (PLAN_CACHE / f"{tk}.pkl").unlink(missing_ok=True)
    return ratios


def load_frames(tickers: list[str], cutoff=None) -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    spy = pd.read_csv(HIST / "SPY_daily.csv", index_col=0, parse_dates=True)
    if cutoff is not None:
        spy = spy[spy.index <= cutoff]
    cal = spy.index
    spy_ok = spy["close"] > spy["close"].rolling(200).mean()
    spy_r20 = spy["close"] / spy["close"].shift(20) - 1
    out = {"SPY": spy}
    for tk in tickers:
        p = HIST / f"{tk}_daily.csv"
        if tk == "SPY" or not p.exists():
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        div = df["dividend"].reindex(cal).fillna(0.0) if "dividend" in df else 0.0
        df = df[["open", "high", "low", "close", "volume"]].reindex(cal).ffill()
        df["dividend"] = div
        out[tk] = indicators(df, spy_ok, spy_r20)
    return cal, out


# ----------------------------------------------------------------------------- live run
def now_et() -> pd.Timestamp:
    return pd.Timestamp.now(tz=ET)


def finished_days(cal: pd.DatetimeIndex) -> list[pd.Timestamp]:
    n = now_et()
    today = pd.Timestamp(n.date())
    return [d for d in cal if d < today or (d == today and n.time() >= BAR_DONE)]


def state_path(bot: str) -> Path:
    return LIVE / bot / "state.json"


def load_state(bot: str) -> dict:
    return json.loads(state_path(bot).read_text(encoding="utf-8"))


def save_state(bot: str, st: dict) -> None:
    d = LIVE / bot
    d.mkdir(parents=True, exist_ok=True)
    state_path(bot).write_text(json.dumps(st, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(st.get("closed", [])).to_csv(d / "trades.csv", index=False)
    pd.DataFrame(st["equity"]).to_csv(d / "equity.csv", index=False)


_PEERS: dict = {}


def _repick_day(cal: pd.DatetimeIndex, day) -> pd.Timestamp:
    """The last peer re-pick day on or before `day` (every 21 trading days from 2019-01-03)."""
    old = pd.read_csv(ROOT / "data" / "history_sp2019" / "SPY_daily.csv", index_col=0,
                      parse_dates=True).index if (ROOT / "data" / "history_sp2019").exists() else cal[:0]
    master = old.union(cal)
    pos = master.get_loc(day) - master.get_loc(GROUP_ANCHOR)
    return master[master.get_loc(day) - pos % GROUP_REPICK]


def group_counts(frames: dict, day) -> dict[str, int]:
    """For every stock: how many of its 5 most correlated stocks (daily returns over the past
    year, re-picked every 21 trading days) had a B signal with grade >= 2 in the last 6 days."""
    tks = [tk for tk in frames if tk != "SPY"]
    cal = frames["SPY"].index
    rp = _repick_day(cal, day)
    key = (rp, tuple(tks))
    if key not in _PEERS:
        C = np.column_stack([frames[tk]["close"].to_numpy(float) for tk in tks])
        R = np.vstack([np.full(len(tks), np.nan), C[1:] / C[:-1] - 1])
        i = cal.get_loc(rp)
        win = np.nan_to_num(R[max(i - GROUP_LOOKBACK + 1, 0):i + 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            cor = np.corrcoef(win.T)
        np.fill_diagonal(cor, -np.inf)
        cor = np.nan_to_num(cor, nan=-np.inf)
        _PEERS.clear()
        _PEERS[key] = np.argsort(-cor, axis=1)[:, :GROUP_PEERS]
    peers = _PEERS[key]
    j = cal.get_loc(day)
    lo = max(j - GROUP_WINDOW, 0)
    hot = np.array([bool((frames[tk]["B"].to_numpy(bool)[lo:j + 1]
                          & (frames[tk]["grade"].to_numpy()[lo:j + 1] >= 2)).any()) for tk in tks])
    return {tk: int(hot[peers[k]].sum()) for k, tk in enumerate(tks)}


def group_note(n: int) -> str:
    return f"; 🔗 group rebound: {n} of {GROUP_PEERS} similar stocks also bounced" if n >= 2 else ""


def candidates(frames: dict, day, sig: str, rank: str) -> list[dict]:
    out = []
    for tk, df in frames.items():
        if tk == "SPY" or day not in df.index:
            continue
        r = df.loc[day]
        if not r[sig]:
            continue
        prev = df["close"].iloc[df.index.get_loc(day) - 1]
        if r["A"] and sig != "B":
            why = (f"dip: closed back above its lower Bollinger band, in an uptrend "
                   f"({(r['close']/r['sma200']-1)*100:+.0f}% vs 200d avg)")
        else:
            why = (f"rebound: opened {(r['open']/prev-1)*100:+.1f}% over the prior close, closed "
                   f"{(r['close']/r['open']-1)*100:+.1f}% above the open, "
                   f"{abs(r['close']/r['sma200']-1)*100:.0f}% under its 200d avg")
        if sig in ("B_g3", "B75_g3"):
            why += (f"; grade 3: volume {r['vol_ratio']:.1f}x normal, SPY {r['spy_r20']*100:+.1f}% "
                    "in 20 days")
        if sig == "B75_g3":
            why += f"; {abs(r['close']/r['sma75']-1)*100:.0f}% under its 75d avg"
        out.append(dict(tk=tk, rank=float(r[rank]), atr=float(r["atr"]), close=float(r["close"]),
                        atr_pct=float(r["atr"] / r["close"] * 100), why=why))
    if out:
        grp = group_counts(frames, day)
        for c in out:
            c["group"] = grp.get(c["tk"], 0)
            c["why"] += group_note(c["group"])
    return out


def _bar(frames, day):
    def bar(tk):
        r = frames[tk].loc[day]
        return dict(open=r["open"], high=r["high"], low=r["low"], close=r["close"], atr=r["atr"])
    return bar


def _div(frames, day):
    return lambda tk: float(frames[tk].loc[day, "dividend"]) if tk in frames else 0.0


def _record(st, ds, frames, day, ev):
    st["last_day"] = ds
    st.setdefault("equity", []).append(dict(day=ds, equity=equity(st), cash=st["cash"],
                                            spy=float(frames["SPY"].loc[day, "close"]),
                                            positions=len(st["positions"])))
    st.setdefault("events", {})[ds] = ev


def catch_up_signal(bot: str, st: dict, cal, frames) -> list[str]:
    cfg, done = BOTS[bot], []
    for day in finished_days(cal):
        if day <= pd.Timestamp(st["last_day"]):
            continue
        ds = day.strftime("%Y-%m-%d")
        ev = step_day(st, ds, _bar(frames, day), _div(frames, day))
        make_plan(st, ds, candidates(frames, day, cfg["sig"], cfg["rank"]), cfg.get("conc"),
                  cfg.get("swap", False), cfg.get("wide", False))
        _record(st, ds, frames, day, ev)
        done.append(ds)
    return done


def catch_up_engine(st: dict, cal, frames, trades: dict) -> list[str]:
    done = []
    fills_by_day, exits = {}, {}
    for tk, trs in trades.items():
        for t in trs:
            if t["fill_day"]:
                fills_by_day.setdefault(t["fill_day"], {})[tk] = t
            if t["exit_day"]:
                exits.setdefault(t["exit_day"], {})[(tk, t["fill_day"])] = (t["exit_px"], t["why"])
    for day in finished_days(cal):
        if day <= pd.Timestamp(st["last_day"]):
            continue
        ds = day.strftime("%Y-%m-%d")
        rank = lambda tk, day=day: float(frames[tk].loc[day, "prev_calm"])
        ev = step_engine(st, ds, _bar(frames, day), _div(frames, day), fills_by_day.get(ds, {}),
                         exits.get(ds, {}), rank)
        _record(st, ds, frames, day, ev)
        done.append(ds)
    st["pending"] = sorted((t for trs in trades.values() for t in trs if t["pending"]),
                           key=lambda t: -float(frames[t["tk"]]["calm"].iloc[-1]))
    held = {p["tk"]: p for p in st["positions"]}
    for tk, p in held.items():                        # carry the engine's current view
        for t in trades.get(tk, []):
            if t["fill_day"] == p["buy_day"]:
                p["target"], p["stop"] = t["target"], t["stop"]
    return done


def apply_splits(st: dict, ratios: dict) -> None:
    for p in st["positions"]:
        r = ratios.get(p["tk"])
        if r:
            p["shares"] *= r
            for k in ("entry", "stop", "init_stop", "hi_close", "last", "target"):
                if k in p:
                    p[k] /= r
    for q in st.get("plan", []):
        r = ratios.get(q["tk"])
        if r:
            q["atr"] /= r


def setup(run_refresh=True):
    u = universe()
    tickers = ["SPY"] + u["ticker"].tolist()
    ratios = refresh(tickers) if run_refresh else {}
    cal, frames = load_frames(tickers)
    return u, cal, frames, ratios


def plan_allowed(last: pd.Timestamp) -> bool:
    """A plan made at `last` close may be used only if the next open is still ahead."""
    n = now_et()
    return not (n.weekday() < 5 and pd.Timestamp(n.date()) > last and n.time() >= dtime(9, 30))


def cmd_init(bot: str, cash: float, day: str | None = None) -> None:
    """day: start after the close of an earlier finished day (so a new bot can start with the
    others); the days since then are replayed with the same rules."""
    if state_path(bot).exists():
        sys.exit(f"{state_path(bot)} already exists - delete it to restart that account.")
    u, cal, frames, _ = setup()
    last = finished_days(cal)[-1] if day is None else pd.Timestamp(day)
    if last not in finished_days(cal):
        sys.exit(f"{day} is not a finished trading day")
    ds = last.strftime("%Y-%m-%d")
    spy = float(frames["SPY"].loc[last, "close"])
    st = dict(bot=bot, start_day=ds, start_cash=cash, cash=cash, positions=[], plan=[], last_day=ds,
              closed=[], skipped=[], start_spy=spy, events={},
              equity=[dict(day=ds, equity=cash, cash=cash, spy=spy, positions=0)])
    cfg = BOTS[bot]
    if cfg["kind"] == "signal" and (day is not None or plan_allowed(last)):   # a past day is replayed
        make_plan(st, ds, candidates(frames, last, cfg["sig"], cfg["rank"]), cfg.get("conc"),
                  cfg.get("swap", False), cfg.get("wide", False))
    if day is not None and cfg["kind"] == "signal":
        catch_up_signal(bot, st, cal, frames)
    if cfg["kind"] == "momentum":
        st["pick_for"], st["mom_plan"] = str(last.to_period("M") - 1), None
        if day is not None or plan_allowed(last):     # first pick at this close, bought at the next open
            plan_momentum(st, ds, momentum_scores(frames, last, cfg["look"]), cfg["top"])
            if is_month_end(last):
                st["pick_for"] = str(last.to_period("M"))
        else:                                         # too late for the next open: pick at the next close
            st["need_pick"] = True
        if day is not None:
            catch_up_momentum(bot, st, cal, frames)
    save_state(bot, st)
    n_buy = len((st.get("mom_plan") or {}).get("buy", [])) if cfg["kind"] == "momentum" else len(st["plan"])
    print(f"{cfg['name']}: started with ${cash:,.0f} after the close of {ds}; {n_buy} buys planned")


def cmd_run(kind: str) -> None:
    u, cal, frames, ratios = setup()
    states, stopped = {}, []
    for bot, cfg in BOTS.items():
        if not state_path(bot).exists():
            continue
        if cfg.get("stopped"):                        # no longer trading; state kept as it was
            stopped.append((bot, load_state(bot)))
            continue
        st = load_state(bot)
        apply_splits(st, ratios)
        if cfg["kind"] == "signal":
            done = catch_up_signal(bot, st, cal, frames)
        elif cfg["kind"] == "momentum":
            done = catch_up_momentum(bot, st, cal, frames)
        else:
            cutoff = finished_days(cal)[-1].strftime("%Y-%m-%d")
            start = (pd.Timestamp(st["start_day"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            trades = all_engine_trades([t for t in u["ticker"] if t in frames], start, cutoff)
            done = catch_up_engine(st, cal, frames, trades)
        save_state(bot, st)
        states[bot] = (st, done)
    try:                                              # Momentum 3 Markets (scripts/live_mix.py), own data
        from scripts import live_mix
        extra = live_mix.run(kind)
    except Exception as e:                            # never lose the other bots' report over it
        import traceback
        traceback.print_exc()
        extra = dict(row=f"| **Momentum 3 Markets** | error | | | | |", section=[f"## Momentum 3 Markets", "",
                     f"Run failed: {type(e).__name__}: {e}", ""])
    write_report(kind, states, u, frames, extra, stopped)


# ----------------------------------------------------------------------------- reports
def _money(x: float) -> str:
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


def _next_session(last_day: str) -> str:
    return (pd.Timestamp(last_day) + pd.offsets.BDay(1)).strftime("%a %b %d")


def earnings_soon(tickers: list[str], after: str, days: int = 7) -> dict[str, str]:
    """Next earnings date in the `days` after the last finished day (best effort)."""
    out = {}
    try:
        import yfinance as yf
        first = pd.Timestamp(after) + pd.Timedelta(days=1)
        for tk in tickers:
            try:
                for d in (yf.Ticker(tk).calendar or {}).get("Earnings Date") or []:
                    d = pd.Timestamp(d)
                    if first <= d <= first + pd.Timedelta(days=days):
                        out[tk] = d.strftime("%a %b %d")
                        break
            except Exception:
                pass
    except Exception:
        pass
    return out


def _bot_section(bot: str, st: dict, kind: str, events: list, info: pd.DataFrame,
                 earnings: dict) -> list[str]:
    cfg = BOTS[bot]
    if cfg["kind"] == "momentum":
        return _mom_section(bot, st, kind, events, info, earnings)
    name = lambda tk: info["name"].get(tk, "") if tk in info.index else ""
    sector = lambda tk: info["sector"].get(tk, "") if tk in info.index else ""
    eq = equity(st)
    L = [f"## {cfg['name']}", "", f"_{cfg['about']}_", ""]
    if kind == "close":
        L.append("**Today**")
        for e in events:
            if e["kind"] == "buy":
                tgt = f", target ${e['target']:.2f}" if e.get("target") else ""
                L.append(f"- **Bought {e['tk']}** at ${e['price']:.2f} ({_money(e['size'])}), "
                         f"stop ${e['stop']:.2f} ({(e['stop']/e['price']-1)*100:+.1f}%){tgt}")
            elif e["kind"] == "sell":
                L.append(f"- **Sold {e['tk']}** at ${e['sell_px']:.2f}: {e['pct']:+.1f}% "
                         f"({_money(e['pnl'])}), {e['why']}, held since {e['buy_day']}")
            elif e["kind"] == "stop_up":
                L.append(f"- Stop raised on {e['tk']}: ${e['old']:.2f} → ${e['new']:.2f}")
            elif e["kind"] == "dividend":
                L.append(f"- Dividend from {e['tk']}: {_money(e['amount'])}")
        if not [e for e in events if e["kind"] != "skip"]:
            L.append("- Nothing happened.")
        L.append("")
    if st["positions"]:
        eng = BOTS[bot]["kind"] == "engine"
        L += ["**Holding**", "", "| Stock | Bought | Last | Gain | Sell low (stop) | Room | "
              + ("Sell high (target) | " if eng else "") + "Sell by |",
              "|---|---|---|---|---|---|" + ("---|" if eng else "") + "---|"]
        limit = 15 if eng else MAX_DAYS
        for p in sorted(st["positions"], key=lambda p: p["buy_day"]):
            last = p.get("last", p["entry"])
            left = max((p.get("max_days", limit) if not eng else limit) - max(p["days"], 0), 0)
            sell_by = (pd.Timestamp(st["last_day"]) + pd.offsets.BDay(left)).strftime("%b %d")
            room = (p["stop"] / last - 1) * 100
            er = f" 📅 earnings {earnings[p['tk']]}" if p["tk"] in earnings else ""
            gr = " 🔗" if p.get("group", 0) >= 2 else ""
            L.append(f"| **{p['tk']}**{gr} {name(p['tk'])}{er} | {p['buy_day'][5:]} @ ${p['entry']:.2f} "
                     f"| ${last:.2f} | {(last/p['entry']-1)*100:+.1f}% "
                     f"({_money(p['shares']*(last-p['entry']))}) | ${p['stop']:.2f}"
                     f"{' ↑' if p['stop'] > p['init_stop'] + 1e-9 else ''} "
                     f"| {room:.1f}%{' ⚠️' if room > -2 else ''} | "
                     + (f"${p['target']:.2f} ({(p['target']/last-1)*100:+.1f}%) | " if eng else "")
                     + f"{sell_by} |")
        L.append("")
    else:
        L += ["**Holding:** nothing.", ""]
    if cfg["kind"] == "signal":
        when = "next open" if kind == "close" else "today's open"
        for x in st.get("sell_plan", []):
            L += [f"**Selling {x['tk']} at the {when}** to make room for {x['for_tk']} (swap: it is "
                  "losing and less beaten-down than the new pick)", ""]
        if st["plan"]:
            L += [f"**Buying at {when}** (price = the opening price; stop = open − 2×ATR)", "",
                  "| Stock | Sector | Why | Amount | Stop if it opens at the last close |",
                  "|---|---|---|---|---|"]
            for q in st["plan"]:
                er = f" 📅 earnings {earnings[q['tk']]}" if q["tk"] in earnings else ""
                L.append(f"| **{q['tk']}** {name(q['tk'])}{er} | {sector(q['tk'])} | {q['why']} "
                         f"| {_plan_amount(q)} | ~${q['close']-STOP_ATR*q['atr']:.2f} "
                         f"({-STOP_ATR*q['atr_pct']:.1f}%) |")
            L.append("")
        else:
            L += [f"**Buying at {when}:** nothing ("
                  + ("no free slot" if len(st["positions"]) >= SLOTS else "no signal") + ").", ""]
    else:
        pend = st.get("pending", [])
        L += ["**Buying:** this bot decides during the day — an 'immediate' plan buys at that "
              "day's close; a breakout order buys if the stock breaks above its trigger and then "
              "dips back to the entry price. Only stocks that fill while a slot is free are bought.", ""]
        if pend:
            L += [f"Breakout orders waiting ({len(pend)}, calmest first):", "",
                  "| Stock | Breaks above | Then buy at | Stop | Target | Since |", "|---|---|---|---|---|---|"]
            for t in pend[:10]:
                L.append(f"| {t['tk']} {name(t['tk'])} | ${t['trigger']:.2f} | ${t['entry']:.2f} "
                         f"| ${t['stop']:.2f} | ${t['target']:.2f} | {t['signal_day'][5:]} |")
            L.append("")
    if st.get("skipped"):
        sk = st["skipped"]
        L += [f"Also signalled, no slot left ({len(sk)}): {', '.join(sk[:12])}"
              + (" …" if len(sk) > 12 else ""), ""]
    closed = st.get("closed", [])
    if closed:
        recent = closed[::-1][:SOLD_ROWS]
        L += [f"**Sold** (last {len(recent)} of {len(closed)}, newest first; all in trades.csv)", "",
              "| Stock | Bought | Sold | Result | Why |", "|---|---|---|---|---|"]
        for t in recent:
            L.append(f"| **{t['tk']}** {name(t['tk'])} | {t['buy_day'][5:]} @ ${t['buy_px']:.2f} "
                     f"| {t['sell_day'][5:]} @ ${t['sell_px']:.2f} | {t['pct']:+.1f}% ({_money(t['pnl'])}) "
                     f"| {t['why']} |")
        w = sum(t["pct"] > 0 for t in closed)
        L += ["", f"Closed so far: {len(closed)} trades, {w} winners, average "
              f"{np.mean([t['pct'] for t in closed]):+.1f}%, total {_money(sum(t['pnl'] for t in closed))}.", ""]
    return L


def _mom_section(bot: str, st: dict, kind: str, events: list, info: pd.DataFrame, earnings: dict) -> list[str]:
    cfg = BOTS[bot]
    name = lambda tk: info["name"].get(tk, "") if tk in info.index else ""
    sector = lambda tk: info["sector"].get(tk, "") if tk in info.index else ""
    L = [f"## {cfg['name']}", "", f"_{cfg['about']}_", ""]
    if kind == "close":
        L.append("**Today**")
        for e in events:
            if e["kind"] == "buy":
                L.append(f"- **Bought {e['tk']}** at ${e['price']:.2f} ({_money(e['size'])}), {e.get('why', '')}")
            elif e["kind"] == "sell":
                L.append(f"- **Sold {e['tk']}** at ${e['sell_px']:.2f}: {e['pct']:+.1f}% ({_money(e['pnl'])}), "
                         f"{e['why']}, held since {e['buy_day']}")
            elif e["kind"] == "topup":
                L.append(f"- Added {_money(e['size'])} to {e['tk']} (idle cash reinvested)")
            elif e["kind"] == "dividend":
                L.append(f"- Dividend from {e['tk']}: {_money(e['amount'])}")
        if not events:
            L.append("- Nothing happened.")
        L.append("")
    if st["positions"]:
        eq = equity(st)
        L += ["**Holding**", "", "| Stock | Sector | Bought | Last | Gain | Share of account |",
              "|---|---|---|---|---|---|"]
        for p in sorted(st["positions"], key=lambda p: -p["shares"] * p.get("last", p["entry"])):
            last = p.get("last", p["entry"])
            er = f" 📅 earnings {earnings[p['tk']]}" if p["tk"] in earnings else ""
            L.append(f"| **{p['tk']}** {name(p['tk'])}{er} | {sector(p['tk'])} | {p['buy_day'][5:]} @ ${p['entry']:.2f} "
                     f"| ${last:.2f} | {(last/p['entry']-1)*100:+.1f}% ({_money(p['shares']*(last-p['entry']))}) "
                     f"| {p['shares']*last/eq*100:.0f}% |")
        L.append("")
    else:
        L += ["**Holding:** nothing yet.", ""]
    mp = st.get("mom_plan")
    when = "next open" if kind == "close" else "today's open"
    if mp:
        if mp["sell"]:
            L.append(f"**Selling at the {when}** (dropped out of the top {cfg['top']}): " + ", ".join(mp["sell"]))
        if mp["buy"]:
            L.append(f"**Buying at the {when}** (cash split evenly): "
                     + ", ".join(f"{tk} {name(tk)} ({mp['why'].get(tk, '')})" for tk in mp["buy"]))
        if not mp["sell"] and not mp["buy"]:
            L.append(f"**Re-pick on {mp['day']}:** no change, all holdings are still in the top {cfg['top']}.")
        L.append("")
    last_day = pd.Timestamp(st["last_day"])
    nxt = last_day + pd.offsets.BMonthEnd(1 if is_month_end(last_day) else 0)
    L += [f"Next re-pick: after the close of {nxt.strftime('%a %b %d')} (trades at the next open). "
          f"Last re-pick: {st.get('last_pick', '—')}.", ""]
    rk = st.get("ranking") or []
    if rk:
        held = {p["tk"] for p in st["positions"]}
        L += [f"**Ranking at the last close** (9-month gain; the top {cfg['top']} are what it would hold now)", "",
              "| # | Stock | Sector | 9-month gain | |", "|---|---|---|---|---|"]
        for k, r in enumerate(rk, 1):
            mark = "held" if r["tk"] in held else ("would buy" if k <= cfg["top"] else "")
            L.append(f"| {k} | **{r['tk']}** {name(r['tk'])} | {sector(r['tk'])} | {r['gain']:+.0f}% | {mark} |")
        L.append("")
    closed = st.get("closed", [])
    if closed:
        recent = closed[::-1][:SOLD_ROWS]
        L += [f"**Sold** (last {len(recent)} of {len(closed)}, newest first)", "",
              "| Stock | Bought | Sold | Result |", "|---|---|---|---|"]
        for t in recent:
            L.append(f"| **{t['tk']}** | {t['buy_day'][5:]} @ ${t['buy_px']:.2f} | {t['sell_day'][5:]} @ "
                     f"${t['sell_px']:.2f} | {t['pct']:+.1f}% ({_money(t['pnl'])}) |")
        L.append("")
    return L


def _plan_amount(q: dict) -> str:
    if q.get("target") is not None:
        return f"up to {_money(q['target'])} (after selling {q['swap_for']})"
    return _money(q["size"])


def _who_holds(states: dict) -> list[str]:
    """One row per stock that any bot holds or will buy: what each bot does with it."""
    rows = {}
    for bot, (st, _) in states.items():
        for p in st["positions"]:
            last = p.get("last", p["entry"])
            rows.setdefault(p["tk"], {})[bot] = f"held {(last/p['entry']-1)*100:+.1f}%"
        for q in st.get("plan", []) if BOTS[bot]["kind"] == "signal" else []:
            rows.setdefault(q["tk"], {})[bot] = f"buying {_plan_amount(q)}"
        mp = st.get("mom_plan") or {}
        for tk in mp.get("buy", []):
            rows.setdefault(tk, {})[bot] = "buying"
        for tk in mp.get("sell", []):
            rows.setdefault(tk, {})[bot] = rows.get(tk, {}).get(bot, "held") + ", selling"
    if not rows:
        return []
    bots = list(states)
    L = ["**Who holds what**", "", "| Stock | " + " | ".join(BOTS[b]["name"] for b in bots) + " |",
         "|---|" + "---|" * len(bots)]
    for tk in sorted(rows, key=lambda t: (-len(rows[t]), t)):
        L.append(f"| **{tk}** | " + " | ".join(rows[tk].get(b, "") for b in bots) + " |")
    return L + [""]


def write_report(kind: str, states: dict, u: pd.DataFrame, frames: dict, extra: dict | None = None,
                 stopped: list | None = None) -> Path:
    info = u.set_index("ticker")
    any_st = next(iter(states.values()))[0]
    last_day = any_st["last_day"]
    if kind == "premarket":
        title = f"# Live bots — before the open, {_next_session(last_day)}"
    else:
        title = f"# Live bots — after the close, {pd.Timestamp(last_day).strftime('%a %b %d')}"
    spy = frames["SPY"]
    L = [title, "", "| Bot | Account | Since start | Last day | Holding | Buys planned |",
         "|---|---|---|---|---|---|"]
    for bot, (st, _) in states.items():
        eq, e = equity(st), st["equity"]
        prev = e[-2]["equity"] if len(e) > 1 else st["start_cash"]
        k = BOTS[bot]["kind"]
        planned = (len(st["plan"]) if k == "signal" else len((st.get("mom_plan") or {}).get("buy", []))
                   if k == "momentum" else f"{len(st.get('pending', []))} orders")
        L.append(f"| **{BOTS[bot]['name']}** | {_money(eq)} | {(eq/st['start_cash']-1)*100:+.2f}% "
                 f"| {(eq/prev-1)*100:+.2f}% | {len(st['positions'])} stocks, "
                 f"{(1-(st['cash']+sum(q['size'] for q in st['plan']))/eq)*100:.0f}% invested | {planned} |")
    if extra:
        L.append(extra["row"])
    e = any_st["equity"]
    spy_prev = e[-2]["spy"] if len(e) > 1 else any_st["start_spy"]
    L.append(f"| SPY (benchmark) | | {(e[-1]['spy']/any_st['start_spy']-1)*100:+.2f}% "
             f"| {(e[-1]['spy']/spy_prev-1)*100:+.2f}% | | |")
    if stopped:
        L += ["", "Stopped on " + BOTS[stopped[0][0]]["stopped"] + " (no longer trading; shown at their last close): "
              + ", ".join(f"{BOTS[b]['name']} {(equity(st)/st['start_cash']-1)*100:+.2f}%" for b, st in stopped) + "."]
    trend = spy["close"].iloc[-1] > spy["close"].rolling(200).mean().iloc[-1]
    L += ["", f"SPY is {'above' if trend else 'below'} its 200-day average. ⚠️ = within 2% of the stop. "
          "↑ = stop has been raised. No fixed 'sell high' for Rebound / Dip & Rebound: the stop "
          "climbs behind winners.", ""]
    L += _who_holds(states)
    earnings = {}
    if kind == "premarket":
        tks = {p["tk"] for st, _ in states.values() for p in st["positions"]}
        tks |= {q["tk"] for st, _ in states.values() for q in st.get("plan", [])}
        earnings = earnings_soon(sorted(tks), last_day)
    for bot, (st, done) in states.items():
        ev = st.get("events", {}).get(done[-1], []) if done else []
        L += _bot_section(bot, st, kind, ev, info, earnings)
    if extra:
        L += extra["section"]
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"{last_day}_{kind}.md"
    text = "\n".join(L)
    out.write_text(text, encoding="utf-8")
    (REPORTS / "latest.md").write_text(text, encoding="utf-8")
    notify(text, kind)
    print(text)
    return out


def notify(text: str, kind: str) -> None:
    """Optional push: data/live/notify.json with {"ntfy_topic": "..."} sends the report to
    the ntfy phone app. Nothing is sent unless that file exists."""
    cfg = LIVE / "notify.json"
    if not cfg.exists():
        return
    try:
        import requests
        c = json.loads(cfg.read_text(encoding="utf-8"))
        if c.get("ntfy_topic"):
            requests.post(f"https://ntfy.sh/{c['ntfy_topic']}", data=text.encode("utf-8"), timeout=20,
                          headers={"Title": f"Live bots {kind}", "Markdown": "yes"})
    except Exception as e:                                   # never fail the run over a push
        print(f"notify failed: {e}")


# ----------------------------------------------------------------------------- self-test
def cmd_selftest() -> None:
    """Replay the live engines over the saved 2019 S&P 500 data and compare with pool()."""
    from scripts import results_store as rs
    data, sigs, ranks, spy = rs.load()
    cal = next(iter(data.values()))[0].index
    divs = rs.load_divs(data, cal)
    st0 = 1000 * len(data)
    spy_ok = spy["close"] > spy["close"].rolling(200).mean()
    spy_r20 = spy["close"] / spy["close"].shift(20) - 1
    frames = {tk: indicators(df[["open", "high", "low", "close", "volume"]].copy(), spy_ok, spy_r20)
              for tk, (df, _f) in data.items()}
    for tk, df in frames.items():
        assert np.array_equal(df["B"].to_numpy(bool), sigs[tk]["B"]), tk
        assert np.array_equal(df["AB"].to_numpy(bool), sigs[tk]["A|B"]), tk
        assert np.array_equal(df["B_g3"].to_numpy(bool), sigs[tk]["B_g3"]), tk
    o = {tk: df[["open", "high", "low", "close", "atr"]].to_numpy(float) for tk, df in frames.items()}
    bar = lambda i: (lambda tk: dict(zip(("open", "high", "low", "close", "atr"), o[tk][i])))
    div = lambda i: (lambda tk: float(divs[tk][i]) if tk in divs else 0.0)
    for bot, sig, rank, ref_sig, ref_rank in (("rebound", "B", "calm", "B", "calm"),
                                              ("dip_rebound", "AB", "a_then_calm", "A|B", "a_then_calm"),
                                              ("rebound_select", "B_g3", "calm", "B_g3", "calm"),
                                              ("rebound_select_50", "B_g3", "calm", "B_g3", "calm"),
                                              ("rebound_select_100", "B_g3", "calm", "B_g3", "calm"),
                                              ("rebound_select_50_swap", "B_g3", "deep", None, None),
                                              ("rebound_select_50_wide", "B_g3", "calm", None, None),
                                              ("rebound_select_50_75d", "B75_g3", "calm", None, None)):
        conc, swap, wide = BOTS[bot].get("conc"), BOTS[bot].get("swap", False), BOTS[bot].get("wide", False)
        if wide and "grp" not in locals():
            sig_days = sorted({i for tk, df in frames.items() for i in np.flatnonzero(df["B_g3"].to_numpy(bool))})
            fr = dict(frames, SPY=spy)
            grp = {i: group_counts(fr, cal[i]) for i in sig_days if rs.START <= i < len(cal) - 1}
        sg = {tk: df[sig].to_numpy(bool) for tk, df in frames.items()}
        rk = {tk: df[rank].to_numpy(float) for tk, df in frames.items()}
        st = dict(cash=float(st0), positions=[], plan=[], closed=[])
        for i in range(rs.START, len(cal)):
            ds = str(cal[i].date())
            step_day(st, ds, bar(i), div(i))
            make_plan(st, ds, [dict(tk=tk, rank=rk[tk][i], atr=o[tk][i][4],
                                    group=grp[i][tk] if wide else 0) for tk in sg if sg[tk][i]]
                      if i < len(cal) - 1 else [], conc, swap, wide)
        a = {(t["tk"], t["buy_day"]) for t in st["closed"]} | {(p["tk"], p["buy_day"]) for p in st["positions"]}
        if wide:
            from scripts import pair_account as pa, verify_independent as vi
            log = []
            conf = {(tk, i) for i, g in grp.items() for tk, n in g.items() if n >= 2}
            r = pa.simulate(*vi.load(set()), conc, conf, "5 ATR / 40d", "confirmed", False, slip=0.0, log=log)
            ref = dict(final=st0 * (1 + r["total"] / 100))
            b = set(log)
        elif sig == "B75_g3":
            from scripts import sma_study as sm, verify_independent as vi
            log = []
            cal_v, S_v, r20_v = vi.load(set())
            sm.prepare(S_v)
            r = sm.simulate(cal_v, S_v, r20_v, 75, 200, 0.20, conc=conc, slip=0.0, log=log)
            ref = dict(final=st0 * (1 + r["total"] / 100))
            b = set(log)
        elif swap:
            from scripts import swap_study as ss, verify_independent as vi
            log = []
            r = ss.simulate(*vi.load(set()), conc, "deep", "score_loser", slip=0.0, log=log)
            ref = dict(final=st0 * (1 + r["total"] / 100))
            b = set(log)
        else:
            log = []
            ref = rs.pool(data, sigs, ranks[ref_rank], ref_sig, rs.RUN, 10, False, {}, st0, next_open=True,
                          log=log, divs=divs, conc=conc)
            b = {(r["ticker"], str(r["buy_day"].date())) for r in log}
        print(f"{BOTS[bot]['name']}: live {(equity(st)/st0-1)*100:+.1f}% vs backtest "
              f"{(ref['final']/st0-1)*100:+.1f}%; same trades {len(a & b)}, only live {len(a-b)}, "
              f"only backtest {len(b-a)}")
    # Original: the saved engine trades (bots_sp2019_trades_honest.pkl) through step_engine
    bots = pickle.load(open(rs.ROOT / "data" / "bots_sp2019_trades_honest.pkl", "rb"))
    fills, exits = {}, {}
    for tk in data:
        for d0, (fd, entry, k, px) in bots.get(tk, {}).items():
            fills.setdefault(fd, {})[tk] = dict(entry=entry, stop=0.0, target=0.0, bot="", signal_day="")
            exits.setdefault(k, {})[(tk, str(cal[fd].date()))] = (px, "")
    st = dict(cash=float(st0), positions=[], plan=[], closed=[])
    pc = {tk: df["prev_calm"].to_numpy(float) for tk, df in frames.items()}
    for i in range(rs.START, len(cal)):
        f_today = fills.get(i, {}) if i < len(cal) - 1 else {}
        step_engine(st, str(cal[i].date()), bar(i), div(i), f_today, exits.get(i, {}),
                    lambda tk, i=i: pc[tk][i])
    fixed = {tk: bots.get(tk, {}) for tk in data}
    log = []
    ref = rs.pool(data, sigs, ranks["prev_calm"], "A|B", None, 10, False, {}, st0, fixed_trades=fixed,
                  log=log, divs=divs)
    a = {(t["tk"], t["buy_day"]) for t in st["closed"]} | {(p["tk"], p["buy_day"]) for p in st["positions"]}
    b = {(r["ticker"], str(r["buy_day"].date())) for r in log}
    print(f"Original: live {(equity(st)/st0-1)*100:+.1f}% vs backtest {(ref['final']/st0-1)*100:+.1f}%; "
          f"same trades {len(a & b)}, only live {len(a-b)}, only backtest {len(b-a)}")


def selftest_momentum() -> None:
    """The live momentum code over the saved 2019 S&P 500 data vs scripts/momentum_study.simulate
    (no slippage, $0.02/share on sales, like the live accounts)."""
    from scripts import momentum_study as ms
    from scripts import swap_study as ss
    from scripts import verify_independent as vi
    ms._init("us")
    cal, S, r20 = ms._G["d"]
    ss.SPREAD = SPREAD
    frames = {tk: pd.DataFrame({"open": s["o"], "high": s["h"], "low": s["l"], "close": s["c"]}, index=cal)
              for tk, s in S.items()}
    bar = lambda i: (lambda tk: dict(open=S[tk]["o"][i], close=S[tk]["c"][i]))
    div = lambda i: (lambda tk: float(S[tk]["div"][i]))
    st0 = 1000.0 * len(S)
    for bot in ("momentum_10", "momentum_7"):
        cfg = BOTS[bot]
        ref = ms.simulate(cal, S, r20, ms._G["F"], base="mom", top=cfg["top"], look=cfg["look"], skip=0,
                          slip=0.0, live=ms._G["live"])
        st = dict(cash=st0, positions=[], plan=[], closed=[], mom_plan=None)
        t0 = vi.FIRST_DAY - 1
        plan_momentum(st, str(cal[t0].date()), momentum_scores(frames, cal[t0], cfg["look"]), cfg["top"])
        for i in range(vi.FIRST_DAY, len(cal)):
            step_momentum(st, str(cal[i].date()), bar(i), div(i))
            if i < len(cal) - 1 and cal[i + 1].month != cal[i].month:
                plan_momentum(st, str(cal[i].date()), momentum_scores(frames, cal[i], cfg["look"]), cfg["top"])
        print(f"{cfg['name']}: live {(equity(st)/st0-1)*100:+.1f}% vs backtest {ref['total']:+.1f}%; "
              f"sales {len(st['closed'])}", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "close", "premarket", "selftest", "selftest_momentum"])
    ap.add_argument("bot", nargs="?", choices=list(BOTS))
    ap.add_argument("--cash", type=float, default=100_000)
    ap.add_argument("--day", help="init only: start after the close of this earlier day (YYYY-MM-DD)")
    a = ap.parse_args()
    if a.cmd == "init":
        cmd_init(a.bot, a.cash, a.day)
    elif a.cmd == "selftest":
        cmd_selftest()
        selftest_momentum()
    elif a.cmd == "selftest_momentum":
        selftest_momentum()
    else:
        cmd_run(a.cmd)


if __name__ == "__main__":
    main()
