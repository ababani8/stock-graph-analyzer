"""Day-by-day replay of the swing bots on real daily history.

Each day the engine sees only data up to that day (no lookahead), exactly like
backtest.py. When a bot rule fires, the trade is followed day by day under both
exit policies:
  * FIXED   - the swing bots' rule: stop / target / expiry never change.
  * MANAGED - breakeven at +1R, trail at +1.5R, tighten on a trend flip
              (manage.py rules, adapted to daily bars).

Prices come from the frozen snapshot in data/history/ (falls back to a
download). The engine's per-day output is computed once per ticker and saved
in .cache/plans/, so exit-rule experiments rerun in seconds.

Usage:
    python -m scripts.replay AAPL                    # list every trade in the window
    python -m scripts.replay AAPL --show 2           # full timeline of trade #2
    python -m scripts.replay AAPL --target-pct 10    # experiment: fixed +10% target
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.pop("DATABASE_URL", None)

import pandas as pd  # noqa: E402

from stockanalyzer.analysis.engine import analyze_timeframe  # noqa: E402
from stockanalyzer.analysis.signals import Direction  # noqa: E402
from stockanalyzer.data.schema import Timeframe, validate_ohlcv  # noqa: E402
from stockanalyzer.explain.swing import build_swing_plan  # noqa: E402
from stockanalyzer.explain.usecase import UseCase  # noqa: E402
from stockanalyzer.strategy import SwingPace  # noqa: E402
from stockanalyzer.verdict.aggregate import build_verdict  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HISTORY = Path(os.environ.get("REPLAY_HISTORY", ROOT / "data" / "history"))  # frozen snapshot
CACHE = ROOT / ".cache" / "replay"           # fresh downloads
PLANS = ROOT / ".cache" / "plans"            # saved engine output per ticker/day
START = 252                                  # one year of history before day one
HORIZON = 10                                 # trading days a standard swing gets
EXPIRY = int(HORIZON * 1.5)                  # bots' expiry factor
CONFIRM = 0.002                              # breakout must clear trigger by 0.2%
SPREAD = 0.02                                # $/share friction (store._SPREAD_PER_SHARE)


# ---------------------------------------------------------------- data ---- #
def load_daily(ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Daily bars: frozen snapshot first, else download 2y into .cache/replay/."""
    snap = HISTORY / f"{ticker}_daily.csv"
    if snap.exists() and not refresh:
        return pd.read_csv(snap, index_col=0, parse_dates=True)
    import yfinance as yf
    CACHE.mkdir(parents=True, exist_ok=True)
    df = yf.download(ticker, period="2y", interval="1d", auto_adjust=False,
                     progress=False, threads=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    df.to_csv(CACHE / f"{ticker}_daily.csv")
    print(f"(downloaded {len(df)} bars for {ticker})")
    return df


def as_of(df: pd.DataFrame, t: int) -> dict:
    """The multi-timeframe view the app would have had on day t."""
    out = {}
    for tf, lookback in ((Timeframe.M1, 22), (Timeframe.M6, 126), (Timeframe.Y1, 252)):
        sl = df.iloc[max(0, t + 1 - lookback):t + 1]
        if len(sl) >= 20:
            try:
                out[tf] = analyze_timeframe(validate_ohlcv(sl.copy()))
            except Exception:
                pass
    return out


def plan_for(df, t):
    reports = as_of(df, t)
    dec = reports.get(Timeframe.M1)
    if dec is None:
        return None, reports
    inv = round((build_verdict(reports).score + 1) / 2 * 100)
    plan = build_swing_plan(dec, UseCase.BUY, SwingPace.STANDARD,
                            all_reports=reports, context={"investor_pct": inv})
    return plan, reports


@dataclass
class DayView:
    """What the engine said on one day — everything the replay needs later."""
    plan: object
    investor_pct: int
    atr: float | None
    ema8: float | None
    flip_bear: float | None      # trend-change confidence if flipping bearish


def precompute(ticker: str, df: pd.DataFrame, start: int = START) -> dict[int, DayView]:
    """Engine output for every day from `start`, saved to .cache/plans/."""
    PLANS.mkdir(parents=True, exist_ok=True)
    key = f"{ticker}_{df.index[-1].date()}_{len(df)}_{start}"
    path = PLANS / f"{key}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    out: dict[int, DayView] = {}
    for t in range(start, len(df)):
        plan, reports = plan_for(df, t)
        m1 = reports.get(Timeframe.M1)
        atr = ema8 = flip = None
        if m1 is not None:
            atr = float(m1.df["atr"].iloc[-1])
            ema8 = float(m1.df["ema8"].iloc[-1])
            tc = m1.trend_change
            if tc.likely and tc.direction == Direction.BEAR:
                flip = float(tc.score)
        inv = round((build_verdict(reports).score + 1) / 2 * 100) if reports else 50
        out[t] = DayView(plan, inv, atr, ema8, flip)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def which_bot(plan) -> str | None:
    """Same entry rules as radar_worker.run_automatic_bots (first match wins)."""
    if plan is None or not plan.actionable:
        return None
    if plan.go:
        return "bot-GO"
    if plan.score >= 70 and plan.kind == "immediate":
        return "bot-70"
    if plan.kind == "breakout_wait" and plan.score >= 55:
        return "bot-BRK"
    return None


# --------------------------------------------------------------- trade ---- #
@dataclass
class Trade:
    bot: str
    signal_day: int
    plan: object
    entry: float
    init_stop: float
    target: float
    fill_day: int | None = None
    events: list[tuple[str, str]] = field(default_factory=list)   # (date, text)
    fixed: tuple[int, float, str] | None = None     # (day, price, reason)
    managed: tuple[int, float, str] | None = None
    status: str = "pending"


def d(df, t) -> str:
    return str(df.index[t].date())


@dataclass(frozen=True)
class ExitRules:
    """Exit-rule experiments for the FIXED/strategy track. Defaults = the bots."""
    target_pct: float | None = None   # fixed target % instead of the engine's
    no_target: bool = False           # no target: trailing stop only
    partial: bool = False             # sell half at target, trail the rest
    expiry: int | None = EXPIRY       # max trading days held (None = no limit)
    stop_mult: float | None = None    # initial stop = entry - mult x daily ATR (bots: 1.2)
    trail_atr: float = 3.0            # trailing distance: highest close - N x ATR
    honest_fills: bool = False        # a drop through entry AND stop = filled then stopped
                                      # (not cancelled); stops fill at the open if it gaps below

    def label(self) -> str:
        parts = []
        if self.target_pct is not None:
            parts.append(f"target +{self.target_pct:g}%")
        if self.no_target:
            parts.append(f"no target, trail {self.trail_atr:g}xATR")
        if self.partial:
            parts.append(f"half at target, trail rest {self.trail_atr:g}xATR")
        if self.expiry != EXPIRY:
            parts.append(f"expiry {self.expiry or 'none'}")
        if self.stop_mult:
            parts.append(f"stop {self.stop_mult:g}xATR")
        return ", ".join(parts) or "baseline (bots' rules)"


BASELINE = ExitRules()


def follow(df, tr: Trade, pre: dict[int, DayView], verbose_engine: bool = False,
           rules: ExitRules = BASELINE) -> None:
    """Walk forward from the signal day: fill, then both exit policies."""
    if rules.no_target:
        rules = ExitRules(**{**rules.__dict__, "expiry": None}) if rules.expiry == EXPIRY else rules
    p = tr.plan
    n = len(df)
    t = tr.signal_day
    if p.kind == "immediate":
        tr.fill_day = t
        tr.status = "open"
        tr.events.append((d(df, t), f"BUY filled at close ${tr.entry:.2f}"))
    else:
        broke = False
        for k in range(t + 1, min(n, t + 1 + EXPIRY)):
            hi, lo = float(df["high"].iloc[k]), float(df["low"].iloc[k])
            if not broke:
                if hi >= p.trigger * (1 + CONFIRM):
                    broke = True
                    tr.events.append((d(df, k), f"breakout confirmed: high ${hi:.2f} cleared "
                                      f"trigger ${p.trigger:.2f} +0.2% -> now wait for retest"))
                    if lo <= tr.entry:     # same-bar throwback
                        tr.fill_day = k
                        if rules.honest_fills and lo <= tr.init_stop:
                            tr.fixed = (k, tr.init_stop, "stopped on fill day")
                        break
                continue
            if lo <= tr.init_stop and rules.honest_fills:
                o_k = float(df["open"].iloc[k])
                tr.fill_day = k
                if o_k <= tr.init_stop:          # opened below the stop: buy and sell at the open
                    tr.entry = o_k
                    tr.fixed = (k, o_k, "opened below stop")
                else:                            # bought at entry on the way down, then stopped
                    tr.entry = min(tr.entry, o_k)
                    tr.fixed = (k, tr.init_stop, "stopped on fill day")
                break
            if lo <= tr.init_stop:
                tr.events.append((d(df, k), "broke out then collapsed through stop "
                                  "before retest -> order CANCELLED (no loss)"))
                tr.status = "cancelled"
                return
            if lo <= tr.entry:
                tr.fill_day = k
                break
        if tr.fill_day is None:
            tr.status = "expired_unfilled"
            tr.events.append((d(df, min(n - 1, t + EXPIRY)),
                              "order expired unfilled (no break, or ran away without retest)"))
            return
        tr.status = "open"
        tr.events.append((d(df, tr.fill_day), f"BUY filled on retest at ${tr.entry:.2f}"))

    risk = tr.entry - tr.init_stop
    m_stop = tr.init_stop
    highest = tr.entry
    f_open = m_open = True
    if tr.fixed:                                  # honest fill: stopped on the fill day
        tr.managed = tr.fixed
        f_open = m_open = False
    f_stop, f_high, half_sold = tr.init_stop, tr.entry, False
    sold: list[tuple[float, float]] = []          # (fraction, price)
    why = ""
    for k in range(tr.fill_day + 1, n):
        o, hi, lo, c = (float(df[x].iloc[k]) for x in ("open", "high", "low", "close"))
        held = k - tr.fill_day
        day = d(df, k)
        tr.events.append((day, f"day {held:>2}: O {o:.2f} H {hi:.2f} L {lo:.2f} C {c:.2f}  "
                               f"({(c/tr.entry-1)*100:+.1f}%)"))

        # FIXED policy (or the experiment's exit rules): stop first
        # (conservative), then target, then expiry; optional trailing stop.
        if f_open:
            runner = rules.no_target or half_sold
            if lo <= f_stop:
                why = "trailing stop hit" if f_stop > tr.init_stop else "stop hit"
                if half_sold:
                    why = "half at target, rest " + why
                sold.append((1 - sum(x[0] for x in sold),
                             min(o, f_stop) if rules.honest_fills else f_stop))
                f_open = False
            elif not runner and hi >= tr.target:
                if rules.partial:
                    sold.append((0.5, tr.target))
                    half_sold = True
                    f_stop = max(f_stop, tr.entry)
                    tr.events.append((day, f"   STRATEGY sells HALF at target ${tr.target:.2f}; "
                                      f"rest trails, stop now ${f_stop:.2f}"))
                else:
                    sold.append((1.0, tr.target)); why = "target hit"; f_open = False
            elif not runner and rules.expiry and held >= rules.expiry:
                sold.append((1.0, c)); why = f"expired after {rules.expiry} days"; f_open = False
            if not f_open:
                avg = sum(f * px for f, px in sold)
                tr.fixed = (k, avg, why)
                tr.events.append((day, f"   STRATEGY -> SELL, avg exit ${avg:.2f} ({why})"))
            elif (rules.no_target or half_sold) and pre.get(k) and pre[k].atr:
                f_high = max(f_high, c)
                trail = f_high - rules.trail_atr * pre[k].atr
                if half_sold:
                    trail = max(trail, tr.entry)
                if trail > f_stop:
                    tr.events.append((day, f"   STRATEGY trail stop ${f_stop:.2f} -> ${trail:.2f} "
                                      f"(highest close ${f_high:.2f} - {rules.trail_atr:g}x ATR)"))
                    f_stop = trail

        # MANAGED policy: check today's stop, then re-assess at the close.
        if m_open:
            if lo <= m_stop:
                why = "trailing stop hit" if m_stop > tr.init_stop else "stop hit"
                tr.managed = (k, m_stop, why); m_open = False
            elif hi >= tr.target:
                tr.managed = (k, tr.target, "target hit"); m_open = False
            elif held >= EXPIRY:
                tr.managed = (k, c, f"expired after {EXPIRY} days"); m_open = False
            if not m_open:
                tr.events.append((day, f"   MANAGED-> SELL at ${tr.managed[1]:.2f} ({tr.managed[2]})"))
            else:
                v = pre.get(k)
                highest = max(highest, c)
                r_now = (c - tr.entry) / risk
                new, why = m_stop, ""
                if v is not None and v.atr is not None:
                    if v.flip_bear is not None and v.flip_bear >= 0.6:
                        cand = c - 0.6 * v.atr
                        if cand > new:
                            new, why = cand, f"trend flipping bearish (conf {v.flip_bear:.2f}) -> tighten to test"
                    if r_now >= 1.5:
                        cand = max(highest - 3 * v.atr, v.ema8 * 0.999)
                        if cand > new:
                            new, why = cand, f"+{r_now:.1f}R -> trail under EMA8 / 3xATR"
                    elif r_now >= 1.0 and tr.entry + SPREAD > new:
                        new, why = tr.entry + SPREAD, f"+{r_now:.1f}R -> stop to breakeven"
                if new > m_stop:
                    tr.events.append((day, f"   MANAGED stop ${m_stop:.2f} -> ${new:.2f}: {why}"))
                    m_stop = new
                if verbose_engine and v is not None and v.plan is not None:
                    tr.events.append((day, f"   engine today: {v.plan.light}, score {v.plan.score}, "
                                      f"would target ${v.plan.target1:.2f}"))
        if not f_open and not m_open:
            break
    tr.status = "closed" if (tr.fixed and tr.managed) else "open"


def find_trades(df, pre: dict[int, DayView], start: int = START,
                target_pct: float | None = None,
                rules: ExitRules | None = None) -> list[Trade]:
    """Walk forward one position at a time; return every signal and its outcome.

    Entry decisions are always the engine's; `rules` only change the exit
    (target_pct is a shortcut for ExitRules(target_pct=...)).
    """
    rules = rules or ExitRules(target_pct=target_pct)
    trades: list[Trade] = []
    t = start
    while t < len(df) - 1:
        v = pre.get(t)
        plan = v.plan if v else None
        bot = which_bot(plan)
        if bot:
            target = (plan.entry * (1 + rules.target_pct / 100)
                      if rules.target_pct is not None else plan.target1)
            stop = plan.stop
            if rules.stop_mult:
                atr = (plan.entry - plan.stop) / 1.2      # engine stop = entry - 1.2 x ATR
                stop = plan.entry - rules.stop_mult * atr
            tr = Trade(bot, t, plan, plan.entry, stop, target)
            follow(df, tr, pre, rules=rules)
            trades.append(tr)
            ends = [x[0] for x in (tr.fixed, tr.managed) if x]
            if tr.status in ("cancelled", "expired_unfilled"):
                t += 1
                while t < len(df) and d(df, t) <= tr.events[-1][0]:
                    t += 1
                continue
            t = max(ends) + 1 if ends else len(df)
            continue
        t += 1
    return trades


# -------------------------------------------------------------- output ---- #
def pnl(tr, exit_price, stake=1000.0):
    shares = stake / tr.entry
    return (exit_price - tr.entry) * shares - SPREAD * shares, (exit_price / tr.entry - 1) * 100


def compound(df, trades, start_cash=1000.0) -> None:
    """Reinvest the whole balance in each trade, one trade at a time."""
    last_close = float(df["close"].iloc[-1])
    print(f"\nCOMPOUNDING ${start_cash:,.0f} (whole balance reinvested each trade, "
          f"$0.02/share friction; open trade valued at last close ${last_close:.2f}):")
    print(f"{'#':<3}{'bought':<12}{'sold':<12}{'result':>8}  "
          f"{'FIXED balance':>14}   {'sold':<12}{'result':>8}  {'MANAGED balance':>16}")
    bal = {"f": start_cash, "m": start_cash}
    count = 0
    for i, tr in enumerate(trades, 1):
        if tr.fill_day is None:
            continue
        count += 1
        cells = []
        for key, x in (("f", tr.fixed), ("m", tr.managed)):
            exit_px, when = (x[1], d(df, x[0])) if x else (last_close, "(open)")
            usd, pct = pnl(tr, exit_px, bal[key])
            bal[key] += usd
            cells.append(f"{when:<12}{pct:>+7.1f}%  ${bal[key]:>12,.2f}")
        print(f"{i:<3}{d(df, tr.fill_day):<12}{cells[0]}   {cells[1]}")
    first = trades[0].signal_day if trades else START
    bh = start_cash * last_close / float(df["close"].iloc[first])
    print(f"\n  {count} trades filled.  FIXED: ${bal['f']:,.2f} ({(bal['f']/start_cash-1)*100:+.1f}%)"
          f"   MANAGED: ${bal['m']:,.2f} ({(bal['m']/start_cash-1)*100:+.1f}%)")
    print(f"  Buy & hold from {d(df, first)} (close ${float(df['close'].iloc[first]):.2f}) "
          f"to {d(df, len(df)-1)}: ${bh:,.2f} ({(bh/start_cash-1)*100:+.1f}%)")


def print_trades(df, trades) -> None:
    print(f"{'#':<3}{'signal':<12}{'bot':<9}{'type':<15}{'entry':>8}{'stop':>8}{'target':>8}"
          f"  {'FIXED exit':<26}{'MANAGED exit':<26}")
    for i, tr in enumerate(trades, 1):
        def fmt(x):
            if not x:
                return tr.status if tr.status != "open" else "still open"
            _, pct = pnl(tr, x[1])
            return f"{x[2][:14]} {pct:+.1f}%"
        print(f"{i:<3}{d(df, tr.signal_day):<12}{tr.bot:<9}{tr.plan.kind:<15}"
              f"{tr.entry:>8.2f}{tr.init_stop:>8.2f}{tr.target:>8.2f}  "
              f"{fmt(tr.fixed):<26}{fmt(tr.managed):<26}")


def show_trade(df, tk, trades, n, pre) -> None:
    old = trades[n - 1]
    p = old.plan
    tr = Trade(old.bot, old.signal_day, p, old.entry, old.init_stop, old.target)
    follow(df, tr, pre, verbose_engine=True)
    print("\n" + "=" * 90)
    print(f"TRADE #{n} — {tk} — signal on {d(df, tr.signal_day)} "
          f"(close ${float(df['close'].iloc[tr.signal_day]):.2f})")
    print("=" * 90)
    print(f"WHY SELECTED : {tr.bot} rule fired. Light={p.light}, score {p.score}/100 "
          f"({p.score_label}), plan type={p.kind}")
    print(f"SETUP        : {p.setup}")
    print(f"ENTRY        : ${p.entry:.2f}  ({p.entry_note})")
    print(f"STOP         : ${p.stop:.2f} ({p.stop_pct:+.1f}%) = entry - 1.2 x daily ATR "
          f"(daily volatility ~{p.daily_atr_pct}%)")
    print(f"TARGET       : ${tr.target:.2f} ({(tr.target/tr.entry-1)*100:+.1f}%)   "
          f"engine's own target ${p.target1:.2f}, R:R {p.rr}:1")
    print(f"ADVICE       : {p.guidance}")
    print("CHECKLIST    :")
    for c in p.checks:
        if c.weight:
            mark = "n/a" if c.na else ("OK " if c.ok else " x ")
            print(f"   [{mark}] {c.name[:44]:<45} {c.detail[:40]}")
    print("\nTIMELINE:")
    for day, text in tr.events:
        print(f"  {day}  {text}")
    print("\nRESULT ($1,000 stake, $0.02/share friction):")
    for name, x in (("FIXED  ", tr.fixed), ("MANAGED", tr.managed)):
        if x:
            usd, pct = pnl(tr, x[1])
            print(f"  {name}: sold {d(df, x[0])} at ${x[1]:.2f} ({x[2]}) "
                  f"after {x[0]-tr.fill_day} days -> {pct:+.2f}%  = ${usd:+.2f}")
        else:
            print(f"  {name}: {tr.status}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--show", type=int, help="print full timeline of trade #N")
    ap.add_argument("--refresh", action="store_true", help="download instead of the snapshot")
    ap.add_argument("--target-pct", type=float, help="experiment: fixed sell target %%")
    args = ap.parse_args()
    tk = args.ticker.upper()
    df = load_daily(tk, args.refresh)
    pre = precompute(tk, df)
    trades = find_trades(df, pre, START, args.target_pct)

    print(f"\n{tk}: replayed {d(df, START)} .. {d(df, len(df)-1)} "
          f"({len(df)-START} trading days), {len(trades)} signals\n")
    print_trades(df, trades)
    compound(df, trades)
    if args.show:
        show_trade(df, tk, trades, args.show, pre)


if __name__ == "__main__":
    main()
