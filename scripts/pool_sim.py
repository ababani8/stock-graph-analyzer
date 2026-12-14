"""Market filter + shared cash pool simulation for the candidate signals.

A) Market filter: only buy when SPY closes above its 200-day average
   (still $1,000 locked per stock, as in signal_sim).
B) Shared pool: one pot of money split into N slots. Each day, after selling
   what hit its exit, free slots buy the stocks that signalled at the close
   (#3 breakouts first, then by volume surge). Slot size = current equity / N.

Usage:
    python -m scripts.pool_sim
    REPLAY_HISTORY=data/history_2022 python -m scripts.pool_sim \
        --universe data/universe_2022.txt --label 2022
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from scripts.replay import HISTORY, SPREAD, START, load_daily
from scripts.signal_lab import SIGNALS, features
from scripts.signal_sim import EXITS, SIG1, SIG3, add_sim_features, arrays, run_trade, simulate
from scripts.universe_sim import read_universe

ROOT = Path(__file__).resolve().parent.parent
FIXED, RUN, BOUNCE = EXITS


def max_drawdown(curve: list[float]) -> float:
    peak, dd = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        dd = min(dd, v / peak - 1)
    return dd * 100


def pool(data, sigs, rank, name, ex, slots, use_filter, mkt_ok, stake_total, next_open=False,
         fixed_trades=None, log=None, divs=None, flex_min=None, conc=None, brake=None, size_fn=None):
    """ex may be a tuple of Exits: the position is split evenly, each part has its own exit.
    fixed_trades: {ticker: {day: (d0, entry, exit_day, exit_px)}} - use these trades
    (e.g. the current bots) instead of signals.
    log: optional list; each trade leg is appended as a dict (for saving results).
    divs: optional {ticker: array of cash dividend per share by day}; a position held
          over the ex-date (bought before it) is paid shares x dividend in cash.
    flex_min: optional fraction of equity (e.g. 1/30). Normal size stays equity/slots,
          but when more stocks signal than the cash covers at that size, buy all of them
          with the cash split evenly, never below equity x flex_min (then take the top
          ranked that fit). The slot count no longer limits positions, only cash does.
    conc: optional max fraction of equity per stock (e.g. 0.2). Each day the free cash is
          split evenly across that day's signals, never more than equity x conc each.
          Few signals = bigger positions; only cash limits the number of positions.
    brake: optional callable brake(i, equity, closes) -> True to skip new buys today.
          closes = list of (day index, $ profit) of every trade closed so far, known by
          day i's close (see scripts/brake_study.py).
    size_fn: optional callable size_fn(i, equity, closes) -> multiplier (e.g. 0.5) applied to
          every new position bought that day; the rest stays in cash (scripts/sizing_study.py)."""
    cal = next(iter(data.values()))[0].index
    idx = {tk: {d: i for i, d in enumerate(df.index)} for tk, (df, _) in data.items()}
    arr = {tk: arrays(df, f) for tk, (df, f) in data.items()}
    cash, open_, res, curve, inv, closes = stake_total, [], [], [], [], []
    last = len(cal) - 1
    for i in range(START, len(cal)):
        date = cal[i]

        def close_due():
            nonlocal cash
            for p in [p for p in open_ if p["exit"] <= date]:
                cash += p["shares"] * (p["px"] - SPREAD)
                res.append((p["px"] / p["entry"] - 1) * 100)
                closes.append((i, p["shares"] * (p["px"] - SPREAD - p["entry"])))
                open_.remove(p)
        if divs is not None:
            for p in open_:
                dv = divs.get(p["tk"])
                if dv is not None and p["d0"] < i and dv[i] > 0:
                    cash += p["shares"] * dv[i]
        close_due()

        def value():
            return cash + sum(p["shares"] * arr[p["tk"]]["close"][idx[p["tk"]][date]] for p in open_)
        eq = value()
        held = {p["tk"] for p in open_}
        free = int(slots - sum(p["w"] for p in open_) + 1e-9)   # a split leg uses part of a slot
        if flex_min:
            free = 10**9 if cash >= eq * flex_min else 0          # only cash limits positions
        if conc:
            free = 10**9
        blocked = brake(i, eq, closes) if brake is not None else False
        mult = size_fn(i, eq, closes) if size_fn is not None else 1.0   # called every day
        if free > 0 and i < last and not blocked and (not use_filter or mkt_ok.get(date, False)):
            if fixed_trades is not None:
                cands = [tk for tk in data if tk not in held and date in idx[tk]
                         and idx[tk][date] in fixed_trades[tk]]
            else:
                cands = [tk for tk in data if tk not in held and date in idx[tk]
                         and sigs[tk][name][idx[tk][date]]]
            cands.sort(key=lambda tk: rank[tk][idx[tk][date]], reverse=True)
            each = None
            if flex_min and cands:
                each = min(eq / slots, cash / len(cands))
                if each < eq * flex_min:                       # too many: smallest size, top ranked
                    each = eq * flex_min
                    cands = cands[:int(cash // each)]
            if conc and cands:
                each = min(eq * conc, cash / len(cands))
            for tk in cands[:free]:
                size = min(each if each else eq / slots, cash) * mult
                if size < 50:
                    break
                if fixed_trades is not None:
                    legs = [fixed_trades[tk][idx[tk][date]]]
                else:
                    legs = [run_trade(arr[tk], idx[tk][date], leg, next_open)
                            for leg in (ex if isinstance(ex, tuple) else (ex,))]
                cash -= size
                for d0, entry, k, px in legs:
                    if log is not None:
                        log.append(dict(ticker=tk, signal_day=date, buy_day=data[tk][0].index[d0],
                                        buy_px=entry, sell_day=data[tk][0].index[k], sell_px=px,
                                        size=size / len(legs), pct=(px / entry - 1) * 100))
                    open_.append(dict(tk=tk, shares=size / len(legs) / entry, entry=entry, px=px,
                                      exit=data[tk][0].index[k], w=1 / len(legs), d0=d0))
        close_due()                    # trades bought and stopped out on the same day
        eq = value()
        curve.append(eq)
        inv.append(1 - cash / eq)
    wins = [r for r in res if r > 0]
    return dict(final=curve[-1], n=len(res), win=len(wins) / max(1, len(res)),
                invested=sum(inv) / len(inv), dd=max_drawdown(curve),
                curve=pd.Series(curve, index=cal[START:]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default=str(ROOT / "data" / "universe_top100.txt"))
    ap.add_argument("--label", default="last_year")
    args = ap.parse_args()

    spy = pd.read_csv(HISTORY / "SPY_daily.csv", index_col=0, parse_dates=True)
    spy_ok = spy["close"] > spy["close"].rolling(200).mean()
    mkt_ok = spy_ok.to_dict()

    data = {}
    for tk in read_universe(Path(args.universe)):
        df = load_daily(tk)
        if len(df) > START + 20:
            data[tk] = (df, add_sim_features(df, features(df)))
    stake_total = 1000 * len(data)
    first, end = spy.index[START].date(), spy.index[-1].date()
    days_ok = spy_ok.iloc[START:].mean() * 100

    sigs, rank, filt = {}, {}, {}
    for tk, (df, f) in data.items():
        s1, s3 = SIGNALS[SIG1](df, f).fillna(False), SIGNALS[SIG3](df, f).fillna(False)
        sigs[tk] = {"#3": s3.to_numpy(bool), "#1 or #3": (s1 | s3).to_numpy(bool)}
        filt[tk] = spy_ok.reindex(df.index).fillna(False)
        rank[tk] = (s3.astype(float) * 10 + (df["volume"] / f["vol20"]).fillna(0)).to_numpy()

    # B&H curve for drawdown
    bh_curve = sum(1000 * data[tk][0]["close"].iloc[START:] / data[tk][0]["close"].iloc[START]
                   for tk in data)
    bh_final = float(bh_curve.iloc[-1])

    L = [f"# Market filter + shared pool — {args.label} ({first} → {end})", "",
         f"{len(data)} stocks, ${stake_total:,} start. SPY above its 200-day average on "
         f"{days_ok:.0f}% of days. Buy & hold: **{(bh_final/stake_total-1)*100:+.1f}%**, "
         f"max drawdown {max_drawdown(list(bh_curve)):.1f}%.", "",
         "## A) Market filter, $1,000 locked per stock", "",
         "| Strategy | No filter | With SPY > 200d filter |", "|---|---|---|"]
    a_rows = [("#3 breakout, +5%/-3%", SIGNALS[SIG3], None, FIXED),
              ("#3 breakout, let it run", SIGNALS[SIG3], None, RUN),
              ("#1 pullback, bounce exit", SIGNALS[SIG1], None, BOUNCE),
              ("#1 or #3, let it run", SIGNALS[SIG1], SIGNALS[SIG3], RUN)]
    for label, fa, fb, ex in a_rows:
        cells = []
        for use in (False, True):
            tot = 0.0
            for tk, (df, f) in data.items():
                s = fa(df, f).fillna(False)
                if fb is not None:
                    s = s | fb(df, f).fillna(False)
                if use:
                    s = s & filt[tk]
                tot += simulate(df, f, s, ex)[0]
            cells.append(f"{(tot/stake_total-1)*100:+.1f}%")
        L.append(f"| {label} | {cells[0]} | {cells[1]} |")

    L += ["", "## B) Shared pool (one pot, N equal slots)", "",
          "| Signal | Exit | Slots | Filter | Final $ | Return | Trades | Win | "
          "Avg % invested | Max drawdown |", "|---|---|---|---|---|---|---|---|---|---|"]
    configs = [(s, ex, 10, flt) for s in ("#3", "#1 or #3") for ex in (FIXED, RUN)
               for flt in (False, True)]
    configs += [("#1 or #3", RUN, n, True) for n in (5, 20)]
    configs += [("#3", RUN, n, True) for n in (5, 20)]
    for s, ex, n, flt in configs:
        r = pool(data, sigs, rank, s, ex, n, flt, mkt_ok, stake_total)
        L.append(f"| {s} | {ex.name.split(':')[0]} | {n} | {'on' if flt else 'off'} "
                 f"| ${r['final']:,.0f} | **{(r['final']/stake_total-1)*100:+.1f}%** | {r['n']} "
                 f"| {r['win']*100:.0f}% | {r['invested']*100:.0f}% | {r['dd']:.1f}% |")
    text = "\n".join(L)
    print(text)
    out = ROOT / "reports" / f"pool_sim_{args.label}.md"
    out.write_text(text, encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
