"""Trading simulation of the candidate signals vs the current bots and buy & hold.

$1,000 per stock, one position at a time, profits re-invested on the same stock,
$0.02/share friction. Signal decided at the close of day t (past data only);
bought at that close (or the next day's open with --next-open rows).

Usage:
    python -m scripts.signal_sim                                    # last year (data/history)
    REPLAY_HISTORY=data/history_2022 python -m scripts.signal_sim \
        --universe data/universe_2022.txt --label 2022
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from scripts.compare_exits import run_variant
from scripts.replay import SPREAD, START, ExitRules, load_daily, precompute
from scripts.signal_lab import SIGNALS, features
from scripts.universe_sim import read_universe

ROOT = Path(__file__).resolve().parent.parent
SIG1 = "1 Pullback in uptrend (RSI2 < 10, above 200-day avg)"
SIG3 = "3 20-day high breakout on 1.5x volume"


@dataclass(frozen=True)
class Exit:
    name: str
    target: float | None = None      # % above entry
    stop: float | None = None        # % below entry
    stop_atr: float | None = None    # initial stop = entry - k x ATR
    trail_atr: float | None = None   # trailing stop = highest close - k x ATR
    sma5_exit: bool = False          # sell on a close above the 5-day average
    max_days: int = 10


EXITS = [
    Exit("+5% / -3%, max 10d", target=5, stop=3, max_days=10),
    Exit("let it run: stop 2xATR, trail 3xATR, max 20d", stop_atr=2, trail_atr=3, max_days=20),
    Exit("bounce: close > 5d avg, stop -5%, max 10d", stop=5, sma5_exit=True, max_days=10),
]


def add_sim_features(df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift()).abs(),
                    (df["low"] - df["close"].shift()).abs()], axis=1).max(axis=1)
    f["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    f["sma5"] = df["close"].rolling(5).mean()
    return f


def arrays(df, f) -> dict:
    a = {c: df[c].to_numpy(float) for c in ("open", "high", "low", "close")}
    a["atr"], a["sma5"] = f["atr"].to_numpy(float), f["sma5"].to_numpy(float)
    return a


def run_trade(a: dict, t: int, ex: Exit, next_open: bool = False):
    """Signal at close of day t -> (entry day, entry price, exit day, exit price)."""
    O, H, L, C = a["open"], a["high"], a["low"], a["close"]
    n = len(C)
    d0 = t + 1 if next_open else t
    entry = O[d0] if next_open else C[t]
    stop = (entry * (1 - ex.stop / 100) if ex.stop else
            entry - ex.stop_atr * a["atr"][t] if ex.stop_atr else 0.0)
    tgt = entry * (1 + ex.target / 100) if ex.target else None
    hi_close, px, k = entry, None, d0
    for k in range(d0 + (0 if next_open else 1), n):
        if L[k] <= stop:                  # stop checked first (pessimistic)
            px = min(O[k], stop)
        elif tgt and H[k] >= tgt:
            px = max(O[k], tgt)
        if px is None:
            hi_close = max(hi_close, C[k])
            if ex.trail_atr:
                stop = max(stop, hi_close - ex.trail_atr * a["atr"][k])
            if (ex.sma5_exit and k > d0 and C[k] > a["sma5"][k]) or k - d0 >= ex.max_days:
                px = C[k]
        if px is not None:
            break
    if px is None:                       # still open at the end: mark at last close
        px, k = C[-1], n - 1
    return d0, entry, k, px


def simulate(df, f, signal: pd.Series, ex: Exit, next_open: bool = False, stake=1000.0):
    """Return (final balance, list of trade %, days invested)."""
    a, sig = arrays(df, f), signal.to_numpy(bool)
    n, bal, res, inv = len(df), stake, [], 0
    t = START
    while t < n - 1:
        if not sig[t]:
            t += 1
            continue
        d0, entry, k, px = run_trade(a, t, ex, next_open)
        shares = bal / entry
        bal += (px - entry) * shares - SPREAD * shares
        res.append((px / entry - 1) * 100)
        inv += k - d0
        t = k + 1
    return bal, res, inv


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default=str(ROOT / "data" / "universe_top100.txt"))
    ap.add_argument("--label", default="last_year")
    args = ap.parse_args()

    data = {}
    for tk in read_universe(Path(args.universe)):
        df = load_daily(tk)
        if len(df) > START + 20:
            data[tk] = (df, add_sim_features(df, features(df)))
    first = min(df.index[START] for df, _ in data.values()).date()
    last = max(df.index[-1] for df, _ in data.values()).date()
    stake_total = 1000 * len(data)
    bh = {tk: 1000 * float(df["close"].iloc[-1]) / float(df["close"].iloc[START])
          for tk, (df, _) in data.items()}
    days = {tk: len(df) - 1 - START for tk, (df, _) in data.items()}

    sigs = {tk: {"#1 pullback": SIGNALS[SIG1](df, f), "#3 volume breakout": SIGNALS[SIG3](df, f)}
            for tk, (df, f) in data.items()}
    for tk in sigs:
        sigs[tk]["#1 or #3"] = sigs[tk]["#1 pullback"] | sigs[tk]["#3 volume breakout"]

    rows = []

    def add(name, finals, res, inv):
        wins = [r for r in res if r > 0]
        tot = sum(finals.values())
        beat = sum(1 for t in finals if finals[t] > bh[t])
        rows.append((name, tot, len(res), len(wins) / max(1, len(res)),
                     sum(wins) / max(1, len(wins)),
                     sum(r for r in res if r <= 0) / max(1, len(res) - len(wins)),
                     inv / sum(days.values()), beat))

    for sname in ("#1 pullback", "#3 volume breakout", "#1 or #3"):
        for ex in EXITS:
            finals, res, inv = {}, [], 0
            for tk, (df, f) in data.items():
                b, r, i = simulate(df, f, sigs[tk][sname], ex)
                finals[tk], res, inv = b, res + r, inv + i
            add(f"{sname} — {ex.name}", finals, res, inv)
        finals, res, inv = {}, [], 0
        for tk, (df, f) in data.items():
            b, r, i = simulate(df, f, sigs[tk][sname], EXITS[0], next_open=True)
            finals[tk], res, inv = b, res + r, inv + i
        add(f"{sname} — {EXITS[0].name}, buy next open", finals, res, inv)

    bots = run_variant({tk: (df, precompute(tk, df)) for tk, (df, _) in data.items()}, ExitRules())
    rows.append(("Current bots (engine rules)", bots["total"], bots["n"], bots["win_rate"],
                 bots["avg_win"], bots["avg_loss"], bots["invested"],
                 sum(1 for t in data if bots["per_stock"][t] > bh[t])))

    L = [f"# Signal trading simulation — {args.label} ({first} → {last})", "",
         f"{len(data)} stocks × $1,000 = ${stake_total:,}. One position per stock, profits "
         "re-invested, $0.02/share cost. Entry at the signal-day close unless noted.", "",
         "| Strategy | Final $ | Return | Trades | Win rate | Avg win | Avg loss "
         "| % time invested | Stocks beating B&H |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, tot, n, wr, aw, al, inv, beat in rows:
        L.append(f"| {name} | ${tot:,.0f} | **{(tot/stake_total-1)*100:+.1f}%** | {n} | {wr*100:.0f}% "
                 f"| {aw:+.1f}% | {al:+.1f}% | {inv*100:.0f}% | {beat}/{len(data)} |")
    L.append(f"| **Buy & hold** | ${sum(bh.values()):,.0f} | **{(sum(bh.values())/stake_total-1)*100:+.1f}%** "
             f"| {len(data)} | {sum(1 for v in bh.values() if v > 1000)/len(bh)*100:.0f}% | | | 100% | |")
    text = "\n".join(L)
    print(text)
    out = ROOT / "reports" / f"signal_sim_{args.label}.md"
    out.write_text(text, encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
