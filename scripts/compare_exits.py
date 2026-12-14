"""Compare exit-rule experiments on the same top-N picks and the same entries.

Usage:
    python -m scripts.compare_exits                 # rank top 10 from the universe, run all variants
    python -m scripts.compare_exits --tickers WMT ORCL ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.replay import (START, ExitRules, find_trades, load_daily, pnl,
                            precompute)

ROOT = Path(__file__).resolve().parent.parent

VARIANTS: list[tuple[str, ExitRules]] = [
    ("0 baseline", ExitRules()),
    ("  +10% target", ExitRules(target_pct=10)),
    ("1 no target, trail 3xATR", ExitRules(no_target=True)),
    ("2 half at target, trail rest", ExitRules(partial=True)),
    ("3 expiry 30 days", ExitRules(expiry=30)),
    ("4 stop 2xATR", ExitRules(stop_mult=2.0)),
    ("1+4 trail 3xATR + stop 2xATR", ExitRules(no_target=True, stop_mult=2.0)),
    ("2+4 half at target + stop 2xATR", ExitRules(partial=True, stop_mult=2.0)),
]


def run_variant(data: dict, rules: ExitRules, stake: float = 1000.0) -> dict:
    per_stock, results, held, invested = {}, [], [], 0
    reasons: dict[str, int] = {}
    total_days = 0
    for tk, (df, pre) in data.items():
        trades = find_trades(df, pre, START, rules=rules)
        last = float(df["close"].iloc[-1])
        bal = stake
        total_days += len(df) - 1 - START
        for tr in trades:
            if tr.fill_day is None:
                continue
            day, px, why = tr.fixed if tr.fixed else (len(df) - 1, last, "still open")
            usd, pct = pnl(tr, px, bal)
            bal += usd
            results.append(pct)
            held.append(day - tr.fill_day)
            invested += day - tr.fill_day
            key = ("trailing stop" if "trailing" in why and "half" not in why else
                   "half+trail" if "half" in why else why.split(" after")[0])
            reasons[key] = reasons.get(key, 0) + 1
        per_stock[tk] = bal
    wins = [r for r in results if r > 0]
    losses = [r for r in results if r <= 0]
    return dict(total=sum(per_stock.values()), per_stock=per_stock, n=len(results),
                win_rate=len(wins) / max(1, len(results)),
                avg_win=sum(wins) / max(1, len(wins)), avg_loss=sum(losses) / max(1, len(losses)),
                best=max(results, default=0), avg_hold=sum(held) / max(1, len(held)),
                invested=invested / max(1, total_days), reasons=reasons)



def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    default_top10 = "WMT ORCL PANW AAPL PLTR TMO GE ACN JNJ C".split()
    ap.add_argument("--tickers", nargs="*", default=default_top10,
                    help="default = the top 10 ranked on 2025-10-28")
    ap.add_argument("--exclude-top10", action="store_true",
                    help="use the universe minus the default top 10")
    ap.add_argument("--out", default="exit_experiments.md")
    args = ap.parse_args()
    if args.exclude_top10:
        from scripts.universe_sim import read_universe
        args.tickers = [t for t in read_universe(ROOT / "data" / "universe_top100.txt")
                        if t not in set(default_top10)]
    data = {}
    for tk in args.tickers:
        df = load_daily(tk)
        if len(df) <= START + 20:
            print(f"skip {tk}: not enough history")
            continue
        data[tk] = (df, precompute(tk, df))
    bh = {tk: 1000 * float(df["close"].iloc[-1]) / float(df["close"].iloc[START])
          for tk, (df, _) in data.items()}
    stake_total = 1000 * len(data)

    rows = [(name, rules, run_variant(data, rules)) for name, rules in VARIANTS]
    L = [f"{len(data)} stocks, ${stake_total:,} total ($1,000 each).\n",
         "| Variant | Final $ | Return | Stocks beating B&H | Trades | Win rate | Avg win "
         "| Avg loss | Best | Avg days held | % time invested | Exits |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, _, r in rows:
        ex = ", ".join(f"{k} {v}" for k, v in sorted(r["reasons"].items(), key=lambda x: -x[1]))
        beat = sum(1 for t in data if r["per_stock"][t] > bh[t])
        L.append(f"| {name.strip()} | ${r['total']:,.0f} | {(r['total']/stake_total-1)*100:+.1f}% "
                 f"| {beat}/{len(data)} | {r['n']} "
                 f"| {r['win_rate']*100:.0f}% | {r['avg_win']:+.1f}% | {r['avg_loss']:+.1f}% | {r['best']:+.1f}% "
                 f"| {r['avg_hold']:.1f} | {r['invested']*100:.0f}% | {ex} |")
    L.append(f"| buy & hold | ${sum(bh.values()):,.0f} | {(sum(bh.values())/stake_total-1)*100:+.1f}% "
             f"| | {len(data)} | | | | | 248 | 100% | |")
    L.append("")
    L.append("Per stock (final value of $1,000):\n")
    names = [n.strip().split(" ")[0] for n, _, _ in rows]
    L.append("| Stock | " + " | ".join(names) + " | buy & hold |")
    L.append("|---|" + "---|" * (len(rows) + 1))
    for t in data:
        L.append(f"| {t} | " + " | ".join(f"{r['per_stock'][t]:,.0f}" for _, _, r in rows)
                 + f" | {bh[t]:,.0f} |")
    text = "\n".join(L)
    print("\n".join(L[:len(rows) + 5]))
    out = ROOT / "reports" / args.out
    out.parent.mkdir(exist_ok=True)
    out.write_text("# Exit-rule experiments (2025-10-28 → 2026-10-23)\n\n"
                   "Same entries for every variant; only the exit changes.\n\n" + text,
                   encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
