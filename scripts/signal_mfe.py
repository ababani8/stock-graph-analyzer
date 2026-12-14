"""How far does price go after a buy signal? (max gain / max dip within N days)

For every trade the bots took (same entries as the replay), look at the next
N trading days after the fill: highest high, lowest low, close on day N.
Compare with buying on ANY day (random entry) to see if the signal has an edge,
then test a grid of fixed target/stop % on those same windows.

Usage:
    python -m scripts.signal_mfe            # all 100, 5-day window
    python -m scripts.signal_mfe --days 10
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

from scripts.replay import START, find_trades, load_daily, precompute

ROOT = Path(__file__).resolve().parent.parent


def window(df, i0: int, entry: float, days: int):
    """(max gain %, max dip %, close on last day %, bars) for days i0+1 .. i0+days."""
    w = df.iloc[i0 + 1:i0 + 1 + days]
    if len(w) < days:
        return None
    hi = float(w["high"].max()) / entry - 1
    lo = float(w["low"].min()) / entry - 1
    cl = float(w["close"].iloc[-1]) / entry - 1
    return hi * 100, lo * 100, cl * 100, w


def sim_exit(w, entry: float, tgt: float, stp: float) -> float:
    """Return % of a trade: stop first if both hit the same bar, else close of last day."""
    for _, r in w.iterrows():
        if r["low"] <= entry * (1 - stp / 100):
            return -stp
        if r["high"] >= entry * (1 + tgt / 100):
            return tgt
    return (float(w["close"].iloc[-1]) / entry - 1) * 100


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summary(name, rows):
    mfe = [r[0] for r in rows]
    mae = [r[1] for r in rows]
    cl = [r[2] for r in rows]
    reach = lambda x: sum(1 for m in mfe if m >= x) / len(mfe) * 100  # noqa: E731
    return (f"| {name} | {len(rows)} | {st.mean(mfe):+.1f}% | {st.median(mfe):+.1f}% "
            f"| {st.mean(mae):+.1f}% | {st.median(mae):+.1f}% | {st.mean(cl):+.2f}% "
            f"| {sum(1 for c in cl if c > 0)/len(cl)*100:.0f}% "
            f"| {reach(2):.0f}% | {reach(3):.0f}% | {reach(5):.0f}% | {reach(7):.0f}% | {reach(10):.0f}% |")


HEAD = ("| Group | N | Avg max gain | Median max gain | Avg max dip | Median max dip "
        "| Avg close day N | Up on day N | Reached +2% | +3% | +5% | +7% | +10% |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    N = args.days
    from scripts.universe_sim import read_universe
    tickers = read_universe(ROOT / "data" / "universe_top100.txt")

    sig, rnd, per_bot = [], [], {}
    sig_w, rnd_w = [], []          # (window df, entry, plan target %, plan stop %)
    for tk in tickers:
        df = load_daily(tk)
        if len(df) <= START + 20:
            continue
        pre = precompute(tk, df)
        for tr in find_trades(df, pre, START):
            if tr.fill_day is None:
                continue
            r = window(df, tr.fill_day, tr.entry, N)
            if r is None:
                continue
            sig.append(r[:3])
            per_bot.setdefault(tr.bot, []).append(r[:3])
            sig_w.append((r[3], tr.entry, (tr.target / tr.entry - 1) * 100,
                          (1 - tr.init_stop / tr.entry) * 100))
        for t in range(START, len(df) - N):       # random entry: buy every day at close
            e = float(df["close"].iloc[t])
            r = window(df, t, e, N)
            rnd.append(r[:3])
            rnd_w.append((r[3], e))

    L = [f"# What happens in the {N} trading days after a buy signal",
         f"\n100 stocks, 2025-10-28 → 2026-10-23. Entry = the bots' fill price. "
         f"'Random' = buying at the close of every day, for comparison.\n", HEAD,
         summary("**All bot signals**", sig), summary("Random day (any day)", rnd)]
    for b, rows in sorted(per_bot.items()):
        L.append(summary(b, rows))

    tg = [s[2] for s in sig_w]
    sp = [s[3] for s in sig_w]
    L.append(f"\nThe engine's own plan on these trades: target median {st.median(tg):+.1f}% "
             f"(25–75%: {pct(tg,.25):.1f}–{pct(tg,.75):.1f}%), stop median -{st.median(sp):.1f}% "
             f"(25–75%: {pct(sp,.25):.1f}–{pct(sp,.75):.1f}%).")
    plan_res = [sim_exit(w, e, t, s) for w, e, t, s in sig_w]
    L.append(f"Engine's target/stop, held max {N} days: avg {st.mean(plan_res):+.2f}% per trade, "
             f"win {sum(1 for x in plan_res if x > 0)/len(plan_res)*100:.0f}%.\n")

    L.append(f"## Fixed target / stop grid (held max {N} days, exit at close of day {N})\n")
    L.append("Average % per trade — signals vs random entry. Stop counted first if both hit "
             "the same day (pessimistic).\n")
    tgts, stps = [2, 3, 4, 5, 7, 10], [2, 3, 4, 5, 7]
    L.append("| Target \\ Stop | " + " | ".join(f"-{s}%" for s in stps) + " |")
    L.append("|---|" + "---|" * len(stps))
    best = None
    for t in tgts:
        cells = []
        for s in stps:
            a = st.mean(sim_exit(w, e, t, s) for w, e, *_ in sig_w)
            b = st.mean(sim_exit(w, e, t, s) for w, e in rnd_w[::3])
            cells.append(f"{a:+.2f}% (rnd {b:+.2f}%)")
            if best is None or a > best[0]:
                best = (a, t, s, b)
        L.append(f"| +{t}% | " + " | ".join(cells) + " |")
    L.append(f"\nBest cell: target +{best[1]}% / stop -{best[2]}% → {best[0]:+.2f}% per trade "
             f"(random entry same rule {best[3]:+.2f}%).")

    text = "\n".join(L)
    print(text)
    out = ROOT / "reports" / (args.out or f"signal_mfe_{N}d.md")
    out.write_text(text, encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
