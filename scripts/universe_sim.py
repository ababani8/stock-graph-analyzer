"""Rank a stock universe with the algorithm, then simulate trading the top N.

1. Rank every ticker in the universe AS OF the start date (no lookahead): the
   swing plan score (0-100), ties broken by the long-term investor read.
2. Take the top N; give each $1,000; replay its bot signals day by day,
   reinvesting that stock's own balance on each new trade.
3. Write a detailed Markdown report explaining every pick and every trade.

Usage:
    python -m scripts.universe_sim                       # data/universe_top100.txt, top 10
    python -m scripts.universe_sim --top 10 --universe data/universe_top100.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from scripts.replay import (EXPIRY, START, Trade, d, find_trades, load_daily, plan_for,
                            pnl, precompute)
from stockanalyzer.verdict.aggregate import build_verdict

ROOT = Path(__file__).resolve().parent.parent
START_OFFSET = START


def read_universe(path: Path) -> list[str]:
    out = []
    for line in path.read_text().splitlines():
        sym = line.split("#")[0].strip()
        if sym:
            out.append(sym)
    return out


def load_all(tickers: list[str], refresh: bool) -> dict[str, pd.DataFrame]:
    """Daily bars per ticker from the frozen snapshot in data/history/."""
    data = {}
    for t in tickers:
        try:
            df = load_daily(t, refresh)
            if len(df) > START_OFFSET + 20:
                data[t] = df
        except Exception as exc:
            print(f"  {t}: no data ({exc})")
    print(f"{len(data)} tickers loaded")
    return data


def rank_at(data: dict[str, pd.DataFrame], date: pd.Timestamp) -> list[dict]:
    rows = []
    for t, df in data.items():
        idx = df.index.searchsorted(date, side="right") - 1
        if idx < START_OFFSET - 5:
            continue
        plan, reports = plan_for(df, idx)
        if plan is None:
            continue
        inv = round((build_verdict(reports).score + 1) / 2 * 100)
        rows.append(dict(ticker=t, idx=idx, plan=plan, inv=inv,
                         price=float(df["close"].iloc[idx])))
    rows.sort(key=lambda r: (-r["plan"].score, -r["inv"]))
    return rows


def why_lines(plan, limit=4) -> tuple[list[str], list[str]]:
    good = [c for c in plan.checks if c.weight and not c.na and c.ok]
    bad = [c for c in plan.checks if c.weight and not c.na and not c.ok]
    good.sort(key=lambda c: -c.weight)
    bad.sort(key=lambda c: -c.weight)
    fmt = lambda c: f"{c.name} ({c.detail})"  # noqa: E731
    return [fmt(c) for c in good[:limit]], [fmt(c) for c in bad[:limit]]


def explain_buy(df, tr: Trade) -> str:
    p = tr.plan
    rule = {"bot-GO": "full GO: every safety gate passed",
            "bot-70": "score >= 70 with an immediate entry (not a full GO)",
            "bot-BRK": "breakout plan with score >= 55: wait for a break, buy the retest"
            }[tr.bot]
    good, bad = why_lines(p, 3)
    s = (f"**Why bought:** `{tr.bot}` ({rule}). Score {p.score}/100, setup "
         f"*{p.setup}*. Plus: {'; '.join(good) or '-'}. Minus: {'; '.join(bad) or '-'}.\n\n"
         f"**Plan:** entry ${p.entry:.2f} ({p.entry_note}); stop ${p.stop:.2f} "
         f"({p.stop_pct:+.1f}%, = 1.2x the {p.daily_atr_pct}% daily move below entry); "
         f"target ${p.target1:.2f} ({p.target1_pct:+.1f}%); reward:risk {p.rr}:1.")
    return s


def explain_exit(df, tr: Trade) -> str:
    fill = next((txt for _, txt in tr.events if txt.startswith(("BUY", "breakout"))), "")
    moves = [f"{day}: {txt.strip()[len('MANAGED '):]}" for day, txt in tr.events
             if txt.strip().startswith("MANAGED stop")]
    out = []
    if tr.fill_day is None:
        last = tr.events[-1][1] if tr.events else tr.status
        return f"**Outcome:** no money moved — {last}."
    out.append(f"**Filled:** {d(df, tr.fill_day)} — {fill}.")
    if tr.fixed:
        k, px, why = tr.fixed
        out.append(f"**Sold (fixed rule):** {d(df, k)} at ${px:.2f}, {why}, "
                   f"after {k - tr.fill_day} trading days.")
    else:
        out.append(f"**Still open** on {d(df, len(df)-1)} — valued at the last close "
                   f"${float(df['close'].iloc[-1]):.2f}.")
    if tr.managed:
        k, px, why = tr.managed
        mv = (" Stop moves: " + "; ".join(moves) + ".") if moves else ""
        out.append(f"*Managed exit for comparison:* {d(df, k)} at ${px:.2f} ({why}).{mv}")
    return "  \n".join(out)


def simulate(t: str, df: pd.DataFrame, start: int, stake: float,
             target_pct: float | None = None) -> dict:
    pre = precompute(t, df, start)
    trades = find_trades(df, pre, start, target_pct)
    last_close = float(df["close"].iloc[-1])
    bal_f = bal_m = stake
    rows = []
    for tr in trades:
        if tr.fill_day is None:
            rows.append((tr, None, None, bal_f, bal_m))
            continue
        exf = tr.fixed[1] if tr.fixed else last_close
        exm = tr.managed[1] if tr.managed else last_close
        usd_f, pct_f = pnl(tr, exf, bal_f)
        usd_m, pct_m = pnl(tr, exm, bal_m)
        bal_f += usd_f
        bal_m += usd_m
        rows.append((tr, (usd_f, pct_f), (usd_m, pct_m), bal_f, bal_m))
    bh = stake * last_close / float(df["close"].iloc[start])
    filled = [r for r in rows if r[1] is not None]
    closed = [r for r in filled if r[0].fixed]
    wins = sum(1 for r in closed if r[1][0] > 0)
    days_in = sum(((r[0].fixed[0] if r[0].fixed else len(df) - 1) - r[0].fill_day)
                  for r in filled)
    return dict(ticker=t, rows=rows, fixed=bal_f, managed=bal_m, bh=bh,
                n_signals=len(trades), n_filled=len(filled), wins=wins,
                n_closed=len(closed), days_in=days_in,
                n_days=len(df) - 1 - start)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default=str(ROOT / "data" / "universe_top100.txt"))
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--stake", type=float, default=1000.0)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--target-pct", type=float, help="experiment: fixed sell target %%")
    ap.add_argument("--tag", default="", help="suffix for the report file name")
    args = ap.parse_args()

    tickers = read_universe(Path(args.universe))
    data = load_all(tickers, args.refresh)
    ref = data["AAPL"] if "AAPL" in data else next(iter(data.values()))
    start_date = ref.index[START_OFFSET]
    end_date = ref.index[-1]

    print(f"ranking {len(data)} stocks as of {start_date.date()} ...", flush=True)
    ranked = rank_at(data, start_date)
    print(f"ranking {len(data)} stocks as of {end_date.date()} (today, reference) ...", flush=True)
    ranked_now = rank_at(data, end_date)
    top = ranked[:args.top]

    results = []
    for r in top:
        print(f"simulating {r['ticker']} ...", flush=True)
        results.append(simulate(r["ticker"], data[r["ticker"]], r["idx"], args.stake,
                                args.target_pct))

    # ------------------------------------------------------------ report ---- #
    L = []
    total0 = args.stake * len(results)
    tf = sum(x["fixed"] for x in results)
    tm = sum(x["managed"] for x in results)
    tb = sum(x["bh"] for x in results)
    L.append(f"# Top-{args.top} simulation — {start_date.date()} to {end_date.date()}\n")
    L.append(f"Universe: {len(data)} stocks from `{Path(args.universe).name}`. "
             f"Ranked by the algorithm **as of {start_date.date()}** (only data up to that day). "
             f"Each pick gets ${args.stake:,.0f}; each stock reinvests its own balance. "
             f"Friction $0.02/share. Daily bars, Standard pace (10-day horizon, "
             + (f"**sell target fixed at +{args.target_pct:g}%**, " if args.target_pct else "engine target, ") +
             f"{EXPIRY}-day expiry).\n")
    L.append("## Bottom line\n")
    L.append("| Stock | Signals | Trades | Wins/closed | Days invested | FIXED | MANAGED | Buy & hold |")
    L.append("|---|---|---|---|---|---|---|---|")
    for x in results:
        L.append(f"| {x['ticker']} | {x['n_signals']} | {x['n_filled']} | {x['wins']}/{x['n_closed']} "
                 f"| {x['days_in']}/{x['n_days']} | ${x['fixed']:,.0f} ({(x['fixed']/args.stake-1)*100:+.1f}%) "
                 f"| ${x['managed']:,.0f} ({(x['managed']/args.stake-1)*100:+.1f}%) "
                 f"| ${x['bh']:,.0f} ({(x['bh']/args.stake-1)*100:+.1f}%) |")
    L.append(f"| **Total** | | | | | **${tf:,.0f} ({(tf/total0-1)*100:+.1f}%)** "
             f"| **${tm:,.0f} ({(tm/total0-1)*100:+.1f}%)** | **${tb:,.0f} ({(tb/total0-1)*100:+.1f}%)** |\n")

    L.append(f"## How the 10 were chosen (ranking as of {start_date.date()})\n")
    L.append("Every stock gets the same swing-plan score (0–100) the app shows; ties broken by "
             "the long-term investor read (0–100%).\n")
    L.append("| Rank | Stock | Price | Score | Investor | Light | Plan type | Setup | R:R |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(ranked[:20], 1):
        p = r["plan"]
        mark = "**" if i <= args.top else ""
        L.append(f"| {i} | {mark}{r['ticker']}{mark} | ${r['price']:.2f} | {p.score} | {r['inv']}% "
                 f"| {p.light} | {p.kind} | {p.setup} | {p.rr} |")
    L.append("")
    for i, r in enumerate(top, 1):
        p = r["plan"]
        good, bad = why_lines(p, 5)
        L.append(f"**{i}. {r['ticker']}** — score {p.score}, investor {r['inv']}%. "
                 f"{p.guidance}  \n  Plus: {'; '.join(good) or '-'}  \n  Minus: {'; '.join(bad) or '-'}\n")

    L.append("## Trade-by-trade\n")
    for x in results:
        df = data[x["ticker"]]
        L.append(f"### {x['ticker']} — $1,000 → ${x['fixed']:,.2f} fixed / ${x['managed']:,.2f} managed "
                 f"(buy & hold ${x['bh']:,.2f})\n")
        if not x["rows"]:
            L.append("No bot signal fired in the whole period — the $1,000 stayed in cash.\n")
        for n, (tr, f, m, bf, bm) in enumerate(x["rows"], 1):
            head = f"**Trade {n}** — signal {d(df, tr.signal_day)}"
            if f:
                head += (f" → result {f[1]:+.1f}% (${f[0]:+.2f}), balance **${bf:,.2f}**"
                         f" · managed {m[1]:+.1f}%, balance ${bm:,.2f}")
            L.append(head + "  ")
            L.append(explain_buy(df, tr) + "  ")
            L.append(explain_exit(df, tr) + "\n")

    L.append(f"## Reference: top 10 by today's ranking ({end_date.date()})\n")
    L.append("| Rank | Stock | Price | Score | Investor | Plan type | Advice |")
    L.append("|---|---|---|---|---|---|---|")
    for i, r in enumerate(ranked_now[:10], 1):
        p = r["plan"]
        L.append(f"| {i} | {r['ticker']} | ${r['price']:.2f} | {p.score} | {r['inv']}% | {p.kind} "
                 f"| {p.guidance[:110]} |")

    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    tag = args.tag or (f"target{args.target_pct:g}" if args.target_pct else "baseline")
    out = out_dir / f"top{args.top}_sim_{end_date.date()}_{tag}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"\nreport written: {out}")
    print(f"TOTAL ${total0:,.0f} -> FIXED ${tf:,.2f}  MANAGED ${tm:,.2f}  BUY&HOLD ${tb:,.2f}")


if __name__ == "__main__":
    main()
