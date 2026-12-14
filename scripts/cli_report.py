"""Terminal report: run the same engine the dashboard uses, print it as text.

Usage:
    python -m scripts.cli_report AAPL NVDA          # analyze tickers
    python -m scripts.cli_report --movers 10        # scan today's most-active stocks
    python -m scripts.cli_report AAPL --pace standard
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("STOCKANALYZER_DB", os.path.join(os.getcwd(), "cli_trades.db"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()
os.environ.pop("DATABASE_URL", None)  # use local file caches, not the app DB

from stockanalyzer.explain.swing import build_swing_plan  # noqa: E402
from stockanalyzer.pipeline import analyze_ticker  # noqa: E402
from stockanalyzer.radar_worker import _decision_report  # noqa: E402
from stockanalyzer.strategy import SwingPace  # noqa: E402
from stockanalyzer.verdict.aggregate import build_verdict  # noqa: E402
from stockanalyzer.explain.recommend import UseCase, preset_for  # noqa: E402


def analyze(ticker: str, pace: SwingPace):
    result = analyze_ticker(ticker)
    report = _decision_report(result)
    sentiment = result.sentiment.score if result.sentiment and result.sentiment.available else None
    investor = build_verdict(result.reports, sentiment)
    investor_pct = round((investor.score + 1) / 2 * 100)
    plan = build_swing_plan(report, UseCase.BUY, pace, all_reports=result.reports,
                            context={"investor_pct": investor_pct, "sentiment": sentiment}
                            ) if report else None
    return result, investor, investor_pct, plan


def bots_that_would_buy(plan) -> list[str]:
    if plan is None or not plan.actionable:
        return []
    out = []
    if plan.go:
        out.append("bot-GO")
    if plan.score >= 70 and plan.kind == "immediate" and not plan.go:
        out.append("bot-70")
    if plan.kind == "breakout_wait" and plan.score >= 55:
        out.append("bot-BRK")
    return out


def print_full(ticker: str, pace: SwingPace) -> None:
    result, investor, inv_pct, plan = analyze(ticker, pace)
    q = result.quote
    print("=" * 78)
    price = f"${q.price:.2f}" if q and q.price else "?"
    print(f"{result.ticker}   price {price}   (data: {result.provider})")
    if result.errors:
        print(f"  data gaps: {result.errors}")

    print("\n-- 1. Trend per timeframe (bias -1 bearish .. +1 bullish) --")
    for tf, rep in result.reports.items():
        bar = "#" * int(round(abs(rep.bias_score) * 10))
        side = "+" if rep.bias_score >= 0 else "-"
        print(f"  {tf.value:>4}: {rep.bias_score:+.2f} {side}{bar:<10} {rep.trend.evidence[:52]}")

    pre = preset_for(investor.score)
    print(f"\n-- 2. Long-term verdict: {investor.label}  score {investor.score:+.2f} "
          f"-> {pre.label} ({inv_pct}%) --")
    for line in investor.explanation[:4]:
        print(f"  * {line}")

    if plan is None:
        print("\n(no swing plan: missing short-term data)")
        return
    print(f"\n-- 3. Swing trade plan ({plan.horizon}) --")
    light = {"go": "GREEN - GO", "forming": "YELLOW - forming", "no": "RED - no trade"}
    print(f"  Light : {light.get(plan.light, plan.light)}   Score {plan.score}/100 "
          f"({plan.score_label})   Plan type: {plan.kind}")
    print(f"  Setup : {plan.setup}")
    print(f"  Entry : ${plan.entry:.2f}" + (f"   (trigger: close above ${plan.trigger:.2f})"
                                          if plan.trigger else ""))
    print(f"  Stop  : ${plan.stop:.2f}  ({plan.stop_pct:+.1f}%)")
    t2 = f"   next: ${plan.target2:.2f}" if plan.target2 else ""
    print(f"  Target: ${plan.target1:.2f}  ({plan.target1_pct:+.1f}%){t2}")
    print(f"  R:R   : {plan.rr}:1    daily volatility ~{plan.daily_atr_pct}%")
    print(f"  Advice: {plan.guidance}")

    print("\n-- 4. Score checklist --")
    for c in plan.checks:
        mark = "n/a" if c.na else ("OK " if c.ok else "x  ")
        print(f"  [{mark}] {c.name:<28} w{c.weight:<3} {c.detail[:60]}")

    bots = bots_that_would_buy(plan)
    print(f"\n-- 5. Paper-trading bots that would buy now: {', '.join(bots) or 'none'} --")


def print_scan(tickers: list[str], pace: SwingPace) -> None:
    print(f"{'TICKER':<7}{'PRICE':>9}{'LIGHT':>9}{'SCORE':>6}  {'TYPE':<14}"
          f"{'ENTRY':>8}{'STOP':>8}{'TARGET':>8}{'R:R':>5}  BOTS")
    rows = []
    for t in tickers:
        try:
            result, _, _, plan = analyze(t, pace)
        except Exception as exc:
            print(f"{t:<7} error: {exc}")
            continue
        if plan is None:
            continue
        rows.append((plan.score, t, result, plan))
    for _, t, result, p in sorted(rows, key=lambda r: -r[0]):
        price = result.quote.price if result.quote else 0
        print(f"{t:<7}{price:>9.2f}{p.light:>9}{p.score:>6}  {p.kind:<14}"
              f"{p.entry:>8.2f}{p.stop:>8.2f}{p.target1:>8.2f}{p.rr:>5}  "
              f"{','.join(bots_that_would_buy(p)) or '-'}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*")
    ap.add_argument("--movers", type=int, help="scan N most-active US stocks")
    ap.add_argument("--pace", choices=["fast", "standard"], default="fast")
    args = ap.parse_args()
    pace = SwingPace(args.pace)
    if args.movers:
        from stockanalyzer.data.movers import most_active
        tickers = [m.symbol for m in most_active(args.movers)]
        print(f"Today's most active: {' '.join(tickers)}\n")
        print_scan(tickers, pace)
    for t in args.tickers:
        print_full(t.upper(), pace)


if __name__ == "__main__":
    main()
