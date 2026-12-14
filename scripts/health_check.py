"""Daily health check of the live paper bots: did every scheduled run happen, and did each bot save its day?

For each of the last N US trading days (Alpaca calendar) it checks:
  - data/live/run.log has a premarket and a close run, with no Python error in either
  - each long-term bot's equity.csv has a row for that day
  - the Alpaca dip bot's equity.csv has a row (= it traded that day), and its log has no ERROR
Writes reports/live/health.md and appends a short "Health" section to reports/live/latest.md
and to that day's *_close.md report. Called at the end of the 23:40 close run (scripts/live_b_run.cmd).

  python -m scripts.health_check [--days 10]
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys

import pandas as pd

from scripts import alpaca_dip_bot as ab

ROOT = ab.ROOT
LIVE = ROOT / "data" / "live"
REPORTS = ROOT / "reports" / "live"
BOTS = {"rebound_select_50": "Rebound Select 50", "original": "Original", "momentum_10": "Momentum 10",
        "momentum_7": "Momentum 7", "momentum_3m": "Momentum 3 Markets"}


def trading_days(n):
    now = dt.datetime.now(ab.NY)
    end = now.date() if now.hour >= 17 else now.date() - dt.timedelta(days=1)
    cal = ab.api("GET", f"{ab.TRADE}/calendar",
                 params=dict(start=(end - dt.timedelta(days=3 * n + 7)).isoformat(), end=end.isoformat())).json()
    return [(dt.date.fromisoformat(c["date"]), c["close"]) for c in cal][-n:]


def run_log_sections():
    """{(date, kind): text} from the ==== headers written by live_b_run.cmd (date is dd/mm/yyyy)."""
    out, key, buf = {}, None, []
    hdr = re.compile(r"^==== (\d\d)/(\d\d)/(\d{4}) .*?(premarket|close)\s*$")
    for line in (LIVE / "run.log").read_text(encoding="utf-8", errors="replace").splitlines():
        m = hdr.match(line)
        if m:
            if key:
                out[key] = out.get(key, "") + "\n".join(buf)
            key, buf = (dt.date(int(m[3]), int(m[2]), int(m[1])), m[4]), []
        elif key:
            buf.append(line)
    if key:
        out[key] = out.get(key, "") + "\n".join(buf)
    return out


def equity_days(path):
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(pd.to_datetime(df.iloc[:, 0]).dt.date)


def check(n):
    days = trading_days(n)
    secs = run_log_sections()
    eq = {b: equity_days(LIVE / b / "equity.csv") for b in BOTS}
    starts = {b: min(v) if v else None for b, v in eq.items()}
    al_eq = equity_days(LIVE / "alpaca_dip" / "equity.csv")
    al_start = min(al_eq) if al_eq else None
    al_log = (LIVE / "alpaca_dip" / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    problems = []
    for d, close in days:
        for kind in ("premarket", "close"):
            txt = secs.get((d, kind))
            if txt is None:
                problems.append(f"{d:%a %d %b}: no {kind} run")
            elif "Traceback" in txt:
                problems.append(f"{d:%a %d %b}: {kind} run had a Python error (see data/live/run.log)")
        for b, name in BOTS.items():
            if starts[b] and d > starts[b] and d not in eq[b]:
                problems.append(f"{d:%a %d %b}: {name} saved no account value")
        if al_start and d >= al_start:
            lines = [l for l in al_log if l.startswith(d.isoformat())]
            if any("ERROR" in l for l in lines):
                problems.append(f"{d:%a %d %b}: Alpaca bot error (see data/live/alpaca_dip/run.log)")
            if d not in al_eq:
                why = f"missed the {close} early close" if close < "16:00" else "did not trade"
                problems.append(f"{d:%a %d %b}: Alpaca bot {why}")
    return days, problems


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10)
    a = ap.parse_args()
    days, problems = check(a.days)
    span = f"{days[0][0]:%d %b} – {days[-1][0]:%d %b}"
    if problems:
        head = f"⚠️ **{len(problems)} problem(s)** in the last {len(days)} trading days ({span}):"
        body = "\n".join(f"- {p}" for p in problems)
    else:
        head = (f"✅ All runs OK in the last {len(days)} trading days ({span}): premarket and close runs every day, "
                f"every bot saved its day, Alpaca bot ran every day, no errors.")
        body = ""
    stamp = f"Checked {dt.datetime.now(ab.NY):%Y-%m-%d %H:%M} New York."
    section = "\n## Health\n\n" + head + ("\n\n" + body if body else "") + "\n"
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "health.md").write_text("# Live bots — health check\n" + section + "\n" + stamp + "\n", encoding="utf-8")
    last = days[-1][0]
    for p in (REPORTS / "latest.md", REPORTS / f"{last.isoformat()}_close.md"):
        if p.exists():
            t = p.read_text(encoding="utf-8")
            t = re.sub(r"\n## Health\n.*?(?=\n## |\Z)", "", t, flags=re.S).rstrip("\n") + "\n"
            p.write_text(t + section, encoding="utf-8")
    print(head)
    if body:
        print(body)


if __name__ == "__main__":
    main()
