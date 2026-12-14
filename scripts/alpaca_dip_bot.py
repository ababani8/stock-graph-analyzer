"""Momentum close dip — live on the Alpaca PAPER account (started 2026-11-18).

Rules (as tested in scripts/swing_lab, idea A, dip 0.5 ATR; reports/swing_lab_cost0.03.md):
  * Stocks: the current S&P 500 list (data/universe_sp500_live.csv), price above $5.
  * Each trading day, 4 minutes before the close (15:56 New York; 12:56 on half days), with the latest
    IEX trade price as 'now':
      - sell a held stock if now > its 5-day average (last 4 closes + now), or it has been held 10 days;
      - the top 50 by 6-month gain (yesterday's close / close 127 trading days earlier) that are down at
        least 0.5 x ATR(14, up to yesterday) from yesterday's close are buy candidates, best gain first;
      - buy into free slots (10 slots, 10% of the account each), never more than the account's own money
        (no margin, although the paper account allows 2x).
  * Orders: plain market orders (time_in_force 'day') sent at ~15:56. Until 2026-11-20 they were
    market-on-close ('cls', decision at 15:45), but Alpaca's PAPER engine does not simulate the closing
    auction: 17 of 19 MOC orders expired unfilled, the other 2 filled in part. With real money the MOC
    version is the one to use (set ORDER_TIF = "cls", MINUTES_BEFORE_CLOSE = 15).
  * Whole shares only.

Each run also records the fills of earlier runs against the official close (data/live/alpaca_dip/fills.csv).
A market order at 15:56 pays the spread plus 4 minutes of drift, so this measured cost is an upper bound
for a real close-auction order.

Files: data/live/alpaca_dip/state.json (entry dates), equity.csv, fills.csv, run.log;
report reports/live/alpaca_dip.md.

Usage:
  python -m scripts.alpaca_dip_bot            # wait until 15:45 New York, then trade (scheduled task)
  python -m scripts.alpaca_dip_bot --dry --now  # decide with current prices, send nothing
  python -m scripts.alpaca_dip_bot --report     # fills + report only
Scheduled task (Windows, Mon-Fri 21:15 Israel time; the script waits for 15:45 New York itself):
  schtasks /Create /TN "TraderBot Alpaca Dip" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 21:15
           /TR "<repo>\\scripts\\run_alpaca_dip.cmd"
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from scripts import intraday_fetch as fx

ROOT = fx.ROOT
DIR = ROOT / "data" / "live" / "alpaca_dip"
REPORT = ROOT / "reports" / "live" / "alpaca_dip.md"
TRADE = "https://paper-api.alpaca.markets/v2"
DATA = "https://data.alpaca.markets/v2"
NY = ZoneInfo("America/New_York")
SLOTS, TOP, DIP, MAX_DAYS, LOOKBACK = 10, 50, 0.5, 10, 127
MINUTES_BEFORE_CLOSE = 4
ORDER_TIF = "day"          # "cls" = market-on-close (real-money version; the paper engine does not fill it)
START_DATE = "2026-11-18"


# ---------- helpers ----------
def log(msg):
    DIR.mkdir(parents=True, exist_ok=True)
    line = f"{dt.datetime.now(NY):%Y-%m-%d %H:%M:%S} NY  {msg}"
    print(line, flush=True)
    with open(DIR / "run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def api(method, url, **kw):
    for i in range(4):
        try:
            r = requests.request(method, url, headers=fx.keys(), timeout=30, **kw)
            if r.status_code == 429:
                time.sleep(3 * (i + 1))
                continue
            return r
        except requests.RequestException as e:
            if i == 3:
                raise
            time.sleep(3 * (i + 1))
    return r


def universe():
    t = pd.read_csv(ROOT / "data" / "universe_sp500_live.csv")["ticker"].tolist()
    return sorted({x.replace("-", ".") for x in t})


def daily_bars(symbols, start, end):
    """daily bars (split-adjusted, SIP) -> dict of DataFrames o/h/l/c (index = date, columns = symbols)."""
    # the free data plan serves SIP bars only if they end 15+ minutes ago
    latest = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = min(end, latest) if "T" in end else min(f"{end}T00:00:00Z", latest)
    rows = []
    for i in range(0, len(symbols), 100):
        part = ",".join(symbols[i:i + 100])
        token = None
        while True:
            p = dict(symbols=part, timeframe="1Day", start=start, end=end, adjustment="split", feed="sip",
                     limit=10000)
            if token:
                p["page_token"] = token
            r = api("GET", f"{DATA}/stocks/bars", params=p)
            r.raise_for_status()
            j = r.json()
            for s, bars in (j.get("bars") or {}).items():
                for b in bars:
                    rows.append((s, b["t"][:10], b["o"], b["h"], b["l"], b["c"]))
            token = j.get("next_page_token")
            if not token:
                break
    df = pd.DataFrame(rows, columns=["s", "d", "o", "h", "l", "c"])
    df["d"] = pd.to_datetime(df["d"])
    return {k: df.pivot(index="d", columns="s", values=k).sort_index() for k in "ohlc"}


def prices_now(symbols):
    out = {}
    for i in range(0, len(symbols), 200):
        r = api("GET", f"{DATA}/stocks/snapshots", params=dict(symbols=",".join(symbols[i:i + 200]), feed="iex"))
        r.raise_for_status()
        for s, v in r.json().items():
            t = (v or {}).get("latestTrade") or {}
            if t.get("p"):
                out[s] = float(t["p"])
    return out


def load_state():
    p = DIR / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"positions": {}, "last_fill_check": None}


def save_state(st):
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = DIR / "state.json.tmp"
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(DIR / "state.json")


# ---------- the decision (pure; also used by the self-check) ----------
def decide(C, H, L, now, held, equity, invested_after):
    """C/H/L: daily panels up to YESTERDAY (last row = yesterday). now: {sym: price}. held: {sym: (days
    held including today, market value)}. Returns (sells, buys[(sym, dollars)], info)."""
    H, L = H.reindex(columns=C.columns), L.reindex(columns=C.columns)
    pc = C.iloc[-1]
    atr = (np.maximum(H - L, np.maximum((H - C.shift(1)).abs(), (L - C.shift(1)).abs()))).rolling(14).mean().iloc[-1]
    mom = pc / C.iloc[-LOOKBACK] - 1                 # = close(t-1) / close(t-127), as swing_lab if len(C) > LOOKBACK else pd.Series(dtype=float)
    sum4 = C.iloc[-4:].sum()
    sells = []
    for s, (days, _mv) in held.items():
        p = now.get(s)
        if p is None or s not in C.columns:
            continue
        sma5 = (sum4[s] + p) / 5
        if days >= MAX_DAYS or p > sma5:
            sells.append(s)
    kept = {s: v for s, v in held.items() if s not in sells}
    nowS = pd.Series(now).reindex(C.columns)
    ok = (pc > 5) & nowS.notna() & mom.notna() & atr.notna()
    top = (mom.where(pc > 5).rank(ascending=False) <= TOP) & ok   # rank first, then require data (as swing_lab)
    dip = nowS <= pc - DIP * atr
    cand = mom[top & dip].sort_values(ascending=False)
    cand = [s for s in cand.index if s not in held]
    free_slots = SLOTS - len(kept)
    cash = equity * 0.99 - invested_after
    buys = []
    for s in cand[:max(free_slots, 0)]:
        amt = min(equity / SLOTS, cash)
        if amt < now[s]:
            break
        buys.append((s, amt))
        cash -= amt
    info = dict(candidates=len(cand), top=int(top.sum()), free=free_slots)
    return sells, buys, info


# ---------- fills / cost measurement ----------
def record_fills(st):
    since = st.get("last_fill_check") or START_DATE
    r = api("GET", f"{TRADE}/orders", params=dict(status="closed", after=f"{since}T00:00:00Z", limit=500,
                                                    direction="asc"))
    r.raise_for_status()
    orders = [o for o in r.json() if o.get("time_in_force") in ("cls", "day") and o.get("type") == "market"]
    p = DIR / "fills.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["id"])
    new = [o for o in orders if o["id"] not in set(old["id"])]
    if not new:
        return
    syms = sorted({o["symbol"] for o in new})
    first = min(o["submitted_at"][:10] for o in new)
    today = dt.datetime.now(NY).date().isoformat()
    bars = daily_bars(syms, first, today)["c"]
    rows = []
    for o in new:
        d = pd.Timestamp(o["submitted_at"][:10])
        close = bars[o["symbol"]].get(d, np.nan) if o["symbol"] in bars.columns else np.nan
        fill = float(o["filled_avg_price"]) if o.get("filled_avg_price") else np.nan
        side = 1 if o["side"] == "buy" else -1
        rows.append(dict(id=o["id"], date=d.date().isoformat(), symbol=o["symbol"], side=o["side"],
                         qty=o.get("filled_qty"), status=o["status"], fill=fill, close=close,
                         order=o.get("time_in_force"), asked=o.get("qty"),
                         cost_pct=side * (fill / close - 1) * 100 if close == close and fill == fill else np.nan))
    if pd.Timestamp(today) not in bars.index:          # today's close not final yet: re-check next run
        rows = [x for x in rows if x["date"] != today]
    if rows:
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(p, index=False)
        log(f"recorded {len(rows)} fills")
    st["last_fill_check"] = max([since] + [x["date"] for x in rows]) if rows else since


def write_report(st):
    acct = api("GET", f"{TRADE}/account").json()
    pos = api("GET", f"{TRADE}/positions").json()
    eqp = DIR / "equity.csv"
    eq = pd.read_csv(eqp) if eqp.exists() else pd.DataFrame(columns=["date", "equity", "spy"])
    fills = pd.read_csv(DIR / "fills.csv") if (DIR / "fills.csv").exists() else pd.DataFrame()
    L = ["# Momentum close dip — Alpaca paper account", "",
         f"Started {START_DATE}. Rules: `scripts/alpaca_dip_bot.py`. Updated {dt.datetime.now(NY):%Y-%m-%d %H:%M} New York.", "",
         f"**Account equity: ${float(acct['equity']):,.0f}** (start $100,000: {(float(acct['equity']) / 1e5 - 1) * 100:+.2f}%). "
         f"Cash ${float(acct['cash']):,.0f}.", ""]
    if len(eq) > 1:
        e, s = eq["equity"].astype(float), eq["spy"].astype(float)
        L.append(f"Since start: bot {(e.iloc[-1] / 1e5 - 1) * 100:+.2f}%, SPY {(s.iloc[-1] / s.iloc[0] - 1) * 100:+.2f}%.")
        L.append("")
    L += ["## Positions", "", "| Stock | Shares | Bought | Days held | Value | Gain |", "|---|---|---|---|---|---|"]
    for p in pos:
        e = st["positions"].get(p["symbol"], {})
        L.append(f"| {p['symbol']} | {p['qty']} | {e.get('entry', '?')} | {e.get('days', '?')} | "
                 f"${float(p['market_value']):,.0f} | {float(p['unrealized_plpc']) * 100:+.2f}% |")
    if not pos:
        L.append("| (none) | | | | | |")
    L += ["", "## Real cost: fill vs official close", "",
          "Market orders at ~15:56 (until 2026-11-20: close-auction orders, which the paper account mostly "
          "did not fill). This includes the spread and the last minutes' moves, so it is an upper bound for a real "
          "close-auction order.", ""]
    if len(fills):
        fq = pd.to_numeric(fills["qty"], errors="coerce").fillna(0)
        f = fills[fq > 0]
    else:
        f = fills
    if len(f):
        c = f["cost_pct"].astype(float).dropna()
        L += [f"{len(c)} filled orders: average cost {c.mean():+.3f}% per side (+ = worse), "
              f"median {c.median():+.3f}%, worst {c.max():+.3f}%. Backtest assumes 0.03%; it fails at 0.10%.", ""]
        L += ["| Date | Stock | Side | Shares | Fill | Close | Cost |", "|---|---|---|---|---|---|---|"]
        for _, x in f.tail(20).iloc[::-1].iterrows():
            L.append(f"| {x['date']} | {x['symbol']} | {x['side']} | {x['qty']} | {x['fill']:.2f} | {x['close']:.2f} | {x['cost_pct']:+.3f}% |")
        asked = pd.to_numeric(fills.get("asked", pd.Series(np.nan, index=fills.index)), errors="coerce")
        bad = fills[(fq == 0) | (fq < asked)]
        if len(bad):
            L += ["", f"Not or only partly filled: {len(bad)} orders ({', '.join(sorted(set(bad['status'].astype(str))))})."]
    else:
        L.append("No fills recorded yet.")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------- main run ----------
def run(dry, now_flag, early_only=False):
    st = load_state()
    clock = api("GET", f"{TRADE}/clock").json()
    today = dt.datetime.now(NY).date()
    cal = api("GET", f"{TRADE}/calendar", params=dict(start=today.isoformat(), end=today.isoformat())).json()
    if not cal or cal[0]["date"] != today.isoformat():
        log("market closed today; report only")
        record_fills(st); save_state(st); write_report(st)
        return
    close_t = dt.datetime.combine(today, dt.time.fromisoformat(cal[0]["close"]), NY)
    decide_t = close_t - dt.timedelta(minutes=MINUTES_BEFORE_CLOSE)
    if early_only and close_t.time() >= dt.time(16, 0):
        log("early-close run: normal close today, the 21:15 run trades")
        return
    record_fills(st)
    eqp = DIR / "equity.csv"
    if not dry and eqp.exists() and today.isoformat() in set(pd.read_csv(eqp)["date"].astype(str)):
        log("already traded today; report only")
        save_state(st); write_report(st)
        return
    syms = universe()
    held_syms = [p["symbol"] for p in api("GET", f"{TRADE}/positions").json()]
    allsyms = sorted(set(syms) | set(held_syms) | {"SPY"})
    bars = daily_bars(allsyms, (today - dt.timedelta(days=330)).isoformat(), today.isoformat())
    C, H, L = (bars[k][bars[k].index < pd.Timestamp(today)] for k in "chl")
    log(f"daily bars: {C.shape[1]} stocks, {len(C)} days up to {C.index[-1].date()}")
    if not now_flag:
        wait = (decide_t - dt.datetime.now(NY)).total_seconds()
        if dt.datetime.now(NY) > close_t - dt.timedelta(minutes=2):
            log("too late for close orders today; report only")
            save_state(st); write_report(st)
            return
        if wait > 0:
            log(f"waiting {wait / 60:.0f} min until {decide_t:%H:%M} New York")
            time.sleep(wait)
    now = prices_now(allsyms)
    acct = api("GET", f"{TRADE}/account").json()
    equity = float(acct["equity"])
    positions = {p["symbol"]: p for p in api("GET", f"{TRADE}/positions").json()}
    # entry dates: keep ours; positions we don't know get today
    for s in positions:
        st["positions"].setdefault(s, {"entry": today.isoformat()})
    for s in [s for s in st["positions"] if s not in positions]:
        del st["positions"][s]                                   # sold, or a buy that never filled
    days_idx = list(C.index.date) + [today]
    held = {}
    for s, p in positions.items():
        ent = dt.date.fromisoformat(st["positions"][s]["entry"])
        days = sum(1 for d in days_idx if d > ent)
        st["positions"][s]["days"] = days
        held[s] = (days, float(p["market_value"]))
    sells, _, _ = decide(C[[c for c in C.columns if c in syms or c in held]], H, L, now, held, equity, 0)
    invested_after = sum(mv for s, (d, mv) in held.items() if s not in sells)
    sells, buys, info = decide(C[[c for c in C.columns if c in syms or c in held]], H, L, now, held, equity,
                               invested_after)
    log(f"equity ${equity:,.0f}; held {len(held)}; sell {sells}; top50 {info['top']}, dip candidates "
        f"{info['candidates']}, free slots {info['free']}; buy {[(s, round(a)) for s, a in buys]}")
    sent = []
    if not dry:
        for s in sells:
            q = positions[s]["qty"]
            r = api("POST", f"{TRADE}/orders", json=dict(symbol=s, qty=q, side="sell", type="market", time_in_force=ORDER_TIF))
            sent.append((s, "sell", q, r.status_code, r.text[:120] if not r.ok else ""))
        for s, amt in buys:
            q = int(math.floor(amt / now[s]))
            if q < 1:
                continue
            r = api("POST", f"{TRADE}/orders", json=dict(symbol=s, qty=str(q), side="buy", type="market", time_in_force=ORDER_TIF))
            sent.append((s, "buy", q, r.status_code, r.text[:120] if not r.ok else ""))
            if r.ok:
                st["positions"][s] = {"entry": today.isoformat(), "days": 0}
        for x in sent:
            log(f"order {x}")
    eq = pd.read_csv(eqp) if eqp.exists() else pd.DataFrame(columns=["date", "equity", "spy"])
    eq = eq[eq["date"] != today.isoformat()]
    if not dry:
        eq = pd.concat([eq, pd.DataFrame([dict(date=today.isoformat(), equity=equity, spy=now.get("SPY"))])])
        eq.to_csv(eqp, index=False)
        save_state(st)
    write_report(st)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="decide but send no orders, save nothing")
    ap.add_argument("--now", action="store_true", help="do not wait for 15:45 New York")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--early-only", action="store_true",
                    help="trade only if the market closes early today (e.g. 13:00 on 24 Dec); else exit")
    a = ap.parse_args()
    try:
        if a.report:
            st = load_state(); record_fills(st); save_state(st); write_report(st)
        else:
            run(a.dry, a.now, a.early_only)
    except Exception:
        log("ERROR " + traceback.format_exc().replace("\n", " | "))
        raise


if __name__ == "__main__":
    main()
