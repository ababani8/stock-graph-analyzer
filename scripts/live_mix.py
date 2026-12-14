"""Live paper account 'Momentum 3 Markets' (approved 2026-11-15 after scripts/momentum_mix.py).

Three parts, one dollar account: the top 10 by 9-month gain in each of the S&P 500, the S&P 400 (US mid
caps) and the TA-125 (Tel Aviv). Inside each part the live momentum rules (scripts/live_bots: re-picked at
that market's last close of the month, traded at its next open, stayers kept, leavers sold). At each
part's re-pick it is reset to a third of the whole account: its stayers are scaled up or down by the same
factor and the rest is split evenly over its newcomers (the 'thirds reset monthly' version of the study).

Tel Aviv trades in shekels: at the start a third of the dollars was changed into shekels once (rate kept
as st['fx0']) and that part is counted at the same fixed rate from then on, so there is no daily currency
effect (the study's 'as if hedged'). Yahoo gives Tel Aviv prices in agorot and sometimes switches units;
fix_units() repairs that. No costs except $0.02 a share on US sales, like the other live momentum bots. Prices for the
mid caps and Tel Aviv live in data/history_live_world/; the S&P 500 uses data/history_live/.

Usage:
  python -m scripts.live_mix init [--cash 100000]     start after the last finished close
  python -m scripts.live_mix run                      catch up (live_bots close/premarket call this)
  python -m scripts.live_mix selftest                 replay 2019-26 on the saved study data
  python -m scripts.live_mix talist                   rebuild the Tel Aviv list (125 largest by market value)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import live_bots as lb

ROOT = lb.ROOT
HISTW = ROOT / "data" / "history_live_world"
BOT = "momentum_3m"
NAME = "Momentum 3 Markets"
ABOUT = ("the 10 stocks with the biggest 9-month gain in each of the S&P 500, the US mid caps (S&P 400) "
         "and Tel Aviv (TA-125), a third of the account each, reset to thirds at each monthly re-pick "
         "(backtest 2019-26: +1011% after costs, beat Momentum 10 at all 7 re-pick timings)")
TOP, LOOK = 10, 189
FX_TK, TA_INDEX = "ILS=X", "^TA125.TA"
MKTS = {
    "ta": dict(name="Tel Aviv (TA-125)", universe=ROOT / "data" / "universe_ta125_live.csv", hist=HISTW,
               cal=(HISTW, TA_INDEX), agorot=True, spread=0.0),
    "us": dict(name="S&P 500", universe=lb.UNIVERSE, hist=lb.HIST, cal=(lb.HIST, "SPY"), agorot=False,
               spread=lb.SPREAD),
    "sp400": dict(name="US mid caps (S&P 400)", universe=ROOT / "data" / "universe_sp400_live.csv", hist=HISTW,
                  cal=(lb.HIST, "SPY"), agorot=False, spread=lb.SPREAD),
}
DEBUG = False
RESET = True                                      # False: parts keep their own money (self-test only)
IL, TA_DONE = "Asia/Jerusalem", dtime(18, 0)      # Tel Aviv closes 17:25 Israel time


# ----------------------------------------------------------------------------- data
def universe(mkt: str) -> pd.DataFrame:
    u = pd.read_csv(MKTS[mkt]["universe"])
    if mkt == "sp400":                                   # a stock that moved up to the S&P 500 counts there
        u = u[~u["ticker"].isin(pd.read_csv(lb.UNIVERSE)["ticker"])]
    return u


NOT_LOCAL = {"CYBR.TA", "UMH.TA"}                  # US companies also listed in Tel Aviv (Palo Alto, UMH)


def ta_list(n: int = 125) -> None:
    """Rebuild data/universe_ta125_live.csv as the n largest Tel Aviv stocks by market value (Yahoo
    screener) - close to the TA-125, whose public lists are out of date. The old file is kept."""
    import yfinance as yf
    from yfinance import EquityQuery
    q = EquityQuery("and", [EquityQuery("eq", ["region", "il"]), EquityQuery("eq", ["exchange", "TLV"])])
    r = yf.screen(q, sortField="intradaymarketcap", sortAsc=False, size=n + 25)
    rows = [(x["symbol"], x.get("longName") or x.get("shortName") or "") for x in r["quotes"]
            if x.get("quoteType") == "EQUITY" and x["symbol"] not in NOT_LOCAL][:n]
    path = MKTS["ta"]["universe"]
    old = pd.read_csv(path)
    old.to_csv(path.with_name(f"universe_ta125_before_{pd.Timestamp.now():%Y-%m-%d}.csv"), index=False)
    pd.DataFrame(rows, columns=["ticker", "name"]).assign(sector="").sort_values("ticker").to_csv(path, index=False)
    new = {t for t, _ in rows}
    print(f"{len(rows)} stocks; added {sorted(new - set(old.ticker))}; removed {sorted(set(old.ticker) - new)}")


def refresh() -> dict[str, float]:
    tks = [FX_TK, TA_INDEX] + universe("sp400")["ticker"].tolist() + universe("ta")["ticker"].tolist()
    return lb.refresh(tks, HISTW)


def fix_units(df: pd.DataFrame) -> pd.DataFrame:
    """Yahoo sometimes switches a Tel Aviv stock between agorot and shekels (a one-day x100 or /100 jump,
    e.g. ISRA/RATI on 2026-05-18, ALRPR on 2026-10-30). Rescale everything before the switch to the
    newer unit, so the history is continuous."""
    df = df.copy()
    c = df["close"].where(df["close"] > 0)
    r = c / c.shift(1)
    cols = [k for k in ("open", "high", "low", "close", "dividend") if k in df]
    for d in r.index[(r > 50) | (r < 0.02)]:
        df.loc[df.index < d, cols] *= 100.0 if r[d] > 50 else 0.01
    return df


def load() -> dict:
    """{mkt: (calendar, {ticker: daily frame on that calendar})}, plus 'fx' (shekels per dollar)."""
    out = {}
    for mkt, m in MKTS.items():
        cal = pd.read_csv(m["cal"][0] / f"{m['cal'][1]}_daily.csv", index_col=0, parse_dates=True).index
        fr = {}
        for tk in universe(mkt)["ticker"]:
            p = m["hist"] / f"{tk}_daily.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p, index_col=0, parse_dates=True)
            df = df[~df.index.duplicated(keep="last")]
            if m["agorot"]:
                df = fix_units(df)
            div =df["dividend"].reindex(cal).fillna(0.0) if "dividend" in df else 0.0
            df = df[["open", "high", "low", "close"]].reindex(cal).ffill()
            df["dividend"] = div
            fr[tk] = df
        out[mkt] = (cal, fr)
    fx = pd.read_csv(HISTW / f"{FX_TK}_daily.csv", index_col=0, parse_dates=True)["close"]
    out["fx"] = fx[fx > 0].sort_index()
    return out


def finished(mkt: str, cal) -> list[pd.Timestamp]:
    if mkt != "ta":
        return lb.finished_days(cal)
    n = pd.Timestamp.now(tz=IL)
    today = pd.Timestamp(n.date())
    return [d for d in cal if d < today or (d == today and n.time() >= TA_DONE)]


def converter(mkt: str, rate: float | None, day=None):
    """Local price -> account units. Tel Aviv stays in shekels: its third was changed into shekels once,
    at the start rate (st['fx0']), and is counted at that same rate from then on - no daily currency
    effect (as the study, 'as if hedged'). rate None = self-test (prices used as they are)."""
    if not MKTS[mkt]["agorot"] or rate is None:
        return lambda x: x
    return lambda x: x / 100.0 / rate


# ----------------------------------------------------------------------------- one part, one day
def part_value(part: dict) -> float:
    return sum(p["shares"] * p["last_usd"] for p in part["positions"])


def equity(st: dict) -> float:
    return st["cash"] + sum(part_value(pt) for pt in st["parts"].values())


def step_part(st: dict, mkt: str, day: str, bar, div, usd, spread: float) -> list[dict]:
    """Dividends; at the open after a re-pick: sell the leavers, reset the part to a third of the
    account (stayers scaled, newcomers split the rest); then the closes."""
    part, ev = st["parts"][mkt], []
    for p in part["positions"]:
        d = div(p["tk"])
        if d:
            st["cash"] += p["shares"] * usd(d)
            ev.append(dict(kind="dividend", mkt=mkt, tk=p["tk"], amount=p["shares"] * usd(d)))
    mp = part.get("mom_plan")
    if mp:
        keep, proceeds = [], 0.0
        for p in part["positions"]:
            if p["tk"] in mp["sell"]:
                px = bar(p["tk"])["open"]
                got = p["shares"] * usd(px - spread)
                st["cash"] += got
                proceeds += got
                t = dict(mkt=mkt, tk=p["tk"], buy_day=p["buy_day"], buy_px=p["entry"], sell_day=day, sell_px=px,
                         size=p["size"], why="dropped out of the top 10 (sold at the open)",
                         pct=(px / p["entry"] - 1) * 100, pnl=got - p["size"])
                st.setdefault("closed", []).append(t)
                ev.append(dict(kind="sell", **t))
            else:
                keep.append(p)
        part["positions"] = keep
        held = {p["tk"] for p in keep}
        new = [tk for tk in mp["buy"] if tk not in held and bar(tk)["open"] > 0]
        val = {p["tk"]: p["shares"] * usd(bar(p["tk"])["open"]) for p in keep}
        stay = sum(val.values())
        others = sum(part_value(pt) for m, pt in st["parts"].items() if m != mkt)
        target = min((st["cash"] + stay + others) / 3, stay + st["cash"]) if RESET else (stay + proceeds or st["start_cash"] / 3)
        f = target / (stay + proceeds) if new and stay + proceeds > 0 else (target / stay if stay > 0 else 0.0)
        for p in keep:                                   # stayers to f x their value
            px = bar(p["tk"])["open"]
            delta = val[p["tk"]] * (f - 1)
            if abs(delta) < 1.0:
                continue
            if delta > 0:
                p["entry"] = (p["shares"] * p["entry"] + delta / usd(1.0)) / (p["shares"] + delta / usd(px))
                p["shares"] += delta / usd(px)
                p["size"] += delta
                st["cash"] -= delta
                ev.append(dict(kind="topup", mkt=mkt, tk=p["tk"], size=delta))
            else:
                cut = -delta / usd(px)
                p["size"] *= 1 - cut / p["shares"]
                p["shares"] -= cut
                st["cash"] += cut * usd(px - spread)
                ev.append(dict(kind="trim", mkt=mkt, tk=p["tk"], size=-delta))
        if new:
            each = (target - stay * f) / len(new)
            for tk in new:
                px = bar(tk)["open"]
                info = mp.get("why", {}).get(tk, "")
                part["positions"].append(dict(tk=tk, buy_day=day, entry=px, shares=each / usd(px), size=each,
                                              last=px, last_usd=usd(px), days=0, why_in=info))
                st["cash"] -= each
                ev.append(dict(kind="buy", mkt=mkt, tk=tk, price=px, size=each, why=info))
        part["mom_plan"] = None
    for p in part["positions"]:
        p["last"] = bar(p["tk"])["close"]
        p["last_usd"] = usd(p["last"])
        p["days"] = p.get("days", 0) + (p["buy_day"] != day)
    return ev


JUMP = 0.6                                          # a one-day move this big = broken data (unit change)
SKIP: set[str] = set()                              # stocks never bought (none now that fix_units repairs units)


def scores(fr: dict, day, guard: bool = False) -> list[tuple[float, str]]:
    """live_bots.momentum_scores; with guard (Tel Aviv) without stocks whose last 9 months hold a one-day
    close move over 60% (Yahoo unit changes: ISRA/RATI x100 on 2026-05-18, ALRPR -99% on 2026-10-30)."""
    out = []
    for x, tk in lb.momentum_scores(fr, day, LOOK):
        if not guard:
            out.append((x, tk))
            continue
        if tk in SKIP:
            continue
        c = fr[tk]["close"].loc[:day].to_numpy(float)[-LOOK - 1:]
        c = c[c > 0]
        if len(c) > 1 and np.abs(c[1:] / c[:-1] - 1).max() > JUMP:
            continue
        out.append((x, tk))
    return out


def _bar(fr, day):
    return lambda tk: dict(open=float(fr[tk].loc[day, "open"]), close=float(fr[tk].loc[day, "close"]))


def _div(fr, day):
    return lambda tk: float(fr[tk].loc[day, "dividend"]) if tk in fr else 0.0


def catch_up(st: dict, data: dict, days: dict, is_end, fx) -> list[str]:
    """Every finished day of any market, in date order (Tel Aviv first on a shared date)."""
    done = []
    days = {m: set(v) for m, v in days.items()}
    todo = sorted({d for m in MKTS for d in days[m] if d > pd.Timestamp(st["parts"][m]["last_day"])})
    for day in todo:
        ds = day.strftime("%Y-%m-%d")
        ev_day = []
        for mkt in MKTS:
            part = st["parts"][mkt]
            if day not in days[mkt] or day <= pd.Timestamp(part["last_day"]):
                continue
            _cal, fr = data[mkt]
            usd = converter(mkt, fx, day)
            ev_day += step_part(st, mkt, ds, _bar(fr, day), _div(fr, day), usd, MKTS[mkt]["spread"])
            month = day.to_period("M")
            missed = pd.Period(part["pick_for"], "M") < month - 1
            end = is_end(mkt, day)
            ranked = scores(fr, day, MKTS[mkt]["agorot"])
            if part.get("need_pick") or end or missed:
                lb.plan_momentum(part, ds, ranked, TOP)
                part["pick_for"] = str(month if end else month - 1)
                part["need_pick"] = False
            else:
                part["ranking"] = [dict(tk=tk, gain=x * 100) for x, tk in ranked[:TOP + 10]]
            part["last_day"] = ds
        st["last_day"] = ds
        st.setdefault("equity", []).append(dict(day=ds, equity=equity(st), cash=st["cash"],
                                                **{m: part_value(st["parts"][m]) for m in MKTS}))
        if ev_day:
            st.setdefault("events", {})[ds] = ev_day
        done.append(ds)
    return done


def live_end(mkt, day):
    return lb.is_month_end(day)


# ----------------------------------------------------------------------------- live commands
def state_path() -> Path:
    return lb.LIVE / BOT / "state.json"


def save(st: dict) -> None:
    d = lb.LIVE / BOT
    d.mkdir(parents=True, exist_ok=True)
    state_path().write_text(json.dumps(st, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(st.get("closed", [])).to_csv(d / "trades.csv", index=False)
    pd.DataFrame(st["equity"]).to_csv(d / "equity.csv", index=False)


def _days(data):
    return {m: finished(m, data[m][0]) for m in MKTS}


def cmd_init(cash: float) -> None:
    if state_path().exists():
        sys.exit(f"{state_path()} already exists - never reset a live account.")
    lb.refresh(["SPY"] + pd.read_csv(lb.UNIVERSE)["ticker"].tolist())
    refresh()
    data = load()
    days = _days(data)
    st = dict(bot=BOT, start_cash=cash, cash=cash, closed=[], events={}, parts={},
              fx0=float(data["fx"].asof(days["ta"][-1])))
    for mkt in MKTS:
        last = days[mkt][-1]
        part = dict(positions=[], mom_plan=None, last_day=last.strftime("%Y-%m-%d"),
                    pick_for=str(last.to_period("M") - 1), need_pick=False)
        lb.plan_momentum(part, part["last_day"], scores(data[mkt][1], last, MKTS[mkt]["agorot"]), TOP)
        if live_end(mkt, last):
            part["pick_for"] = str(last.to_period("M"))
        st["parts"][mkt] = part
        print(f"{MKTS[mkt]['name']}: picked at the close of {part['last_day']}: {', '.join(part['mom_plan']['buy'])}")
    st["start_day"] = st["last_day"] = max(p["last_day"] for p in st["parts"].values())
    st["equity"] = [dict(day=st["start_day"], equity=cash, cash=cash, **{m: 0.0 for m in MKTS})]
    save(st)
    print(f"{NAME}: started with ${cash:,.0f}; each part buys at its market's next open")


def run(kind: str, do_refresh: bool = True) -> dict | None:
    """Catch up and return the report pieces for live_bots.write_report (None if not started)."""
    if not state_path().exists():
        return None
    ratios = refresh() if do_refresh else {}
    st = json.loads(state_path().read_text(encoding="utf-8"))
    for part in st["parts"].values():                    # splits in the re-downloaded histories
        for p in part["positions"]:
            r = ratios.get(p["tk"])
            if r:
                p["shares"] *= r
                p["entry"] /= r
                p["last"] /= r
    data = load()
    done = catch_up(st, data, _days(data), live_end, st["fx0"])
    save(st)
    return dict(row=summary_row(st), section=section(st, kind, done))


def summary_row(st: dict) -> str:
    eq, e = equity(st), st["equity"]
    prev = e[-2]["equity"] if len(e) > 1 else st["start_cash"]
    n = sum(len(pt["positions"]) for pt in st["parts"].values())
    planned = sum(len((pt.get("mom_plan") or {}).get("buy", [])) for pt in st["parts"].values())
    return (f"| **{NAME}** | {lb._money(eq)} | {(eq / st['start_cash'] - 1) * 100:+.2f}% | {(eq / prev - 1) * 100:+.2f}% "
            f"| {n} stocks, {(1 - st['cash'] / eq) * 100:.0f}% invested | {planned} |")


def section(st: dict, kind: str, done: list[str]) -> list[str]:
    eq = equity(st)
    L = [f"## {NAME}", "", f"_{ABOUT}_", "",
         f"Tel Aviv part in shekels (a third changed once at {st['fx0']:.3f} shekels a dollar, counted at that rate). "
         f"Cash {lb._money(st['cash'])}.", ""]
    ev = [e for d in done for e in st.get("events", {}).get(d, [])]
    if kind == "close":
        L.append("**Since the last report**")
        for e in ev:
            mk = MKTS[e["mkt"]]["name"]
            k = 0.01 if MKTS[e["mkt"]]["agorot"] else 1.0                # Tel Aviv prices in shekels
            if e["kind"] == "buy":
                L.append(f"- **Bought {e['tk']}** ({mk}) at {e['price'] * k:.2f}, {lb._money(e['size'])}, {e.get('why', '')}")
            elif e["kind"] == "sell":
                L.append(f"- **Sold {e['tk']}** ({mk}) at {e['sell_px'] * k:.2f}: {e['pct']:+.1f}% ({lb._money(e['pnl'])}), "
                         f"held since {e['buy_day']}")
            elif e["kind"] in ("topup", "trim"):
                L.append(f"- {'Added' if e['kind'] == 'topup' else 'Trimmed'} {lb._money(e['size'])} "
                         f"{'to' if e['kind'] == 'topup' else 'from'} {e['tk']} ({mk}, reset to a third)")
            elif e["kind"] == "dividend":
                L.append(f"- Dividend from {e['tk']}: {lb._money(e['amount'])}")
        if not ev:
            L.append("- Nothing happened.")
        L.append("")
    for mkt, m in MKTS.items():
        part = st["parts"][mkt]
        pv = part_value(part)
        info = universe(mkt).set_index("ticker")
        name = lambda tk: info["name"].get(tk, "") if tk in info.index else ""
        cur, k = ("₪", 0.01) if m["agorot"] else ("$", 1.0)
        val = f"₪{pv * st['fx0']:,.0f}" if m["agorot"] else lb._money(pv)
        L += [f"### {m['name']}: {val} ({pv / eq * 100:.0f}% of the account), last close {part['last_day']}", ""]
        if part["positions"]:
            L += [f"| Stock | Bought ({cur}) | Last | Gain | Share of account |", "|---|---|---|---|---|"]
            for p in sorted(part["positions"], key=lambda p: -p["shares"] * p["last_usd"]):
                L.append(f"| **{p['tk']}** {name(p['tk'])} | {p['buy_day'][5:]} @ {p['entry'] * k:.2f} | {p['last'] * k:.2f} "
                         f"| {(p['last'] / p['entry'] - 1) * 100:+.1f}% | {p['shares'] * p['last_usd'] / eq * 100:.1f}% |")
            L.append("")
        mp = part.get("mom_plan")
        if mp:
            when = "next open" if kind == "close" else "the next open"
            if mp["sell"]:
                L.append(f"**Selling at the {when}:** " + ", ".join(mp["sell"]))
            if mp["buy"]:
                L.append(f"**Buying at the {when}:** " + ", ".join(f"{tk} {name(tk)} ({mp['why'].get(tk, '')})"
                                                                  for tk in mp["buy"]))
            if not mp["sell"] and not mp["buy"]:
                L.append(f"**Re-pick on {mp['day']}:** no change (part reset to a third at the next open).")
            L.append("")
        rk = part.get("ranking") or []
        if rk and not part["positions"] and not mp:
            L.append("Top 10 now: " + ", ".join(f"{r['tk']} {r['gain']:+.0f}%" for r in rk[:TOP]))
            L.append("")
    last = pd.Timestamp(st["last_day"])
    nxt = last + pd.offsets.BMonthEnd(1 if lb.is_month_end(last) else 0)
    L += [f"Next re-pick: after each market's close on {nxt.strftime('%a %b %d')} (trades at its next open).", ""]
    closed = st.get("closed", [])
    if closed:
        L += [f"**Sold** (last {min(len(closed), lb.SOLD_ROWS)} of {len(closed)}, newest first)", "",
              "| Stock | Market | Bought | Sold | Result |", "|---|---|---|---|---|"]
        for t in closed[::-1][:lb.SOLD_ROWS]:
            L.append(f"| **{t['tk']}** | {MKTS[t['mkt']]['name']} | {t['buy_day'][5:]} @ {t['buy_px']:.2f} "
                     f"| {t['sell_day'][5:]} @ {t['sell_px']:.2f} | {t['pct']:+.1f}% ({lb._money(t['pnl'])}) |")
        L.append("")
    return L


# ----------------------------------------------------------------------------- self-test
def selftest() -> None:
    """This file's code over the saved study data (2019-26, Tel Aviv in shekels, no costs) vs the study:
    scripts/momentum_exits.sim per market (no costs) mixed by scripts/momentum_mix.mix, thirds reset
    monthly. Small gaps are expected: the study resets at the month's first day, the live code at
    each part's re-pick open."""
    from scripts import momentum_exits as mx
    from scripts import momentum_mix as mm
    from scripts import momentum_study as ms
    from scripts import momentum_swings as sw
    from scripts import verify_independent as vi
    global MKTS
    data, days, curves, ends = {}, {}, [], {}
    for mkt in MKTS:
        cal, S, A, live, _slip, _spread = sw._load(mkt)
        cv = []
        mx.sim(cal, A, live, slip=0.0, spread=0.0, curve_out=cv)
        curves.append(cv[0])
        fr = {tk: pd.DataFrame({"open": s["o"], "high": s["h"], "low": s["l"], "close": s["c"], "dividend": s["div"]},
                               index=cal) for tk, s in S.items()}
        data[mkt] = (cal, fr)
        ends[mkt] = {cal[i] for i in range(len(cal) - 1) if cal[i + 1].month != cal[i].month}
        days[mkt] = cal
    ref = mm.stats(mm.mix(curves, "M" if RESET else None))
    s0 = max(data[m][0][vi.FIRST_DAY - 1] for m in MKTS)
    saved = {m: MKTS[m]["spread"] for m in MKTS}
    for m in MKTS:
        MKTS[m]["spread"] = 0.0
    st = dict(cash=1_000_000.0, start_cash=1_000_000.0, parts={}, closed=[])
    for mkt in MKTS:
        cal, fr = data[mkt]
        last = cal[vi.FIRST_DAY - 1]                     # each part starts on its own first day
        part = dict(positions=[], mom_plan=None, last_day=last.strftime("%Y-%m-%d"),
                    pick_for=str(last.to_period("M")), need_pick=False)
        lb.plan_momentum(part, part["last_day"], scores(fr, last, MKTS[mkt]["agorot"]), TOP)
        st["parts"][mkt] = part
    catch_up(st, data, {m: list(days[m]) for m in MKTS}, lambda m, d: d in ends[m], None)
    for m in MKTS:
        MKTS[m]["spread"] = saved[m]
    eq = pd.Series({e["day"]: e["equity"] for e in st["equity"]})
    eq.index = pd.to_datetime(eq.index)
    eq = eq[eq.index >= s0]                              # compared from the date all three run (as the study)
    got = mm.stats(eq / eq.iloc[0])
    if DEBUG:
        e0 = next(e for e in st["equity"] if pd.Timestamp(e["day"]) >= s0 and min(e[m] for m in MKTS) > 0)
        for m, c in zip(MKTS, curves):
            c0 = c[c.index >= s0].iloc[0]
            print(m, f"live part x{st['equity'][-1][m] / e0[m]:.2f}  study x{c.iloc[-1] / c0:.2f}  "
                  f"(live part at start {e0[m]:,.0f}, cash at start {e0['cash']:,.0f}, cash at end {st['cash']:,.0f})")
    print(f"{NAME} self-test: live code {got['total']:+.1f}% (worst drop {got['drop']:.0f}%) vs study "
          f"{ref['total']:+.1f}% (worst drop {ref['drop']:.0f}%); sales {len(st['closed'])}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "run", "selftest", "talist"])
    ap.add_argument("--cash", type=float, default=100_000)
    a = ap.parse_args()
    if a.cmd == "init":
        cmd_init(a.cash)
    elif a.cmd == "selftest":
        selftest()
    elif a.cmd == "talist":
        ta_list()
    else:
        r = run("close")
        print("\n".join([r["row"], ""] + r["section"]) if r else "not started")


if __name__ == "__main__":
    main()
