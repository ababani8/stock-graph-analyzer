"""Saved results for every tested strategy on one fixed test: S&P 500 as of 2019
(stocks with full history), 2019 → Oct 2026, $1,000 per stock as the starting pot,
10-slot shared pool, buy at the next open.

Each strategy is computed once and saved to data/results_sp2019/:
  trades/<key>.csv   every trade (ticker, signal day, buy/sell day and price, size, %)
  curves.csv         daily account value, one column per strategy
  summary.md / .csv  per-year returns, total, worst drop, 2019–23 vs 2024–26
Already-saved strategies are skipped; --force KEY recomputes one, --force all redoes all.
A new strategy = add one entry to STRATEGIES and rerun.

Usage: python -m scripts.results_store [--force KEY|all]
"""
from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.pool_sim import max_drawdown, pool
from scripts.replay import SPREAD, START
from scripts.signal_lab import SIGNALS, features
from scripts.signal_sim import EXITS, SIG1, SIG3, Exit, add_sim_features
from scripts.universe_sim import read_universe

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history_sp2019"
OUT = ROOT / "data" / "results_sp2019"
DIVS = ROOT / "data" / "dividends_sp2019"
FIXED, RUN, _ = EXITS
WIDE = Exit("+10% / -5%, max 20d", target=10, stop=5, max_days=20)
SLOTS, SEEDS = 10, 5

# key: (description, signal, exit, pick rule[, flex_min])
# flex_min: buy every signal the cash covers (smaller size each, never below pot x flex_min)
STRATEGIES = {
    "ab_wide_calm": ("A or B, +10/-5/20d, pick: A before B, then calmest", "A|B", WIDE, "a_then_calm"),
    "ab_wide_trend": ("A or B, +10/-5/20d, pick: strongest 6-month trend", "A|B", WIDE, "trend"),
    "ab_wide_dollar": ("A or B, +10/-5/20d, pick: most traded ($ volume)", "A|B", WIDE, "dollar"),
    "ab_wide_volspike": ("A or B, +10/-5/20d, pick: volume spike (old)", "A|B", WIDE, "volspike"),
    "ab_wide_random": ("A or B, +10/-5/20d, pick: random (avg of 5)", "A|B", WIDE, "random"),
    "ab_run_calm": ("A or B, let it run, pick: A before B, then calmest", "A|B", RUN, "a_then_calm"),
    "b_run_calm": ("B only, let it run, pick: calmest", "B", RUN, "calm"),
    "b_run_random": ("B only, let it run, pick: random (avg of 5)", "B", RUN, "random"),
    "b_run_calm_flex20": ("B only, let it run, FLEX min 1/20 of pot, pick: calmest", "B", RUN, "calm", 1 / 20),
    "b_run_calm_flex30": ("B only, let it run, FLEX min 1/30 of pot, pick: calmest", "B", RUN, "calm", 1 / 30),
    "b_run_calm_flex50": ("B only, let it run, FLEX min 1/50 of pot, pick: calmest", "B", RUN, "calm", 1 / 50),
    "b_run_random_flex30": ("B only, let it run, FLEX min 1/30, pick: random (avg of 5)", "B", RUN, "random", 1 / 30),
    "ab_run_calm_flex30": ("A or B, let it run, FLEX min 1/30, pick: A before B, then calmest", "A|B", RUN,
                           "a_then_calm", 1 / 30),
    "ab_wide_calm_flex30": ("A or B, +10/-5/20d, FLEX min 1/30, pick: A before B, then calmest", "A|B", WIDE,
                            "a_then_calm", 1 / 30),
    "a_wide_calm": ("A only, +10/-5/20d, pick: calmest", "A", WIDE, "calm"),
    "b_wide_calm": ("B only, +10/-5/20d, pick: calmest", "B", WIDE, "calm"),
    "s3_fixed": ("#3 volume breakout, +5/-3/10d, pick: volume spike", "#3", FIXED, "volspike"),
    "s13_run": ("#1 or #3, let it run, pick: volume spike", "#1|#3", RUN, "volspike"),
    "random_wide": ("RANDOM entry (A-or-B rate), +10/-5/20d (avg of 5)", "rnd", WIDE, "random"),
    "random_run": ("RANDOM entry (A-or-B rate), let it run (avg of 5)", "rnd", RUN, "random"),
    # pick rules from scripts/b_feature_study (features that held in both 2019-23 and 2024-26)
    "b_run_deep": ("B only, let it run, pick: deepest under its 200d avg", "B", RUN, "deep"),
    "b_run_quiet": ("B only, let it run, pick: quietest volume vs 20d avg", "B", RUN, "quiet"),
    "b_run_wild": ("B only, let it run, pick: wildest (highest ATR %)", "B", RUN, "wild"),
    "b_run_deepquiet": ("B only, let it run, pick: deep under 200d + quiet volume (rank sum)", "B", RUN,
                        "deep_quiet"),
    # grade = 1 point each: >=20% under the 200d avg, volume <= 20d avg, SPY up < 7.85% in 20d
    "b_run_g2": ("B grade>=2 only, 10 equal slots, let it run, pick: grade then calmest", "B_g2", RUN,
                 "grade_calm"),
    "b_run_g3": ("B grade 3 only, 10 equal slots, let it run, pick: calmest", "B_g3", RUN, "calm"),
    "b_run_gradefirst": ("B all, let it run, pick: grade first, then calmest", "B", RUN, "grade_calm"),
    "b_run_g2_conc20": ("B grade>=2, cash split over the day's picks (max 20% each)", "B_g2", RUN,
                        "grade_calm", None, 0.20),
    "b_run_g2_conc33": ("B grade>=2, cash split over the day's picks (max 33% each)", "B_g2", RUN,
                        "grade_calm", None, 1 / 3),
    "b_run_g3_conc20": ("B grade 3, cash split over the day's picks (max 20% each)", "B_g3", RUN, "calm",
                        None, 0.20),
    "b_run_g3_conc33": ("B grade 3, cash split over the day's picks (max 33% each)", "B_g3", RUN, "calm",
                        None, 1 / 3),
    "b_run_g3_conc50": ("B grade 3, cash split over the day's picks (max 50% each)", "B_g3", RUN, "calm",
                        None, 0.5),
    "b_run_deepquiet_cool": ("B only (skip when SPY rose 7.85%+ in 20d), let it run, pick: deep + quiet",
                             "B_cool", RUN, "deep_quiet"),
}
CURVE_ONLY = {"buy_hold": "Buy & hold (every stock, $1,000 each)",
              "trend_hold": "Trend hold (own a stock only above its 200d avg)"}
# key: (description, trades file, pick rule[, flex_min])
BOT_VARIANTS = {
    "current_bots": ("IGNORE - current bots, OLD flawed replay (peeks at fill-day volume, kind fills)",
                     "bots_sp2019_trades.pkl", "volspike"),
    "current_bots_honest": ("Current bots, honest fills (pick: calmest as of prior close)",
                            "bots_sp2019_trades_honest.pkl", "prev_calm"),
    "current_bots_prevcalm": ("IGNORE - current bots, kind fills (calmest prior close)",
                              "bots_sp2019_trades.pkl", "prev_calm"),
    "current_bots_honest_flex30": ("Current bots, honest fills, FLEX min 1/30 (pick: calmest prior close)",
                                   "bots_sp2019_trades_honest.pkl", "prev_calm", 1 / 30),
}


def load_divs(data: dict, cal) -> dict:
    """{ticker: cash dividend per share on each calendar day (ex-date)}, from data/dividends_sp2019."""
    out = {}
    for tk in data:
        p = DIVS / f"{tk}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, index_col=0, parse_dates=True)["dividend"]
        d = d[(d.index >= cal[0]) & (d.index <= cal[-1])]
        arr = np.zeros(len(cal))
        for day, amt in d.items():
            j = cal.searchsorted(day)              # ex-date on a holiday -> next trading day
            if j < len(cal):
                arr[j] += amt
        out[tk] = arr
    return out


def buy_hold_curve(df: pd.DataFrame, dv, stake=1000.0) -> pd.Series:
    """$1,000 bought at the first day's close; dividends reinvested at that day's close."""
    c = df["close"].to_numpy(float)
    shares, val = stake / c[START], []
    for i in range(START, len(c)):
        if dv is not None and i > START and dv[i] > 0:
            shares += shares * dv[i] / c[i]
        val.append(shares * c[i])
    return pd.Series(val, index=df.index[START:])


def trend_hold_curve(df: pd.DataFrame, dv, stake=1000.0) -> pd.Series:
    """Own the stock only while it closes above its 200d avg (trade next open); dividends as cash."""
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    want = (df["close"] > df["close"].rolling(200).mean()).to_numpy()
    val, shares, cash = [], 0.0, stake
    for t in range(START, len(df)):
        if t > START:
            if shares > 0 and dv is not None and dv[t] > 0:
                cash += shares * dv[t]
            if want[t - 1] and shares == 0:
                shares = (cash - 0) / (o[t] + SPREAD)
                cash = 0.0
            elif not want[t - 1] and shares > 0:
                cash += shares * (o[t] - SPREAD)
                shares = 0.0
        val.append(cash + shares * c[t])
    return pd.Series(val, index=df.index[START:])


def load():
    spy = pd.read_csv(HIST / "SPY_daily.csv", index_col=0, parse_dates=True)
    spy_ok = spy["close"] > spy["close"].rolling(200).mean()
    data, sigs, ranks = {}, {}, {}
    for tk in read_universe(ROOT / "data" / "universe_sp500_2019.txt"):
        p = HIST / f"{tk}_daily.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        if df.index[0] > spy.index[0] + pd.Timedelta(days=7):      # needs the full history
            continue
        df = df.reindex(spy.index).ffill()
        f = add_sim_features(df, features(df))
        c, o, v = df["close"], df["open"], df["volume"]
        s200, s50 = c.rolling(200).mean(), c.rolling(50).mean()
        mid, sd = c.rolling(20).mean(), c.rolling(20).std()
        bl = mid - 2 * sd
        A = ((c.shift(1) < bl.shift(1)) & (c > bl) & (c > s200) & (s50 > s200)
             & spy_ok.reindex(df.index).fillna(False).astype(bool)).fillna(False)
        B = ((o > c.shift(1) * 1.02) & (c > o) & (c < s200)).fillna(False)
        s1, s3 = SIGNALS[SIG1](df, f).fillna(False), SIGNALS[SIG3](df, f).fillna(False)
        data[tk] = (df, f)
        sigs[tk] = {"A": A.to_numpy(bool), "B": B.to_numpy(bool), "A|B": (A | B).to_numpy(bool),
                    "#3": s3.to_numpy(bool), "#1|#3": (s1 | s3).to_numpy(bool)}
        atr_pct = (f["atr"] / c).fillna(1)
        ranks.setdefault("calm", {})[tk] = (-atr_pct).to_numpy()
        ranks.setdefault("prev_calm", {})[tk] = (-atr_pct.shift(1).fillna(1)).to_numpy()
        ranks.setdefault("a_then_calm", {})[tk] = (A.astype(float) * 10 - atr_pct).to_numpy()
        ranks.setdefault("trend", {})[tk] = (c / c.shift(126) - 1).fillna(0).to_numpy()
        ranks.setdefault("dollar", {})[tk] = (c * v).rolling(20).mean().fillna(0).to_numpy()
        ranks.setdefault("volspike", {})[tk] = (v / f["vol20"]).fillna(0).to_numpy()
        ranks.setdefault("deep", {})[tk] = (-(c / s200 - 1)).fillna(-9).to_numpy()
        ranks.setdefault("quiet", {})[tk] = (-(v / f["vol20"])).fillna(-99).to_numpy()
        ranks.setdefault("wild", {})[tk] = atr_pct.to_numpy()
    # cross-sectional (same day, all stocks) percentile ranks for the combined pick
    below = pd.DataFrame({tk: d["close"] / d["close"].rolling(200).mean() - 1 for tk, (d, _) in data.items()})
    volr = pd.DataFrame({tk: d["volume"] / f["vol20"] for tk, (d, f) in data.items()})
    combo = (-below).rank(axis=1, pct=True).fillna(0) + (-volr).rank(axis=1, pct=True).fillna(0)
    spy_r20 = (spy["close"] / spy["close"].shift(20) - 1).reindex(below.index).fillna(0).to_numpy()
    for tk in data:
        ranks.setdefault("deep_quiet", {})[tk] = combo[tk].to_numpy()
        sigs[tk]["B_cool"] = sigs[tk]["B"] & (spy_r20 <= 0.0785)
        d, f = data[tk]
        g = ((below[tk] <= -0.20).astype(int) + (volr[tk] <= 1.0).astype(int)
             + (spy_r20 < 0.0785).astype(int)).to_numpy()
        sigs[tk]["B_g2"] = sigs[tk]["B"] & (g >= 2)
        sigs[tk]["B_g3"] = sigs[tk]["B"] & (g >= 3)
        ranks.setdefault("grade_calm", {})[tk] = g * 10 + ranks["calm"][tk]
    return data, sigs, ranks, spy


def run_one(key, data, sigs, ranks, st, divs):
    _, sig, ex, pick, *rest = STRATEGIES[key]
    kw = dict(next_open=True, divs=divs, flex_min=rest[0] if rest else None,
              conc=rest[1] if len(rest) > 1 else None)
    if pick != "random":
        log = []
        r = pool(data, sigs, ranks[pick], sig, ex, SLOTS, False, {}, st, log=log, **kw)
        return r["curve"], pd.DataFrame(log)
    curves, log0 = [], []
    rate = np.mean([v["A|B"][START:].mean() for v in sigs.values()])
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        rr = {tk: rng.random(len(v["A|B"])) for tk, v in sigs.items()}
        if sig == "rnd":
            for tk in sigs:
                sigs[tk]["rnd"] = rng.random(len(sigs[tk]["A|B"])) < rate
        log = [] if seed == 0 else None
        r = pool(data, sigs, rr, sig, ex, SLOTS, False, {}, st, log=log, **kw)
        curves.append(r["curve"])
        if seed == 0:
            log0 = log
    return sum(curves) / SEEDS, pd.DataFrame(log0)          # trades = seed 0 run only


def summarize(curves: pd.DataFrame, names: dict, ntrades: dict, st: float) -> tuple[str, pd.DataFrame]:
    years = sorted(set(curves.index.year))
    rows = []
    for key in curves.columns:
        c = curves[key].dropna()
        ye, prev, yr = c.groupby(c.index.year).last(), st, {}
        for y, v in ye.items():
            yr[y] = v / prev - 1
            prev = v
        part = lambda ys: np.prod([1 + yr[y] for y in ys if y in yr]) - 1
        rows.append(dict(key=key, strategy=names[key], **{str(y): yr.get(y, np.nan) for y in years},
                         total=c.iloc[-1] / st - 1, per_year=(c.iloc[-1] / st) ** (252 / len(c)) - 1,
                         worst_drop=max_drawdown(list(c)) / 100,
                         y2019_23=part(range(2019, 2024)), y2024_26=part((2024, 2025, 2026)),
                         trades=ntrades.get(key, np.nan)))
    S = pd.DataFrame(rows).sort_values("total", ascending=False)
    pc = lambda x: "" if pd.isna(x) else f"{x*100:+.0f}%"
    L = [f"# Saved strategy results — S&P 500 as of 2019 ({st/1000:.0f} stocks), "
         f"{curves.index[0].date()} → {curves.index[-1].date()}", "",
         f"${st:,.0f} start ($1,000 per stock), {SLOTS}-slot pool unless FLEX, buy next open, "
         "dividends included (held over the ex-date = paid; buy & hold reinvests). "
         "Sorted by total. Regenerate: `python -m scripts.results_store`.", "",
         "| Strategy | " + " | ".join(str(y) for y in years)
         + " | Total | Per year | Worst drop | 2019–23 | 2024–26 | Trades |",
         "|---|" + "---|" * (len(years) + 6)]
    for r in S.to_dict("records"):
        L.append(f"| {r['strategy']} | " + " | ".join(pc(r[str(y)]) for y in years)
                 + f" | **{pc(r['total'])}** | {r['per_year']*100:+.1f}% | {pc(r['worst_drop'])} "
                 f"| {pc(r['y2019_23'])} | {pc(r['y2024_26'])} "
                 f"| {'' if pd.isna(r['trades']) else int(r['trades'])} |")
    return "\n".join(L), S


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", default="")
    args = ap.parse_args()
    (OUT / "trades").mkdir(parents=True, exist_ok=True)
    cpath = OUT / "curves.csv"
    curves = pd.read_csv(cpath, index_col=0, parse_dates=True) if cpath.exists() else pd.DataFrame()
    stale = lambda k: args.force in ("all", k) or k not in curves.columns
    data, sigs, ranks, spy = load()
    st = 1000 * len(data)
    cal = spy.index[START:]
    if curves.empty:
        curves = pd.DataFrame(index=cal)
    divs = load_divs(data, spy.index)

    if stale("buy_hold"):
        curves["buy_hold"] = sum(buy_hold_curve(d, divs.get(tk)) for tk, (d, _) in data.items())
    if stale("trend_hold"):
        curves["trend_hold"] = sum(trend_hold_curve(d, divs.get(tk)) for tk, (d, _) in data.items())
    for key in STRATEGIES:
        if stale(key):
            curve, trades = run_one(key, data, sigs, ranks, st, divs)
            curves[key] = curve
            trades.to_csv(OUT / "trades" / f"{key}.csv", index=False)
            print(f"saved {key}: {(curve.iloc[-1]/st-1)*100:+.0f}%", flush=True)
    for key, (_, fname, pick, *rest) in BOT_VARIANTS.items():
        path = ROOT / "data" / fname
        if not path.exists():
            print(f"{key}: not ready yet (run scripts.bots_sp2019 first)")
        elif stale(key):
            bots = pickle.load(open(path, "rb"))
            fixed = {tk: bots.get(tk, {}) for tk in data}
            log = []
            r = pool(data, sigs, ranks[pick], "A|B", None, SLOTS, False, {}, st,
                     fixed_trades=fixed, log=log, divs=divs, flex_min=rest[0] if rest else None)
            curves[key] = r["curve"]
            pd.DataFrame(log).to_csv(OUT / "trades" / f"{key}.csv", index=False)
            print(f"saved {key}: {(r['final']/st-1)*100:+.0f}%", flush=True)
    curves.to_csv(cpath)

    names = {**CURVE_ONLY, **{k: v[0] for k, v in BOT_VARIANTS.items()},
             **{k: v[0] for k, v in STRATEGIES.items()}}
    ntrades = {}
    for k in names:
        p = OUT / "trades" / f"{k}.csv"
        if p.exists():
            ntrades[k] = sum(1 for _ in open(p, encoding="utf-8")) - 1
    text, S = summarize(curves, names, ntrades, st)
    S.to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
