"""Grade every strategy's signals, chosen on 2019-23 only, judged on 2024-26.

For each signal (the 20 common signals from rally_study + A dip + B rebound):
  1. Trade every occurrence with 'let it run' from the next open (no slot limit) and
     measure ~20 features known at the signal close.
  2. Grade points are picked automatically on 2019-23 trades only: for every feature and
     cut point (2019-23 percentiles 20/33/50/67/80, either direction), how much better are
     the signals that pass? A point must help in both 2019-21 and 2022-23. The best 2-4
     points (by t-stat, not too overlapping) become the grade.
  3. Account test on the shared pool: all signals (10 equal slots) vs graded signals with
     the cash split over the day's picks (max 33% / 50% each).
2024-26 was never used to choose anything, so it is a fair test of the procedure.

Cache: data/results_sp2019/grade_signals.parquet (every signal with features and result).
Report: reports/grade_study.md; account results also in data/results_sp2019/grade_accounts.csv.

Usage: python -m scripts.grade_study [--force] [--workers 8] [--report]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import results_store as rs
from scripts.rally_study import signals as common_signals
from scripts.signal_sim import arrays, run_trade

warnings.filterwarnings("ignore")
CACHE = rs.OUT / "grade_signals.parquet"
ACCOUNTS = rs.OUT / "grade_accounts.csv"
REPORT = rs.ROOT / "reports" / "grade_study.md"
TRAIN_END = 2023
CUTS = (0.2, 1 / 3, 0.5, 2 / 3, 0.8)
MIN_TRAIN = 300            # signals with fewer 2019-23 trades are not graded

FEATURES = {
    "below200": "close vs 200d avg (%)",
    "vs50": "close vs 50d avg (%)",
    "trend": "50d avg vs 200d avg (%)",
    "vol_ratio": "volume vs prior 20d avg (x)",
    "atr_pct": "ATR % of price",
    "gap": "open vs prior close (%)",
    "body": "close vs open (%)",
    "day_ret": "day's change (%)",
    "close_loc": "close position in day's range (0-1)",
    "ret5": "5-day return (%)",
    "ret20": "20-day return (%)",
    "ret63": "3-month return (%)",
    "ret252": "1-year return (%)",
    "rel63": "3-month return minus SPY's (%)",
    "off_high": "close vs 52-week high close (%)",
    "rsi14": "RSI(14)",
    "dollar_vol": "log10 of $ volume (20d avg)",
    "spy_r20": "SPY 20-day return (%)",
    "spy_vs200": "SPY vs its 200d avg (%)",
    "spy_atr": "SPY ATR % (market calm = low)",
    "breadth": "% of stocks above their 200d avg",
    "n_sig": "stocks with this signal that day",
}


def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build() -> pd.DataFrame:
    data, sigs, _ranks, spy = rs.load()
    cal = spy.index
    sc = spy["close"]
    tr = pd.concat([spy["high"] - spy["low"], (spy["high"] - sc.shift()).abs(),
                    (spy["low"] - sc.shift()).abs()], axis=1).max(axis=1)
    mkt = pd.DataFrame({"spy_r20": (sc / sc.shift(20) - 1) * 100,
                        "spy_vs200": (sc / sc.rolling(200).mean() - 1) * 100,
                        "spy_atr": tr.ewm(alpha=1 / 14, adjust=False).mean() / sc * 100,
                        "spy_r63": (sc / sc.shift(63) - 1) * 100})
    above = pd.DataFrame({tk: d["close"] > d["close"].rolling(200).mean() for tk, (d, _) in data.items()})
    mkt["breadth"] = above.mean(axis=1) * 100

    sig_tbl, feat_tbl, arr = {}, {}, {}
    for tk, (df, f) in data.items():
        s = {k: v.fillna(False).to_numpy(bool) for k, v in common_signals(df).items()}
        s["A dip (lower band bounce, uptrend, SPY ok)"] = sigs[tk]["A"]
        s["B rebound (gap up 2% holds, below 200d)"] = sigs[tk]["B"]
        sig_tbl[tk] = s
        c, o, h, l, v = (df[k] for k in ("close", "open", "high", "low", "volume"))
        s200, s50 = c.rolling(200).mean(), c.rolling(50).mean()
        vol20 = v.rolling(20).mean().shift(1)
        ret63 = (c / c.shift(63) - 1) * 100
        rng = (h - l).replace(0, np.nan)
        feat_tbl[tk] = pd.DataFrame({
            "below200": (c / s200 - 1) * 100, "vs50": (c / s50 - 1) * 100, "trend": (s50 / s200 - 1) * 100,
            "vol_ratio": v / vol20.replace(0, np.nan), "atr_pct": f["atr"] / c * 100,
            "gap": (o / c.shift(1) - 1) * 100, "body": (c / o - 1) * 100,
            "day_ret": (c / c.shift(1) - 1) * 100, "close_loc": ((c - l) / rng).fillna(1.0),
            "ret5": (c / c.shift(5) - 1) * 100, "ret20": (c / c.shift(20) - 1) * 100, "ret63": ret63,
            "ret252": (c / c.shift(252) - 1) * 100, "rel63": ret63 - mkt["spy_r63"],
            "off_high": (c / c.rolling(252).max() - 1) * 100, "rsi14": _rsi(c, 14),
            "dollar_vol": np.log10((c * vol20).replace(0, np.nan)),
        }).to_numpy(float)
        arr[tk] = arrays(df, f)
    names = list(next(iter(sig_tbl.values())))
    n_sig = {nm: np.sum([sig_tbl[tk][nm] for tk in data], axis=0) for nm in names}
    m = mkt[["spy_r20", "spy_vs200", "spy_atr", "breadth"]].to_numpy(float)
    stock_cols = [k for k in FEATURES if k not in ("spy_r20", "spy_vs200", "spy_atr", "breadth", "n_sig")]

    out = []
    for tk in data:
        cache, rows = {}, []
        for nm in names:
            for t in np.flatnonzero(sig_tbl[tk][nm]):
                if t < rs.START or t >= len(cal) - 1:
                    continue
                if t not in cache:
                    d0, entry, k, px = run_trade(arr[tk], t, rs.RUN, next_open=True)
                    cache[t] = ((px / entry - 1) * 100 - rs.SPREAD / entry * 100, k - d0)
                rows.append((nm, t, *cache[t], n_sig[nm][t]))
        if not rows:
            continue
        r = pd.DataFrame(rows, columns=["sig", "t", "pct", "days", "n_sig"])
        ti = r["t"].to_numpy()
        r[stock_cols] = feat_tbl[tk][ti]
        r[["spy_r20", "spy_vs200", "spy_atr", "breadth"]] = m[ti]
        r.insert(0, "tk", tk)
        out.append(r)
    s = pd.concat(out, ignore_index=True)
    s["day"] = cal[s["t"].to_numpy()]
    s["year"] = s["day"].dt.year
    s["sig"] = s["sig"].astype("category")
    return s


# ----------------------------------------------------------------------------- grading
def _day_tstat(y: np.ndarray, code: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    """t-stat of (pass - fail) using one average per signal day, so a crash day with 60
    signals counts once, not 60 times."""
    def daily(m):
        n = np.bincount(code[m], minlength=code.max() + 1)
        s = np.bincount(code[m], weights=y[m], minlength=code.max() + 1)
        return s[n > 0] / n[n > 0]
    a, b = daily(p), daily(q)
    if len(a) < 30 or len(b) < 30:
        return -np.inf
    return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))


def choose_points(tr: pd.DataFrame, k_max: int = 4) -> list[dict]:
    """Best single-feature conditions on train trades. Each must help in both halves of
    the train period and pass for at least 5% of signals in every train year (so a
    'market crashed' condition that only fired in 2020 and 2022 can't become a point)."""
    yr = tr.year.to_numpy()
    h1, h2 = yr <= 2021, yr >= 2022
    years = np.unique(yr)
    y = tr.pct.to_numpy()
    code = pd.factorize(tr.t)[0]
    cands = []
    for feat in FEATURES:
        x = tr[feat].to_numpy(float)
        ok = ~np.isnan(x)
        for q in CUTS:
            cut = float(np.nanquantile(x, q))
            for side in ("le", "ge"):
                p = (x <= cut) if side == "le" else (x >= cut)
                p &= ok
                share = p.mean()
                if not 0.15 <= share <= 0.85:
                    continue
                if min(p[yr == Y].mean() for Y in years) < 0.05:
                    continue
                if not all(y[p & hh].mean() > y[~p & ok & hh].mean() for hh in (h1, h2)):
                    continue
                cands.append(dict(feat=feat, side=side, cut=cut, share=share,
                                  t=_day_tstat(y, code, p, ~p & ok),
                                  lift=y[p].mean() - y[~p & ok].mean(), mask=p))
    cands.sort(key=lambda d: -d["t"])
    chosen = []
    for c in cands:
        if any(c["feat"] == d["feat"] for d in chosen):
            continue
        if any(abs(np.corrcoef(c["mask"], d["mask"])[0, 1]) > 0.5 for d in chosen):
            continue
        chosen.append(c)
        if len(chosen) == k_max:
            break
    return chosen


def passes(df: pd.DataFrame, pt: dict) -> np.ndarray:
    x = df[pt["feat"]].to_numpy(float)
    return (x <= pt["cut"]) if pt["side"] == "le" else (x >= pt["cut"])


def describe(pt: dict) -> str:
    return f"{pt['feat']} {'≤' if pt['side'] == 'le' else '≥'} {pt['cut']:.2f}"


# ----------------------------------------------------------------------------- accounts
_G = {}


def _init():
    data, sigs, ranks, spy = rs.load()
    _G.update(data=data, ranks=ranks, divs=rs.load_divs(data, spy.index), st=1000 * len(data))


def _run(job):
    key, flags, conc = job
    data, st = _G["data"], _G["st"]
    sg = {tk: {"X": flags.get(tk, np.zeros(len(next(iter(data.values()))[0]), bool))} for tk in data}
    r = rs.pool(data, sg, _G["ranks"]["calm"], "X", rs.RUN, 10, False, {}, st, next_open=True,
                divs=_G["divs"], conc=conc)
    c = r["curve"]
    ye = c.groupby(c.index.year).last()
    yrs = (ye / ye.shift(1).fillna(st) - 1) * 100
    span = (c.index[-1] - c.index[0]).days / 365.25
    return dict(key=key, total=(r["final"] / st - 1) * 100, per_year=((r["final"] / st) ** (1 / span) - 1) * 100,
                drop=r["dd"], train=(ye.loc[TRAIN_END] / st - 1) * 100,
                test=(ye.iloc[-1] / ye.loc[TRAIN_END] - 1) * 100, worst_year=yrs.min(),
                trades=r["n"], invested=r["invested"] * 100,
                **{f"y{y}": v for y, v in yrs.items()})


def flags_from(rows: pd.DataFrame, n_days: int) -> dict:
    out = {}
    for tk, g in rows.groupby("tk"):
        a = np.zeros(n_days, bool)
        a[g["t"].to_numpy()] = True
        out[tk] = a
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", action="store_true", help="rebuild the report from saved account results")
    args = ap.parse_args()
    if CACHE.exists() and not args.force:
        s = pd.read_parquet(CACHE)
    else:
        s = build()
        s.to_parquet(CACHE)
    n_days = len(pd.read_csv(rs.HIST / "SPY_daily.csv", index_col=0))

    grades, jobs, per_sig = {}, [], []
    for nm, g in s.groupby("sig", observed=True):
        g = g.reset_index(drop=True)
        tr, te = g[g.year <= TRAIN_END], g[g.year > TRAIN_END]
        row = dict(sig=nm, n_train=len(tr), n_test=len(te), all_train=tr.pct.mean(), all_test=te.pct.mean())
        jobs.append(((nm, "all, 10 slots"), flags_from(g, n_days), None))
        if len(tr) < MIN_TRAIN:
            per_sig.append(row)
            continue
        pts = choose_points(tr)
        grades[nm] = pts
        sc = sum(passes(g, p).astype(int) for p in pts[:3])
        for k in (2, 3, 4):
            if len(pts) < k:
                continue
            top = np.all([passes(g, p) for p in pts[:k]], axis=0)
            row[f"top{k}_train"] = g.pct[top & (g.year <= TRAIN_END)].mean()
            row[f"top{k}_test"] = g.pct[top & (g.year > TRAIN_END)].mean()
            row[f"top{k}_n_test"] = int((top & (g.year > TRAIN_END)).sum())
            jobs.append(((nm, f"all {k} points, max 33%"), flags_from(g[top], n_days), 1 / 3))
            if k == 3:
                jobs.append(((nm, "all 3 points, max 50%"), flags_from(g[top], n_days), 0.5))
        jobs.append(((nm, "2+ of 3 points, max 33%"), flags_from(g[sc >= 2], n_days), 1 / 3))
        for gr in range(4):
            m = sc == gr
            row[f"g{gr}_train"] = g.pct[m & (g.year <= TRAIN_END)].mean()
            row[f"g{gr}_test"] = g.pct[m & (g.year > TRAIN_END)].mean()
        per_sig.append(row)
    per_sig = pd.DataFrame(per_sig)

    if args.report and ACCOUNTS.exists():
        acc = pd.read_csv(ACCOUNTS)
    else:
        print(f"{len(jobs)} account runs on {args.workers} workers ...", flush=True)
        with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
            res = list(ex.map(_run, jobs))
        acc = pd.DataFrame([dict(sig=r["key"][0], variant=r["key"][1],
                                 **{k: v for k, v in r.items() if k != "key"}) for r in res])
        acc.to_csv(ACCOUNTS, index=False)
    write_report(s, per_sig, grades, acc)


def write_report(s, per_sig, grades, acc) -> None:
    L = ["# Grade study — every strategy, grade chosen on 2019–23, judged on 2024–26", "",
         f"{len(s):,} signals on the 2019 S&P 500 list (439 stocks), each traded with 'let it run' from "
         "the next open, after $0.02/share. Grade points were picked automatically from 2019–23 trades "
         "only (each must help in 2019–21 *and* 2022–23); 2024–26 was never looked at. "
         "Buy & hold: +216% total, +99% in 2019–23, +59% in 2024–26, worst drop -39%.", "",
         "## Best account results (sorted by 2019–23, the period used for choosing)", "",
         "| Signal | Variant | Total | Per year | Worst drop | 2019–23 | 2024–26 | Worst year | Trades | Invested |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in acc.sort_values("train", ascending=False).head(30).iterrows():
        L.append(f"| {r.sig} | {r.variant} | **{r.total:+.0f}%** | {r.per_year:+.1f}% | {r["drop"]:.0f}% "
                 f"| {r.train:+.0f}% | {r.test:+.0f}% | {r.worst_year:+.0f}% | {r.trades} | {r.invested:.0f}% |")
    L += ["", "## Per signal: grade points and per-trade average (2019–23 / 2024–26)", ""]
    for _, r in per_sig.sort_values("all_train", ascending=False).iterrows():
        L.append(f"### {r.sig}")
        L.append(f"All signals: {r.all_train:+.2f}% ({r.n_train}) / {r.all_test:+.2f}% ({r.n_test}).")
        if r.sig in grades:
            L.append("Points: " + "; ".join(f"{describe(p)} ({FEATURES[p['feat']]}, {p['share']*100:.0f}% pass, "
                                          f"+{p['lift']:.2f}% train)" for p in grades[r.sig]))
            L.append("By grade (first 3 points): " + ", ".join(
                f"{g}: {r[f'g{g}_train']:+.2f}% / {r[f'g{g}_test']:+.2f}%" for g in range(4)))
            L.append("All top-k points: " + ", ".join(
                f"{k}: {r[f'top{k}_train']:+.2f}% / {r[f'top{k}_test']:+.2f}% ({int(r[f'top{k}_n_test'])} in test)"
                for k in (2, 3, 4) if pd.notna(r.get(f"top{k}_train"))))
        a = acc[acc.sig == r.sig].sort_values("train", ascending=False)
        L += ["", "| Variant | Total | Worst drop | 2019–23 | 2024–26 | Trades |", "|---|---|---|---|---|---|"]
        for _, x in a.iterrows():
            L.append(f"| {x.variant} | {x.total:+.0f}% | {x["drop"]:.0f}% | {x.train:+.0f}% | {x.test:+.0f}% | {x.trades} |")
        L.append("")
    text = "\n".join(L)
    REPORT.write_text(text, encoding="utf-8")
    print(text[:6000])


if __name__ == "__main__":
    main()
