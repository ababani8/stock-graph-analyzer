"""What, known at the signal close, separates good B trades from bad ones?

Every B signal on the 2019 S&P 500 list (no slot limit), traded with the 'let it run'
exit from the next open. Each feature is split into 5 equal groups (quintiles) using
2019-23 cut points; a feature is only useful if the ordering holds in 2024-26 too.

Saves every signal with its features and result to data/results_sp2019/b_signals.csv
(reused on later runs) and the report to reports/b_feature_study.md.

Usage: python -m scripts.b_feature_study [--force]
"""
from __future__ import annotations

import argparse
import sys
import warnings

import numpy as np
import pandas as pd

from scripts import results_store as rs
from scripts.signal_sim import arrays, run_trade

warnings.filterwarnings("ignore")
CACHE = rs.OUT / "b_signals.csv"
REPORT = rs.ROOT / "reports" / "b_feature_study.md"

FEATURES = {
    "gap": "Opening gap over the prior close (%)",
    "body": "Close above the open (%)",
    "close_loc": "Close position in the day's range (0 = low, 1 = high)",
    "below200": "Close vs 200-day average (%)",
    "vol_ratio": "Volume vs 20-day average (x)",
    "atr_pct": "ATR as % of price (calm = low)",
    "ret5": "Return over the 5 days before (%)",
    "ret20": "Return over the 20 days before (%)",
    "off_high": "Close vs 52-week high (%)",
    "rsi_prev": "RSI(14) at the prior close",
    "n_sig": "Number of stocks with a B signal that day",
    "spy_ret20": "SPY return over the 20 days before (%)",
}


def build() -> pd.DataFrame:
    data, sigs, _ranks, spy = rs.load()
    cal = spy.index
    spy_c = spy["close"].reindex(cal)
    spy_ok = (spy_c > spy_c.rolling(200).mean()).to_numpy()
    spy_r20 = (spy_c / spy_c.shift(20) - 1).to_numpy() * 100
    n_sig = np.sum([sigs[tk]["B"] for tk in data], axis=0)
    rows = []
    for tk, (df, f) in data.items():
        a = arrays(df, f)
        c, o, h, l, v = (df[k].to_numpy(float) for k in ("close", "open", "high", "low", "volume"))
        s200 = df["close"].rolling(200).mean().to_numpy()
        vol20 = df["volume"].rolling(20).mean().shift(1).to_numpy()
        hi252 = df["close"].rolling(252).max().to_numpy()
        d = df["close"].diff()
        rs_ = (d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
               / (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean())
        rsi = (100 - 100 / (1 + rs_)).shift(1).to_numpy()
        for t in np.flatnonzero(sigs[tk]["B"]):
            if t < rs.START or t >= len(cal) - 1:
                continue
            d0, entry, k, px = run_trade(a, t, rs.RUN, next_open=True)
            rows.append(dict(
                tk=tk, day=cal[t], year=cal[t].year, pct=(px / entry - 1) * 100 - 0.02 / entry * 100,
                days=k - d0, gap=(o[t] / c[t - 1] - 1) * 100, body=(c[t] / o[t] - 1) * 100,
                close_loc=(c[t] - l[t]) / (h[t] - l[t]) if h[t] > l[t] else 1.0,
                below200=(c[t] / s200[t] - 1) * 100, vol_ratio=v[t] / vol20[t] if vol20[t] else np.nan,
                atr_pct=a["atr"][t] / c[t] * 100, ret5=(c[t - 1] / c[t - 6] - 1) * 100,
                ret20=(c[t - 1] / c[t - 21] - 1) * 100, off_high=(c[t] / hi252[t] - 1) * 100,
                rsi_prev=rsi[t], n_sig=int(n_sig[t]), spy_ok=bool(spy_ok[t]), spy_ret20=spy_r20[t]))
    return pd.DataFrame(rows)


def quintiles(s: pd.DataFrame, feat: str) -> list[str]:
    ins = s[s.year <= 2023]
    cuts = ins[feat].quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
    grp = np.searchsorted(cuts, s[feat].to_numpy(), side="right")
    out = []
    for g in range(5):
        m = grp == g
        a, b = s.pct[m & (s.year <= 2023)], s.pct[m & (s.year >= 2024)]
        lo = "min" if g == 0 else f"{cuts[g-1]:.2f}"
        hi = "max" if g == 4 else f"{cuts[g]:.2f}"
        out.append(f"| {lo} → {hi} | {a.mean():+.2f}% ({len(a)}) | {(a > 0).mean()*100:.0f}% "
                   f"| {b.mean():+.2f}% ({len(b)}) | {(b > 0).mean()*100:.0f}% |")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if CACHE.exists() and not args.force:
        s = pd.read_csv(CACHE, parse_dates=["day"])
    else:
        s = build()
        s.to_csv(CACHE, index=False)
    ins, oos = s[s.year <= 2023], s[s.year >= 2024]
    L = ["# B signal feature study — what predicts a good B trade?", "",
         f"{len(s)} B signals on the 2019 S&P 500 list, each traded with 'let it run' from the next "
         f"open (no slot limit, after $0.02/share). All B: **{ins.pct.mean():+.2f}%** per trade in "
         f"2019–23 ({len(ins)}), **{oos.pct.mean():+.2f}%** in 2024–26 ({len(oos)}).", "",
         "Groups are cut at the 2019–23 quintiles. A feature helps only if the same groups win "
         "in both periods. Signals cluster on the same days, so small differences are noise.", ""]
    for feat, desc in FEATURES.items():
        L += [f"## {desc}", "", "| Group | 2019–23 avg (n) | Win | 2024–26 avg (n) | Win |",
              "|---|---|---|---|---|"] + quintiles(s, feat) + [""]
    L += ["## Market trend (SPY vs its 200-day average)", "", "| SPY | 2019–23 avg (n) | 2024–26 avg (n) |",
          "|---|---|---|"]
    for ok in (True, False):
        a, b = ins.pct[ins.spy_ok == ok], oos.pct[oos.spy_ok == ok]
        L.append(f"| {'above' if ok else 'below'} | {a.mean():+.2f}% ({len(a)}) | {b.mean():+.2f}% ({len(b)}) |")
    text = "\n".join(L)
    REPORT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
