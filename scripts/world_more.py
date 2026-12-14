"""The two live bots world_study left out, on the same six data sets, rules unchanged:

* Dip & Rebound: the dip signal A (closes back above its lower Bollinger band, in an uptrend:
  above its 200d avg, 50d avg above 200d avg, the local index above its 200d avg) or the
  rebound signal B; 10 slots, A first, then the calmest.
* Rebound Select 50 Wide: Select 50, but after a group rebound (2+ of the stock's 5 most
  correlated stocks had a B signal with grade >= 2 in the last 6 days; peers re-picked every
  21 trading days from one year of daily returns) the trailing stop is 5 ATR and the limit
  40 days.

Same data, calendars and costs as world_study (no local taxes). Group peers come from the
market's own stocks and calendar (same as live_bots.group_counts on the US).
Usage: python -m scripts.world_more -> reports/world_more.md
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import pair_account as pa
from scripts import sma_study as sm
from scripts import swap_study as ss
from scripts import verify_independent as v
from scripts import world_fetch as wf
from scripts import world_study as w

REPORT = v.ROOT / "reports" / "world_more.md"
ORDER = ("us", "sp400", "sp2010", "ta", "kospi", "europe")
PEERS, WINDOW, LOOKBACK, REPICK = 5, 5, 252, 21


def index_ok(mkt: str, cal: pd.DatetimeIndex) -> np.ndarray:
    """Local index above its 200-day average (the market filter of the dip signal)."""
    folder = v.HIST if mkt == "us" else wf.OUT / mkt / "history"
    x = pd.read_csv(folder / f"{wf.INDEX.get(mkt, 'SPY')}_daily.csv", index_col=0, parse_dates=True)["close"]
    if mkt not in w.US_LIKE:
        x = x.reindex(cal).ffill()
    ok = (x > x.rolling(200).mean()).reindex(cal).fillna(False)
    return ok.to_numpy(bool)


def dip_signal(S: dict, ok: np.ndarray) -> dict:
    A = {}
    for tk, s in S.items():
        c = pd.Series(s["c"])
        bl = c.rolling(20).mean() - 2 * c.rolling(20).std()
        s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
        a = (c.shift(1) < bl.shift(1)) & (c > bl) & (c > s200) & (s50 > s200)
        A[tk] = a.fillna(False).to_numpy(bool) & ok
    return A


def group_conf(cal, S: dict, r20: np.ndarray) -> set:
    """(ticker, day) pairs where a grade-3 signal came with a group rebound (2+ of 5 peers)."""
    tks = list(S)
    C = np.column_stack([S[t]["c"] for t in tks])
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.vstack([np.full(len(tks), np.nan), C[1:] / C[:-1] - 1])
        B = np.column_stack([S[t]["B"] for t in tks])
        grade = (np.column_stack([S[t]["deep"] <= -0.20 for t in tks]).astype(int)
                 + np.column_stack([S[t]["volr"] <= 1.0 for t in tks]).astype(int)
                 + (np.nan_to_num(r20, nan=0.0) < 0.0785)[:, None].astype(int))
    hot2, g3 = B & (grade >= 2), B & (grade >= 3)
    peers, out = {}, set()
    for i in range(v.FIRST_DAY, len(cal) - 1):
        if not g3[i].any():
            continue
        rp = i - (i - v.FIRST_DAY) % REPICK
        if rp not in peers:
            win = np.nan_to_num(R[max(rp - LOOKBACK + 1, 0):rp + 1])
            with np.errstate(invalid="ignore", divide="ignore"):
                cor = np.corrcoef(win.T)
            np.fill_diagonal(cor, -np.inf)
            cor = np.nan_to_num(cor, nan=-np.inf)
            peers = {rp: np.argsort(-cor, axis=1)[:, :PEERS]}
        hot = hot2[max(i - WINDOW, 0):i + 1].any(axis=0)
        for k in np.flatnonzero(g3[i]):
            if hot[peers[rp][k]].sum() >= 2:
                out.add((tks[k], i))
    return out


def _run(mkt):
    cal, S, r20 = w.load(mkt)
    sm.prepare(S)
    ss.SPREAD = 0.02 if mkt in w.US_LIKE else 0.0
    slip = ss.SLIP if mkt in w.US_LIKE else w.WORLD_SLIP
    out = {"Buy and hold": w.buy_hold(cal, S)}
    out["Rebound Select 50"] = sm.simulate(cal, S, r20, 200, 200, 0.20, conc=0.5, slip=slip)
    out["Dip & Rebound"] = sm.simulate(cal, S, r20, 200, 200, 0.0, conc=None, slip=slip, graded=False,
                                       first=dip_signal(S, index_ok(mkt, cal)))
    conf = group_conf(cal, S, r20)
    out["Rebound Select 50 Wide"] = pa.simulate(cal, S, r20, 0.5, conf, "5 ATR / 40d", "confirmed", False,
                                                slip=slip)
    for r in out.values():
        r["learn"], r["test"] = w.halves(mkt, r["years"])
    return mkt, out, len(conf)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with ProcessPoolExecutor(3) as ex:
        R = {m: (o, n) for m, o, n in ex.map(_run, ORDER)}
    L = ["# Dip & Rebound and Rebound Select 50 Wide on the six data sets", "",
         "Rules and costs unchanged (see `reports/world_study.md`); no local taxes. "
         "Parts: 2019–23 / 2024–26 (2010–14 / 2015–18).", ""]
    for m in ORDER:
        o, n = R[m]
        a1, a2 = w.labels(m)
        L += [f"## {w.MARKETS[m]}", "", f"| Strategy | Total | Per year | Worst drop | {a1} | {a2} | Trades |",
              "|---|---|---|---|---|---|---|"]
        for b, r in o.items():
            L.append(f"| {b} | {r['total']:+.0f}% | {r['per_year']:.1f}% | {r['drop']:.0f}% | {r['learn']:+.0f}% "
                     f"| {r['test']:+.0f}% | {r['trades'] or '—'} |")
        L += ["", f"Grade-3 signals with a group rebound (Wide holds these longer): {n}", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
