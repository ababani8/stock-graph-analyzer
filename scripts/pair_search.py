"""Open pair search: learn pairs on 2020-2024, test them untouched on 2025-2026.

Every stock X, every day t: the result of buying X at the next open with the normal exit
(stop 2 ATR, trailing 3 ATR, day 20; 0.1% cost per side + $0.02/share). 'Excess' = that result
minus the average of all stocks bought the same day (removes market-wide moves).
Two kinds of pair X <- Y (all ordered pairs of the 2019 S&P 500 list, BBT/IR/AIV out):
  lead     Y has a B signal on day t -> buy X at t+1 (X needs no signal of its own)
  confirm  X has a B signal on day t and Y had one in t-5..t -> X's trade
Learning (2020-2024 only): a pair needs 8+ events, positive average excess in 2020-22 AND in
2023-24; pairs are ranked by t-stat of the excess. The top 20 / 50 / 100 / 200 lists are frozen.
Test (2025-2026 only): the frozen lists' average excess vs 1,000 random lists of the same size
drawn from all pairs that had 8+ learning events.

Saves data/results_sp2019/trade_matrix.npz, pair_search_<kind>.csv; report reports/pair_search.md.
Usage: python -m scripts.pair_search [--workers 3] [--force]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scripts import pair_study as ps
from scripts import verify_independent as v

MATRIX = v.ROOT / "data" / "results_sp2019" / "trade_matrix.npz"
OUT = v.ROOT / "data" / "results_sp2019"
REPORT = v.ROOT / "reports" / "pair_search.md"
LEARN = (2020, 2024)
PARTS = ((2020, 2022), (2023, 2024))
TEST = (2025, 2026)
MIN_EVENTS, TOPS, N_RANDOM = 8, (20, 50, 100, 200), 1000
_G = {}


def _init():
    _G["d"] = v.load(ps.EXCLUDE)


def _trades(tk):
    cal, S, _ = _G["d"]
    s = S[tk]
    out = np.full(len(cal), np.nan)
    for t in range(v.FIRST_DAY, len(cal) - 1):
        if s["o"][t + 1] > 0 and s["atr"][t] > 0:
            out[t] = ps.trade(s, t)[0]
    return tk, out


def matrix(workers: int, force: bool):
    if MATRIX.exists() and not force:
        z = np.load(MATRIX, allow_pickle=True)
        return z["T"], list(z["tks"]), pd.DatetimeIndex(z["days"]), z["B"]
    cal, S, _ = v.load(ps.EXCLUDE)
    tks = list(S)
    T = np.full((len(cal), len(tks)), np.nan)
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for tk, col in ex.map(_trades, tks, chunksize=8):
            T[:, tks.index(tk)] = col
            print(f"trades {tk}", flush=True)
    B = np.column_stack([S[tk]["B"] for tk in tks]).astype(bool)
    np.savez_compressed(MATRIX, T=T, tks=np.array(tks), days=cal.values.astype("datetime64[ns]"), B=B)
    return T, tks, cal, B


def pair_stats(E: np.ndarray, X: np.ndarray, mask: np.ndarray):
    """E: events (days x Y) bool, X: excess results (days x X) with nan. Rows limited to mask.
    Returns n, mean, t for every (Y, X)."""
    e = E[mask].astype(float)
    x = X[mask]
    ok = ~np.isnan(x)
    x0 = np.where(ok, x, 0.0)
    n = e.T @ ok.astype(float)
    s1 = e.T @ x0
    s2 = e.T @ (x0 ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        var = (s2 - n * mean ** 2) / (n - 1)
        t = mean / np.sqrt(var / n)
    return n, mean, t


def search(kind: str, T, tks, cal, B):
    yr = cal.year.to_numpy()
    xs = T - np.nanmean(T, axis=1, keepdims=True)            # excess over the same-day average
    if kind == "lead":
        E, Xv = B, xs                                        # Y's signal -> X's trade
    else:
        Bw = np.zeros_like(B)
        for k in range(ps.WINDOW + 1):
            Bw[k:] |= B[:len(B) - k]
        E, Xv = Bw, np.where(B, xs, np.nan)                  # only X's own B days
    m = lambda a, b: (yr >= a) & (yr <= b)
    n_l, mu_l, t_l = pair_stats(E, Xv, m(*LEARN))
    _, mu_a, _ = pair_stats(E, Xv, m(*PARTS[0]))
    _, mu_b, _ = pair_stats(E, Xv, m(*PARTS[1]))
    n_t, mu_t, _ = pair_stats(E, Xv, m(*TEST))
    raw_mask = m(*TEST)
    _, raw_t, _ = pair_stats(E, np.where(np.isnan(Xv), np.nan, T), raw_mask)
    iy, ix = np.meshgrid(np.arange(len(tks)), np.arange(len(tks)), indexing="ij")
    df = pd.DataFrame(dict(y=np.array(tks)[iy.ravel()], x=np.array(tks)[ix.ravel()],
                           n_learn=n_l.ravel(), excess_learn=mu_l.ravel(), t_learn=t_l.ravel(),
                           excess_2020_22=mu_a.ravel(), excess_2023_24=mu_b.ravel(),
                           n_test=n_t.ravel(), excess_test=mu_t.ravel(), raw_test=raw_t.ravel()))
    df = df[df.y != df.x]
    df.to_csv(OUT / f"pair_search_{kind}.csv", index=False)
    return df


def judge(df: pd.DataFrame, kind: str, rng) -> list[str]:
    pool = df[(df.n_learn >= MIN_EVENTS)].copy()
    good = pool[(pool.excess_2020_22 > 0) & (pool.excess_2023_24 > 0)].sort_values("t_learn", ascending=False)
    tested = pool[pool.n_test > 0]
    L = [f"Pairs with {MIN_EVENTS}+ learning events: {len(pool):,}; positive in both 2020–22 and "
         f"2023–24: {len(good):,}. All pairs' average in 2025–26: excess {_w(tested):+.2f}% per trade.", "",
         "| Top list (by 2020–24 t) | Excess 2020–24 | Test events 2025–26 | Excess 2025–26 "
         "| Raw trade 2025–26 | Random lists beaten | Verdict |", "|---|---|---|---|---|---|---|"]
    w = tested.n_test.to_numpy()
    e = tested.excess_test.to_numpy()
    for k in TOPS:
        top = good.head(k)
        tt = top[top.n_test > 0]
        if tt.empty:
            continue
        val = _w(tt)
        sims = []
        for _ in range(N_RANDOM):
            idx = rng.choice(len(tested), len(tt), replace=False)
            sims.append(np.sum(e[idx] * w[idx]) / np.sum(w[idx]))
        pct = float(np.mean(np.array(sims) < val) * 100)
        raw = np.sum(tt.raw_test * tt.n_test) / tt.n_test.sum()
        verdict = "✅ better than 95% of random" if pct >= 95 else "❌ like random"
        L.append(f"| top {k} | {_w(top, 'learn'):+.2f}% | {int(tt.n_test.sum())} | {val:+.2f}% | {raw:+.2f}% "
                 f"| {pct:.0f}% | {verdict} |")
    L += ["", f"Top 15 pairs found in 2020–24 ({kind}) and how they did in 2025–26:", "",
          "| Signal stock (Y) → traded stock (X) | Events 20–24 | Excess 20–24 | t | Events 25–26 | Excess 25–26 |",
          "|---|---|---|---|---|---|"]
    for _, r in good.head(15).iterrows():
        L.append(f"| {r.y} → {r.x} | {int(r.n_learn)} | {r.excess_learn:+.1f}% | {r.t_learn:.1f} "
                 f"| {int(r.n_test)} | " + (f"{r.excess_test:+.1f}% |" if r.n_test > 0 else "– |"))
    return L


def _w(d, part="test"):
    n, x = (d.n_test, d.excess_test) if part == "test" else (d.n_learn, d.excess_learn)
    return float(np.sum(n * x) / np.sum(n))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    T, tks, cal, B = matrix(a.workers, a.force)
    rng = np.random.default_rng(11)
    L = ["# Open pair search — learn 2020–24, test 2025–26", "",
         "Every ordered pair of the 2019 S&P 500 list (436 stocks, ~190K pairs). Trade = buy the next "
         "open, normal exit, 0.1% cost per side + $0.02/share. Excess = trade minus the average of all "
         "stocks bought that day. Pairs are chosen on 2020–24 only (8+ events, positive in 2020–22 and "
         "2023–24, ranked by t); 2025–26 was not looked at until the lists were frozen. "
         "'Random lists beaten' = share of 1,000 random lists of the same size the chosen list beats.", ""]
    for kind, title in (("lead", "Lead: Y rebounds today → buy X tomorrow (X needs no signal)"),
                        ("confirm", "Confirm: X rebounds and Y rebounded in the last 6 days")):
        df = search(kind, T, tks, cal, B)
        L += [f"## {title}", ""] + judge(df, kind, rng) + [""]
        print(f"{kind} done", flush=True)
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
