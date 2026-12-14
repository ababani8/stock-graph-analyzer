"""A / B / A|B in the pool on the 2019 S&P 500 list: volume-ranked vs random pick order.

Usage: python -m scripts.pool_rank_check
"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from scripts.pool_sim import pool
from scripts.replay import START
from scripts.signal_lab import features
from scripts.signal_sim import add_sim_features, Exit
from scripts.universe_sim import read_universe
sys.stdout.reconfigure(encoding="utf-8")
hist = Path("data/history_sp2019")
spy = pd.read_csv(hist / "SPY_daily.csv", index_col=0, parse_dates=True)
spy_ok = spy["close"] > spy["close"].rolling(200).mean()
WIDE = Exit("w", target=10, stop=5, max_days=20)
data, sigs, vrank = {}, {}, {}
for tk in read_universe(Path("data/universe_sp500_2019.txt")):
    p = hist / f"{tk}_daily.csv"
    if not p.exists(): continue
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    if df.index[0] > spy.index[0] + pd.Timedelta(days=7): continue
    df = df.reindex(spy.index).ffill(); f = add_sim_features(df, features(df))
    c, o = df["close"], df["open"]; s200 = c.rolling(200).mean(); s50 = c.rolling(50).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(); bl = mid - 2 * sd
    A = ((c.shift(1) < bl.shift(1)) & (c > bl) & (c > s200) & (s50 > s200)
         & spy_ok.reindex(df.index).fillna(False).astype(bool)).fillna(False)
    B = ((o > c.shift(1) * 1.02) & (c > o) & (c < s200)).fillna(False)
    data[tk] = (df, f); sigs[tk] = {"A": A.to_numpy(bool), "B": B.to_numpy(bool), "A|B": (A | B).to_numpy(bool)}
    vrank[tk] = (df["volume"] / f["vol20"]).fillna(0).to_numpy()
st = 1000 * len(data)
# how many signals per day?
cnt = sum(pd.Series(v["A|B"], index=spy.index) for v in sigs.values()).iloc[START:]
print(f"A|B signals per day: median {cnt.median():.0f}, mean {cnt.mean():.1f}, max {cnt.max():.0f} on {cnt.idxmax().date()}; days with >10: {(cnt>10).mean()*100:.0f}%")
def yr(curve):
    ye = curve.groupby(curve.index.year).last(); prev = st; o = []
    for y, v in ye.items(): o.append(f"{y % 100:02d}:{(v/prev-1)*100:+.0f}%"); prev = v
    return " ".join(o)
for s in ("A", "B", "A|B"):
    r = pool(data, sigs, vrank, s, WIDE, 10, False, {}, st, next_open=True)
    print(f"{s:<4} volume-rank : {(r['final']/st-1)*100:+5.0f}%  {yr(r['curve'])}")
    outs = []
    for seed in range(3):
        rng = np.random.default_rng(seed); rr = {tk: rng.random(len(v)) for tk, v in vrank.items()}
        r = pool(data, sigs, rr, s, WIDE, 10, False, {}, st, next_open=True); outs.append(r)
    print(f"{s:<4} random-rank : {np.mean([(x['final']/st-1)*100 for x in outs]):+5.0f}%  {yr(sum(x['curve'] for x in outs)/3)}")
