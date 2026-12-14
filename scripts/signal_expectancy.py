"""Win/loss/timeout and average trade (+10% / -5% / 20 days) for each rally_study signal vs a random day.

Usage: python -m scripts.signal_expectancy > reports/rally_expectancy.md
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scripts.rally_study import HIST, TRAIN, TEST, UP, DOWN, WIN, signals, dedupe
from scripts.universe_sim import read_universe
from scripts.replay import ROOT
sys.stdout.reconfigure(encoding="utf-8")
def outcome(df):
    o,h,l,c = (df[k].to_numpy(float) for k in ("open","high","low","close"))
    n=len(df); res=np.full(n,np.nan); kind=np.full(n,"",dtype=object)
    for t in range(n-WIN-1):
        e=o[t+1]; r=None
        for k in range(t+1,t+1+WIN):
            if l[k]<=e*(1-DOWN): r=-DOWN; kd="loss"; break
            if h[k]>=e*(1+UP): r=UP; kd="win"; break
        if r is None: r=c[t+WIN]/e-1; kd="timeout"
        res[t]=r; kind[t]=kd
    return pd.Series(res,df.index), pd.Series(kind,df.index)
acc = {}
for tk in [t for t in read_universe(ROOT/"data"/"universe_top100.txt") if (HIST/f"{t}_daily.csv").exists()]:
    df=pd.read_csv(HIST/f"{tk}_daily.csv",index_col=0,parse_dates=True)
    r,k=outcome(df); sig=signals(df)
    for per,(a,b) in (("train",TRAIN),("test",TEST)):
        m=(df.index>=a)&(df.index<=b)&r.notna().to_numpy()
        acc.setdefault(("RANDOM DAY",per),[]).append((r[m],k[m]))
        for name,s in sig.items():
            s=dedupe(s.fillna(False).astype(bool))[m]
            acc.setdefault((name,per),[]).append((r[m][s],k[m][s]))
print("Rule: buy next open, sell at +10% or -5%, else at day-20 close.\n")
print(f"| Signal | Period | Trades | Win (+10%) | Loss (-5%) | Timeout | Avg trade |")
print("|---|---|---|---|---|---|---|")
rows=[]
for (name,per),lst in acc.items():
    r=pd.concat([x[0] for x in lst]); k=pd.concat([x[1] for x in lst])
    rows.append((name,per,len(r),(k=="win").mean(),(k=="loss").mean(),(k=="timeout").mean(),r.mean()))
test_avg={n:a for n,p,_,_,_,_,a in rows if p=="test"}
for name in sorted({x[0] for x in rows}, key=lambda n:-test_avg[n]):
    for x in rows:
        if x[0]==name:
            print(f"| {name} | {x[1]} | {x[2]} | {x[3]*100:.0f}% | {x[4]*100:.0f}% | {x[5]*100:.0f}% | **{x[6]*100:+.2f}%** |")
