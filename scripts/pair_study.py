"""Pair study: does a rebound (B) do better, or run higher, when a related stock rebounds too?

Every B signal 2019-01 → 2026-10 (2019 S&P 500 list, BBT/IR/AIV out) is traded from the next
open and measured:
  ret      normal exit (stop 2 ATR, trailing 3 ATR, day 20), 0.1% cost per side + $0.02/share
  ret_wide wider exit (trailing 5 ATR, day 40) - "enjoy the full rally"
  mfe      highest high within 20 days vs the entry
  hit10/15/20  reached +10/15/20% before the first stop (a day touching both counts as a stop)
Confirmation, all known at the signal-day close (peers re-picked every 21 days from the
previous 252 days of daily returns, so no hindsight):
  corr     the stock's 5 most correlated stocks
  sector   stocks in the same sector (current S&P list; 2019-only names have none)
  random   5 random stocks (control: confirms only "many stocks rebound now")
  conf_*   number of those that had a B signal in the last 6 days (t-5 .. t)
Parts: 1. hand-picked pairs (pilot); 2. confirmed vs not, by group, both periods; 3. same for
busy vs quiet market days; 4. every ordered pair: pairs chosen on 2019-23 checked on 2024-26.

Saves data/results_sp2019/pair_signals.parquet; report reports/pair_study.md.
Usage: python -m scripts.pair_study [--force]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from scripts import verify_independent as v

EXCLUDE = {"BBT", "IR", "AIV"}
SLIP, SPREAD = 0.001, 0.02
WINDOW, N_PEERS, REPICK, LOOKBACK = 5, 5, 21, 252
TRAIN_END = 2023
CACHE = v.ROOT / "data" / "results_sp2019" / "pair_signals.parquet"
PAIRS_OUT = v.ROOT / "data" / "results_sp2019" / "pair_scan.csv"
REPORT = v.ROOT / "reports" / "pair_study.md"
PILOT = [("V", "MA"), ("KO", "PEP"), ("HD", "LOW"), ("JPM", "BAC"), ("XOM", "CVX"), ("AMAT", "LRCX"),
         ("KLAC", "LRCX"), ("UNP", "CSX"), ("UPS", "FDX"), ("MCD", "YUM"), ("PG", "CL"), ("WMT", "COST"),
         ("DAL", "UAL"), ("CCL", "RCL"), ("MAR", "HLT"), ("GS", "MS"), ("C", "WFC"), ("SLB", "HAL"),
         ("COP", "EOG"), ("LMT", "NOC"), ("MRK", "PFE"), ("T", "VZ"), ("NVDA", "AMD"), ("CAT", "DE"),
         ("AAL", "LUV"), ("NCLH", "CCL"), ("MU", "WDC"), ("DAL", "AAL"), ("ABT", "MDT"), ("TGT", "WMT")]


def trade(s, t, trail=3.0, maxd=20):
    """Buy at the open of t+1; returns (net return %, sell day index)."""
    o, h, l, c, atr = s["o"], s["h"], s["l"], s["c"], s["atr"]
    b = t + 1
    entry = o[b]
    stop, hi = entry - 2 * atr[t], entry
    last = len(c) - 1
    k = b
    while True:
        if l[k] <= stop:
            px = min(o[k], stop)
            break
        hi = max(hi, c[k])
        stop = max(stop, hi - trail * atr[k])
        if k - b >= maxd or k == last:
            px = c[k]
            break
        k += 1
    net = (px * (1 - SLIP) - SPREAD) / (entry * (1 + SLIP)) - 1
    return net * 100, k


def reach(s, t, days=20):
    """Highest high within `days` (%), and whether +10/15/20% came before the first stop."""
    b = t + 1
    entry = s["o"][b]
    stop = entry - 2 * s["atr"][t]
    end = min(b + days, len(s["c"]) - 1)
    mfe = (np.nanmax(s["h"][b:end + 1]) / entry - 1) * 100
    hits = []
    for x in (0.10, 0.15, 0.20):
        hit = False
        for k in range(b, end + 1):
            if s["l"][k] <= stop:
                break
            if s["h"][k] >= entry * (1 + x):
                hit = True
                break
        hits.append(hit)
    return mfe, hits


def build() -> pd.DataFrame:
    cal, S, r20 = v.load(EXCLUDE)
    tks = list(S)
    n = len(cal)
    C = np.column_stack([S[tk]["c"] for tk in tks])
    R = np.vstack([np.full(len(tks), np.nan), C[1:] / C[:-1] - 1])
    B = np.column_stack([S[tk]["B"] for tk in tks]).astype(bool)
    G = np.column_stack([(S[tk]["deep"] <= -0.20).astype(int) + (S[tk]["volr"] <= 1.0).astype(int)
                         + (r20 < 0.0785).astype(int) for tk in tks])
    # B in the last 6 days (t-5..t), and the same for grade >= 2
    Bw = np.zeros_like(B)
    Bg = np.zeros_like(B)
    for k in range(WINDOW + 1):
        Bw[k:] |= B[:n - k]
        Bg[k:] |= (B & (G >= 2))[:n - k]
    sec = pd.read_csv(v.ROOT / "data" / "universe_sp500_live.csv").set_index("ticker")["sector"]
    sector = np.array([sec.get(tk, "") for tk in tks])
    rng = np.random.default_rng(7)
    rows = []
    peers = rand = None
    for t in range(v.FIRST_DAY, n - 1):
        if (t - v.FIRST_DAY) % REPICK == 0:            # re-pick peers from the past year only
            win = np.nan_to_num(R[t - LOOKBACK + 1:t + 1])
            cor = np.corrcoef(win.T)
            np.fill_diagonal(cor, -np.inf)
            cor = np.nan_to_num(cor, nan=-np.inf)
            peers = np.argsort(-cor, axis=1)[:, :N_PEERS]
            rand = np.array([rng.choice(np.delete(np.arange(len(tks)), j), N_PEERS, replace=False)
                             for j in range(len(tks))])
            top_cor = np.take_along_axis(cor, peers, axis=1)
        n_all = int(B[t].sum())
        for j in np.flatnonzero(B[t]):
            s = S[tks[j]]
            if not s["o"][t + 1] > 0:
                continue
            ret, k = trade(s, t)
            ret_w, _ = trade(s, t, trail=5.0, maxd=40)
            mfe, (h10, h15, h20) = reach(s, t)
            same = np.flatnonzero((sector == sector[j]) & (np.arange(len(tks)) != j)) if sector[j] else []
            rows.append(dict(
                tk=tks[j], t=t, day=cal[t], grade=int(G[t, j]), n_all=n_all, ret=ret, ret_wide=ret_w,
                days=k - t - 1, mfe=mfe, hit10=h10, hit15=h15, hit20=h20,
                conf_corr=int(Bw[t, peers[j]].sum()), conf_corr_g2=int(Bg[t, peers[j]].sum()),
                conf_corr_same=int(B[t, peers[j]].sum()), peer_cor=float(top_cor[j].mean()),
                conf_rand=int(Bw[t, rand[j]].sum()),
                conf_sector=float(Bw[t, same].mean()) if len(same) else np.nan,
                n_sector=len(same)))
    df = pd.DataFrame(rows)
    df["year"] = df["day"].dt.year
    df.to_parquet(CACHE)
    pair_scan(cal, S, tks, B, Bw)
    return df


def pair_scan(cal, S, tks, B, Bw):
    """Every ordered pair X <- Y: X's B signals confirmed by Y (Y had B in t-5..t) vs all X signals."""
    df = pd.read_parquet(CACHE)
    out = []
    years = cal.year.to_numpy()
    idx = {tk: i for i, tk in enumerate(tks)}
    for x, g in df.groupby("tk"):
        t = g["t"].to_numpy()
        ret = g["ret"].to_numpy()
        tr = years[t] <= TRAIN_END
        conf = Bw[t]                                   # signals x all stocks
        conf[:, idx[x]] = False
        for part, m in (("train", tr), ("test", ~tr)):
            if m.sum() == 0:
                continue
            c = conf[m]
            n_c = c.sum(axis=0)
            s_c = (c * ret[m][:, None]).sum(axis=0)
            for y in np.flatnonzero(n_c):
                out.append((x, tks[y], part, int(n_c[y]), s_c[y] / n_c[y], ret[m].mean(), int(m.sum())))
    p = pd.DataFrame(out, columns=["x", "y", "part", "n_conf", "avg_conf", "avg_all", "n_all"])
    p = p.pivot_table(index=["x", "y"], columns="part", values=["n_conf", "avg_conf", "avg_all"])
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    p.reset_index().to_csv(PAIRS_OUT, index=False)


def day_t(values: pd.Series, days: pd.Series) -> float:
    m = values.groupby(days).mean()
    return float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m)))) if len(m) > 2 else np.nan


def row(name, g):
    if len(g) == 0:
        return f"| {name} | 0 | | | | | | | | |"
    return (f"| {name} | {len(g)} | {g.ret.mean():+.2f}% | {(g.ret > 0).mean()*100:.0f}% "
            f"| {g.hit10.mean()*100:.0f}% | {g.hit15.mean()*100:.0f}% | {g.hit20.mean()*100:.0f}% "
            f"| {g.mfe.mean():.1f}% | {g.ret_wide.mean():+.2f}% | {day_t(g.ret, g.day):.1f} |")


HEAD = ["| Group | Signals | Avg trade | Win % | Hit +10% | Hit +15% | Hit +20% | Best high (20d) "
        "| Avg, wide exit | t (by day) |", "|---|---|---|---|---|---|---|---|---|---|"]


def report(df: pd.DataFrame) -> str:
    L = ["# Pair study — does a rebound do better when a related stock rebounds too?", "",
         "B signals 2019-01 → 2026-10, 2019 S&P 500 list (BBT/IR/AIV out), next-open entry, 0.1% cost "
         "per side + $0.02/share. 'Confirmed' = the partner had a B signal in the last 6 days "
         "(t-5..t). Peers are re-picked every 21 days from the previous year only. "
         "Wide exit = trailing 5 ATR, day 40 (normal: 3 ATR, day 20). t (by day) = each day counts once.", ""]
    # 1. pilot
    sig = df.set_index(["tk", "t"])
    L += ["## 1. Pilot — 30 hand-picked look-alike pairs", ""]
    recs = []
    for a, b in PILOT:
        for x, y in ((a, b), (b, a)):
            gx = df[df.tk == x]
            ty = set(df.loc[df.tk == y, "t"])
            for _, r in gx.iterrows():
                recs.append(dict(r, conf=any((r.t - k) in ty for k in range(WINDOW + 1))))
    pil = pd.DataFrame(recs)
    for part, m in (("2019–23", pil.year <= TRAIN_END), ("2024–26", pil.year > TRAIN_END)):
        L += [f"**{part}**", ""] + HEAD
        L.append(row("partner also rebounded", pil[m & pil.conf]))
        L.append(row("partner did not", pil[m & ~pil.conf]))
        L.append("")
    # 2. groups
    for title, sub in (("All B signals", df), ("B with grade ≥ 2", df[df.grade >= 2]),
                       ("B with grade 3 (Rebound Select)", df[df.grade == 3])):
        L += [f"## 2. {title}", ""]
        for part, m in (("2019–23", sub.year <= TRAIN_END), ("2024–26", sub.year > TRAIN_END)):
            g = sub[m]
            L += [f"**{part}**", ""] + HEAD
            L.append(row("all", g))
            for k, lab in ((0, "0 of 5 top-correlated rebounded"), (1, "1 of 5"), (2, "2+ of 5")):
                L.append(row(lab, g[g.conf_corr == k] if k < 2 else g[g.conf_corr >= 2]))
            L.append(row("2+ of 5 rebounded with grade ≥ 2", g[g.conf_corr_g2 >= 2]))
            L.append(row("same day: 1+ of 5 top-correlated", g[g.conf_corr_same >= 1]))
            L.append(row("control: 0 of 5 random", g[g.conf_rand == 0]))
            L.append(row("control: 2+ of 5 random", g[g.conf_rand >= 2]))
            L.append(row("sector: none rebounded", g[g.conf_sector == 0]))
            L.append(row("sector: 1–10% rebounded", g[(g.conf_sector > 0) & (g.conf_sector <= 0.10)]))
            L.append(row("sector: 10%+ rebounded", g[g.conf_sector > 0.10]))
            L.append("")
    # 3. busy vs quiet days
    L += ["## 3. Same split inside quiet and busy market days (all B)", "",
          "Busy days (many stocks rebound at once) could explain any 'confirmation' effect.", ""]
    for lab, m in (("1–5 B signals that day", df.n_all <= 5), ("6–20", (df.n_all > 5) & (df.n_all <= 20)),
                   ("21+", df.n_all > 20)):
        for part, pm in (("2019–23", df.year <= TRAIN_END), ("2024–26", df.year > TRAIN_END)):
            g = df[m & pm]
            L += [f"**{lab}, {part}**", ""] + HEAD
            L.append(row("no top-correlated peer rebounded", g[g.conf_corr == 0]))
            L.append(row("1+ top-correlated peer rebounded", g[g.conf_corr >= 1]))
            L.append("")
    # 4. pair scan
    p = pd.read_csv(PAIRS_OUT)
    L += ["## 4. Every pair on its own (2019–23 → 2024–26)", "",
          f"{len(p):,} ordered pairs (X confirmed by Y). Lift = X's average trade when Y also "
          "rebounded minus X's average over all its signals in that period.", ""]
    p["lift_train"] = p.avg_conf_train - p.avg_all_train
    p["lift_test"] = p.avg_conf_test - p.avg_all_test
    for nmin in (3, 5, 8):
        q = p[(p.n_conf_train >= nmin) & (p.n_conf_test >= 1)].dropna(subset=["lift_train", "lift_test"])
        if len(q) < 20:
            continue
        rho = q.lift_train.rank().corr(q.lift_test.rank())
        top = q.nlargest(max(len(q) // 20, 10), "lift_train")
        bot = q.nsmallest(max(len(q) // 20, 10), "lift_train")
        L.append(f"- Pairs with {nmin}+ confirmed signals in 2019–23 (and 1+ in 2024–26): {len(q):,}. "
                 f"Train-vs-test rank correlation of lift: **{rho:+.2f}**. Top 5% by 2019–23 lift: "
                 f"{top.lift_train.mean():+.1f}% then → {top.lift_test.mean():+.1f}% in 2024–26 "
                 f"({int(top.n_conf_test.sum())} trades); bottom 5%: {bot.lift_train.mean():+.1f}% → "
                 f"{bot.lift_test.mean():+.1f}%.")
    L.append("")
    return "\n".join(L)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    df = build() if (a.force or not CACHE.exists() or not PAIRS_OUT.exists()) else pd.read_parquet(CACHE)
    text = report(df)
    REPORT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
