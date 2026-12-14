"""Out-of-sample markets for the rebound study: Tel Aviv, Seoul, Europe.

Stock lists are taken from BEFORE the test (like the S&P 2019 list), so no later winners leak in:
  ta      Tel Aviv TA-125 members, English Wikipedia "constituents as of July 2019" (revid 905502653);
          the 2018 revision was a stale list (companies gone since 2013-16)
  kospi   the 110 largest KOSPI 200 members, Naver Finance as of 2017-07-17 (Wayback Machine)
  europe  DAX, CAC 40, FTSE 100, AEX, IBEX 35, FTSE MIB, SMI: English Wikipedia, latest revision
          before 2019-01-01 (late 2018)
  sp400   S&P 400 mid caps, English Wikipedia as of 2018-12-05 (revid 872201966); market filter SPY
  sp2010  S&P 500 members on 2010-01-04 (github.com/fja05680/sp500, the source of the 2019 list);
          prices 2009-2018 only: a period none of the rules were chosen on. Names that later left
          carry a "-YYYYMM" tag there and are skipped (Yahoo has no data for them).
Sectors (GICS, from the same-era Wikipedia lists): data/world/<market>/sectors.csv, also for
"us" (the 2019 S&P 500 list).
Prices: Yahoo daily, 2018-01-01 to today, split-adjusted, not dividend-adjusted (same as
data/history_sp2019), plus dividends. Saved once to data/world/<market>/ and reused: files that
already exist are never downloaded again.

Usage: python -m scripts.world_fetch [--market ta,kospi,europe] [--lists-only]
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time

import pandas as pd
import requests

from scripts import verify_independent as v

OUT = v.ROOT / "data" / "world"
START = "2018-01-01"
SPAN = {"sp2010": ("2009-01-01", "2019-01-03")}           # others: START to today
FJA = "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components%20%26%20Changes.csv"
UA = {"User-Agent": "TraderBot research script"}
INDEX = {"ta": "^TA125.TA", "kospi": "^KS11", "europe": "^STOXX", "sp400": "SPY", "sp2010": "SPY"}
WIKI_EU = {  # page -> (ticker column, Yahoo suffix)
    "DAX": ("Ticker symbol", ".DE"), "CAC_40": ("Ticker", None), "FTSE_100_Index": ("Ticker", ".L"),
    "AEX_index": ("Ticker symbol", ".AS"), "IBEX_35": ("Ticker symbol", ""), "FTSE_MIB": ("Ticker", ".MI"),
    "Swiss_Market_Index": ("Ticker symbol", ".SW")}
CAC_EXCH = {"EPA": ".PA", "AMS": ".AS", "EBR": ".BR", "ELI": ".LS"}
# Same company, new Yahoo ticker (Yahoo keeps the full history under the new one). Companies that
# were bought out or delisted (Shire, Wirecard, Credit Suisse, NMC Health, ...) have no data and
# stay missing, like the 60 missing S&P names.
RENAME = {
    "DAI.DE": "MBG.DE", "DPW.DE": "DHL.DE", "LHN.SW": "HOLN.SW", "SOLB.PA": "SOLB.BR", "STM.PA": "STMPA.PA",
    "FP.PA": "TTE.PA", "URW.AS": "URW.PA", "BDEV.L": "BTRW.L", "GVC.L": "ENT.L", "LSE.L": "LSEG.L",
    "PPB.L": "FLTR.L", "RB.L": "RKT.L", "RBS.L": "NWG.L", "RDSA.L": "SHEL.L", "SLA.L": "ABDN.L",
    "TUI.L": "TUI1.DE", "UL.AS": "UNA.AS", "REE.MC": "RED.MC", "EXO.MI": "EXO.AS", "FCA.MI": "STLAM.MI",
    "BLT.L": "BHP.L", "ROG.SW": "RO.SW",
    "DEDR.L.TA": "NWMD.TA", "GZT.TA": "GCT.TA", "PZOL.TA": "PAZ.TA", "BYSD.TA": "GVYM.TA", "ISRA.L.TA": "ISRA.TA",
    "RATI.L.TA": "RATI.TA", "DELT.TA": "DELG.TA", "MTDS.TA": "MTAV.TA", "CRSO.TA": "CRSM.TA",
}


def _renamed(rows):
    seen, out = set(), []
    for s, n in rows:
        if s in SKIP:
            continue
        if s in RENAME:
            s, n = RENAME[s], f"{n} [was {s}]"
        if s not in seen:
            seen.add(s)
            out.append((s, n))
    return out
SKIP = {"LHN.PA", "STM.MI", "RDSA.AS"}   # second listing of a company already in the list


def _get(url, **kw):
    for k in range(6):                                       # archive.org rate-limits: back off and retry
        try:
            r = requests.get(url, headers=UA, timeout=120, **kw)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(10 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def _wiki_html(page: str, revid: int | None = None, before: str = "2019-01-01T00:00:00Z") -> str:
    api = "https://en.wikipedia.org/w/api.php"
    if revid is None:
        q = requests.get(api, params=dict(action="query", prop="revisions", titles=page, rvlimit=1,
                                          rvstart=before, rvdir="older", rvprop="ids", format="json"),
                         headers=UA, timeout=60).json()
        revid = list(q["query"]["pages"].values())[0]["revisions"][0]["revid"]
    r = requests.get(api, params=dict(action="parse", oldid=revid, prop="text", format="json"), headers=UA, timeout=60)
    return r.json()["parse"]["text"]["*"]


def _members_table(html: str, col: str) -> pd.DataFrame:
    for t in pd.read_html(io.StringIO(html)):
        if col in t.columns and len(t) >= 15:
            return t
    raise ValueError(f"no table with column {col!r}")


def list_ta() -> list[tuple[str, str]]:
    t = _members_table(_wiki_html("TA-125_Index", 905502653), "Symbol")
    return [(f"{str(s).strip().upper()}.TA", str(n)) for s, n in zip(t["Symbol"], t["Name"])
            if str(s) != "nan" and str(s).strip()]


def list_kospi() -> list[tuple[str, str]]:
    cdx = _get("https://web.archive.org/cdx/search/cdx",
               params={"url": "finance.naver.com/sise/entryJongmok.nhn*", "from": "201707", "to": "201707",
                       "output": "json", "filter": "statuscode:200"}).json()
    snaps = {}
    for _k, ts, orig, *_ in cdx[1:]:
        m = re.search(r"\?&page=(\d+)$", orig)
        if m:
            snaps[int(m.group(1))] = (ts, orig)
    rows = []
    for page in range(1, 12):  # 10 a page, largest first
        ts, orig = snaps[page]
        raw = _get(f"https://web.archive.org/web/{ts}id_/{orig}").content.decode("euc-kr", errors="replace")
        rows += [(f"{c}.KS", n) for c, n in re.findall(r'code=(\d{6})"[^>]*>([^<]+)<', raw)]
        time.sleep(5)
    return rows


def list_europe() -> list[tuple[str, str]]:
    rows = []
    for page, (col, suf) in WIKI_EU.items():
        t = _members_table(_wiki_html(page), col)
        name_col = "Company" if "Company" in t.columns else t.columns[0]
        for s, n in zip(t[col], t[name_col]):
            s = str(s).strip()
            if s == "nan":
                continue
            if suf is None:                                  # CAC 40: "EPA:AC"
                ex, _, s = s.partition(":")
                s += CAC_EXCH.get(ex, ".PA")
            elif suf == ".L":
                s = s.rstrip(".").replace(".", "-") + ".L"    # BT.A -> BT-A.L
            else:
                s += suf
            rows.append((s, f"{n} ({page.replace('_Index', '').replace('_', ' ')})"))
        time.sleep(1)
    return rows


def list_sp400() -> list[tuple[str, str]]:
    t = _members_table(_wiki_html("List_of_S&P_400_companies", 872201966), "Ticker symbol")
    return [(str(s).strip().replace(".", "-"), str(n)) for s, n in zip(t["Ticker symbol"], t["Security"])]


def list_sp2010() -> list[tuple[str, str]]:
    d = pd.read_csv(io.BytesIO(_get(FJA).content))
    row = d[d.date <= "2010-01-04"].iloc[-1]
    tks = row.tickers.split(",")
    keep = [t for t in tks if not re.search(r"-\d{6}$", t)]
    print(f"sp2010: {len(tks)} members on {row.date}, {len(tks) - len(keep)} later left (skipped)")
    return [(t.replace(".", "-"), "") for t in keep]


def sectors(mkt: str):
    """GICS sector per ticker from a same-era Wikipedia list -> data/world/<mkt>/sectors.csv"""
    p = OUT / mkt / "sectors.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0)["sector"]
    if mkt == "us":
        t = _members_table(_wiki_html("List_of_S&P_500_companies", 876091698), "Symbol")
        col = "Symbol"
    elif mkt == "sp400":
        t, col = _members_table(_wiki_html("List_of_S&P_400_companies", 872201966), "Ticker symbol"), "Ticker symbol"
    else:
        t = _members_table(_wiki_html("List_of_S&P_500_companies", None, before="2010-01-05T00:00:00Z"),
                           "Ticker symbol")
        col = "Ticker symbol"
    sec = pd.Series(t["GICS Sector"].astype(str).str.strip().values,
                    index=t[col].astype(str).str.strip().str.replace(".", "-", regex=False), name="sector")
    p.parent.mkdir(parents=True, exist_ok=True)
    sec[~sec.index.duplicated()].to_csv(p)
    return sec


LISTS = {"ta": list_ta, "kospi": list_kospi, "europe": list_europe, "sp400": list_sp400, "sp2010": list_sp2010}


def universe(mkt: str, refresh: bool = False) -> list[str]:
    p = OUT / mkt / "universe.txt"
    if p.exists() and not refresh:
        return [l.split("#")[0].strip() for l in p.read_text(encoding="utf-8").splitlines() if l.split("#")[0].strip()]
    rows = _renamed(LISTS[mkt]())
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(f"{s}  # {n}" for s, n in rows) + "\n", encoding="utf-8")
    return [s for s, _ in rows]


def fetch_prices(mkt: str, names: list[str]):
    import yfinance as yf
    hist, divs = OUT / mkt / "history", OUT / mkt / "dividends"
    hist.mkdir(parents=True, exist_ok=True)
    divs.mkdir(parents=True, exist_ok=True)
    todo = [t for t in [INDEX[mkt]] + names if not (hist / f"{t}_daily.csv").exists()]
    print(f"{mkt}: {len(names)} stocks, {len(todo)} to download", flush=True)
    for k in range(0, len(todo), 40):
        chunk = todo[k:k + 40]
        start, end = SPAN.get(mkt, (START, None))
        raw = yf.download(chunk, start=start, end=end, interval="1d", auto_adjust=False, actions=True, group_by="ticker",
                          progress=False, threads=True)
        for t in chunk:
            try:
                d = raw[t] if len(chunk) > 1 else raw
                if isinstance(d.columns, pd.MultiIndex):
                    d = d.droplevel(0, axis=1) if t in d.columns.get_level_values(0) else d.droplevel(1, axis=1)
            except KeyError:
                print("  no data:", t)
                continue
            d = d.rename(columns=str.lower).dropna(subset=["open", "close"])
            if d.empty:
                print("  no data:", t)
                continue
            d.index.name = "Date"
            d[["open", "high", "low", "close", "volume"]].to_csv(hist / f"{t}_daily.csv")
            if "dividends" in d and (d["dividends"] > 0).any():
                d.loc[d["dividends"] > 0, ["dividends"]].rename(columns={"dividends": "dividend"}).to_csv(
                    divs / f"{t}.csv")
        time.sleep(2)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="ta,kospi,europe")
    ap.add_argument("--lists-only", action="store_true")
    ap.add_argument("--refresh-lists", action="store_true")
    a = ap.parse_args()
    for m in a.market.split(","):
        if m == "us":
            sectors("us")
            continue
        names = universe(m, a.refresh_lists)
        if m in ("sp400", "sp2010"):
            sectors(m)
        print(m, len(names), "stocks:", " ".join(names[:12]), "...", flush=True)
        if not a.lists_only:
            fetch_prices(m, names)


if __name__ == "__main__":
    main()
