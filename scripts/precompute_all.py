"""Build the saved per-day engine output (.cache/plans/) for many tickers in parallel.

Usage: python -m scripts.precompute_all [--universe data/universe_top100.txt] [--workers N]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _one(tk: str) -> str:
    import warnings
    warnings.filterwarnings("ignore")
    from scripts.replay import load_daily, precompute
    t0 = time.time()
    df = load_daily(tk)
    precompute(tk, df)
    return f"{tk} {time.time() - t0:.0f}s"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default=str(ROOT / "data" / "universe_top100.txt"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    from scripts.universe_sim import read_universe
    tickers = read_universe(Path(args.universe))
    print(f"{len(tickers)} tickers, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(_one, t) for t in tickers]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                print(f"[{i}/{len(tickers)}] {f.result()}", flush=True)
            except Exception as exc:
                print(f"[{i}/{len(tickers)}] failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
