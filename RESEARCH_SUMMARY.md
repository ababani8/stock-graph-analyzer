# Research summary — where we are (updated 2026-10-29)

Start here when picking the work up again. Details and every experiment: `IDEAS.md`
(dated sections) and `algolab/LEARNINGS.md`. Raw results: `data/results_sp2019/`, `reports/`.

## 1. The chosen strategy: "Rebound Select"

**Signal (B, "rebound"):** the stock opens 2%+ above the prior close, closes above its open,
and is below its 200-day average (a beaten-down stock bouncing on news).

**Grade (all 3 points needed, known at the signal-day close):**
1. close 20%+ under its 200-day average
2. volume at most its prior 20-day average (quiet bounce)
3. SPY up less than 7.85% in the last 20 days (market not overheated)

**Trading:** buy at the next open. Stop = entry − 2×ATR; trailing stop = highest close − 3×ATR
(only moves up); otherwise sell at the close of day 20. No slot limit: the free cash is split
over that day's picks, each capped at a share of the account (33% / 50% / 100% versions).
Among same-day picks the calmest (lowest ATR %) goes first.

## 2. Results — 2019-01 to 2026-10 (7.8 years), 2019 S&P 500 list (no hindsight on members)

Realistic: 0.1% extra cost on every buy and sell + $0.02/share, 3 bad tickers removed,
dividends included, no taxes.

| Strategy | Total | Per year | Worst drop | 2024–26 | Trades (per year) |
|---|---|---|---|---|---|
| Buy & hold (every stock) | +216% | 15.9% | −39% | — | — |
| Rebound (all B, 10 slots) | +248% | 17.3% | −25% | +22% | 944 (~121) |
| Rebound Select, max 33% | +496% | 25.7% | −32% | +48% | 419 (~54) |
| **Rebound Select, max 50%** (main) | **+666%** | **29.8%** | −31% | +58% | 414 (~53) |
| Rebound Select, max 70% | +663% | 29.7% | −31% | +63% | 414 |
| Rebound Select, max 100% (all-in) | +780% | 32.1% | −50% | +70% | 388 |

- 70% ≈ 50% because usually only one stock qualifies at a time; the next one gets the rest.
- All-in: +2.3%/yr more, but worst drop −50% and one bad overnight gap hits the whole account.
- **Decision (user, 2026-10-29): play safer at the start — 50% is the main version;**
  the 100% version runs as a paper bot only to watch.

## 3. Verified (2026-10-29 code review)

- An independent from-scratch simulator (`python -m scripts.verify_independent`) reproduces the
  backtests within 0.2 points; saved curves rerun to the cent; the live bots' `selftest` makes
  the same trades as the backtest for all 8 bots; `pytest` passes.
- No look-ahead: everything uses data up to the signal-day close, buys at the next open.

## 4. Known weak spots (why real results will likely be lower)

1. **Grade chosen with hindsight.** The 3 points were picked after seeing both periods, so
   2024–26 is not a clean test. The "SPY cool" point mostly works through 2020.
   A fairly chosen grade (train 2019–23 only) gave +374% (33%) / +621% (50%), 2024–26 +26%/+34%.
2. **Survivorship:** 60 of the 505 2019 members have no data (e.g. SIVB, FRC, WBA, DISH).
3. **Concentration:** the top 10 of ~430 trades are ~72% of the dollar profit.
4. **Taxes:** not included. Outside a tax-sheltered account, gains are usually taxed in the
   year of the sale even if the money stays in the account (all trades close within ~20 days).
5. **Does not carry over to other markets** (section 5d): Tel Aviv +85%, Seoul +26%, Europe +1%
   vs buy & hold +145% to +224%. Treat the US edge as unproven until the live bots confirm it.

## 5. Tried and NOT adopted (don't repeat without new data)

| Idea | Result |
|---|---|
| Best-looking grid cell for the grade (+810%) | overfit; kept middle settings |
| Grade ≥ 2 instead of 3 | +197..224%, worse than plain B |
| Grade 3 in 10 equal slots | +262% — the concentration is what pays |
| Grading the other 21 signals (auto, train-only) | nothing beat Rebound Select; best MACD-cross +434% |
| Dip (A) with a grade | +65%; A + B grade 3 combined +298% |
| Crash brake (pause buys after losses / SPY −4% in 10d …) | fixes fast crashes (2020, 2022), not slow multi-month drops; cuts profit |
| Smaller buys in a dangerous market (6 rules × 50%/25%) | safe but lowers profit on Rebound and Select |
| Longer holding (40/60 days), more slots (20/30), flex sizing | no stable gain |
| Swaps in plain Rebound (10 equal slots, every B signal) | churn: +43..+271% vs +248%, none better in both periods |
| Pair / peer confirmation (correlated stock also rebounds), incl. full 177K-pair scan | pairs don't repeat (rank corr ~0); 'group rebound' runs higher per trade but no account rule wins in both periods |
| Open pair search, learn 2020–24 / test 2025–26 (lead + confirm, ~190K pairs each) | chosen pairs = random pairs in 2025–26 (`reports/pair_search.md`) |
| Wider exit (4–5 ATR trailing, 30–40 days), for all or after a group rebound | +560..+806% vs +666%: wins 2024–26, loses a little 2019–23 |
| Ranking by biggest volume jump | look-ahead + picks the wildest names |
| Shorter moving average (20–250 days; filter, depth avg and depth level, 1,521 runs) | pick by 2019–23 = depth vs the 50-day avg: +721% there, −1% in 2024–26 vs +47%. Plain Rebound: 200 is best (`reports/sma_study.md`) |

User rule: **profit first** — adopt a risk rule only if long-term profit holds in both
2019–23 and 2024–26.

## 5b. Swap idea (2026-10-29, `scripts/swap_study.py`, live as paper bot since 2026-10-30)

When the cash is used up and a new grade-3 stock appears: sell a holding that is **losing** and
has a lower score (score = depth under the 200d avg), buy the new one at the next open.
50% cap: +888% (34.1%/yr) vs +666%, better in 2019–23 (+470% vs +386%) and 2024–26 (+73% vs
+57%), worst drop -38% vs -31%. 33% cap: +645% vs +496%. Never sell a winner to make room (that
loses). A random score with the losing-only rule gets most of the gain. Only ~6 swaps a year.

## 6. Live paper bots (9, $100K each, from the 2026-10-27 close, current S&P 500)

- **2026-11-04: Momentum 10 and Momentum 7 added** (`live_bots.py` kind "momentum"; top 10 / 7 by
  9-month gain, monthly re-pick at the last close). Not back-started: first pick from the Nov 3
  close, buys at the Nov 4 open. First picks: MRNA, DELL, HPE, CRWD, MPC, MRVL, HUM (top 7), PANW,
  MU, VLO. `python -m scripts.live_bots selftest_momentum` matches `momentum_study.simulate` exactly.
- **Original bot caveat:** its backtest and paper bot run the app engine on daily bars only
  (`scripts/replay.as_of`: 1M / 6M / 1Y daily frames, SwingPace.STANDARD). The app's real swing
  bots (`radar_worker.build_radar_plan`) decide on the 5D (30-minute) / 1D (5-minute) frames with
  SwingPace.FAST, sentiment and live quotes; Yahoo keeps 5m / 30m bars ~60 days only, so the real
  bots can't be replayed years back.

| Bot | Rules |
|---|---|
| Rebound | B only, 10 slots, calmest first |
| Dip & Rebound | A or B, 10 slots, A first |
| Original | the app's swing-bot engine, honest fills |
| Rebound Select | B grade 3, max 33% each |
| Rebound Select 50 | B grade 3, max 50% each (main candidate) |
| Rebound Select 100 | B grade 3, all-in allowed (added 2026-10-29, back-started at 10-27) |
| Rebound Select 50 Swap | Select 50 + swap a losing, less-deep holding for a new pick (added 2026-10-30, back-started at 10-27) |
| Rebound Select 50 Wide | Select 50 + after a 🔗 group rebound: trailing 5 ATR, up to 40 days (added 2026-10-30, back-started at 10-27) |
| Rebound Select 50 75d | Select 50 + the bounce must close under its 75-day avg (added 2026-10-30, back-started at 10-27) |

- Code `scripts/live_bots.py` (`init <bot> [--day]`, `close`, `premarket`, `selftest`).
  State `data/live/<bot>/state.json` — never reset. Reports `reports/live/latest.md`.
- Windows tasks (registered by the user): premarket 15:05 and close 23:40 Israel time →
  `scripts/live_b_run.cmd`. Phone push (ntfy) deferred by the user.
- Status 2026-10-28 close: Rebound and Dip & Rebound hold the same 10 stocks (+1.4%);
  the three Select bots all hold COHR (33K / 50K / 100K); Original holds 4 + 46 orders waiting.
- Reports flag 🔗 group rebounds on every bot's picks (2+ of the 5 most correlated stocks also rebounded).
- Judge the bots after months / 50+ closed trades, not day by day.

## 5c. Moving-average length (2026-10-30, `scripts/sma_study.py`, `scripts/sma_others.py`)

Depth must stay measured against the 200-day avg (short averages overfit 2019–23 and fail 2024–26).
One mild, consistent effect: the B signal's filter at **close < 75–100-day avg** (instead of 200),
still needing 20% under the 200d avg = skip deep stocks that already climbed back above their
mid-term avg. Select 50: 75d +725% (19–23 +398%, 24–26 +66%), 100d +750% (+440%, +57%) vs +666%
(+386%, +57%); same direction for Select 33, Swap, Wide; no change for Select 100; plain Rebound
worse. 20–40 days: better 2024–26 but much worse 2019–23 (Select 50 20d +493%, 30d +492%).
Found after looking at 2024–26, so a candidate only — live as paper bot "Rebound Select 50 75d".

## 5d. Other markets — out-of-sample test (2026-11-01, `scripts/world_fetch.py`, `scripts/world_study.py`)

Same rules, nothing re-tuned, on stock lists from before the test (TA-125 July 2019, the 110
largest KOSPI 200 of July 2017, DAX/CAC/FTSE 100/AEX/IBEX/FTSE MIB/SMI late 2018), Yahoo prices,
0.11% per side, local index as the market filter. Report: `reports/world_study.md`.

| Market | Stocks | Select 50 | 2019–23 | 2024–26 | Worst drop | Trades | Buy & hold | Plain Rebound avg trade |
|---|---|---|---|---|---|---|---|---|
| US (reference) | 436 | +666% | +386% | +57% | −31% | 414 | +216% | +1.35% |
| Tel Aviv | 101 | +85% | +112% | −13% | −39% | 150 | +224% | −0.69% |
| Seoul | 107 | +26% | +42% | −11% | −24% | 42 | +145% | +0.07% |
| Europe | 240 | +1% | −22% | +31% | −41% | 236 | +165% | +0.37% |
| US mid caps (S&P 400, Dec 2018 list) | 295 | +124% | +180% | −20% | −52% | 465 | +177% | +1.22% |
| S&P 500 2010–18 (Jan 2010 list) | 310 | +7% | −13% (10–14) | +23% (15–18) | −54% | 155 | +198% | −0.19% |

**Why (`scripts/us_gap_study.py` → `reports/us_gap_study.md`, 2026-11-01):**
- The raw rebound signal works in the US in 2019–26 only: average trade +1.35% (S&P 500) and
  +1.22% (mid caps), but −0.19% in 2010–18 and about 0 abroad; strongest 2019–23, ~0 in 2024–25.
- The Select layer (grade 3 + 50% sizing) is fragile: on mid caps, in the same years and with
  the same signal edge, Select 50 loses to buy & hold (Select 100 +15%, worst drop −69%).
- A few trades decide it: on the S&P 500, 10 of 414 trades = 91% of the dollar profit (realistic
  costs); without those 10 stocks Select 50 makes +156% (< buy & hold +216%).
- Not a tech or 2020 effect: without Information Technology +602%, with no buys in 2020 +410%.
- So the +666% = a period when US dip-buying paid + rules chosen on the same data + a few lucky
  big trades. Expect far less live. Any new rule must pass all six data sets in `data/world/`.

**All live bots on the six data sets** (2026-11-01; `reports/world_study.md`, and
`scripts/world_more.py` → `reports/world_more.md` for Dip & Rebound and Wide). Total return:

| Bot | S&P 500 19–26 | Mid caps 19–26 | S&P 500 10–18 | Tel Aviv | Seoul | Europe |
|---|---|---|---|---|---|---|
| Buy & hold | +216% | +177% | +198% | +224% | +145% | +165% |
| Rebound | +248% | +162% | −11% | −32% | +2% | +37% |
| Dip & Rebound | +130% | +104% | +36% | +1% | +69% | +69% |
| Rebound Select (33%) | +496% | **+279%** | −2% | +65% | +21% | +2% |
| Rebound Select 50 | +666% | +124% | +7% | +85% | +26% | +1% |
| Rebound Select 100 | +780% | +15% | −13% | +13% | +34% | −8% |
| Select 50 Swap | +888% | +89% | −17% | +49% | +15% | +0% |
| Select 50 Wide | +806% | +130% | +19% | +46% | +11% | +75% |
| Select 50 75d | +725% | +140% | +1% | +22% | +26% | +12% |
| Original | +77%* | not run | not run | not run | not run | not run |

- Only one cell beats buy & hold outside the design data: Rebound Select 33% on mid caps
  (+279% vs +177%, but −47% worst drop and −1% in 2024–26). Everything else loses.
- The more a bot won on the S&P 500 2019–26 (Swap, Wide, Select 100), the worse it tends to do
  elsewhere = more fitted, not better.
- Dip & Rebound is the steadiest (worst drops −24% to −30% except Tel Aviv −52%) but trails
  buy & hold everywhere, the US included.
- *Original = the app engine, honest fills, no slippage; already below buy & hold on its home
  data. Not run abroad: the engine needs ~0.07 s per stock-day, about 15 hours with 3 workers.
- Checks: Dip & Rebound in the study simulator = the live bot (+199.6%, same 1,288 trades, no
  slippage); Wide reproduces +806%; live_bots selftest still exact for all 9 bots.

**Luck and nervous-market checks** (2026-11-01, `scripts/luck_regime_study.py` →
`reports/luck_regime_study.md`; 200 random runs per bot and market, same exits, sizing, costs):
- Better than random buying only on the S&P 500 2019–26 (Rebound and Select 50 beat 100% of the
  random runs) and, for plain Rebound, US mid caps (94–98%). Elsewhere Select 50 is within luck
  (47–84%; Europe 6%) and plain Rebound is worse than random (0–31%).
- Random buying with our exits makes +30% to +110% (median) and trails buy & hold everywhere:
  the short-trade framework starts with a handicap.
- The one pattern in all six sets: rebound signals pay when the local index is below its 200-day
  avg and lose when it is above (signals traded alone, after costs): US +2.60% vs −0.08%, mid caps
  +4.12% vs +0.55%, 2010–18 +0.02% vs −0.61%, Tel Aviv +2.06% vs −0.82%, Seoul +5.87% vs −0.84%,
  Europe +1.55% vs +0.18%. High volatility (above its 1-year median) is a weaker, mixed split.
  Caveat: those signals cluster in a few sell-offs, so the real sample is small.
- But trading only in nervous markets leaves the cash idle most of the time: no account version
  beats buy & hold on any data set.
- Next idea (not tested): hold the market normally and switch to rebound trades only while the
  index is below its 200-day avg — one fixed rule, to test on all six sets.

**The strategy does not carry over**: it loses to buy & hold everywhere outside the US, and the
plain rebound signal itself has about no edge there. The US result is likely partly US-specific
(big tech/growth rebounds in 2020 and 2022–23) and partly fitted to US data (grade chosen with
hindsight). Two independent simulators agree on every market. Data caveats: Yahoo has no
Sunday sessions for Tel Aviv before 2026; 15/126, 3/110, 32/284 names have no data; 7 names
excluded for broken data (ISRA, RATI, LIN.DE, ATO.PA, DIA.MC, VIV.PA, SPM.MI).

## 5e. Momentum and fund + rebounds (2026-11-03, `scripts/momentum_study.py`, `scripts/momentum_grid.py`)

New direction after 5d: stay invested and use effects known worldwide. S&P 500 2019 list only so far;
the other five data sets are kept untouched for the final test. Simulator reproduces Rebound
(+248%) and Select 50 (+666%) exactly.

| Strategy (textbook settings) | Total | 2019–23 | 2024–26 | Worst drop |
|---|---|---|---|---|
| Index fund (SPY) | +243% | +108% | +65% | −34% |
| 1. Momentum top 20 (12 months skip 1, monthly) | +360% | +114% | +114% | −39% |
| 2a. Fund + Rebound when index < 200d | +278% | +142% | +56% | −32% |
| 2b. Fund + Select 50 when index < 200d | +368% | +159% | +81% | −33% |
| 3a. Momentum + Rebound when index < 200d | +297% | +125% | +77% | −29% |
| 3b. Momentum + Select 50 when index < 200d | +505% | +198% | +103% | −31% |

- Select-based rows carry the US-fitted grade; only rows 1, 2a, 3a are clean.
- Momentum grid (48 settings, `reports/momentum_grid.md`): 41/48 beat SPY in total, 31/48 in both
  halves; median 2024–26 +89% vs SPY +65%. Pick by 2019–23 = top 10, 9 months, no skip, every
  3 months: +256% / +118% (beats 83% of runs on the test). Unlike the rebound grid (5c), the pick
  held up on the test. Fewer stocks (top 10) is better in both halves.
- 3b grid (64 settings, `reports/momentum_grid_3b.md`; grade untouched): 51/64 beat SPY in both
  halves, but only 13/64 beat Select 50 alone in both. Pick by 2019–23 = top 20, 9 months, skip,
  every 3 months, rebounds always, max 50%: +1115% total but 2024–26 only +85% (beats 31% of runs).
  "Always" beats "when nervous" in the US (2024–26 +105% vs +70%), the opposite of the six-market
  luck study, so treat it as US-specific until tested. The grade was fitted on all of 2019–26, so
  no US split is clean for Select rows; the other markets decide.
- **Six-data-set test (`scripts/momentum_world.py`, `reports/momentum_world.md`), versions fixed
  before any non-US result was seen.** Total gain vs buy & hold of all stocks:

| Data set | Buy & hold | 1. Momentum textbook (20 / 12m skip / monthly) | 2. Momentum 10 / 9m / monthly | 3. 3b textbook | 4. 3b US pick |
|---|---|---|---|---|---|
| S&P 500 2019–26 (design) | +216% | +360% | +739% | +500% | +1245% |
| US mid caps 2019–26 | +177% | +485% | +956% | +370% | +1179% |
| S&P 500 2010–18 | +198% | +218% | +313% | +192% | +181% |
| Tel Aviv | +224% | +542% | +888% | +572% | +746% |
| Seoul | +145% | +248% | +216% | +143% | +227% |
| Europe | +165% | +266% | +304% | +88% | +75% |

  - Both momentum versions beat buy & hold on all six sets; first strategy to do so.
  - 3b fails on 2010–18 and Europe (and Seoul for the textbook version): the Select overlay hurts
    outside the US; momentum alone is better than 3b on 4 of the 5 new sets.
  - Checks: no data glitches in the held stocks (big moves are real events). Mid caps lean on
    GameStop Jan 2021 (+1566% in a month); without GME still +370% / +541% vs +175%. Tel Aviv and
    Europe are broad (avg stock-month barely changes without the top 10). Seoul: momentum lost in
    2019–23 (−8% vs +21%) and won only in the 2024–26 rally.
  - Weak spots: deeper worst drops (mid caps −62%, Seoul −56% for version 2); missing names
    (sp400 115/401, sp2010 94/404, Europe 44/284 incl. Wirecard, NMC Health; mostly buyouts).
- **Luck and drop-control checks (`scripts/momentum_checks.py`, `reports/momentum_checks.md`).**
  Fast month-by-month simulator, matches the full one within a few %.
  - Luck: momentum 10 / 9 months beats 100% of 200 random-pick runs on 5 sets, 96% in Seoul;
    the textbook version 98–100%. Not luck.
  - Drop control (fixed textbook rules, none tuned): no rule keeps the profit and cuts the drop.
    Index < 200d → cash: big profit loss (whipsaws), drops barely change; 4/6 and 1/6 sets.
    Positive momentum only: almost the same as plain (rarely binds). Volatility target 20%: smaller
    drops in mid caps (−62% → −44%) and Seoul (−56% → −41%) but much less profit; 4/6 and 3/6.
    Full monthly rebalance: 6/6 for top 10, mid-caps drop −44%, but less profit on 3 sets.
  - Decision (profit first): keep plain momentum; none adopted.
- **Ranking improvements (`scripts/momentum_rank.py`, `reports/momentum_rank.md`; sectors for
  TA / Seoul / Europe fetched once by `scripts/world_sectors.py`).** On top 10 / 9 months, vs plain:
  - Steadier winners (return / volatility): better on 1/6 (Tel Aviv), much worse on the US. No.
  - Near the 1-year high: worse on 6/6 (smaller drops, far less profit). No.
  - Sector cap 3: better on 1/6 (2010–18), Seoul halved (+115% vs +217%). No.
  - Blend 9 + 12 months: better on 4/6 (US +796%, mid caps +1145%, Tel Aviv +992%, Seoul +393%),
    worse on 2010–18 (+245% vs +305%) and Europe (+280% vs +305%); beats buy & hold 6/6. On the
    textbook version only 2/6 better. Promising but not a clear win.
  - Decision: plain top 10 / 9 months stays the main version; Blend is the only candidate left.
- **User ideas (`scripts/momentum_more.py`, `reports/momentum_more.md`), top 10 / monthly:**
  - 3-month gain: beats 9 months only on 2010–18 (+339% vs +305%); Seoul collapses (+26%). 9 months
    stays best of 3 / 6 / 9 / 12 on 5 of 6 sets. Not adopted.
  - Bigger stakes for higher ranks (10, 9 … 1 parts, reset monthly): beats equal stakes under the
    same monthly reset on 6/6, but plain (stayers kept) on only 4/6, and 3/6 once GameStop is removed
    from mid caps (+507% vs plain +542%). Stakes in proportion to the gain: worse than by rank.
    Not adopted.
  - Stayers kept, newcomers split the cash by rank (user idea): on top 10 / 9 months beats plain
    on 5/6 (US +832%, 2010–18 +379%, Tel Aviv +973%, Seoul +301%, Europe +358%), loses mid caps
    (+725% vs +958%; +446% vs +542% without GME). But on three neighbouring settings (20/12m skip,
    10/12m, 20/9m) it beats plain on only 3, 3 and 4 of 6, so the 5/6 is partly the setting.
    Promising, not robust: candidate for a second paper bot, not the main version.
  - Fewer stocks (9 months, stayers kept): top 7 beats top 10 on 4/6 (US +883%, 2010–18 +380%,
    Tel Aviv +956%, Seoul +372%; loses mid caps +820% vs +958% and Europe +284% vs +305%) with about
    the same drops; on 12 months top 7 beats top 10 on 4/6 and ties 2. Top 5 / top 3: more profit on
    some sets but drops of −51% to −81% and erratic (top 3 Seoul 12m +38%). Top 7 = the one change
    that holds on both look-backs.
  - Number of stocks set by a bar (3–20, even split): gain ≥ 30 / 50 / 100% beats top 10 on only
    1–3/6. Gain ≥ 50 / 75 / 90% of the leader's: usually ends up with ~3 stocks, so it behaves like
    top 3 (wins abroad, loses the US, drops −51% to −61%). Mid-cap +2000–5800% figures are GameStop
    (lead 75%: +683% without it). Not adopted.
- **Middle gainers instead of the top (user idea, 2026-11-04, `scripts/momentum_band.py`,
  `reports/momentum_band.md`):** "a +441% stock may have little room left; buy +50–100% instead".
  - Gain brackets (next-month return minus the average stock, no rules): the higher the 9-month
    gain, the better the next month on average, on 5 of 6 sets (US: +50–100% → +0.3 pt/month,
    +100–200% → +0.9, +300% or more → +6.5). Seoul is the exception (its +300% group: median −10.7).
    The top brackets are small samples (tens of stock-months), so the means are noisy.
  - Cap (top 10 under +100/150/200/300%, sold above): worse than plain on 4–5 of 6; only Seoul gains.
  - Band (top 10 inside +50–100%, +50–150%, +30–80%, +100–200%): wins 2–4 of 6, loses mid caps and
    2010–18, often holds few stocks (0–10).
  - Skipping the top ranks (ranks 6–15, 11–20, 21–30, 41–50): worse than ranks 1–10 on 6/6 each time.
  - "Buy +50–100%, keep winners above it" looked like a 6/6 win (US +868%, mid caps +1803%), but it
    was concentration: with few stocks in the band, all the cash went into 1–2 newcomers (largest
    stock 100% of the account at some point on every set; mid-cap drop −85%). With each buy capped at
    10% of the account it loses to plain on 6/6 (US +545%), and so do the nearby bands (+30/40/60%
    floor, +80/120/150% ceiling) with the cap. The same cap leaves plain momentum unchanged (US +724%).
  - Decision: keep buying the very top gainers. Not adopted. Lesson: check the largest position
    before trusting a version that holds fewer stocks.
- **After tax and with the missing companies (2026-11-04, `scripts/momentum_costs.py`,
  `reports/momentum_costs.md`), Momentum 10 and 7 (the live bots):**
  - Israeli tax (25% on yearly net gains, losses carried forward; dividends net of 25%), everything
    sold at the end: Momentum 10 +465 / +599 / +208 / +563 / +148 / +204% vs buy & hold +159 / +131 /
    +145 / +163 / +105 / +118% (US, mid caps, 2010–18, Tel Aviv, Seoul, Europe). Still 6/6; the lead
    shrinks by about 40% (US per year after tax: 24.9% vs 13.0%). Momentum 7 also 6/6.
  - Missing companies: 69 / 115 / 190 / 25 / 3 / 44 names (no data or dropped by the list source),
    mostly bought out; known failures 2 / 10 / 5 / 1 / 0 / 4 (SVB, First Republic; 2020 energy
    bankruptcies; Kodak, Sears; Wirecard, NMC, Credit Suisse ...). Top-10 stocks fall 30%+ in a
    month 1.9x as often as the average stock, so a holding is assumed 2x as likely to be hit.
    - Known failures at random: almost no change (medians the same, unlucky 10% −10 to −15%).
    - Every missing name went to zero (very pessimistic): after tax still ahead of buy & hold
      under the same assumption on 6/6, but 2010–18 is a near tie (+65% vs +63%).
    - Worst case, every known failure a full momentum holding: after tax Momentum 10 still ahead on
      5/6 (loses 2010–18, +102% vs +144%); Momentum 7 on only 3/6 (bigger stakes).
  - Decision: the edge survives tax and the missing names; top 10 is the safer of the two.
    Trading inside a tax-deferred account would avoid most of the yearly tax drag.
- **Low volatility (2026-11-05, `scripts/lowvol_study.py`, `reports/lowvol_study.md`), textbook
  settings (lowest 1-year daily volatility, monthly, stayers kept):**
  - Alone (calmest 20 / 30 / 50): beats buy & hold on only 1–2 of 6 (wins 2010–18 and Seoul):
    US +112% vs +216%. Smaller drops in the US sets (2010–18 −10% vs −21%), not abroad. Not adopted.
  - Momentum 10 among the calmer half: 3/6, far below plain momentum (US +100%). Not adopted.
  - 50/50 Momentum 10 + Low vol 30, rebalanced yearly: beats buy & hold 6/6 (US +342%, mid caps
    +419%, 2010–18 +266%, Tel Aviv +470%, Seoul +200%, Europe +212%) with smaller drops than
    momentum (mid caps −47% vs −62%, Seoul −41% vs −56%, 2010–18 −18% vs −32%), but about half the
    profit. Never rebalanced: a bit more profit, same drops.
  - Control, 50/50 Momentum 10 + buy & hold: more profit than the low-vol mix on 4/6 (US +433%),
    deeper drops on 4/6 (2010–18 −26%, Seoul −49%). So low vol is a slightly calmer partner than
    the index, not a better one. Decision: Momentum 10 alone stays (profit first); a mix is the
    option if smaller drops are ever wanted.
- **Exits: stops, targets, looser selling (2026-11-05, user ideas, `scripts/momentum_exits.py`,
  `reports/momentum_exits.md`; a daily simulator that reproduces the monthly one exactly):**
  - How plain Momentum 10 sells (US backtest, 350 sales): half are sold after ~1 month at a small
    loss (avg −2.7%); stocks held 7+ months average +50% (Nvidia Apr 2023 – Jan 2025 +394%).
    Median sale ~0%, 50% winners: small cut losers, large winners.
  - Stop-loss 10–30% below the buy price: beats plain on at most 1/6; tight stops much worse.
  - Trailing stop 10–30% below the peak since the buy: 20–30% keep 6/6 vs buy & hold and cut drops
    (mid caps −62% → −32/−37%, Tel Aviv −40% → −32%, Seoul −56% → −46%) but cost profit on 4–5/6
    (trail 25%: US +699% vs +739%, 2010–18 +256% vs +305%). The best 'calmer' option found so far,
    better than the 50/50 low-vol mix. 10–15% trails: far worse.
  - Profit targets +30/+50/+100% (buy back at a later re-pick): worse on 5/6, before and after tax.
  - Never selling for rank, only a 25/35% trailing stop (hold Nvidia-like winners): worse 6/6.
  - Keep a holding while it stays in the top 15/20/25/30/40/50 (buy only from the top 10): better
    than plain on 1–5/6 (top 15: 5/6, top 20: 4/6); consistently better on mid caps, 2010–18 and
    Europe, but consistently worse on the S&P 500 2019–26 (+465% to +604% vs +739%, and worse in
    2024–26). Not concentration (largest stock 16–28% on average). Half the sales (27 vs 45 a year),
    so less tax. Same picture on top 7 (kept in top 10: US +1131%, but loses Tel Aviv and Seoul).
    Candidate for a third paper bot, not a replacement: it loses on the market the bots trade.
- **Typical swings as sell points (2026-11-05, user idea, `scripts/momentum_swings.py`,
  `reports/momentum_swings.md`):** every plain Momentum 10 holding (2,003 over six sets) from buy to
  sale: max rise average +24% (median +7%), max drop average −9% (median −6%); result at the sale
  average +8%, median ~0%. The average rise is pulled up by a few big winners; only 20% of holdings
  ever reach +24%. Using those numbers as target / stop (sell at the next open, buy back at a later
  re-pick): much worse on 6/6 (US +261% vs +739%, medians +91%); target only or stop only also lose
  6/6; cash reused at once still loses 5/6. Values from the first half only: worse in the second half
  on 6/6. Reason: momentum's profit comes from the few holdings that keep rising; a target cuts them,
  a −8% stop sells the normal wobble. Ruled out.
  - Buy-back check: Nvidia Apr 2023 – Jan 2025 is +394% held once; with target +24% / stop −8% it
    is 11 trades and +160% (bought back at the next re-pick) or 17 trades and +313% (bought back at
    once). Lost to the weeks out of the stock, stop-outs on dips then buying back higher (Aug 2024),
    and costs. After reaching +24% a stock does about as well as the average stock next month
    (−1.5% to +4% across the sets), so there is no reliable pullback to buy back cheaper.
- **Faster momentum (2026-11-08, user idea, `scripts/momentum_speed.py`, `reports/momentum_speed.md`):**
  look-back 1/2/3/6/9 months x re-pick weekly / every 2 weeks / monthly (top 10, stayers kept).
  The user's 2 months / weekly: below buy & hold on 6/6 (US +175% vs +216%; plain +739%), ~200
  sales a year. Shorter look-backs and more frequent re-picks are each worse, almost everywhere:
  1-month look-backs lose money on several sets (short-term reversal). Only 9 months every 2 weeks
  comes close (6/6 vs buy & hold, beats plain on 2010–18 and Seoul, but US +604% vs +739%, and 50%
  more sales). The live 9 months / monthly stays.
- **Whipsaw: sold, then bought back soon after (2026-11-08, user saw it on AMD, `scripts/momentum_whipsaw.py`,
  `reports/momentum_whipsaw.md`):** in plain Momentum 10, 23–39% of sales are bought back within 3
  months, on average +9% to +19% above the sale price (~40% of them were first sold at a loss).
  - Keep longer: rank buffer 15/20 (5/6, 4/6, lose the US, as before); two strikes 2/6; two strikes
    with a hard floor at rank 20/30: 4/6, lose the US; held at least 2 months: 5/6 (US +844%,
    Tel Aviv worse), held at least 3 months 2/6.
  - Buy carefully: newcomer in the top 10 two month-ends in a row 1/6; newcomers only from the top 5
    5/6 but much deeper drops (mid caps −76%) and largest stock 28–40%: concentration, not adopted.
  - Smoother score (9-month gain averaged over 2/3 month-ends): 4/6, 3/6, lose the US.
  - **No buy-back for 3 months after a sale** (buy the next-ranked stock instead): beats plain 5/6
    (US +1208% vs +739%, mid caps +1516%, 2010–18 +464%; Tel Aviv +875% vs +890%), after tax 5/6,
    drops the same or smaller. Neighbours: 2 months 4/6, 4 months 5/6, 6 months 3/6, 12 months 3/6.
    Warnings: on Momentum 7 it wins only 2/6; largest stock rises (US average 23% vs 16%, worst
    month 44% vs 27%); found after looking at US trades. Plausible reason: a quick return to the top
    10 comes from a sharp 1–3 month jump, and 1-month jumps tend to reverse (see faster momentum).
    Status: best candidate, not proven.
- **Keep until the trend breaks (2026-11-08, user idea, `scripts/momentum_keep.py`, `reports/momentum_keep.md`):**
  a holding out of the top 10 is sold only if also under its 50/100/200-day average, 3/6-month gain
  below 0, or 15/25% under its 1-year high; with and without a floor at rank 50; Momentum 10 and 7.
  Whipsaw buy-backs fall to 0–4 a year, but no version beats plain on more than 4/6, and every one
  loses the S&P 500 2019–26 (best: 6-month gain below 0, +864%, but 1/6). Direct check: at a re-pick,
  the stocks sold and the newcomers do about the same next month (US +1.2% vs +2.0%, mid caps +2.8% vs
  +2.6%, others within 1 point). The sold-then-bought-back ones did +5% to +12%, but that group is only
  known afterwards. So selling a stock that slipped is neither a clear mistake nor a clear win; the
  monthly rank exit stays.
- **Momentum + rebound in one bot (2026-11-11, user idea, `scripts/momentum_rebound.py`, `reports/momentum_rebound.md`;
  `rb=` option of `momentum_exits.sim`):** a 'bounce' = the Rebound bot's day pattern (opens 2%+ above
  the prior close, closes above its open); also 'from a dip' (10%+ under the 3-month high) and 'under
  the 200-day average' (the Rebound signal itself). Vs plain Momentum 10:
  - A. At the re-pick, a former holding (sold in the last 3/6 months) that bounced in the last month
    gets a free slot before the usual newcomers: 2–3 of 6. Wins the US (+964% vs +739%) and Tel Aviv,
    loses mid caps (+625% vs +958%), 2010–18, Seoul, Europe. On Momentum 7: 1/6.
  - B. Bought back mid-month at the next open after the bounce, paid for by the weakest holding: 1–3
    of 6, 10–25% more sales. On Momentum 7: 1/6.
  - C. A holding out of the top 10 is not sold if it bounced in the last month and still ranks in the
    top 30: 4/6 (mid caps +1152%, 2010–18 +379%, Tel Aviv +905%, Seoul +228%; loses the US +712% and
    Europe +290% vs +305%), after tax 4/6, 20–30% fewer sales, same concentration. On Momentum 7 5/6
    (Seoul +186% vs +372%). But in the second half of each data set it loses to plain on 5/6. Other
    versions (2 weeks, dip, any rank) 3–4/6. Best of the family; same class as the rank buffer.
  - D. Any top-15/20/30 stock that bounced gets a free slot first: 1–2 of 6.
  - Direct check (next 21 days minus the average stock): a former holding after its first bounce
    −0.9% to +1.9% (US −0.9%), vs +0.7% to −0.3% on any day; medians mixed, 135–210 cases per set.
    Top-30 stocks after a bounce: +0.1% to +2.1% vs +0.1% to +0.9% on any day, medians about 0.
    So the bounce adds little; the US gain of A is not backed by the direct check (a few trades).
  - Decision: none adopted; plain Momentum 10 stays. C is a candidate of the 'keep longer' kind only.
- **Sell in steps, buy back on return (2026-11-11, user idea, `scripts/momentum_fade.py`, `reports/momentum_fade.md`;
  `fade=` option of `momentum_exits.sim`, 1 step reproduces plain exactly):** a holding out of the top 10
  sells 1/2, 1/3 or 1/4 of its shares at each re-pick (or all of it below rank 20–50); the cash goes to
  the newcomers; back in the top 10 it buys the sold shares back.
  - With the buy-back (the user's version): 1–3 of 6, loses the S&P 500 2019–26 every time (2 steps,
    all sold below rank 30: +728% vs +739%; 3 steps +561%). Momentum 7: 4–5 of 6 but loses the US
    every time (+529% to +743% vs +883%).
  - Without the buy-back (only a slower exit), all sold below rank 20/30: **4 of 6 on every nearby
    setting** (2/3/4 steps, floor 20/30, step by rank): e.g. 3 steps / floor 30 US +823%, mid caps
    +1417%, 2010–18 +478%, Seoul +490%; always loses Tel Aviv (+619–813% vs +890%) and Europe (+203–270%
    vs +305%), in both halves. After tax 4/6. Floor 40/50: 3/6. Momentum 7: 5/6 but loses the US.
  - Costs: 60–90 sales a year vs 45; the largest stock rises (US worst month 44–46% vs 27%).
  - Buying back is the harmful part (US 3 steps / floor 30: +662% with, +823% without), the same
    lesson as 'no buy-back for 3 months' (whipsaw study). Status: candidate, not adopted.
- **How many stocks: a grade instead of a fixed top 10 (2026-11-12, user idea, `scripts/momentum_count.py`,
  `reports/momentum_count.md`; new bar kinds 'grade' and 'z' in `momentum_checks.fast`):** hold every stock
  with a high grade (3 or 5 to 20 stocks), equal split reset monthly or stayers kept. Fixed top 3/5/7
  was already tested (2026-11-04): more profit on 4–5/6 but drops −50% to −81% for top 3/5.
  - Grade 0–100 (0 = median stock's gain, 100 = the leader's) ≥ 70/80/90: the leader is usually far
    ahead, so it holds the minimum almost every month (3.0–4.1 stocks on average). It behaves like top 3
    or top 5 with equal stakes: wins 4–5/6 but loses the US (min 3: +344% to +527% vs +739%, drop −56%;
    min 5: +782% to +856%, drop −47%). Mid-cap +1600–3300% is mostly GameStop at a 20–33% stake.
  - z-score (gain vs the average stock, in standard deviations) ≥ 1.5/2/2.5/3: really changes the count
    (US z ≥ 2: 6–20, average 13). Loose bars (z ≥ 1.5/2, more stocks) lose the US badly (+366–457%);
    strict bars (z ≥ 3, 4–6 stocks) win 4–5/6 with deeper drops (US +827%, −56%).
  - So the count itself adds nothing beyond 'fewer stocks = more profit on some sets, deeper drops'.
    Top 7 stays the balanced option; Momentum 10 / 7 unchanged.

- **Noise band from re-pick timing (2026-11-12, `scripts/momentum_timing.py`, `reports/momentum_timing.md`):**
  the live rules re-picked 0/3/5/8/10/13/15 trading days after each month's end.
  - Plain Momentum 10, lowest to highest: US +426% to +739% (median +561%; the live last-close timing is
    the best of the 7), mid caps +665% to +1135%, 2010–18 +305% to +440%, Tel Aviv +762% to +965%, Seoul
    +132% to +314%, Europe +201% to +312%. Momentum 7: US +495% to +1023% (median +770%). Still above buy
    & hold at every timing on every set. Realistic US expectation: the median, not +739%.
  - So one-timing differences of 100–300 points are noise. Every earlier 'win' needs re-checking this way.
  - Candidates vs plain at the same timing (win = 5+ of 7 timings): no buy-back for 3 months 2/6 (US median
    +483% vs +561%; its +1208% was the luckiest timing); sell in thirds / below rank 30 / no buy-back 1/6;
    both 1/6. On Momentum 7: 0/6, 3/6, 3/6, all lose the US. **None adopted; the 'do not rush back' lead
    was timing luck.**
  - Momentum 7 has a higher median than Momentum 10 on 5/6 (not Seoul), with deeper drops.
  - Idea from this: split the account into parts re-picked on different weeks to cut timing luck.


  - 2026-11-14 three markets (scripts/momentum_mix.py, reports/momentum_mix.md, user idea), 7 timings, 2019-26,
    Tel Aviv in shekels as if hedged: top 20 each of S&P 500 + mid caps + Tel Aviv (60 stocks, thirds) median
    +459% (reset monthly +529%) vs Momentum 10 S&P 500 +561%: top 20 dilutes in every market (S&P 500 alone
    +328%). **Top 10 each (30 stocks): +717% left alone, +1022% reset monthly, beats M10 at 7 of 7 timings,
    worst drop -39% to -40% (M10 -36%).** M7 S&P 500 alone +770%. Gain is from spreading over markets, not
    from more stocks. Not live; caveats: shekel/dollar effect, Tel Aviv access and costs, reset costs
    uncounted, only one test period (2019-26).

    Checks (same day): reset cost counted (0.12%/0.11% per side on the amount moved): monthly +1011%, every
    3 months +871%, yearly +825%, left alone +717%. Tel Aviv in dollars (data/world/fx_usdils.csv; shekel 3.56 ->
    3.19): monthly +1070%, left alone +768%. All beat M10 at 7 of 7 timings. Top 10 Tel Aviv alone: +868%
    (shekels) / +1022% (dollars), drop -41% / -47%. **User approved a live paper bot 'Momentum 3 Markets'
    (top 10 each, thirds reset monthly); live from 2026-11-15 (scripts/live_mix.py, first buys Nov 16 opens; selftest +1144% vs study +1208%, gap = dividends wait for the monthly reset). Tel Aviv list = 125 largest by market value (Yahoo screener; the Wikipedia TA-125 table is stale); Yahoo agorot/shekel unit switches repaired; Tel Aviv part kept in shekels at the fixed start rate (user's choice).**
- **Luck tests (2026-11-15, `scripts/luck_tests.py`, `reports/luck_tests.md`):** (1) vs 1,000 random pickers with the same rules/costs: Momentum 10 beats 98-100% of them on 6/6 sets (held-random version: 87-100%; weakest Seoul), the mix beats 100%. (2) Without the top winners it leans on few stocks: S&P 500 +561% -> +237% without 3 (MU, WDC, NVDA) and +126% without 10 (< buy & hold +182%); mid caps +958% -> +199% (still > +162%); Tel Aviv +306% vs +153% even without 10; Seoul/Europe/2010-18 fall to or below buy & hold without 3. Mix +1011% -> +390% (-3 each) / +197% (-10 each). (3) Rolling starts: mix beats the 3 index funds in 94% of 2-year and 99% of 3-year starts, no 3-year start lost money; S&P 500 68%/74%; Seoul/Europe ~56-66%. (4) Risk: S&P 500 momentum = about a 1.85x borrowed index on return per swing (Sharpe 0.95 vs 0.93; alpha +11%/yr, t 1.1); mid caps and 2010-18 similar. Real extra edge only in Tel Aviv (Sharpe 1.50 vs 0.94, t 3.2) and Europe (t 2.0); mix Sharpe 1.17 vs 0.94 (t 1.7) - the gain from spreading over markets. Verdict: not luck vs random picking, but in the US most of the edge = more risk + a few big winners; expect lower than the backtest. Also checked: Tel Aviv study list is the July 2019 list (no hindsight).
## 5f. Intraday (5-minute bars, Alpaca, 2020 - Nov 2026; started 2026-11-17)

- Data: `scripts/intraday_fetch.py` -> `data/intraday_5m/<TK>.parquet` (regular hours, split-adjusted; today's + 2019 S&P 500 lists, SPY, QQQ). Keys in ~/.alpaca.json (never print).
- Round 1 (`scripts/intraday_play.py`, SPY/QQQ/AAPL/NVDA): open->close, ORB 15/30, gap go/fade, intraday momentum (Gao 2018), VWAP pullback. Edge before costs 0.02-0.1% a trade; at 0.10% per side every idea loses 60-98%; even at 0.02% nothing comes near buy & hold. 'Gap and go' won 2020-23 on 4/4 and lost 2024-26 on 4/4.
- Round 2 (`scripts/intraday_play2.py`, fewer/bigger trades, moves in ATR units, 0.10% per side): dip buys (12:00/14:00/close, exit close/next open/next close), afternoon run, ORB on loud-volume days, prior-high breakout, overnight pullback. Nothing positive in both halves on more than 1 of 4 stocks; the only winners are on NVDA (its trend). Big liquid names look efficient intraday at this cost.

- 'Stocks in play' ORB (`scripts/intraday_inplay.py`, after Zarattini/Barbon/Aziz 2024; 634 names, top 5/10/20 by first-5-min relative volume, stop 10% ATR): +619% at 0.02% cost ONLY if the stop is assumed not hit inside the entry bar; with the worst-case order -95%. Wider stops (25/50/100% ATR) remove that doubt and lose in both orders at 0.04%+ per side, at 0.10% -75% to -99%. A 5-min test cannot judge a tight-stop strategy; ruled out at our costs. User's next direction: option B (swing 2-10 days, 5-min bars for entry timing).

- Swing 2-20 days (`scripts/swing_study.py`, `reports/swing_study.md`, 2019 S&P 500 list, daily bars from the 5-min data, Nov 2020 - Nov 2026, 10 slots x 10%, 0.10% per side): **1. Momentum dip** (top 20 by 9-month gain, limit buy at prior close - 0.5 ATR, sell at first close above the 5-day avg, max 10 days): +267%, drop -27%, learn +97% / test +86%, 3,610 trades, 67% winners, avg +0.41%, ~3 days held; all 6 settings beat SPY (+124%, -25%). Plain momentum top 10 monthly on the same list/period: +243%, drop -40% (learn +66% / test +106%). 2. RSI(2) reversion +54-68% (below SPY); 3. quiet breakout +59%; 4. gap & go +12%. Next: refine idea 1, random-entry check, and test it on the 6 daily data sets (it needs only daily bars).
- Momentum dip round 2 (`scripts/swing_refine.py`, `reports/swing_refine.md`, 2026-11-18): single changes that helped: 6-month look-back (+698%, test +185%), dip 0.3 ATR (+682%), top 50 (+703%), 5 slots (+764%); hurt: fixed-5-day or trailing exits, SPY-200 filter, idle cash in SPY (switching costs), 20 slots. All 16 combos of {top 20/50, 9m/6m, dip 0.5/0.3, 10/5 slots} beat the base; best = top 50, 6m, dip 0.3, 5 slots: +2380%, drop -27%, learn +532% / test +292%. **Fill caveat:** requiring the low to go 0.3% through the limit cuts the base to +39% and the best to +1453% -> results lean on 'touch = fill' near the day's low. Next: 5-minute fill simulation (orders in time order, trade-through), then random-entry and other-markets checks.
- Momentum dip on 6 markets (`scripts/swing_world.py`, `reports/swing_world.md`; `swing_world 0.003` -> `swing_world_through0.003.md`): touch = fill gives absurd results (best version +41-120% a year in every market, S&P 400 +110%/yr), and the same US stocks on Yahoo daily bars give nearly double the 5-min-derived result (base +42%/yr vs +24%) -> the edge sits in the day's low, i.e. in fill assumptions. With 0.3% trade-through: best version +55% us, +41% ta, +23% kospi, +9% europe, +52% sp400, +30% sp2010 a year vs Momentum 10 +21/+33/+13/+12/+33/+15%. Not trusted until a 5-minute fill replay.
- **Momentum dip is DEAD (2026-11-18, `scripts/swing_replay.py`, `reports/swing_replay.md`).** The daily sims in swing_study / swing_refine / swing_world had a timing error: sales at the close freed slots and cash that were then used for buys at that same day's intraday dip, incl. re-buying the stock just sold (it closed strong, so its dip rebounded). Blocking only the same-day re-buy: base +263% -> +110%, best +2380% -> +885%; with slots limited to those free at the open (the honest rule) the daily test gives base +11%, best +188%. 5-minute replay (orders filled in time order, 1 cent through): base -26%, top 50/6m/0.3/10 slots +51%, best +33% (+4.9%/yr) vs SPY +124%, Momentum 10 +209%. Ideas 2-4 bought at the close, so they were not affected. Lesson: in any sim, an intraday entry may only use slots/cash available at the open.
- **Honest test bench** (`scripts/swing_lab.py`, `reports/swing_lab.md`, 2026-11-18): trades only at the open/close, close decisions on the 15:50 price (cache `.cache/daily_from_5m_v2.parquet` adds c50/h50/l50), buys only with cash/slots available then, built-in random-stock check (20 runs). 6 ideas, 2019 list, Nov 2020 - Nov 2026, 0.10%/side: A momentum close dip (top 50 by 6m, down 1 ATR at 15:50 -> buy at close, exit above 5-day avg / 10 days) +122%, drop -20%, Sharpe 0.85, beats 100% of random (median +25%); B overnight momentum -53 to -75% (costs); C turn of month +2-6%; D 52-week-high breakout +11-41% (beats 95% random); E weekly losers +68-82% and F IBS +36-57% = no better than random stocks (+54/+60%) i.e. just market exposure; IBS on SPY/QQQ alone +24%. All below SPY +124%.
- Momentum close dip on 6 markets (`scripts/swing_lab_world.py`, `reports/swing_lab_world.md`): beats random stocks nearly everywhere, but random dip-buying itself loses, and the idea loses to equal-weight buy & hold in 5 of 6 markets and to Momentum 10 in all 6 (US +15%/yr vs mom 21%; TA +6 vs 33; Seoul -6; Europe -6; S&P 400 +5 vs 33; 2010-18 +5 vs 15). Ruled out at 0.10%/side.
- Book strategies (`scripts/swing_books.py`, `reports/swing_books.md`, 2026-11-18; target 2x SPY = +248%): Connors Double 7s SPY/QQQ +35/+39% (3x synthetic +135/+114%), stocks +129% (random +64%); Connors RSI(2) SPY/QQQ +14-31% (3x up to +154%, drop -23%, Sharpe 1.02); Williams volatility breakout -43 to -83% (5-min fills); Chan buy-on-gap ~0% (few trades); Clenow Stocks on the Move +66% (drop -14%); Raschke Holy Grail +71%. None reaches the target; only 3x buy & hold does (SPY +342% but drop -65%, QQQ +277%/-82%).
- Boost ideas (`scripts/swing_boost.py` / `reports/swing_boost.md`; other markets `scripts/swing_boost_world.py` / `reports/swing_boost_world.md`, 2026-11-18): US 2020-26: SPY 1x + 3x while RSI(2) +255% (drop -31%, Sharpe 1.04, boost 12% of days) and Momentum 10 x1.5 / x2 on margin while SPY RSI(2) or Double 7s +394% / +636% (drops -50/-57%) reach 2x SPY; buying new momentum picks on a dip hurts (+135-176% vs +209%). **Other markets: index boost fails** (SPY 2010-18 +105% vs B&H +128%; TA-125, Europe worse; Seoul/S&P 400 better) -> not robust. Momentum boost vs plain 'always 1.5x': about the same return in the US (2010-18 +421% vs +424%, S&P 400 +1370% vs +1375%) with smaller drops, worse in TA/Seoul/Europe. Conclusion: the short-term signal adds little; reaching 2x the index = momentum + leverage.
- User 2026-11-18: no leverage. Round 2 (`scripts/swing_lab2.py`, `reports/swing_lab2.md`): sector-adjusted weekly reversal beats 100% of random (+51% vs +11%) but weekly turnover cost kills it; high-volume premium, sector momentum, earnings-gap drift, SPY calendar (pre-Fed, pre-holiday, turn of month) no edge at 0.10%.
- **Cost rerun at 0.03% per side** (`SWING_COST=0.0003`, reports `*_cost0.03.md`; MOC/MOO orders fill at the auction price, Alpaca has no commission, so ~0.01-0.03% is realistic): momentum close dip (5-min data, 15:50) dip 0.5 ATR +224% (drop -19%, Sharpe 1.05), dip 1.0 +194% (-18%, 1.11), random +79%; Double 7s stocks +163% (Sharpe 1.10); sector reversal +125%; Holy Grail +104%. vs SPY +124%, Momentum 10 +209% (-42%). Six markets at 0.03%, dip 0.5: US 2019 (Yahoo) +525% vs mom +392%; **US 2010-18 +289% vs B&H +160%, mom +285%**; TA +209% vs +192%; fails S&P 400 (+124% vs +142%), Seoul, Europe. -> Promising for US large caps only if real costs are ~0.03%; at 0.10% it fails. Next: measure real MOC costs on Alpaca paper.
- 2026-11-18: built `scripts/alpaca_dip_bot.py` (Alpaca paper account, MOC orders at 15:45 NY decision, current S&P 500 list, 10 slots, no margin); logs fills vs official close in `data/live/alpaca_dip/fills.csv`, report `reports/live/alpaca_dip.md`. Decision function matched swing_lab signals on 20 sample days. Note: the 5-min daily panel drops half days (n >= 60 bars), so the backtest skips ~14 days after each half day (ATR NaN) - slightly conservative.
- 2026-11-22: Alpaca PAPER does not simulate the closing auction (17/19 MOC orders expired, 2 part-filled) -> the bot now sends market orders at 15:56 NY; measured cost = upper bound for real MOC.
- Noise-boundary intraday momentum (`scripts/intraday_noise.py`, `reports/intraday_noise.md`, 2026-11-23; Zarattini/Aziz/Barbon 2024, 1x no leverage, next-bar-open fills, Nov 2020 - Nov 2026): SPY long+short +16% at 0.01%/side (test 2024-26 -8%), +33% at 0.005%; QQQ long+short +64% (drop -10%, learn +35% / test +22%, ~0 correlation with QQQ) at 0.01%, -4% at 0.03%. vs buy & hold SPY +124% / QQQ +145%. Edge ~0.02-0.04% a trade: real but small and fading on SPY; only useful as an uncorrelated add-on, not as a main strategy.
- **Combining short-term ideas** (`scripts/swing_combo.py`, `reports/swing_combo.md`, 2026-11-23; dip, Double 7s, Holy Grail, sector reversal; priority = best learn-years avg trade: d7 > grail > dip > rev). At 0.03%/side: alone dip +224% / d7 +163% / grail +104% / rev +34% (slot version); split money 4 ways +130%; shared 10 slots +181%, agreement-first +206%; all-in 1 slot +322% but drop -50% (luck: learn +34%, test +215%); 5 slots +287% (drop -22%); **shared 20 slots of 5% +253%, drop -19%, learn +97% / test +80%, 94% invested**; at 0.10%: 20 slots +156% (drop -21%) vs SPY +124%, dip alone +110%. Random-stock check (10 runs, same signal counts): 20-slot combo beats 100% (0.03%: random median +97%, best +140%; 0.10%: +25% / +33%). Gain comes from fewer idle days (dip alone 79% invested).
- **Combination on 6 markets** (`scripts/swing_combo_world.py`, `reports/swing_combo_world.md`; daily data, decision on the final close = optimistic, priority fixed from US): the 5-min winner (20 slots of 5%) does NOT hold: at 0.03% US 2019 +163% (vs dip alone +525%), 2010-18 +176% (B&H +160%), Europe +51% (B&H +95%, loses to random). 'Agreement first, 10 slots' is the most consistent: US +507%, TA +740%, S&P 400 +351%, 2010-18 +220% (all > equal-weight B&H; 2010-18 loses at 0.10%), fails Seoul/Europe - but picked after seeing these results (hindsight). Monthly Momentum 10 beats every combo in 5 of 6 markets (only US 2019 lower: +392%). Verdict: short-term combos add little over long-term momentum; best short-term candidate = agreement-first, US/TA only, needs a forward test.

## 7. Open ideas / next steps

- Watch the live bots; compare Select 50 vs Select 100 vs the backtest per trade.
- Fill the data gaps: the 60 missing 2019 members (delisted prices from another source).
- Possible extra paper bot: "Rebound Fair" (train-only grade) as an honest benchmark.
- Bigger universe (S&P 400 mid caps) for more B signals; sector cap.
- Rerun with a yearly tax rate once the user's tax situation is known.
- Phone view of the daily report (user: "add phone view later").

## 8. How to rerun

```
PYTHONUTF8=1 PYTHONPATH=. .venv/Scripts/python -m scripts.results_store        # saved backtests (only missing ones)
PYTHONUTF8=1 PYTHONPATH=. .venv/Scripts/python -m scripts.verify_independent --exclude BBT,IR,AIV --slip_bps 10
PYTHONUTF8=1 PYTHONPATH=. .venv/Scripts/python -m scripts.live_bots selftest
```
Studies: `grade_study`, `brake_study`, `sizing_study` (each `--report` rebuilds from saved
results; use 2–4 workers — 12 ran out of memory). Never re-download data: prices are in
`data/history_sp2019/`, dividends in `data/dividends_sp2019/`.
