# Azalyst Alpha X

**A pure-Python quantitative research and paper-watch system run in JupyterLab.** Alpha X validates retail trading rules across `M15`, `H1`, `H4`, and `D1` with zero-lookahead fills, `2×` cost stress, MT5 Parquet caching, bar-by-bar shared-account prop-firm simulations, and dark Plotly WebGL notebooks ([01_explore.ipynb](quant_lab/01_explore.ipynb)). It also includes the legacy read-only M15 Discord scanner for 41 instruments. Everything is for research and manual review — no Pine Script, no order placement, and no auto-trading.

[JupyterLab & quant system](#jupyterlab--unified-quant-system) · [Quick start](#quick-start) · [Retail quant engine](#retail-quant-engine-and-causal-sweep) · [Signal walkthrough](#how-a-watch-works) · [Source library](#source-library) · [QA report](qa_report.md)

| Discord coverage | Discord runtime | Research library |
| --- | --- | --- |
| 28 FX pairs, 2 metals, 2 energies, 7 indices, 2 crypto pairs | 1 setup, 10 reviewed components, 4 timeframes | 574 records from 12 sources in 14 JSON files |

> **Read the feed label first.** `YAHOO REFERENCE` identifies indicative prices that may be delayed. For example, the gold chart uses `GC=F` futures as a proxy for XAUUSD. Confirm the instrument, price, news and account limits independently. A watch can appear with unknown account or news status.

## Which scanner is running?

| Mode | Input and coverage | What appears |
| --- | --- | --- |
| [Oracle and Discord](#oracle-linux-and-discord) | 41 instruments, completed broker M15 candles and H1/H4 checks | A tagged **CONFIRMED BUY** or **CONFIRMED SELL** with chart for manual review. All other results stay local. |
| [Local Windows paper watch](alpha_lab/README.md#current-paper-watch) | FundingPips MT5, eight instrument and model combinations across six instruments, M30, H1 and D1 | A local dashboard and a sound when a new qualifying paper event appears after startup. |
| [Historical research](alpha_lab/README.md) | Private MT5 history and strategy records | Independent replays, evaluation scenarios and an offline chart explorer. |
| [Retail quant engine](#retail-quant-engine-and-causal-sweep) | Completed `M15`/`M30`/`H1`/`H4`/`D1` bars (no HFT) | Causal `close_confirmed` verification, `2×`/`3×` cost stress, DSR/BHY verdicts, and a frozen [forward watch shortlist](forward_watch_shortlist.json). |
| [JupyterLab & quant system](#jupyterlab--unified-quant-system) | Unified `quant_system.py` CLI + `quant_lab/01_explore.ipynb` (pure Python, no Pine Script) | Daily D1 paper-watch briefing, MT5 Parquet lake, bar-by-bar shared-account backtests (`prop5k`, `multi_asset`, `crypto_basket`), and interactive dark Plotly WebGL charts. |

**Confirmation describes a closed-bar setup.** Discord requires a fresh MT5 failure test, matching H1 and H4 Impulse colors, clear news and successful account and minimum-size checks. A neutral higher timeframe keeps the result at WATCH. The Windows monitor marks a completed pattern as `MATCH`, a crossed reference level as `TOUCHED` and a rejected size as `BLOCKED`. It does not verify open exposure, the remaining drawdown budget or news. Neither scanner places trades.

To open the Windows dashboard, install the requirements below, open your FundingPips USD terminal and double-click [Start Alpha X.cmd](Start%20Alpha%20X.cmd). Leave its window open for minute-by-minute updates. Press Ctrl+C to stop. The [bundled watchlist](alpha_lab/watchlist.json) is for paper observation. Books, MT5 histories, account snapshots and generated results stay local.

## Quick start

Use Python 3.12. Chart rendering uses Segoe UI on Windows or DejaVu Sans on Linux. On Ubuntu, install `python3.12-venv` and `fonts-dejavu-core` if missing.

```sh
git clone https://github.com/gitdhirajs/azalyst-alpha-x.git
cd azalyst-alpha-x
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell. Use `python3.12` for the initial command if Linux has no `python` alias.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python run_scanner.py AUDCAD XAUUSD --reference --preview
```

The tests run offline. The preview needs network access for quotes and the calendar. Open `output/last.json` for the per-symbol report and `output/XAUUSD_M15_card.png` for the chart if data loaded. Preview also renders quiet and historical bars. The commands above send nothing to Discord.

| Task | Command |
| --- | --- |
| Dry-run the entire [watchlist](instruments.json) | `python run_scanner.py --reference` |
| Try the local MT5 terminal first | `python run_scanner.py EURUSD --preview` |
| Supply a local event calendar | `python run_scanner.py --reference --calendar private/events.json` |
| Write to a separate output directory | `python run_scanner.py --reference --out output/trial` |
| Show every option | `python run_scanner.py --help` |

Only `--send` enables delivery. It cannot be combined with `--preview` or `--reference`. Yahoo reference results always stay local.

## How a watch works

```mermaid
flowchart TD
  A[Completed M15 candles] --> B{Fresh failed break?}
  B -->|No| C[Record status locally]
  B -->|Yes| D{H1 and H4 permit direction?}
  D -->|No| C
  D -->|Yes| E{Valid frames, no spike or news lock?}
  E -->|No| C
  E -->|Yes| F[Add chart context and account checks]
  F --> G[Render watch card]
  G --> H{Broker setup confirmed, send enabled and key new?}
  H -->|Yes| I[Tag one user and store delivery receipt]
  H -->|No| C
```

**A worked example from the [synthetic test](tests/test_alpha.py)**

1. A confirmed swing low lies at 1.0980. Price trades down to 1.0970 and closes back above the level at 1.1010. This is a possible long failure test. A close exactly at 1.0980 fails the test.
2. The scanner also accepts a break that closes outside and returns inside on the following bar. It rebuilds the level from information available before the break. An opposing signal on the same decision bar cancels both directions.
3. Green on H1 and blue on H4 permit the long watch. Red on either timeframe vetoes it. A short watch reverses the color test. Blue is neutral.
4. If the remaining checks pass, the card marks the reversal close, a reference stop beyond the furthest excursion and a gross target twice the distance from close to stop. The setup can appear without a lot size.

The 120-bar search, 0.10 × ATR(14) stop buffer and 2R target are project settings in [scanner.py](scanner.py). The chart displays the latest 70 completed M15 candles, EMA20, nearby support and resistance, and H1, H4 and D1 context. A trend label and the Impulse veto measure different things.

## Why these rules

The selection starts with what the feed can measure, when the information becomes available, and what decision each calculation can make. **Only the Grimes failure test starts a watch.** A volatility badge cannot create a signal, and a sizing formula cannot override a veto. The selection has not been optimized for returns.

| Decision | Reviewed component | How Alpha X uses it |
| --- | --- | --- |
| Locate a level | `GRIMES_CH01_R02` | Wait for a bar on each side of a strict swing high or low. Equal extremes do not qualify. |
| Detect a failed break | `GRIMES_CH06_R01` | Check for a return across a previously unbroken swing on the same or next M15 close. |
| Veto a direction | `ELDER_CH40_R01` | Compare EMA and MACD histogram slopes on H1 and H4. Either timeframe can block the watch. |
| Label quiet conditions | `ELDER_CH41_R02` | Use the RMS distance from EMA21. The bottom tenth of the last 40 readings is a local threshold. |
| Label daily contraction | `RASCHKE_CH19_R01` | Require an inside day **and** a range strictly smaller than the previous three. |
| Label a volatility squeeze | `RASCHKE_CH20_R01` | Require an inside day **or** a four-day narrow range, plus six-day log-return volatility below half the 100-day figure. |
| Limit loss at the stop | `THARP_CH12_R04` | Divide the available cash risk budget by estimated loss per lot, including modeled costs. |
| Limit volatility exposure | `CARVER_M01_R01`, `CARVER_M05_R01`, `CARVER_M05_R02` | Estimate daily volatility from close changes, convert the annual budget to a daily amount and use contract value to calculate a second ceiling. |

Both size ceilings must allow the broker minimum. The only candidate size is that minimum. A passing setup with an unavailable account snapshot stays visible for review without a size.

[Runtime scopes](audit/scopes.json) record the exact boundaries and citations. [Conflict decisions](audit/conflicts.json) explain why the project keeps incompatible stop, sizing, indicator and time-base conventions separate. The Python modules implement the logic. Editing a JSON description cannot activate an additional strategy.

## Source library

The [original rule summaries](rules/raw/) preserve the inputs to the audit. The [normalized master](master_rules.json) adds corrections, applicability tags and citations. Brooks and Aronson each have two input files. The repository contains structured records only for the source material. Books, page images, full-text extracts and the local evidence viewer are excluded.

| ID | Author and source | Records | Role |
| --- | --- | ---: | --- |
| [GRIMES](rules/raw/GRIMES.json) | Adam Grimes · *The Art and Science of Technical Analysis* | 40 | Swing structure and failed breaks |
| [LIEN](rules/raw/LIEN.json) | Kathy Lien · *Day Trading and Swing Trading the Currency Market* | 19 | Research on FX sessions and macro events. Historical release patterns need separate validation. |
| [VOLMAN](rules/raw/VOLMAN.json) | Bob Volman · *Forex Price Action Scalping* | 13 | Research only. M15 candles cannot reconstruct a 70-tick chart. |
| [RASCHKE](rules/raw/RASCHKE.json) | Linda Bradford Raschke and Larry Connors · *Street Smarts* | 18 | Daily compression context |
| [CONNORS](rules/raw/CONNORS.json) | Larry Connors and César Alvarez · *Short Term Trading Strategies That Work* | 12 | Equity studies. Results do not establish transfer to these instruments. |
| BROOKS [1](rules/raw/BROOKS_part1.json) / [2](rules/raw/BROOKS_part2.json) | Al Brooks · *Trading Price Action Trends* | 152 | Discretionary patterns still need reproducible definitions. |
| [THARP](rules/raw/THARP.json) | Van K. Tharp · *Trade Your Way to Financial Freedom* | 67 | Stop-based risk ceiling |
| [ELDER](rules/raw/ELDER.json) | Alexander Elder · *The New Trading for a Living* | 60 | Impulse veto and channel context |
| [DOUGLAS](rules/raw/DOUGLAS.json) | Mark Douglas · *Trading in the Zone* | 14 | Process and discipline. No automated stop management. |
| ARONSON [1](rules/raw/ARONSON_part1.json) / [2](rules/raw/ARONSON_part2.json) | David Aronson · *Evidence-Based Technical Analysis* | 72 | Statistical evaluation and research controls |
| [PARDO](rules/raw/PARDO.json) | Robert Pardo · *The Evaluation and Optimization of Trading Strategies* | 64 | Evaluation methods and worked examples |
| [CARVER](rules/raw/CARVER.json) | Robert Carver · *Systematic Trading* and [pysystemtrade](https://github.com/robcarver17/pysystemtrade/tree/bbf5cf823e16be1cca27493a94099eb8cf33f6e7) | 43 | Volatility sizing, checked against code at revision `bbf5cf8` |

**Reading a citation.** In `GRIMES_CH06_R01`, the prefix identifies the source, `CH06` is chapter 6 and `R01` is the first extracted rule in that chapter. The failure test refers to printed pages 150–153. Carver records use module IDs and code locations.

**Reading-list context.** Unger Academy’s [systematic trading guide](https://ungeracademy.com/blog/guide-to-the-8-best-books-on-systematic-trading) features Carver and Douglas. Its [guide to building a trading method](https://ungeracademy.com/blog/the-best-trading-books-to-build-a-real-method-not-just-read-about-markets) also features Tharp and Pardo. Alpha X independently selected the combination, timeframes and parameters above. The reading lists establish no endorsement of this scanner or its performance.

## Account and news checks

[profile.json](profile.json) is an example configuration for a USD 5,000 two-step Swing evaluation. Its percentages are software inputs. Verify current terms and reset times with the account provider before relying on them.

| Input | Example | Effect |
| --- | --- | --- |
| Daily / total limits | 5% / 10% | Compare the lower of balance and equity with the stricter daily or overall floor. |
| Phase target | 8% | Withhold a candidate size once the balance reaches the modeled target. |
| Risk / reversal risk | 0.25% / 0.125% | This reversal setup uses the smaller budget, subject to available room. |
| Reserve / margin fraction | 0.25% / 0.20 | Keep a cash reserve and cap usable margin. |
| Annual volatility | 4% | Input to the second size ceiling. It makes no return prediction. |
| Event buffer | 5 minutes | Suppress watches during the configured window around a relevant high-impact event. |

The default calendar refreshes hourly. Missing or incomplete coverage can produce **CHECK NEWS**. To use `--calendar`, supply a current, independently checked JSON array with timezone-aware times. The optional `end_utc` extends an event. This example shows the schema only.

```json
[
  {"currency":"USD","impact":"HIGH","title":"Example event","time_utc":"2026-12-21T13:30:00Z"}
]
```

### Price and account inputs

- **Yahoo reference** uses a separate symbol mapping for each instrument. H4 bars require four consecutive H1 bars. Yahoo daily FX ranges are adjusted to enclose the open and close for display. Daily compression flags are disabled for that proxy.
- **MT5** requires a configured Windows terminal. Without `--reference`, the reader requests candles starting at position 1 and falls back to Yahoo for a symbol if terminal data are unavailable. Set `MT5_SERVER_OFFSET_SECONDS` when timestamps need an offset. Check the source printed on each card.
- **Optional snapshot** comes from a separate read-only exporter. Set `ALPHA_SNAPSHOT` to its private file path and `ALPHA_PROFILE` to the matching profile identifier. The default path is `~/.config/fp-swing-mt5.json`. The exporter and credentials are outside this project. Missing, expired or mismatched data can produce **DD UNKNOWN**.

<details>
<summary>Snapshot fields and sizing checks</summary>

The reader expects `profile`, Unix seconds in `asof` and `reset_at`, a provider-aligned `daily_anchor`, `balance`, `equity`, `busy`, `free_margin`, `used_margin` and a `contracts` object keyed by scanner symbol. Supply `open_risk_usd` if the optional open-risk cap is enabled.

Each contract needs `timestamp`, `bid`, `ask`, `margin`, `step`, `min_lot`, `max_lot`, `contract`, `point_usd` and `min_distance`. Here `point_usd` is the USD value of one full price unit per lot. The snapshot and broker quote must be current within 150 seconds. Exposure, stale prices, excessive price differences, missing inputs or insufficient margin can suppress sizing. See [guards.py](guards.py) for the exact tests.

</details>

## Oracle Linux and Discord

The [launcher](run.sh) enables confirmed-only Discord delivery. Run the CLI without `--send` to test. Use a private configuration directory outside the checkout.

```sh
install -d -m 700 "$HOME/.config/azalyst-alpha-x"
umask 077
```

Under `~/.config/azalyst-alpha-x/`, keep the webhook URL in `discord`, the verified profile identifier in `profile`, and the single Discord user ID in `mention`. Use mode 600. The launcher reads the account and candle relay from `broker.json`. The private Windows relay runs two minutes after each M15 close and requires the verified MT5 terminal to be connected and the user logged in. The snapshot includes `frames[symbol][timeframe]` for M15, H1, H4 and D1 with completed bars in UTC epoch seconds, open, high, low, close order. Reference data cannot authorize a post.

The scanner checks the latest M15 bar only. A long requires two green Impulse readings and a short requires two red readings. A fresh account snapshot, no positions or pending orders, a current broker quote, a clear calendar, no spike and successful minimum-lot risk and margin checks are required. The normal reduced risk budget also applies within the $10 ceiling. If checks fail the scanner stays silent. A confirmed alert does not place an order or predict the outcome.

For a checkout at `~/azalyst-alpha-x`, this example runs three minutes after each quarter hour. Use one schedule per installation and a UTC host clock. The lock prevents overlapping runs.

```cron
3,18,33,48 * * * * /usr/bin/flock -n "$HOME/.config/azalyst-alpha-x/scan.lock" "$HOME/azalyst-alpha-x/run.sh" >> "$HOME/.config/azalyst-alpha-x/scan.log" 2>&1
```

Remove that entry to stop scheduled scans. The repository has no automatic deployment step.

### Reading the output

| Status in `output/last.json` | Meaning |
| --- | --- |
| `watch` | Review only. No Discord delivery. |
| `confirmed` | Closed-bar setup met the confirmation checks. See the delivery receipt for posting status. |
| `expired` | Data changed or expired before sending. No Discord delivery. |
| `quiet` | No failure test on the latest decision bar. |
| `closed_or_stale` | Fewer than 70 M15 bars, gaps in the latest three bars, or a close outside the configured 22-minute freshness window. |
| `impulse_or_data_veto` | Direction blocked or higher-timeframe history insufficient or stale. |
| `spike` / `news_lock` | The latest return triggered the spike filter or a relevant event is inside the buffer. |
| `error` | A symbol failed. Inspect the exception class. A scan with any error exits with status 1. |

Each run replaces `output/last.json`. Card files use `output/<symbol>_M15_card.png` and may come from an earlier run. Check the timestamp. The local SQLite database at `output/alerts.sqlite` deduplicates on symbol, timeframe, close, rule and direction. A pending receipt after an ambiguous network failure requires checking Discord before retrying. Keep the database across upgrades. Separate output folders have independent delivery histories.

## Retail quant engine and causal sweep

[retail_quant_engine.py](retail_quant_engine.py) adds a standalone, zero-lookahead research runner for retail intraday and swing timeframes (`M15`, `M30`, `H1`, `H4`, `D1`) under small-account / prop-firm MT5 constraints ($5,000 example, spread, commission, slippage, overnight swaps, min-lot rounding, margin cap, and daily/overall drawdown floors). It has no order-placement or HFT functions.

**Key correctness fixes included**

- `execution_mode="close_confirmed"` is the default for `RASCHKE_IDNR4`, `RASCHKE_HV_SQUEEZE`, `PARDO_SURGE`, and `LIEN_DOUBLE_ZERO` (confirm on bar close, enter next-bar open). This removes the `amb`-drop lookahead bias where silently discarding losing two-sided bars manufactured phantom profit on random walks. The legacy `intrabar_amb_drop` mode remains opt-in for forensic comparisons only.
- Short-side stops and targets trigger on **Ask** (`High`/`Low + spread`) in both [retail_quant_engine.py](retail_quant_engine.py) and [alpha_lab/engine.py](alpha_lab/engine.py), with Bid-consistent fill/path accounting so exit spread is never double-charged.
- Fixed `alpha_lab/short.py` `np.roll` wraparound/bucket counting, aligned `alpha_lab/watch.py` `GRIMES_S01`/`GRIMES_S10` targets to `1R` (matching `alpha_lab/run.py`), switched `guards.py` crypto fee calculation to `point_usd` and floored zero-median spike checks, and returned `0.0` from `indicators.py::pardo_wfe_pct` when `annualized_is <= 0`.

**December 2026 causal sweep (41 MT5 CFD instruments × `M15`/`H1`/`D1`, 1,560 cells)**

| Asset class | TF | Profitable at `2×` cost | Median `2×` net | Median spread / ATR |
| --- | --- | ---: | ---: | ---: |
| Forex | `M15` / `H1` | `0.0%` (`0/322` each) | `−$487.32` / `−$473.50` | `0.086` / `0.042` |
| Forex | `D1` | `21.2%` (`14/66`) | `−$55.38` | `0.006` |
| Indices | `M15` / `H1` / `D1` | `3.9%` / `15.6%` / `23.5%` | `−$389.38` / `−$139.69` / `−$51.73` | `0.060` / `0.029` / `0.005` |
| Crypto | `M15` / `H1` / `D1` | `0.0%` / `0.0%` / `33.3%` | `−$487.44` / `−$260.74` / `−$84.99` | `0.061` / `0.028` / `0.005` |

Only **6 of 1,560** short-history MT5 cells passed all four gates (`NDX100 H1` `HV_SQZ`/`IDNR4`, `GBPUSD D1 GRIMES_FT`, `GBPCAD D1 GRIMES_FT`). Follow-up **10–20-year stress testing** then killed `GBPUSD D1 GRIMES_FT` (`−222.6R`, `2/20` green) and `GBPCAD D1` (`2×` spread + swap), leaving `NDX100 H1 HV_SQZ_4 [07-20 UTC]` as an unvalidated short-history lead only.

## 10–20-year validation, visual replay & Wave 2 book rules

### Developer-friendly GitHub Dark replay & gallery

Run the live desktop viewer (with mouse-rotatable 3D `viridis` surface) via `Run Live Quant Lab.cmd` or:

```powershell
python -u live_plot_runner.py --swap -15 --grid 11 --record
```

![Azalyst Alpha X Live Validation Replay](docs/media/validation_replay.gif)

| 4-Panel Dashboard | Monte Carlo Simulated Paths | 3D Parameter Plateau (`121/121`) |
| :---: | :---: | :---: |
| ![Dashboard](docs/media/01_live_quant_dashboard.png) | ![MC Paths](docs/media/02_mc_paths_ethusd.png) | ![3D Surface](docs/media/03_surface_3d_ethusd.png) |

*(Full 1280×720 HD replay: [validation_replay.mp4](docs/media/validation_replay.mp4).)*

### Wave 1: Long vs Short + drift check (`PARDO_SURGE D1`, `30 bps` 2× spread, `−15%/yr` swap)

> **Account restriction:** For crypto, **only `ETHUSD` and `BTCUSD` are allowed** (`*BTCUSD` `0.01` lot requires `~$590` margin at `1×` leverage — `59%` of a `$1,000` 20% margin cap on `$5,000`). `SOLUSD`, `XRPUSD`, and `LTCUSD` are research benchmarks only.

| Symbol | Account rule | Years | Trades | Total R | PF | Green yrs | Long R | Short R | Drift-adj R |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ETHUSD` | **ALLOWED** | 2017–2026 | 467 | `+50.7R` | 1.36 | 8/10 | `+47.9R` | **`+2.8R`** | `+0.093R` |
| `BTCUSD` | **ALLOWED\*** | 2014–2026 | 643 | `+69.5R` | 1.34 | 9/13 | `+91.8R` | `−22.4R` | `+0.075R` |
| `SOLUSD` | Benchmark only | 2020–2026 | 338 | `+46.9R` | 1.26 | 4/7 | `+48.6R` | `−1.7R` | `+0.099R` |
| `XRPUSD` | Benchmark only | 2017–2026 | 449 | `+115.3R` | 1.16 | 6/10 | `+122.5R` | `−7.3R` | `+0.234R` |
| `LTCUSD` | Benchmark only | 2014–2026 | 635 | `+30.4R` | 1.05 | 6/13 | `+46.2R` | `−15.9R` | `+0.033R` |

Across **22 non-crypto symbols × 5 Wave 1 rules (`110` cells, 2006–2026, `2×` spread + `2×` swap)**, only **6/110** were positive (`0/110` at `p < 0.05`); `PARDO_SURGE`, `GRIMES_FT_2R`, and `GRIMES_FT_1R` scored **`0/22`**. Only **`GBPJPY` `RASCHKE_HV_SQUEEZE`** (`+16.2R`, `PF 1.54`, `L=+16.0R / S=+0.2R`, `p=0.153`) and `GBPJPY` `RASCHKE_IDNR4` (`+9.7R`, `p=0.282`) were positive on both sides.

### Wave 2: Untapped Carver & Raschke book rules ([wave2_book_rules.py](wave2_book_rules.py), `297` cells)

All 11 rules (`CARVER EWMAC 16/64, 32/128, 64/256`, `NORMMOM 16/64`, `BREAKOUT 20/40/80`, `RASCHKE Holy Grail`, `The Anti`, `Turtle Soup+1`, `Momentum Pinball D1`) passed strict zero-lookahead mutation tests before running across 27 cached 10–20yr D1 symbols at `2×` cost (with `−15%/yr` and `−30%/yr` swap checks for allowed crypto).

- **Honest multiple-testing result:** **`0/297`** passed strict BHY (`q < 0.05`) or DSR (`> 0.90`). Non-crypto Carver `EWMAC`/`BREAKOUT` posted negative medians (`−0.15R` to `−0.62R`) because negative broker swaps + sideways chop drain slow CFD holds.
- **Top all-around survivors (`n ≥ 30`, `Total > 0`, `Long > 0`, `Short > 0`, `Drift-adj > 0`, `IS > 0`, `OOS > 0`):**

| Symbol | Rule / rule ID | Account | Trades | Total R | PF | `p_boot` | Long / Short | IS / OOS R | Swap / hold |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ETHUSD` | `CARVER_BREAKOUT_20` (`M02_R03`) | **ALLOWED** | 108 | **`+66.7R`** | 2.55 | 0.020 | `+57.1 / +9.6` | `+56.7 / +10.1` | `8.8R / 23.4d` |
| `ETHUSD` | `CARVER_BREAKOUT_40` (`M02_R03`) | **ALLOWED** | 57 | `+38.2R` | 2.43 | 0.083 | `+33.8 / +4.4` | `+28.3 / +9.9` | `8.3R / 43.5d` |
| `ETHUSD` | `CARVER_NORMMOM_16_64` (`M02_R02`) | **ALLOWED** | 39 | `+52.5R` | 3.65 | 0.153 | `+51.0 / +1.5` | `+45.0 / +7.5` | `7.3R / 70.2d` |
| `EURAUD` | `RASCHKE_THE_ANTI` (`CH09_R01`) | `5k-OK` FX | 37 | `+8.3R` | 2.20 | 0.080 | `+6.9 / +1.3` | `+3.8 / +4.4` | `0.9R / 5.1d` |
| `ETHUSD` | `RASCHKE_THE_ANTI` (`CH09_R01`) | **ALLOWED** | 59 | `+7.3R` | 1.42 | 0.186 | `+6.8 / +0.5` | `+2.4 / +4.9` | `1.1R / 3.7d` |

Even at **`−30%/yr` swap** (`30 bps` 2× spread), **`ETHUSD CARVER_BREAKOUT_20`** held `+58.0R` (`PF 2.28`, `p=0.027`, `L=+52.5R / S=+5.5R`, `IS=+52.0R / OOS=+6.0R`). Note that `BTCUSD` `CARVER_EWMAC`/`NORMMOM` headline R (`+145R` to `+488R`) was heavily concentrated in early 2014–2021 crypto bubbles (`IS`) with much smaller `OOS` (`+1.6R` to `+13.7R`) — never extrapolate early bubble R to live prop trading.

All current paper-watch candidates are frozen in [forward_watch_shortlist.json](forward_watch_shortlist.json) (**v4**, paper-watch only; verified against live `FundingPips-SIM1` specs on `2026-12-26`). The existing [alpha_lab/watchlist.json](alpha_lab/watchlist.json) remains unchanged to preserve `tests/test_paper_watch.py`.

## JupyterLab & unified quant system

Research, daily paper-watch checks, and interactive charts now run in **pure Python + JupyterLab** (no Pine Script, no live order placement, no auto-trading). Heavy backtests run headless into `output/` and `output/mt5_lake/`, and **[quant_lab/01_explore.ipynb](quant_lab/01_explore.ipynb)** reads those saved JSON/Parquet outputs to render interactive dark Plotly WebGL charts.

| Launcher / Command | What it does |
| --- | --- |
| [Start JupyterLab.cmd](Start%20JupyterLab.cmd) | Starts JupyterLab locally and opens [quant_lab/01_explore.ipynb](quant_lab/01_explore.ipynb) (live daily table, shared-account Plotly comparison, Wave 2 IS/OOS trial scatter). |
| [Run Quant System.cmd](Run%20Quant%20System.cmd) (`check` + `status`) | Runs the daily completed-bar D1 paper-watch check (`ETHUSD` + `BTCUSD` margin-wall monitor), flags stale bars (`>2d` old) and FundingPips' `30d` inactivity warning, and updates `output/daily_status.json` + `output/daily_journal.jsonl`. |
| `python quant_system.py sync` | Syncs read-only MT5 bars into the local Parquet lake (`output/mt5_lake/`). |
| `python quant_system.py backtest --mode prop5k --start 2022-01-01` | Runs the true bar-by-bar shared-equity, shared-margin, mark-to-market DD simulation (`prop5k`, `multi_asset`, or `crypto_basket`). |
| `python quant_system.py report` | Exports the standalone dark WebGL HTML report (`output/quant_plots/system_report.html`). |

See [quant_lab/WORKFLOW.md](quant_lab/WORKFLOW.md) for the daily and weekly playbook.

### Wave 3 & Wave 4 cross-asset checks (`2006–2026`, `2×` cost)

- **Wave 3 (`132` extra global cells, `33` markets × `4` rules):** `CARVER_BREAKOUT_40` was positive on **both** Full and `OOS 2022–26` in **`5/5`** newly added crypto coins (`BNBUSD +116.8R / OOS +24.5R`, `ADAUSD +82.0R / OOS +10.5R`, `DOGEUSD +55.4R / OOS +7.8R` — benchmark only, not FundingPips-eligible), while scoring **`0/28`** on non-crypto markets (`0/10` FX, `0/6` equity indices, `0/8` commodities, `0/4` bonds/DXY).
- **Wave 4 (`115` non-crypto institutional cells, `23` markets × `5` rules):** `CONNORS_RSI2` (with `2.5× ATR` protective stop) generalized across equity indices (`CONNORS_RSI2_LONG`: **`7/10`** indices positive `OOS 2022–26`, sum `+31.7R` full / `+13.8R` OOS), while failing on FX (`0/8` full+OOS), energies (`0/3`), and precious metals (`0/2`).

| Symbol | Strategy (Wave 4) | Trades | Total R | `OOS 2022–26` | PF | Green yrs | `p_boot` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DJI30` | `CONNORS_RSI2_LONG` | 176 | `+17.1R` | `+7.5R` | 1.54 | 14/19 | 0.010 |
| `SPX500` | `CONNORS_RSI2_LS` | 208 | `+12.5R` | `+3.4R` | 1.36 | 13/20 | 0.037 |
| `RUT2000` | `CONNORS_RSI2_LS` | 212 | `+11.5R` | `+6.6R` | 1.35 | 14/20 | 0.050 |
| `DJI30` | `CONNORS_RSI2_LS` | 221 | `+16.3R` | `+6.8R` | 1.40 | 15/20 | 0.057 |
| `NIFTY50` | `CONNORS_RSI2_LONG` | 175 | `+6.2R` | `+2.8R` | 1.16 | 10/18 | 0.209 |

### Live `FundingPips-SIM1` MT5 check (`2026-12-26`, `$5,000` account)

- **Only `BTCUSD` and `ETHUSD` crypto are available.** `ETHUSD` fits `$5,000` cleanly (`contract=1`, `0.01` min lot = `$15.50` margin, live spread `6.46 bps`, `−18%/yr` Long swap). `BTCUSD` min lot (`0.01`) requires `$486.11` margin and hits risk/margin caps.
- **Index margin wall on `$5,000`:** `NDX100` (`contract=20`) needs **`$1,118.86`** min-lot margin (> `$1,000` `20%` cap); `SPX500` (`contract=50`) needs **`$742.65`**; `XAUUSD` (`contract=100`) needs **`$363.65`**.
- **Real MT5 D1 replay:** `PARDO_SURGE ETHUSD` turned negative `OOS 2022–26` and was demoted in [forward_watch_shortlist.json](forward_watch_shortlist.json) **v4**. `CARVER_BREAKOUT_40`, `CARVER_BREAKOUT_20`, and `RASCHKE_THE_ANTI` remained positive on `ETHUSD` (see v4 shortlist JSON for exact metrics).

### True bar-by-bar shared-account backtests (`quant_system.py`, `2022–2026`, `2×` cost)

| Mode | Account | Legs / Scope | Trades | Net USD | Return | Monthly | Max DD (MtM) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `prop5k` *(old 3-leg, `2.5%` cap)* | `$5,000` | `ETHUSD` `B40 1% + ANTI 1% + B20 0.5%` | 100 | `+$447.21` | `+8.94%` | `+0.15%` | `12.22%` *(over `10%`)* |
| `prop5k` *(tuned 2-leg, `1.6%` cap)* | `$5,000` | `ETHUSD` `B40 0.75% + ANTI 0.75%` | 52 | `+$438.20` | `+8.76%` | `+0.15%` | **`5.63%`** |
| `multi_asset` *(research)* | `$25,000` | `ETH` `B40/ANTI` + `DJI30`/`SPX500`/`RUT2000` `CONNORS_RSI2` | 217 | `+$4,064.79` | `+16.26%` | `+0.27%` | **`3.15%`** |
| `crypto_basket` *(research, 6 coins)* | `$25,000` | `BTC`/`ETH`/`BNB`/`ADA` `B40` + `DOGE`/`AVAX` `B20` | 260 | `+$7,136.27` | `+28.55%` | `+0.48%` | `11.86%` |

> **Reality check:** `0/297` Wave 2 cells passed strict BHY (`q < 0.05`) or DSR (`> 0.90`), and `multi_asset` / `crypto_basket` are **research modes** (not eligible on a `$5,000` FundingPips crypto-restricted account). Cumulative trials logged in `output/trials_ledger.jsonl`: **749** across 8 logged runs. Collect `30–50` forward paper/demo trades post-Nov-2026 before risking live capital.

## Maintenance and validation

| Files | Responsibility |
| --- | --- |
| [run_scanner.py](run_scanner.py) · [data_feed.py](data_feed.py) | CLI, closed bars, caching, scan reports and delivery |
| [scanner.py](scanner.py) · [indicators.py](indicators.py) | Swing confirmation, context and calculations |
| [guards.py](guards.py) · [card_renderer.py](card_renderer.py) | News, snapshot checks, risk estimates and PNG generation |
| [retail_quant_engine.py](retail_quant_engine.py) · [wave2_book_rules.py](wave2_book_rules.py) | Causal retail research engine (`close_confirmed` default), Wave 2 Carver & Raschke rules, and frozen [forward_watch_shortlist.json](forward_watch_shortlist.json) (**v4**) |
| [quant_system.py](quant_system.py) · [quant_lab/](quant_lab/) | Unified CLI (`status`, `sync`, `backtest`, `check`, `report`), shared-account bar-by-bar portfolio simulator, MT5 Parquet lake sync, daily D1 paper-watch check, and [01_explore.ipynb](quant_lab/01_explore.ipynb) |
| [live_plot_runner.py](live_plot_runner.py) · `*.cmd` | GitHub Dark visual replay plus Windows launchers ([Start JupyterLab.cmd](Start%20JupyterLab.cmd), [Run Quant System.cmd](Run%20Quant%20System.cmd), [Run Daily Quant Check.cmd](Run%20Daily%20Quant%20Check.cmd), [Run Live Quant Lab.cmd](Run%20Live%20Quant%20Lab.cmd)) |
| [rules_loader.py](rules_loader.py) · [audit/](audit/) | Runtime scope checks, source metadata, audit scripts and ledgers |
| [tests/](tests/) | Synthetic replay, causality, cost/sizing, delivery behavior, quant lab, shared-account simulator, and library integrity (79 tests) |

Run `python -m pytest -q` after changes. The suite checks that altering future bars leaves earlier decisions unchanged and that the source JSON files match the [input hashes](audit/sources.json). No books or live accounts are required for these tests.

The [QA report](qa_report.md) distinguishes structural checks from semantic review. The [ledger](audit/rules.json) covers 574 IDs. The [threshold review](audit/thresholds.json) flags 174 comparisons across 93 rules for inspection. The full collection still needs semantic review. No historical profitability or out-of-sample performance has been established.

Before enabling a new rule, document its market and timeframe, verify its cited conditions, define how conflicts are handled, and add positive, negative and future-data tests. Update the reviewed scope and loader checks together. Evaluate costs and out-of-sample behavior separately.

<details>
<summary>Optional local evidence rebuild</summary>

This step requires your own copies of the 11 source PDFs, numbered 1 through 11 with a space after each number in your Downloads folder. Use the same ordering as the source table and set `CARVER_REPO` to a local checkout of the pinned revision. Run from the repository root in a separate working copy. The build regenerates the master and review metadata.

```sh
python -m pip install PyMuPDF
python audit/extract.py
python audit/render.py
python audit/build.py
python audit/review.py
python -m pytest -q
```

The optional render step produces page images for visual review. Open `private/review.html` locally for field comparisons. Keep the entire `private/` directory, all books, screenshots, credentials and runtime state out of Git.

</details>
