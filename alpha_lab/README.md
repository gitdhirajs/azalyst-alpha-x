# Alpha X native timeframe research

An offline research scanner with independent strategy replays, a book-to-chart browser and evaluation stress tests. It does not trade, send messages or control the Oracle readers.

## What works in a fresh checkout

The Windows paper monitor uses the bundled [watchlist](watchlist.json) and an already open MT5 terminal. Install the root requirements first. Run `python -m alpha_lab.watch --watch --open` from the project root. See [current paper watch](#current-paper-watch) for the status labels. The monitor writes its private dashboard and event history to `booksjson/Alpha X native study/`. The historical explorer link appears after a local replay has generated the file.

## Inputs for historical replays

Run from the project root using Python 3.12, NumPy, pandas, pyarrow and pytest. The optional history exporter also requires Windows, psutil and MetaTrader5. Keep the private broker exports and research folder on the local machine.

- `instruments.json` and `profile.json` provide the universe and evaluation configuration.
- `booksjson/Research/*_strategies.json` contains source IDs, original timeframes and citations. The code implements explicit detectors. It never evaluates free-form JSON as executable code.
- `private/study/prices` contains broker metadata, M15 and available M5 exports. Additional M5 data lives in `private/native_bars`. Native daily bars come from `private/v2/screen/<symbol>.D1.pq`. The event-day exclusion for double-zero studies reads `private/study/events.json`.
- Run `python -m alpha_lab.history` only to populate absent M5 exports from an already open FundingPips USD terminal. No login, order or position operation is required. The export interval is fixed to the study. Source inputs are private and required to reproduce results. Install the additional Parquet dependency with `python -m pip install pyarrow` before running the replay commands.

## Reproduce

```powershell
python -m alpha_lab.run M15
python -m alpha_lab.run M5
python -m alpha_lab.extra
python -m alpha_lab.report
python -m alpha_lab.explorer
python -m pytest -q
```

M15 and M5 are the underlying execution datasets. The model timeframe appears separately in every result. The M15 batch includes native daily signals, weekly context and time bars aggregated on the broker clock. The M5 batch also supplies the M10 strategy. The extra pass tests additional geometry and multi-market conditions. Supply symbols after the batch name for a focused rerun. Rebuild all batches after changing common logic or input files. `RESUME=1` skips existing main-batch files, so leave it unset for a fresh rebuild.

## Inspect

Open `booksjson/Alpha X native study/Explorer.html` locally. Select an instrument and timeframe or click a shortlist row. Each example contains up to 52 candles that precede the trigger interval. The source reference and implemented logic are shown together. Some descriptions specify the long case and use mirrored short rules. A model may be a single component of a discretionary example.

- `rules.csv` maps variants to sources and implementation assumptions. `rr` of zero denotes an exit without a fixed R target. A day limit of −1 exits at session end. Zero means no separate session limit. Unless a model overrides it, the protective distance for a close-based study is twice ATR14 and the comparison target is 2R.
- `coverage.csv` explains scope and exclusions. `individual.csv` distinguishes raw triggers, busy positions, invalid price levels, news exclusions, lot or margin rejection and fills. `history_checks.csv` counts verified OHLC comparisons.
- `account.csv`, `windows.csv`, `through_cutoff.csv` and `individual_challenges.csv` separate periodic returns from evaluation outcomes. The detailed interpretation and period-specific caveats are in the local study's `Findings.md`.
- `private/alpha_native` contains atomic per-symbol simulation files. Each trade row stores the model, entry and exit timestamps in seconds on the broker clock, direction, entry, initial stop, target, exit, reason, lots, then planned loss, margin, costs and net per lot, followed by daily opening and adverse equity observations per lot. Multiple studies can describe the same market event.

The research dates and account assumptions are fixed in this version. The offline gate checks the 41-symbol profile. Historical matches are never promoted automatically to the existing alert scanner.

## Current paper watch

With the FundingPips USD terminal open, run the Start Alpha X command file in the project root. It opens a local dashboard, polls MT5 each minute and sounds a Windows alert on newly detected unblocked matches after the initial snapshot. Keep the terminal and console open. Ctrl+C stops the monitor. For a single refresh, run python -m alpha_lab.watch. The current snapshot expires visibly after three minutes. A disconnected terminal or stale EURUSD clock stops the process. Restart when the market is open.

The watch reads eight retrospective finalists from [watchlist.json](watchlist.json). That file contains the instrument, timeframe, model ID and source reference. A new backtest never changes the watchlist automatically. It checks price conditions, the assumed $5,000 model and approximate current spread, minimum lot and margin. No open positions, pending orders, news or remaining daily budget are checked. The signal types are paper observations. MATCH refers to the previous completed candle, TOUCHED refers to the first intraday break of a daily threshold and WATCH is unconfirmed. BLOCKED, WAIT, DATA GAP, EXPIRED and AMBIGUOUS never create paper events. The first observation is recorded as a baseline. Duplicate model, instrument, direction and bar combinations are suppressed across restarts. The log is stored privately in Paper events.jsonl. No Discord posting or broker execution is enabled.
