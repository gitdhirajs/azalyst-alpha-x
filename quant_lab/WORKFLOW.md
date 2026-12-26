# Daily Quant Lab Playbook (`Azalyst Alpha X`)

Your repeatable, pure-Python workflow centered on **JupyterLab** and the unified **`quant_system.py`** CLI — **paper-watch & research only, NO Pine Script, NO auto-trading.**

## 1. Daily Routine (~30 seconds after D1 close)

1. Open MT5 (optional — falls back to local cache if closed) and double-click **[Run Quant System.cmd](../Run%20Quant%20System.cmd)** (or the Desktop copy), which runs:
   ```powershell
   python quant_system.py check
   python quant_system.py status
   ```
   - Checks completed D1 bars for `ETHUSD` (`CARVER_BREAKOUT_40`, `CARVER_BREAKOUT_20`, `RASCHKE_THE_ANTI`) and monitors `BTCUSD` (`MONITOR_MARGIN_WALL` on `$5,000`).
   - Flags **`stale_bar_warning`** when the latest completed bar is more than **2 days old** (holiday/weekend feed pause).
   - Flags **`inactivity_warning`** when `days_since_signal >= 25` (ahead of FundingPips' **30-day** inactivity rule).
   - Writes `output/daily_status.json` and appends to `output/daily_journal.jsonl`.

2. Open **JupyterLab** via **[Start JupyterLab.cmd](../Start%20JupyterLab.cmd)** and open **[quant_lab/01_explore.ipynb](01_explore.ipynb)** → **Run All Cells** to inspect:
   - Live daily paper-watch table (`output/daily_status.json`)
   - Shared-account bar-by-bar equity comparison (`prop5k`, `multi_asset`, `crypto_basket`) with dark Plotly WebGL charts
   - Wave 2 IS vs OOS trial scatter (`output/wave2_book_rules/results.json`)

## 2. Weekly / Research Routine

1. Sync real MT5 bars into the local Parquet data lake (`output/mt5_lake/`):
   ```powershell
   python quant_system.py sync
   ```
2. Run true bar-by-bar shared-account, shared-margin, mark-to-market DD backtests (`2×` spread & swaps):
   ```powershell
   python quant_system.py backtest --mode prop5k --start 2022-01-01
   python quant_system.py backtest --mode multi_asset --start 2022-01-01
   python quant_system.py backtest --mode crypto_basket --start 2022-01-01
   ```
   - **`prop5k`** (`$5,000` FundingPips): tuned 2-leg `ETHUSD` (`CARVER_BREAKOUT_40 0.75%` + `RASCHKE_THE_ANTI 0.75%`, `1.6%` max combined open risk) → `+$438.20 (+8.76%)`, **Max DD `5.63%`** (52 trades, 2022–2026).
   - **`multi_asset`** (`$25,000` research): `ETHUSD B40/ANTI` + `DJI30`/`SPX500`/`RUT2000 CONNORS_RSI2` → `+$4,064.79 (+16.26%)`, **Max DD `3.15%`** (217 trades).
   - **`crypto_basket`** (`$25,000` research benchmark, 6 coins — *not* FundingPips-eligible): `+$7,136.27 (+28.55%)`, Max DD `11.86%` (260 trades).
3. Regenerate the standalone HTML WebGL report or tearsheet:
   ```powershell
   python quant_system.py report
   python quant_lab/tearsheet.py output/wave2_book_rules/results.json
   ```
4. Every hypothesis run logs to `output/trials_ledger.jsonl` so multiple-testing counts stay honest.

## 3. Hard Ground Rules

- **No parameter edits mid-batch.** Keep `CARVER_BREAKOUT_40` and `RASCHKE_THE_ANTI` frozen during the forward paper-watch batch (`CARVER_BREAKOUT_20` stays monitored read-only in `daily_quant_check.py`; `PARDO_SURGE` was demoted after negative MT5 `OOS 2022–26`).
- **Crypto account rule:** **`ETHUSD`** & **`BTCUSD`** only for FundingPips prop mode (`BTCUSD` is margin/risk-blocked at `0.01` lot on `$5,000`).
- **Promotion gate (before risking even `0.25%` real money):** collect `30–50` closed forward paper/demo trades post-Nov-2026 verifying actual fills, slippage, and Friday crypto swap (`rollover3days=5`).
- **Always check `OOS` (`2022–2026`) and `q` / `BHY`, never cherry-pick one symbol.**
- **Keep `output/`, `private/`, `booksjson/`, credentials, and Jupyter server tokens out of Git.**
