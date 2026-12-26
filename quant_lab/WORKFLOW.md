# Daily Quant Lab Playbook (`Azalyst Alpha X`)

Your repeatable, zero-hype daily workflow — **paper-watch & research only, ZERO auto-trading.**

## 1. Daily Routine (takes ~30 seconds after D1 close)

1. Open MT5 (optional — falls back to cache if closed) and double-click **[Run Daily Quant Check.cmd](../Run%20Daily%20Quant%20Check.cmd)** (or run in terminal):
   ```powershell
   python quant_lab/daily_quant_check.py
   ```
2. Ask in this chat: **"daily check"** — we inspect `output/daily_status.json` and review:
   - Any **`NEW_LONG_PAPER` / `NEW_SHORT_PAPER` / `EXIT_*`** signal on completed D1 bars (`ETHUSD`).
   - Exact **live FundingPips spread (bps)** and **swap rates** (confirm `rollover3days=5` Friday charge on demo).
   - **Inactivity alarm** (`days_since_signal >= 25` warns before FundingPips' **30-day** inactivity rule).
   - Append-only log builds automatically in `output/daily_journal.jsonl`.

## 2. Weekly / Research Routine

1. Sync real MT5 bars into the local Parquet data lake:
   ```powershell
   python quant_lab/sync_mt5_data.py --symbols ETHUSD BTCUSD --tfs D1 H4
   ```
2. Run new hypothesis tests headless (log every trial to `output/trials_ledger.jsonl`!):
   ```powershell
   python wave2_book_rules.py
   ```
3. Build smooth **compute-free WebGL/Plotly tearsheets** from saved results:
   ```powershell
   python quant_lab/tearsheet.py output/wave2_book_rules/results.json
   ```

## 3. Hard Ground Rules (No Exceptions)

- **No parameter edits mid-batch.** Keep `CARVER_BREAKOUT_40`, `CARVER_BREAKOUT_20`, and `RASCHKE_THE_ANTI` frozen during the forward paper-watch batch.
- **Crypto account rule:** **`ETHUSD`** & **`BTCUSD`** only (`BTCUSD` is margin/risk-blocked at `0.01` lot on `$5,000`).
- **Promotion gate (before risking even `0.25%` real money):** collect `30–50` closed forward paper/demo trades post-Nov-2026 verifying actual fills, slippage, and Friday crypto swap match backtest assumptions.
- **Always check `OOS` (`2022–2026`) and `q` / `BHY`, never cherry-pick one symbol.**
