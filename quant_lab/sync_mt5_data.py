"""Pro-quant step 1: Headless MT5 -> Parquet data lake exporter (read-only, zero orders).

Saves completed OHLCV bars and non-credential contract specs into:
  output/mt5_lake/<SYMBOL>_<TF>.parquet
  output/mt5_lake/specs.json

Usage:
    python quant_lab/sync_mt5_data.py --symbols ETHUSD BTCUSD EURAUD GBPJPY --tfs D1 H4 H1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import retail_quant_engine as rqe

LAKE = ROOT / "output" / "mt5_lake"
TF_MAP = {
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}
BAR_CAPS = {"M15": 25000, "M30": 20000, "H1": 20000, "H4": 15000, "D1": 6000}


def sync(symbols: list[str], tfs: list[str]) -> None:
    LAKE.mkdir(parents=True, exist_ok=True)
    if not mt5.initialize():
        raise SystemExit(f"mt5.initialize() failed: {mt5.last_error()}")
    specs = {}
    try:
        for sym in symbols:
            if not mt5.symbol_select(sym, True):
                print(f"SKIP {sym}: not found")
                continue
            info = mt5.symbol_info(sym)
            tick = mt5.symbol_info_tick(sym)
            px = tick.ask if (tick and tick.ask > 0) else 0.0
            margin_min = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, info.volume_min, px) if px > 0 else None
            # Exact USD value per 1.0 price-unit move per 1.0 lot:
            # Some brokers (e.g., FundingPips XAUUSD) report wrong trade_tick_value_loss (0.01 vs 1.00).
            if getattr(info, "currency_profit", "") == "USD" and info.trade_contract_size > 0:
                pt_usd = float(info.trade_contract_size)
            elif info.trade_tick_size > 0 and info.trade_tick_value_loss > 0:
                pt_usd = float(info.trade_tick_value_loss / info.trade_tick_size)
            else:
                pt_usd = float(info.trade_contract_size)
            specs[sym] = {
                "digits": info.digits, "point": info.point, "tick_size": info.trade_tick_size,
                "contract_size": info.trade_contract_size, "point_usd": round(pt_usd, 6),
                "volume_min": info.volume_min, "volume_step": info.volume_step, "volume_max": info.volume_max,
                "margin_min_usd": round(margin_min, 2) if margin_min is not None else None,
                "swap_long": info.swap_long, "swap_short": info.swap_short,
                "swap_mode": info.swap_mode, "rollover3days": info.swap_rollover3days,
            }
            for tf in tfs:
                rates = mt5.copy_rates_from_pos(sym, TF_MAP[tf], 1, BAR_CAPS[tf])
                if rates is None or len(rates) == 0:
                    print(f"  {sym} {tf}: no data")
                    continue
                df = pd.DataFrame(rates)
                idx = pd.DatetimeIndex(pd.to_datetime(df["time"], unit="s", utc=True))
                if tf == "D1":
                    idx = idx.normalize()
                df.index = idx
                df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "tick_volume": "Volume", "spread": "Spread"})
                df = rqe.normalize_ohlcv(df[["Open", "High", "Low", "Close", "Volume", "Spread"]], tf)
                out_p = LAKE / f"{sym}_{tf}.parquet"
                df.to_parquet(out_p)
                print(f"  OK {sym:7s} {tf:3s}: {len(df):5d} bars ({df.index[0].date()} -> {df.index[-1].date()}) -> {out_p.name}")
    finally:
        mt5.shutdown()
    (LAKE / "specs.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
    print(f"Saved {len(specs)} specs -> {LAKE / 'specs.json'}")


def main():
    ap = argparse.ArgumentParser(description="Export MT5 completed bars to local Parquet data lake")
    ap.add_argument("--symbols", nargs="+", default=["ETHUSD", "BTCUSD", "EURAUD", "GBPJPY"])
    ap.add_argument("--tfs", nargs="+", choices=list(TF_MAP.keys()), default=["D1", "H4"])
    args = ap.parse_args()
    sync(args.symbols, args.tfs)


if __name__ == "__main__":
    main()
