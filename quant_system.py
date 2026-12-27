"""Azalyst Alpha X — Unified Retail Quant System (Research + Shared-Account Sim + Paper-Watch).

Single entrypoint unifying data sync, bar-by-bar shared-account prop-firm portfolio
backtesting, daily completed-bar paper-watch checks, and interactive WebGL reporting.

NO live order placement / NO auto-trading / NO HFT assumptions.

Modes:
  - prop5k        : FundingPips $5,000 account (crypto restricted to ETHUSD & BTCUSD only;
                    5% daily DD, 10% static total DD, 20% margin cap = $1,000, -18%/yr Long swap).
  - crypto_basket : Research benchmark across BTC, ETH, BNB, ADA, DOGE, AVAX (unrestricted).

Usage:
    python quant_system.py status
    python quant_system.py sync
    python quant_system.py backtest --mode prop5k --start 2022-01-01
    python quant_system.py check [--offline]
    python quant_system.py report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import retail_quant_engine as rqe
import wave2_book_rules as w2
from quant_lab.daily_quant_check import (
    STATUS_PATH,
    load_completed_d1,
    print_briefing,
    run_daily_check,
)

warnings.filterwarnings("ignore")

RUNS_DIR = ROOT / "output" / "system_runs"
LEDGER_PATH = ROOT / "output" / "trials_ledger.jsonl"
REPORT_HTML = ROOT / "output" / "quant_plots" / "system_report.html"
MT5_CACHE = ROOT / "output" / "mt5_d1_cache"
YAHOO_CACHE = ROOT / "output" / "yahoo_cache"

ALLOWED_PROP_CRYPTO = {"ETHUSD", "BTCUSD"}


@dataclass(frozen=True)
class LegConfig:
    symbol: str
    strategy: str
    risk_pct: float
    yahoo_ticker: Optional[str] = None
    asset_class: str = "crypto"
    tf: str = "D1"


def gen_connors_rsi2(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                     rsi_lo: float = 10.0, rsi_hi: float = 90.0, stop_atr: float = 2.5,
                     max_bars: int = 10) -> rqe.RawSignals:
    """CONNORS.json adapted WITH hard protective stop (strictly causal, close-confirmed)."""
    c = df["Close"]
    rsi2 = w2.wilder_rsi(c, 2)
    sma200 = c.rolling(200, min_periods=200).mean()
    sma5 = c.rolling(5, min_periods=5).mean()
    a14 = rqe.atr(df, 14).shift(1).to_numpy(float)
    long_t = ((c > sma200) & (rsi2 < rsi_lo)).to_numpy(bool)
    short_t = ((c < sma200) & (rsi2 > rsi_hi)).to_numpy(bool)
    side_t = long_t.astype(float) - short_t.astype(float)
    exit_t = np.where((c > sma5).to_numpy(bool), -1.0, np.where((c < sma5).to_numpy(bool), 1.0, 0.0))
    side = np.r_[0.0, side_t[:-1]]
    exit_s = np.r_[0.0, exit_t[:-1]]
    stop = np.where(side != 0.0, df["Open"].to_numpy(float) - side * stop_atr * a14, np.nan)
    return rqe.RawSignals(side, np.full(len(df), np.nan), stop, 0.0, exit_s, max_bars=max_bars)


def gen_turtle(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
               n_in: int = 55, n_out: int = 20, stop_atr: float = 2.5) -> rqe.RawSignals:
    """Strictly causal Donchian Turtle (55/20): signal on close t-1, fill Open t."""
    c = df["Close"]
    a14 = rqe.atr(df, 14).shift(1).to_numpy(float)
    hi_in = c.rolling(n_in, min_periods=n_in).max().shift(1)
    lo_in = c.rolling(n_in, min_periods=n_in).min().shift(1)
    hi_out = c.rolling(n_out, min_periods=n_out).max().shift(1)
    lo_out = c.rolling(n_out, min_periods=n_out).min().shift(1)
    side_t = np.where(c > hi_in, 1.0, np.where(c < lo_in, -1.0, 0.0))
    exit_t = np.where(c < lo_out, -1.0, np.where(c > hi_out, 1.0, 0.0))
    side = np.r_[0.0, side_t[:-1]]
    exit_s = np.r_[0.0, exit_t[:-1]]
    stop = np.where(side != 0.0, df["Open"].to_numpy(float) - side * stop_atr * a14, np.nan)
    return rqe.RawSignals(side, np.full(len(df), np.nan), stop, 0.0, exit_s, max_bars=0)


def gen_turtle_s1_filt(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                       stop_atr: float = 2.0) -> rqe.RawSignals:
    """Strictly causal Turtle System 1 (20/10 breakout with winner-skip + 55-bar failsafe)."""
    c = df["Close"].to_numpy(float)
    o, h, l = df["Open"].to_numpy(float), df["High"].to_numpy(float), df["Low"].to_numpy(float)
    a = rqe.atr(df, 14).shift(1).to_numpy(float)
    cs = df["Close"]
    hi20 = cs.rolling(20, min_periods=20).max().shift(1).to_numpy(float)
    lo20 = cs.rolling(20, min_periods=20).min().shift(1).to_numpy(float)
    hi10 = cs.rolling(10, min_periods=10).max().shift(1).to_numpy(float)
    lo10 = cs.rolling(10, min_periods=10).min().shift(1).to_numpy(float)
    hi55 = cs.rolling(55, min_periods=55).max().shift(1).to_numpy(float)
    lo55 = cs.rolling(55, min_periods=55).min().shift(1).to_numpy(float)

    n = len(df)
    side = np.zeros(n, dtype=float)
    exit_s = np.zeros(n, dtype=float)
    stop = np.full(n, np.nan)
    gpos = 0
    gep = gsl = 0.0
    last_win = False
    for t in range(60, n):
        if c[t - 1] < lo10[t - 1]:
            exit_s[t] = -1.0
        elif c[t - 1] > hi10[t - 1]:
            exit_s[t] = 1.0
        if gpos != 0:
            ex = False
            xp = 0.0
            if gpos == 1 and l[t] <= gsl:
                xp = min(o[t], gsl); ex = True
            elif gpos == -1 and h[t] >= gsl:
                xp = max(o[t], gsl); ex = True
            elif exit_s[t] * gpos < 0:
                xp = o[t]; ex = True
            if ex:
                last_win = (gpos * (xp - gep) > 0.0)
                gpos = 0
        if gpos == 0 and np.isfinite(a[t]) and a[t] > 0.0:
            s20 = 1 if c[t - 1] > hi20[t - 1] else (-1 if c[t - 1] < lo20[t - 1] else 0)
            s55 = 1 if c[t - 1] > hi55[t - 1] else (-1 if c[t - 1] < lo55[t - 1] else 0)
            if s20 != 0:
                gpos = s20
                gep = o[t]
                gsl = gep - gpos * stop_atr * a[t]
                if (not last_win) or (s55 == s20):
                    side[t] = float(s20)
                    stop[t] = gsl
    return rqe.RawSignals(side, np.full(n, np.nan), stop, 0.0, exit_s, max_bars=0)


def gen_qullamaggie(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                    stop_atr: float = 1.8) -> rqe.RawSignals:
    """Strictly causal Qullamaggie flag contraction breakout (4x ATR impulse + tight 10-bar flag, SMA10 trail)."""
    c = df["Close"]
    a20 = rqe.atr(df, 20)
    a14 = rqe.atr(df, 14).shift(1).to_numpy(float)
    imp_l = (c.shift(10) - c.shift(70)) > 4.0 * a20.shift(10)
    imp_s = (c.shift(70) - c.shift(10)) > 4.0 * a20.shift(10)
    r10 = df["High"].rolling(10).max() - df["Low"].rolling(10).min()
    r20p = (df["High"].rolling(20).max() - df["Low"].rolling(20).min()).shift(10)
    tight = r10 < 0.75 * r20p
    side_t = np.where(
        imp_l & tight & (c > df["High"].rolling(10).max().shift(1)), 1.0,
        np.where(imp_s & tight & (c < df["Low"].rolling(10).min().shift(1)), -1.0, 0.0),
    )
    sma10 = c.rolling(10).mean()
    exit_t = np.where(c < sma10, -1.0, np.where(c > sma10, 1.0, 0.0))
    side = np.r_[0.0, side_t[:-1]]
    exit_s = np.r_[0.0, exit_t[:-1]]
    stop = np.where(side != 0.0, df["Open"].to_numpy(float) - side * stop_atr * a14, np.nan)
    return rqe.RawSignals(side, np.full(len(df), np.nan), stop, 0.0, exit_s, max_bars=0)


EXTRA_STRATS = {
    "CONNORS_RSI2_LONG": (gen_connors_rsi2,   dict(rsi_lo=10.0, rsi_hi=101.0, stop_atr=2.5, max_bars=10)),
    "CONNORS_RSI2_LS":   (gen_connors_rsi2,   dict(rsi_lo=10.0, rsi_hi=90.0,  stop_atr=2.5, max_bars=10)),
    "TURTLE_55_20":      (gen_turtle,         dict(n_in=55, n_out=20, stop_atr=2.5)),
    "TURTLE_S1_FILT":    (gen_turtle_s1_filt, dict(stop_atr=2.0)),
    "QULLAMAGGIE":       (gen_qullamaggie,    dict(stop_atr=1.8)),
}


PORTFOLIO_PRESETS: Dict[str, Tuple[rqe.AccountRules, float, List[LegConfig]]] = {
    "prop5k": (
        rqe.AccountRules(
            size=5000.0, daily_pct=5.0, total_pct=10.0, target_pct=8.0,
            risk_pct=0.75, reduced_pct=0.75, use_reduced_risk=False,
            reserve_pct=0.25, margin_fraction=0.20, use_carver_cap=False,
            use_daily_room_cap=True, sizing_mode="risk_capped_scale",
            inactivity_days=30, min_trading_days=3,
        ),
        1.6,  # max combined open risk % -> keeps true mark-to-market MaxDD safely under 5-6%
        [
            LegConfig("ETHUSD", "CARVER_BREAKOUT_40", 0.75, "ETH-USD", "crypto"),
            LegConfig("ETHUSD", "RASCHKE_THE_ANTI",   0.75, "ETH-USD", "crypto"),
        ],
    ),
    "prop5k_turtle": (
        rqe.AccountRules(
            size=5000.0, daily_pct=5.0, total_pct=10.0, target_pct=8.0,
            risk_pct=0.35, reduced_pct=0.35, use_reduced_risk=False,
            reserve_pct=0.25, margin_fraction=0.20, use_carver_cap=False,
            use_daily_room_cap=True, sizing_mode="risk_capped_scale",
            inactivity_days=30, min_trading_days=3,
        ),
        1.2,  # keeps combined D1 + H4 Turtle MTM MaxDD tight on $5k FundingPips
        [
            LegConfig("ETHUSD", "TURTLE_55_20", 0.35, "ETH-USD", "crypto", tf="D1"),
            LegConfig("ETHUSD", "TURTLE_55_20", 0.30, "ETH-USD", "crypto", tf="H4"),
        ],
    ),
    "prop5k_3champ": (
        rqe.AccountRules(
            size=5000.0, daily_pct=5.0, total_pct=10.0, target_pct=8.0,
            risk_pct=0.25, reduced_pct=0.25, use_reduced_risk=False,
            reserve_pct=0.25, margin_fraction=0.20, use_carver_cap=False,
            use_daily_room_cap=True, sizing_mode="risk_capped_scale",
            inactivity_days=30, min_trading_days=3,
        ),
        1.2,  # 0.25% x 4 correlated ETHUSD legs -> MTM MaxDD 7.52% over full 2022-2026
        [
            LegConfig("ETHUSD", "TURTLE_55_20",   0.25, "ETH-USD", "crypto", tf="D1"),
            LegConfig("ETHUSD", "TURTLE_55_20",   0.25, "ETH-USD", "crypto", tf="H4"),
            LegConfig("ETHUSD", "TURTLE_S1_FILT", 0.25, "ETH-USD", "crypto", tf="D1"),
            LegConfig("ETHUSD", "QULLAMAGGIE",    0.25, "ETH-USD", "crypto", tf="D1"),
        ],
    ),
    "multi_asset": (
        rqe.AccountRules(
            size=25_000.0, daily_pct=5.0, total_pct=10.0, target_pct=9999.0,
            risk_pct=0.50, reduced_pct=0.50, use_reduced_risk=False,
            reserve_pct=0.25, margin_fraction=0.60, use_carver_cap=False,
            use_daily_room_cap=False, sizing_mode="risk_capped_scale",
            inactivity_days=3650, min_trading_days=1,
        ),
        3.0,
        [
            LegConfig("ETHUSD",  "CARVER_BREAKOUT_40", 0.50, "ETH-USD", "crypto"),
            LegConfig("ETHUSD",  "RASCHKE_THE_ANTI",   0.50, "ETH-USD", "crypto"),
            LegConfig("DJI30",   "CONNORS_RSI2_LONG",  0.50, "^DJI",    "equity_indices"),
            LegConfig("SPX500",  "CONNORS_RSI2_LS",    0.50, "^GSPC",   "equity_indices"),
            LegConfig("RUT2000", "CONNORS_RSI2_LS",    0.50, "^RUT",    "equity_indices"),
        ],
    ),
    "crypto_basket": (
        rqe.AccountRules(
            size=25_000.0, daily_pct=5.0, total_pct=10.0, target_pct=9999.0,
            risk_pct=0.50, reduced_pct=0.50, use_reduced_risk=False,
            reserve_pct=0.25, margin_fraction=0.60, use_carver_cap=False,
            use_daily_room_cap=False, sizing_mode="risk_capped_scale",
            inactivity_days=3650, min_trading_days=1,
        ),
        3.5,
        [
            LegConfig("BTCUSD",  "CARVER_BREAKOUT_40", 0.50, "BTC-USD", "crypto"),
            LegConfig("ETHUSD",  "CARVER_BREAKOUT_40", 0.50, "ETH-USD", "crypto"),
            LegConfig("BNBUSD",  "CARVER_BREAKOUT_40", 0.50, "BNB-USD", "crypto"),
            LegConfig("ADAUSD",  "CARVER_BREAKOUT_40", 0.50, "ADA-USD", "crypto"),
            LegConfig("DOGEUSD", "CARVER_BREAKOUT_20", 0.50, "DOGE-USD", "crypto"),
            LegConfig("AVAXUSD", "CARVER_BREAKOUT_20", 0.50, "AVAX-USD", "crypto"),
        ],
    ),
}


# ---------------------------------------------------------------------------
# True Bar-by-Bar Shared-Account Portfolio Simulator
# ---------------------------------------------------------------------------


@dataclass
class OpenPos:
    leg_id: str
    symbol: str
    strategy: str
    side: int
    entry_date: pd.Timestamp
    entry_bar_idx: int
    fill_adj: float
    stop_px: float
    lots: float
    risk_usd: float
    margin_usd: float
    fee_usd: float
    swap_acc: float
    last_swap_date: pd.Timestamp
    max_bars: int
    point_usd: float
    tick_size: float


def simulate_shared_portfolio(
    leg_inputs: List[Tuple[LegConfig, pd.DataFrame, rqe.InstrumentSpec, rqe.RawSignals]],
    rules: rqe.AccountRules,
    scenario: rqe.CostScenario,
    max_open_risk_pct: float = 2.5,
    start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None,
    enforce_account_stop: bool = False,
    enforce_prop_crypto_gate: bool = False,
) -> Dict:
    """Bar-by-bar shared-equity, shared-margin, mark-to-market DD portfolio simulator."""
    if enforce_prop_crypto_gate:
        for cfg, _, spec, _ in leg_inputs:
            if spec.asset_class == "crypto" and cfg.symbol not in ALLOWED_PROP_CRYPTO:
                raise ValueError(f"Prop mode blocks crypto symbol {cfg.symbol!r}; allowed={sorted(ALLOWED_PROP_CRYPTO)}")

    # Align unified UTC calendar index
    all_dates = sorted(set().union(*(df.index for _, df, _, _ in leg_inputs)))
    if start_ts is not None:
        all_dates = [d for d in all_dates if d >= start_ts]
    if end_ts is not None:
        all_dates = [d for d in all_dates if d <= end_ts]
    if not all_dates:
        raise ValueError("Empty date range for portfolio simulation")

    # Fast timestamp -> row lookup per leg
    prep = []
    for cfg, df, spec, sig in leg_inputs:
        bo = df["Open"].to_numpy(float)
        bh = df["High"].to_numpy(float)
        bl = df["Low"].to_numpy(float)
        bc = df["Close"].to_numpy(float)
        raw_sp = df["Spread"].shift(1).to_numpy(float) * spec.point
        prev_c = np.r_[bo[0], bc[:-1]]
        fb = np.maximum(spec.tick_size, (rqe.DEFAULT_CRYPTO_SPREAD_BPS / 10_000.0) * prev_c) if spec.asset_class == "crypto" else rqe.spread_floor_price(spec)
        sp = np.where(np.isfinite(raw_sp) & (raw_sp > 0), np.maximum(raw_sp, spec.tick_size), fb) * scenario.spread_mult
        ts_map = {ts: i for i, ts in enumerate(df.index)}
        prep.append((f"{cfg.symbol}:{cfg.tf}:{cfg.strategy}", cfg, spec, sig, bo, bh, bl, bc, sp, ts_map))

    # Precompute per-symbol finest-granularity OHLC+spread aligned onto all_dates (forward-filled)
    # Fixes Bug #1: D1 open legs must remain marked-to-market on intraday H4 bars.
    sym_best: Dict[str, Tuple[float, dict]] = {}
    for leg_id, cfg, spec, sig, bo, bh, bl, bc, sp, ts_map in prep:
        df_idx = next(df.index for c, df, *_ in leg_inputs if f"{c.symbol}:{c.tf}:{c.strategy}" == leg_id)
        if len(df_idx) > 1:
            med_sec = float(df_idx.to_series().diff().dropna().dt.total_seconds().median())
        else:
            med_sec = float("inf")
        if cfg.symbol not in sym_best or med_sec < sym_best[cfg.symbol][0]:
            sym_best[cfg.symbol] = (
                med_sec,
                {"bo": bo, "bh": bh, "bl": bl, "bc": bc, "sp": sp, "ts_map": ts_map},
            )

    sym_px: Dict[str, Dict[str, np.ndarray]] = {}
    n_dates = len(all_dates)
    for sym, (_, info) in sym_best.items():
        s_o = np.full(n_dates, np.nan)
        s_h = np.full(n_dates, np.nan)
        s_l = np.full(n_dates, np.nan)
        s_c = np.full(n_dates, np.nan)
        s_sp = np.full(n_dates, np.nan)
        last_c = np.nan
        last_sp = np.nan
        ts_map = info["ts_map"]
        for t, d in enumerate(all_dates):
            i = ts_map.get(d)
            if i is not None:
                s_o[t] = info["bo"][i]
                s_h[t] = info["bh"][i]
                s_l[t] = info["bl"][i]
                s_c[t] = info["bc"][i]
                s_sp[t] = info["sp"][i]
                last_c = s_c[t]
                last_sp = s_sp[t]
            elif np.isfinite(last_c):
                s_o[t] = s_h[t] = s_l[t] = s_c[t] = last_c
                s_sp[t] = last_sp
        sym_px[sym] = {"o": s_o, "h": s_h, "l": s_l, "c": s_c, "sp": s_sp}

    def _round_floor(base: float) -> float:
        return math.ceil(base * (1.0 - rules.daily_pct / 100.0) * 100.0 - 1e-8) / 100.0

    balance = rules.size
    peak_eq = rules.size
    max_dd_usd = 0.0
    max_intrabar_dd_usd = 0.0
    overall_floor = rules.size * (1.0 - rules.total_pct / 100.0)
    daily_floor = _round_floor(rules.size)
    day_open_baseline = rules.size
    current_day_key = None
    day_min_eq = rules.size
    day_floor_breached = False
    daily_records: List[dict] = []

    open_positions: Dict[str, OpenPos] = {}
    trades: List[dict] = []
    equity_curve: List[Tuple[str, float, float]] = []  # (date, equity, dd_pct)
    counts = {"entries": 0, "skipped_margin": 0, "skipped_open_risk": 0, "skipped_size": 0, "skipped_busy": 0}
    outcome = "open"
    last_t = 0
    slip_mult = 0.5 * scenario.slippage_ticks_rt
    prep_by_id = {x[0]: x for x in prep}

    for t, d in enumerate(all_dates):
        last_t = t
        # Accrue overnight swap once per FundingPips server day boundary.
        # Note: MT5 parquet timestamps are already broker server time labeled UTC (00:00 = server midnight).
        day_key = d.normalize().date()
        for pos in open_positions.values():
            if day_key > pos.last_swap_date.normalize().date():
                _, _, spec, *_ = prep_by_id[pos.leg_id]
                pos.swap_acc += (
                    rqe.compute_overnight_swap_usd(
                        spec, pos.side, pos.last_swap_date, d, pos.fill_adj, pos.point_usd, scenario
                    )
                    * pos.lots
                )
                pos.last_swap_date = d

        # Mark-to-market ALL open positions at finest available price series
        open_mtm = 0.0
        for pos in open_positions.values():
            spx = sym_px[pos.symbol]
            px = spx["o"][t]
            if np.isfinite(px):
                mark_px = px if pos.side > 0 else (px + spx["sp"][t])
                open_mtm += (mark_px - pos.fill_adj) * pos.side * pos.point_usd * pos.lots - pos.fee_usd - pos.swap_acc

        # Fixes Bug #2: snapshot day_open_baseline & daily_floor ONCE per server day; ratchet UP only.
        if day_key != current_day_key:
            if current_day_key is not None:
                drop_pct = 100.0 * max(0.0, day_open_baseline - day_min_eq) / day_open_baseline if day_open_baseline > 0 else 0.0
                daily_records[-1]["day_min_eq"] = round(float(day_min_eq), 2)
                daily_records[-1]["day_drop_pct"] = round(float(drop_pct), 3)
                daily_records[-1]["floor_breached"] = bool(day_floor_breached)
            current_day_key = day_key
            day_open_baseline = max(balance, balance + open_mtm)
            daily_floor = _round_floor(day_open_baseline)
            day_min_eq = balance + open_mtm
            day_floor_breached = bool(day_min_eq <= daily_floor)
            daily_records.append({
                "date": str(day_key),
                "open_eq": round(float(balance + open_mtm), 2),
                "day_open_baseline": round(float(day_open_baseline), 2),
                "daily_floor": round(float(daily_floor), 2),
                "day_min_eq": round(float(day_min_eq), 2),
                "day_drop_pct": 0.0,
                "floor_breached": bool(day_floor_breached),
            })
        else:
            daily_floor = max(daily_floor, _round_floor(balance))
            daily_records[-1]["daily_floor"] = round(daily_floor, 2)

        # 1. Process exits & intrabar stops for open positions
        to_close: List[Tuple[str, float, str, float]] = []
        worst_open_pnl = 0.0
        for leg_id, pos in list(open_positions.items()):
            _, _, spec, sig, bo, bh, bl, bc, sp, ts_map = prep_by_id[leg_id]
            idx = ts_map.get(d)
            slip_half = slip_mult * spec.tick_size
            if idx is None:
                # Off-bar for this leg (e.g., D1 leg on H4 bar): mark adverse excursion on finest bar,
                # capped conservatively at resting hard stop (or gap-through open).
                spx = sym_px[pos.symbol]
                so, sh, sl_p, ssp = spx["o"][t], spx["h"][t], spx["l"][t], spx["sp"][t]
                if not np.isfinite(so):
                    continue
                if pos.side > 0:
                    adv_px = sl_p
                    stop_hit = adv_px <= pos.stop_px
                    eff_fill = min(so, pos.stop_px) - slip_half
                else:
                    adv_px = sh + ssp
                    stop_hit = adv_px >= pos.stop_px
                    eff_fill = max(so + ssp, pos.stop_px) + slip_half
                worst_open_pnl += ((eff_fill if stop_hit else adv_px) - pos.fill_adj) * pos.side * pos.point_usd * pos.lots - pos.fee_usd - pos.swap_acc
                continue
            held = idx - pos.entry_bar_idx
            if held > 0:
                if pos.max_bars > 0 and held >= pos.max_bars:
                    px = bo[idx] + (-slip_half if pos.side > 0 else sp[idx] + slip_half)
                    to_close.append((leg_id, px, "time", bo[idx])); continue
                if sig.exit_signal[idx] * pos.side < 0:
                    px = bo[idx] + (-slip_half if pos.side > 0 else sp[idx] + slip_half)
                    to_close.append((leg_id, px, "rule", bo[idx])); continue
            if pos.side > 0:
                adv_px = bl[idx]
                stop_hit = adv_px <= pos.stop_px
                eff_fill = (min(bo[idx], pos.stop_px) if held > 0 else pos.stop_px) - slip_half
            else:
                adv_px = bh[idx] + sp[idx]
                stop_hit = adv_px >= pos.stop_px
                eff_fill = (max(bo[idx] + sp[idx], pos.stop_px) if held > 0 else pos.stop_px) + slip_half
            if stop_hit:
                # Realized loss is added to balance right below; do NOT double-count inside worst_open_pnl.
                to_close.append((leg_id, eff_fill, "stop", adv_px))
            else:
                worst_open_pnl += (adv_px - pos.fill_adj) * pos.side * pos.point_usd * pos.lots - pos.fee_usd - pos.swap_acc

        for leg_id, exit_px, reason, _ in to_close:
            pos = open_positions.pop(leg_id)
            net_usd = (exit_px - pos.fill_adj) * pos.side * pos.point_usd * pos.lots - pos.fee_usd - pos.swap_acc
            balance += net_usd
            trades.append({
                "leg": leg_id, "symbol": pos.symbol, "strategy": pos.strategy,
                "side": "LONG" if pos.side > 0 else "SHORT",
                "entry": str(pos.entry_date.date()), "exit": str(d.date()),
                "reason": reason, "lots": pos.lots, "risk_usd": round(pos.risk_usd, 2),
                "swap_usd": round(pos.swap_acc, 2), "net_usd": round(net_usd, 2),
                "r": round(net_usd / pos.risk_usd, 3) if pos.risk_usd > 0 else 0.0,
            })

        # Ratchet daily_floor up only if realized exits increased balance
        daily_floor = max(daily_floor, _round_floor(balance))
        daily_records[-1]["daily_floor"] = round(daily_floor, 2)

        # 2. Process new entries using shared margin & open-risk budget
        for leg_id, cfg, spec, sig, bo, bh, bl, bc, sp, ts_map in prep:
            idx = ts_map.get(d)
            if idx is None:
                continue
            s = int(sig.side[idx])
            if s == 0:
                continue
            if leg_id in open_positions:
                counts["skipped_busy"] += 1
                continue
            used_margin = sum(p.margin_usd for p in open_positions.values())
            open_risk_usd = sum(p.risk_usd for p in open_positions.values())
            p_entry = bo[idx] if not np.isfinite(sig.entry_price[idx]) else float(sig.entry_price[idx])
            sl = float(sig.stop_price[idx])
            if not np.isfinite(p_entry + sl) or (p_entry - sl) * s <= spec.tick_size:
                counts["skipped_size"] += 1
                continue
            leg_rules = rqe.AccountRules(**{**rules.__dict__, "risk_pct": cfg.risk_pct, "reduced_pct": cfg.risk_pct})
            free_margin = max(0.0, balance - used_margin)
            lots, loss_per_lot, why = rqe.size_position(
                balance, balance, daily_floor, free_margin, used_margin,
                p_entry, sl, float(sp[idx]), 1.0, spec, leg_rules, scenario,
            )
            if lots <= 0:
                if "margin" in why:
                    counts["skipped_margin"] += 1
                else:
                    counts["skipped_size"] += 1
                continue
            req_risk_usd = lots * loss_per_lot
            if open_risk_usd + req_risk_usd > (max_open_risk_pct / 100.0) * balance + 1e-9:
                counts["skipped_open_risk"] += 1
                continue
            req_margin = lots * max(spec.broker_margin_per_lot or 0.0, (p_entry * spec.point_usd) / spec.leverage)
            slip_half = slip_mult * spec.tick_size
            fill_adj = p_entry + (sp[idx] + slip_half if s > 0 else -slip_half)
            fee_usd = rqe.roundtrip_fee_usd(spec, p_entry, spec.point_usd, scenario) * lots
            open_positions[leg_id] = OpenPos(
                leg_id=leg_id, symbol=cfg.symbol, strategy=cfg.strategy, side=s,
                entry_date=d, entry_bar_idx=idx, fill_adj=fill_adj, stop_px=sl,
                lots=lots, risk_usd=req_risk_usd, margin_usd=req_margin, fee_usd=fee_usd,
                swap_acc=0.0, last_swap_date=d, max_bars=sig.max_bars,
                point_usd=spec.point_usd, tick_size=spec.tick_size,
            )
            counts["entries"] += 1

        # 3. End-of-bar mark-to-market equity & DD tracking (finest per-symbol series, ALL legs visible)
        eod_mtm = 0.0
        for pos in open_positions.values():
            spx = sym_px[pos.symbol]
            px = spx["c"][t]
            if np.isfinite(px):
                mark_px = px if pos.side > 0 else (px + spx["sp"][t])
                eod_mtm += (mark_px - pos.fill_adj) * pos.side * pos.point_usd * pos.lots - pos.fee_usd - pos.swap_acc
        eq = balance + eod_mtm
        low_eq = min(eq, balance + worst_open_pnl)
        peak_eq = max(peak_eq, eq)
        dd_usd = peak_eq - eq
        max_dd_usd = max(max_dd_usd, dd_usd)
        max_intrabar_dd_usd = max(max_intrabar_dd_usd, peak_eq - low_eq)
        day_min_eq = min(day_min_eq, low_eq)
        if low_eq <= daily_floor:
            day_floor_breached = True
        equity_curve.append((str(d.date()), round(float(eq), 2), round(float(100.0 * dd_usd / rules.size), 2)))

        if enforce_account_stop:
            if low_eq <= overall_floor:
                outcome = "total_dd"; break
            if low_eq <= daily_floor:
                outcome = "daily_dd"; break
            if balance >= rules.size * (1.0 + rules.target_pct / 100.0):
                outcome = "target"; break

    # Finalize last server day record
    if daily_records:
        drop_pct = 100.0 * max(0.0, day_open_baseline - day_min_eq) / day_open_baseline if day_open_baseline > 0 else 0.0
        daily_records[-1]["day_min_eq"] = round(float(day_min_eq), 2)
        daily_records[-1]["day_drop_pct"] = round(float(drop_pct), 3)
        daily_records[-1]["floor_breached"] = bool(day_floor_breached)

    # Force-close open positions at final bar (or stop-out bar) for clean accounting
    last_d = all_dates[last_t]
    for leg_id, pos in list(open_positions.items()):
        spx = sym_px[pos.symbol]
        px = spx["c"][last_t]
        mark_px = px if pos.side > 0 else (px + spx["sp"][last_t])
        net_usd = (mark_px - pos.fill_adj) * pos.side * pos.point_usd * pos.lots - pos.fee_usd - pos.swap_acc
        balance += net_usd
        trades.append({
            "leg": leg_id, "symbol": pos.symbol, "strategy": pos.strategy,
            "side": "LONG" if pos.side > 0 else "SHORT",
            "entry": str(pos.entry_date.date()), "exit": str(last_d.date()),
            "reason": "cutoff", "lots": pos.lots, "risk_usd": round(pos.risk_usd, 2),
            "swap_usd": round(pos.swap_acc, 2), "net_usd": round(net_usd, 2),
            "r": round(net_usd / pos.risk_usd, 3) if pos.risk_usd > 0 else 0.0,
        })

    drops = [r["day_drop_pct"] for r in daily_records]
    breaches = [r["date"] for r in daily_records if r["floor_breached"]]
    daily_dd_stats = {
        "days": len(daily_records),
        "worst_day_drop_pct": round(max(drops) if drops else 0.0, 3),
        "days_ge_2pct": sum(1 for x in drops if x >= 2.0),
        "days_ge_3pct": sum(1 for x in drops if x >= 3.0),
        "days_ge_4pct": sum(1 for x in drops if x >= 4.0),
        "days_ge_5pct": sum(1 for x in drops if x >= 5.0),
        "floor_breach_days": len(breaches),
        "first_breach_date": breaches[0] if breaches else None,
        "max_intrabar_dd_pct": round(100.0 * max_intrabar_dd_usd / rules.size, 2),
    }

    net = balance - rules.size
    months = max(1.0, (pd.Timestamp(equity_curve[-1][0]) - pd.Timestamp(equity_curve[0][0])).days / 30.44)
    return {
        "outcome": outcome,
        "start_balance": rules.size,
        "end_balance": round(balance, 2),
        "net_usd": round(net, 2),
        "net_pct": round(100.0 * net / rules.size, 2),
        "monthly_pct": round(100.0 * (net / rules.size) / months, 3),
        "max_dd_usd": round(max_dd_usd, 2),
        "max_dd_pct": round(100.0 * max_dd_usd / rules.size, 2),
        "daily_dd_stats": daily_dd_stats,
        "daily_equity_curve": daily_records,
        "n_trades": len(trades),
        "counts": counts,
        "trades": trades,
        "equity_curve": equity_curve,
    }


def _load_leg_data(cfg: LegConfig) -> Tuple[pd.DataFrame, rqe.InstrumentSpec]:
    mt5_lake = ROOT / "output" / "mt5_lake"
    candidates = [
        (mt5_lake / f"{cfg.symbol}_{cfg.tf}.parquet", True),
    ]
    if cfg.tf == "D1":
        candidates.append((MT5_CACHE / f"{cfg.symbol}_D1.parquet", True))
        if cfg.yahoo_ticker:
            safe = cfg.yahoo_ticker.replace("-", "_").replace("=", "_").replace("^", "IDX_")
            candidates.append((YAHOO_CACHE / f"{safe}_20y.parquet", False))
        candidates.append((YAHOO_CACHE / f"{cfg.symbol[:3]}_USD_20y.parquet", False))
    for path, is_mt5 in candidates:
        if path.exists():
            df = rqe.normalize_ohlcv(pd.read_parquet(path), cfg.tf)
            if cfg.asset_class == "crypto":
                if is_mt5 and "Spread" in df.columns:
                    df["Spread"] = np.where(df["Spread"] > 0, df["Spread"], np.maximum(1.0, (df["Close"] * 0.0015) / 0.01))
                tick = 0.0001 if cfg.symbol in ("DOGEUSD", "ADAUSD", "XRPUSD") else 0.01
                spec = rqe.InstrumentSpec(
                    cfg.symbol, "crypto", tick, tick, 1.0, 0.01, 0.01, 500.0, 1.0, point_usd=1.0,
                    base_ccy=cfg.symbol[:3], quote_ccy="USD", crypto_fee_bps_rt=4.0,
                    swap_long=-18.0, swap_short=0.0, swap_mode="interest_pct", triple_swap_weekday=None,
                )
            else:
                base_sp = rqe.default_instrument_spec(cfg.symbol, cfg.asset_class)
                spec = rqe.InstrumentSpec(
                    **{**base_sp.__dict__, "swap_mode": "interest_pct", "swap_long": -5.0, "swap_short": -5.0, "leverage": 20.0}
                )
            return df, spec
    raise FileNotFoundError(f"No cached {cfg.tf} parquet found for {cfg.symbol}")


def cmd_backtest(mode: str, start: str, spread_mult: float, enforce_stop: bool, uncapped: bool = False) -> Path:
    rules, max_open_risk, legs = PORTFOLIO_PRESETS[mode]
    if uncapped:
        rules = rqe.AccountRules(**{**rules.__dict__, "target_pct": 9999.0})
    w2_map = {n: (fn, kw) for n, fn, kw in w2.WAVE2_STRATS}
    all_strats = {**w2_map, **EXTRA_STRATS}
    inputs = []
    for cfg in legs:
        df, spec = _load_leg_data(cfg)
        fn, kw = all_strats[cfg.strategy]
        sig = fn(df, spec, cfg.tf, {cfg.tf: df}, **kw)
        inputs.append((cfg, df, spec, sig))

    sc = rqe.CostScenario(f"{mode}_{spread_mult:.0f}x", spread_mult, spread_mult, spread_mult, 1.0, False)
    res = simulate_shared_portfolio(
        inputs, rules, sc, max_open_risk_pct=max_open_risk,
        start_ts=pd.Timestamp(start, tz="UTC"),
        enforce_account_stop=enforce_stop,
        enforce_prop_crypto_gate=(mode in ("prop5k", "prop5k_turtle", "prop5k_3champ")),
    )

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    out_dir = RUNS_DIR / f"{ts}_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = hashlib.sha256(json.dumps({"mode": mode, "start": start, "mult": spread_mult, "legs": [asdict(l) for l in legs]}, sort_keys=True).encode()).hexdigest()[:12]
    payload = {
        "run_utc": ts, "config_hash": cfg_hash, "mode": mode, "start": start,
        "spread_mult": spread_mult, "max_open_risk_pct": max_open_risk,
        "rules": asdict(rules), "legs": [asdict(l) for l in legs], **res,
    }
    (out_dir / "portfolio.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(res["trades"]).to_csv(out_dir / "trades.csv", index=False)
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"run_utc": ts, "wave": f"system_{mode}", "config_hash": cfg_hash, "m_trials": 1, "net_usd": res["net_usd"], "max_dd_pct": res["max_dd_pct"]}) + "\n")

    print(f"=== Quant System Backtest [{mode}] ({start} -> latest, {spread_mult:.0f}x spread, -18%/yr Long swap) ===")
    print(f"  Outcome: {res['outcome'].upper()} | Trades: {res['n_trades']} | Skips: {res['counts']}")
    print(f"  Start: ${res['start_balance']:,.2f} -> End: ${res['end_balance']:,.2f} | Net: ${res['net_usd']:+,.2f} ({res['net_pct']:+.2f}%, {res['monthly_pct']:+.2f}%/mo)")
    print(f"  Mark-to-Market Max DD: ${res['max_dd_usd']:,.2f} ({res['max_dd_pct']:.2f}% vs {rules.total_pct:.0f}% limit)")
    ds = res["daily_dd_stats"]
    print(f"  Daily DD (server day): worst {ds['worst_day_drop_pct']:.2f}% | intrabar DD {ds['max_intrabar_dd_pct']:.2f}% | >=2/3/4/5%: {ds['days_ge_2pct']}/{ds['days_ge_3pct']}/{ds['days_ge_4pct']}/{ds['days_ge_5pct']} | floor breaches: {ds['floor_breach_days']}")
    print(f"  Saved -> {out_dir}")
    return out_dir


def cmd_report(run_dir: Optional[Path] = None) -> Path:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if run_dir is None:
        dirs = sorted(p for p in RUNS_DIR.glob("*") if (p / "portfolio.json").exists()) if RUNS_DIR.exists() else []
        if not dirs:
            raise SystemExit("No saved runs found. Run: python quant_system.py backtest")
        run_dir = dirs[-1]
    data = json.loads((run_dir / "portfolio.json").read_text(encoding="utf-8"))
    eq = pd.DataFrame(data["equity_curve"], columns=["date", "equity", "dd_pct"])
    eq["date"] = pd.to_datetime(eq["date"])

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06,
                        subplot_titles=(f"Shared-Account Equity (${data['start_balance']:,.0f} -> ${data['end_balance']:,.2f}, Net ${data['net_usd']:+,.2f})", "Underwater Drawdown (%)"))
    fig.add_trace(go.Scattergl(x=eq["date"], y=eq["equity"], name="Account Equity", line=dict(color="#3fb950", width=2.4)), row=1, col=1)
    fig.add_hline(y=data["start_balance"], line=dict(color="#8b949e", dash="dot"), row=1, col=1)
    if data["rules"]["target_pct"] < 100:
        tgt = data["start_balance"] * (1 + data["rules"]["target_pct"] / 100.0)
        fig.add_hline(y=tgt, line=dict(color="#f2cc60", dash="dash"), annotation_text=f"+{data['rules']['target_pct']:.0f}% Target", row=1, col=1)
    fig.add_trace(go.Scattergl(x=eq["date"], y=-eq["dd_pct"], name="Drawdown %", fill="tozeroy", line=dict(color="#f85149", width=1.6)), row=2, col=1)
    fig.add_hline(y=-data["rules"]["total_pct"], line=dict(color="#f85149", dash="dash"), annotation_text=f"-{data['rules']['total_pct']:.0f}% Limit", row=2, col=1)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#161b22", height=640, hovermode="x unified",
                      title=f"Azalyst Alpha X System Report — {data['mode']} ({run_dir.name}, {data['spread_mult']:.0f}x spread)")

    REPORT_HTML.parent.mkdir(parents=True, exist_ok=True)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Azalyst Alpha X System Report</title>
<style>body{{margin:0;background:#0d1117;color:#e6edf3;font-family:-apple-system,Segoe UI,sans-serif;padding:18px}}
.kpi{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:14px}}
.box{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px 14px;min-width:140px}}
.lbl{{color:#8b949e;font-size:12px}}.val{{font-size:18px;font-weight:700;margin-top:2px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:10px}}</style></head><body>
<h2 style="margin:0 0 12px">Azalyst Alpha X — Unified Quant System ({data['mode']})</h2>
<div class="kpi">
  <div class="box"><div class="lbl">Net Profit</div><div class="val" style="color:{'#3fb950' if data['net_usd']>=0 else '#f85149'}">${data['net_usd']:+,.2f} ({data['net_pct']:+.1f}%)</div></div>
  <div class="box"><div class="lbl">Monthly Avg</div><div class="val">{data['monthly_pct']:+.2f}% / mo</div></div>
  <div class="box"><div class="lbl">Max Drawdown</div><div class="val">{data['max_dd_pct']:.2f}%</div></div>
  <div class="box"><div class="lbl">Trades</div><div class="val">{data['n_trades']}</div></div>
  <div class="box"><div class="lbl">Status</div><div class="val">{data['outcome'].upper()}</div></div>
</div>
<div class="card">{fig.to_html(full_html=False, include_plotlyjs='cdn')}</div>
</body></html>"""
    REPORT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote system report -> {REPORT_HTML} ({REPORT_HTML.stat().st_size/1024:.0f} KB)")
    return REPORT_HTML


def cmd_status() -> None:
    trials = 0
    if LEDGER_PATH.exists():
        for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                trials += int(json.loads(line).get("m_trials", 0))
    runs = sorted(p for p in RUNS_DIR.glob("*") if (p / "portfolio.json").exists()) if RUNS_DIR.exists() else []
    print("=== Azalyst Alpha X — System Status ===")
    print(f"Cumulative logged trials: {trials} (output/trials_ledger.jsonl)")
    if runs:
        d = json.loads((runs[-1] / "portfolio.json").read_text(encoding="utf-8"))
        print(f"Latest shared backtest  : {runs[-1].name} | Net ${d['net_usd']:+,.2f} ({d['net_pct']:+.2f}%) | MaxDD {d['max_dd_pct']:.2f}% | {d['n_trades']} trades")
    else:
        print("Latest shared backtest  : none yet (run: python quant_system.py backtest)")
    if STATUS_PATH.exists():
        s = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        print(f"Latest daily check      : {s['checked_utc']} | inactivity_warn={s['inactivity_warning']} ({s['eth_days_since_any_signal']}d since ETH signal)")
        for l in s["legs"]:
            print(f"  - {l['symbol']:6s} {l['strategy']:18s}: {l['action']} ({l['indicator']})")
    else:
        print("Latest daily check      : none yet (run: python quant_system.py check)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Azalyst Alpha X Unified Retail Quant System")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Show system overview")
    sub.add_parser("sync", help="Sync FundingPips MT5 data into Parquet lake")
    p_bt = sub.add_parser("backtest", help="Run true shared-account portfolio backtest")
    p_bt.add_argument("--mode", choices=list(PORTFOLIO_PRESETS.keys()), default="prop5k")
    p_bt.add_argument("--start", default="2022-01-01")
    p_bt.add_argument("--spread-mult", type=float, default=2.0)
    p_bt.add_argument("--enforce-stop", action="store_true")
    p_bt.add_argument("--uncapped", action="store_true", help="Disable +8% phase target auto-pause (full funded MTM)")
    p_chk = sub.add_parser("check", help="Run daily read-only D1 paper-watch check")
    p_chk.add_argument("--offline", action="store_true")
    sub.add_parser("report", help="Render smooth WebGL Plotly report from latest run")
    args = ap.parse_args()

    if args.cmd == "status":
        cmd_status()
    elif args.cmd == "sync":
        from quant_lab.sync_mt5_data import sync
        sync(["ETHUSD", "BTCUSD"], ["D1", "H4"])
    elif args.cmd == "backtest":
        cmd_backtest(args.mode, args.start, args.spread_mult, args.enforce_stop, uncapped=args.uncapped)
    elif args.cmd == "check":
        rep = run_daily_check(offline=args.offline, write_log=True)
        print_briefing(rep)
    elif args.cmd == "report":
        cmd_report()


if __name__ == "__main__":
    main()
