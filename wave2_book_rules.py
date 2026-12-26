"""Wave 2 Untapped Book-Rule Backtest Suite for Azalyst Alpha X.

Strictly causal (zero-lookahead) implementations of rules already extracted in rules/raw/:
  - Robert Carver (CARVER.json):
      * CARVER_M01_R03 mixed_vol_calc (causal, NO backfill)
      * CARVER_M02_R01 EWMAC (16/64, 32/128, 64/256)
      * CARVER_M02_R02 normmom (16/64 vol-standardized momentum)
      * CARVER_M02_R03 breakout (20, 40, 80 Donchian channel oscillator)
  - Linda Raschke (RASCHKE.json):
      * RASCHKE_CH10_R01 Holy Grail (ADX(14)>30 + EMA20 pullback + post-win reset, uncapped EMA20 trail)
      * RASCHKE_CH09_R01 The Anti (Stoch(7,4,10) 3-bar opposing slope, max 4 bars)
      * RASCHKE_CH05_R01 Turtle Soup Plus One (20d break + Day 2 close back inside, max 6 bars)
      * RASCHKE_CH07_R01 Momentum Pinball D1 proxy (RSI(diff, 3) <30/>70, max 2 bars)

Follows THARP_CH02_R04 (minimal parameters), THARP_CH03_R02 (uncapped exits),
ARONSON (Long vs Short split + drift-adjusted R + BHY/DSR penalized by exact m_trials),
and enforces retail completed-bar D1 execution with zero auto-trading.
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

import retail_quant_engine as rqe
from indicators import atr, ema

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "output" / "yahoo_cache"
OUT_DIR = ROOT / "output" / "wave2_book_rules"

QUOTE_TO_USD = {
    "USD": 1.0, "JPY": 1.0 / 150.0, "CAD": 1.0 / 1.38, "CHF": 1.0 / 0.88,
    "GBP": 1.27, "AUD": 0.65, "NZD": 0.60, "EUR": 1.08,
}

RULES = rqe.AccountRules(
    size=100_000.0, daily_pct=50.0, total_pct=90.0, target_pct=9999.0,
    sizing_mode="risk_capped_scale", risk_pct=0.50, reduced_pct=0.50,
    use_reduced_risk=False, use_carver_cap=False, use_daily_room_cap=False, reserve_pct=0.0,
)

# ---------------------------------------------------------------------------
# Causal Indicators (Wilder ADX/RSI, Carver mixed_vol_calc, Slow Stoch)
# ---------------------------------------------------------------------------


def carver_mixed_vol(close: pd.Series, fast_days: int = 35, slow_years: float = 10.0,
                     slow_weight: float = 0.30, trading_days: float = 256.0) -> pd.Series:
    """CARVER_M01_R02/R03: causal mixed EWMA vol with rolling 5% quantile floor (NO backfill)."""
    rets = close.diff()
    fast_vol = rets.ewm(span=fast_days, min_periods=10, adjust=True).std()
    slow_span = slow_years * trading_days
    long_vol = fast_vol.ewm(span=slow_span, min_periods=10, adjust=True).mean()
    mixed = slow_weight * long_vol + (1.0 - slow_weight) * fast_vol
    mixed = mixed.clip(lower=1e-10)
    q05 = mixed.rolling(window=500, min_periods=100).quantile(0.05).ffill().fillna(0.0)
    return np.maximum(mixed, q05)


def wilder_adx_di(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    h, l, c = df["High"], df["Low"], df["Close"]
    up = h.diff()
    dn = -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    alpha = 1.0 / period
    atr_w = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    pdi = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=alpha, min_periods=period, adjust=False).mean() / atr_w.replace(0, np.nan)
    mdi = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=alpha, min_periods=period, adjust=False).mean() / atr_w.replace(0, np.nan)
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    return adx, pdi, mdi


def wilder_rsi(series: pd.Series, period: int = 3) -> pd.Series:
    d = series.diff()
    gain = d.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    loss = (-d.clip(upper=0.0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.where(loss > 0, 100.0).where(gain > 0, 0.0).where((gain > 0) | (loss > 0), 50.0)


def slow_stochastic(df: pd.DataFrame, k_period: int = 7, k_smooth: int = 4, d_period: int = 10) -> Tuple[pd.Series, pd.Series]:
    ll = df["Low"].rolling(k_period, min_periods=k_period).min()
    hh = df["High"].rolling(k_period, min_periods=k_period).max()
    raw_k = 100.0 * (df["Close"] - ll) / (hh - ll).replace(0.0, np.nan)
    k = raw_k.rolling(k_smooth, min_periods=k_smooth).mean()
    d = k.rolling(d_period, min_periods=d_period).mean()
    return k, d


# ---------------------------------------------------------------------------
# Strictly Causal Rule Generators (signal computed on close t-1, enter Open t)
# ---------------------------------------------------------------------------


def _forecast_to_signals(df: pd.DataFrame, forecast_t: pd.Series, entry_th: float = 1.0,
                         stop_atr: float = 3.0) -> rqe.RawSignals:
    """Enter when forecast crosses >= +entry_th (long) or <= -entry_th (short); exit when <=0 / >=0.
    Strictly shifted by 1 bar: decision uses forecast[t-1], fills at Open[t].
    """
    n = len(df)
    fc = forecast_t.to_numpy(float)
    a_prev = atr(df, 14).shift(1).to_numpy(float)
    side_t = np.zeros(n, dtype=float)
    exit_t = np.zeros(n, dtype=float)
    # Trigger entries when forecast crosses into active territory (or holds active while flat; simulate_single skips if busy)
    long_on = np.isfinite(fc) & (fc >= entry_th)
    short_on = np.isfinite(fc) & (fc <= -entry_th)
    side_t[long_on] = 1.0
    side_t[short_on] = -1.0
    # Exit signal uses opposite polarity in simulate_single: exit_signal[k] * s < 0
    # So to exit a LONG when fc <= 0 -> exit_t = -1; to exit a SHORT when fc >= 0 -> exit_t = +1.
    # Avoid exiting on flat 0 simultaneously unless actually crossing zero.
    prev_long = np.r_[False, np.isfinite(fc[:-1]) & (fc[:-1] > 0.0)]
    prev_short = np.r_[False, np.isfinite(fc[:-1]) & (fc[:-1] < 0.0)]
    exit_t[np.isfinite(fc) & (fc <= 0.0) & prev_long] = -1.0
    exit_t[np.isfinite(fc) & (fc >= 0.0) & prev_short] = 1.0
    # If forecast jumped directly across 0 from + to -, both exit and reverse trigger next bar cleanly
    side = np.r_[0.0, side_t[:-1]]
    exit_sig = np.r_[0.0, exit_t[:-1]]
    stop = np.where(side != 0.0, df["Open"].to_numpy(float) - side * stop_atr * a_prev, np.nan)
    return rqe.RawSignals(side, np.full(n, np.nan), stop, 0.0, exit_sig, max_bars=0)


def gen_carver_ewmac(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                     l_fast: int = 16, l_slow: int = 64, scalar: float = 3.75,
                     entry_th: float = 5.0, stop_atr: float = 3.0) -> rqe.RawSignals:
    c = df["Close"]
    vol = carver_mixed_vol(c, trading_days=spec.trading_days_per_year)
    raw = c.ewm(span=l_fast, min_periods=l_fast, adjust=True).mean() - c.ewm(span=l_slow, min_periods=l_slow, adjust=True).mean()
    fc = ((raw / vol) * scalar).clip(-20.0, 20.0)
    return _forecast_to_signals(df, fc, entry_th=entry_th, stop_atr=stop_atr)


def gen_carver_normmom(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                       l_fast: int = 16, l_slow: int = 64, scalar: float = 4.12,
                       entry_th: float = 5.0, stop_atr: float = 3.0) -> rqe.RawSignals:
    c = df["Close"]
    vol = carver_mixed_vol(c, trading_days=spec.trading_days_per_year)
    norm_ret = (c.diff() / vol.shift(1)).fillna(0.0)
    cum_norm = norm_ret.cumsum()
    v2 = carver_mixed_vol(cum_norm, trading_days=spec.trading_days_per_year)
    raw = cum_norm.ewm(span=l_fast, min_periods=l_fast, adjust=True).mean() - cum_norm.ewm(span=l_slow, min_periods=l_slow, adjust=True).mean()
    fc = ((raw / v2) * scalar).clip(-20.0, 20.0)
    return _forecast_to_signals(df, fc, entry_th=entry_th, stop_atr=stop_atr)


def gen_carver_breakout(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                        lookback: int = 40, scalar: float = 0.7037,
                        entry_th: float = 8.0, stop_atr: float = 2.5) -> rqe.RawSignals:
    c = df["Close"]
    rmax = c.rolling(lookback, min_periods=lookback).max()
    rmin = c.rolling(lookback, min_periods=lookback).min()
    rmid = 0.5 * (rmax + rmin)
    span = (rmax - rmin).replace(0.0, np.nan)
    raw = 40.0 * ((c - rmid) / span)
    smooth = max(int(lookback / 4.0), 1)
    fc = (raw.ewm(span=smooth, min_periods=max(1, smooth // 2), adjust=True).mean() * scalar).clip(-20.0, 20.0)
    return _forecast_to_signals(df, fc, entry_th=entry_th, stop_atr=stop_atr)


def gen_raschke_holy_grail(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                            adx_th: float = 30.0, exit_mode: str = "ema20_trail") -> rqe.RawSignals:
    """RASCHKE_CH10_R01 close-confirmed: ADX(14)>30 + recent EMA(20) touch + break of prior bar extreme.
    Includes mandatory ADX reset state machine after triggering a trade, plus uncapped EMA20 trail exit.
    """
    n = len(df)
    adx, pdi, mdi = wilder_adx_di(df, 14)
    e20 = ema(df["Close"], 20)
    h, l, c = df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float)
    adx_a, pdi_a, mdi_a, e20_a = adx.to_numpy(float), pdi.to_numpy(float), mdi.to_numpy(float), e20.to_numpy(float)
    a_prev = atr(df, 14).shift(1).to_numpy(float)

    side_t = np.zeros(n, dtype=float)
    stop_t = np.full(n, np.nan)
    exit_t = np.zeros(n, dtype=float)
    need_reset = False
    armed_dir = 0
    armed_low = np.nan
    armed_high = np.nan

    for t in range(25, n):
        if not np.isfinite(adx_a[t] + e20_a[t] + pdi_a[t] + mdi_a[t]):
            continue
        # Exit signal: close crosses back beyond EMA(20)
        if c[t] < e20_a[t]:
            exit_t[t] = -1.0
        elif c[t] > e20_a[t]:
            exit_t[t] = 1.0

        if need_reset:
            if adx_a[t] > adx_th and adx_a[t] > adx_a[t - 1]:
                need_reset = False
            else:
                armed_dir = 0
                continue

        # Arm pullback touch to EMA20 while ADX > 30
        if adx_a[t - 1] > adx_th or adx_a[t] > adx_th:
            if pdi_a[t] > mdi_a[t] and l[t] <= e20_a[t] and c[t] >= e20_a[t] * 0.995:
                armed_dir = 1
                armed_low = l[t] if armed_dir != 1 else np.fmin(armed_low, l[t])
            elif mdi_a[t] > pdi_a[t] and h[t] >= e20_a[t] and c[t] <= e20_a[t] * 1.005:
                armed_dir = -1
                armed_high = h[t] if armed_dir != -1 else np.fmax(armed_high, h[t])

        if armed_dir == 1 and c[t] > h[t - 1] and pdi_a[t] > mdi_a[t]:
            side_t[t] = 1.0
            sl = np.fmin(armed_low, l[t]) - spec.tick_size
            stop_t[t] = sl if sl < c[t] else c[t] - 1.5 * a_prev[t]
            need_reset = True
            armed_dir = 0
            armed_low = np.nan
        elif armed_dir == -1 and c[t] < l[t - 1] and mdi_a[t] > pdi_a[t]:
            side_t[t] = -1.0
            sl = np.fmax(armed_high, h[t]) + spec.tick_size
            stop_t[t] = sl if sl > c[t] else c[t] + 1.5 * a_prev[t]
            need_reset = True
            armed_dir = 0
            armed_high = np.nan
        elif adx_a[t] < 20.0:
            armed_dir = 0

    side = np.r_[0.0, side_t[:-1]]
    stop = np.r_[np.nan, stop_t[:-1]]
    exit_sig = np.r_[0.0, exit_t[:-1]]
    return rqe.RawSignals(side, np.full(n, np.nan), stop, 0.0, exit_sig, max_bars=0)


def gen_raschke_the_anti(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                         max_bars: int = 4) -> rqe.RawSignals:
    """RASCHKE_CH09_R01 close-confirmed: Stoch(7,4,10), >=3 bars opposing slope, enter on turn bar."""
    n = len(df)
    k, d = slow_stochastic(df, 7, 4, 10)
    dk = k.diff()
    dd = d.diff()
    # >=3 consecutive bars where %D rises and %K falls (long pullback), then %K turns up while %D rises
    opp_long = (dd > 0) & (dk < 0)
    opp_short = (dd < 0) & (dk > 0)
    opp_l3 = (opp_long.shift(1).eq(True) & opp_long.shift(2).eq(True) & opp_long.shift(3).eq(True))
    opp_s3 = (opp_short.shift(1).eq(True) & opp_short.shift(2).eq(True) & opp_short.shift(3).eq(True))
    long_sig = opp_l3 & (dd > 0) & (dk > 0) & (df["Close"] > df["High"].shift(1))
    short_sig = opp_s3 & (dd < 0) & (dk < 0) & (df["Close"] < df["Low"].shift(1))
    side_t = long_sig.astype(float).to_numpy() - short_sig.astype(float).to_numpy()
    ll3 = df["Low"].rolling(4).min().to_numpy(float) - spec.tick_size
    hh3 = df["High"].rolling(4).max().to_numpy(float) + spec.tick_size
    stop_t = np.where(side_t > 0, ll3, np.where(side_t < 0, hh3, np.nan))
    return rqe.RawSignals(
        side=np.r_[0.0, side_t[:-1]], entry_price=np.full(n, np.nan),
        stop_price=np.r_[np.nan, stop_t[:-1]], rr=0.0, exit_signal=np.zeros(n), max_bars=max_bars,
    )


def gen_raschke_turtle_soup_p1(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                               max_bars: int = 6) -> rqe.RawSignals:
    """RASCHKE_CH05_R01 close-confirmed Turtle Soup Plus One."""
    n = len(df)
    h, l, c = df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float)
    side_t = np.zeros(n, dtype=float)
    stop_t = np.full(n, np.nan)
    for t in range(25, n):
        # Day 1 is t-1; prior 20-bar window is [t-21 .. t-2]
        win_l = l[t - 21:t - 1]
        win_h = h[t - 21:t - 1]
        prev_l_idx = int(np.argmin(win_l))
        prev_h_idx = int(np.argmax(win_h))
        prev_l = float(win_l[prev_l_idx])
        prev_h = float(win_h[prev_h_idx])
        # >=3 bars earlier => index <= 16 in 20-bar window [0..19]
        buy_d1 = (l[t - 1] < prev_l) and (prev_l_idx <= 16) and (c[t - 1] <= prev_l)
        sell_d1 = (h[t - 1] > prev_h) and (prev_h_idx <= 16) and (c[t - 1] >= prev_h)
        if buy_d1 and c[t] > prev_l:
            side_t[t] = 1.0
            stop_t[t] = min(l[t - 1], l[t]) - spec.tick_size
        elif sell_d1 and c[t] < prev_h:
            side_t[t] = -1.0
            stop_t[t] = max(h[t - 1], h[t]) + spec.tick_size
    return rqe.RawSignals(
        side=np.r_[0.0, side_t[:-1]], entry_price=np.full(n, np.nan),
        stop_price=np.r_[np.nan, stop_t[:-1]], rr=0.0, exit_signal=np.zeros(n), max_bars=max_bars,
    )


def gen_raschke_mom_pinball(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                            max_bars: int = 2) -> rqe.RawSignals:
    """RASCHKE_CH07_R01 D1 proxy (close-confirmed): RSI(close.diff(1), 3) <30/>70 on t-1 + breakout close on t."""
    n = len(df)
    lbr = wilder_rsi(df["Close"].diff(1), 3)
    long_sig = (lbr.shift(1) < 30.0) & (df["Close"] > df["High"].shift(1))
    short_sig = (lbr.shift(1) > 70.0) & (df["Close"] < df["Low"].shift(1))
    side_t = long_sig.astype(float).to_numpy() - short_sig.astype(float).to_numpy()
    stop_t = np.where(side_t > 0, df["Low"].to_numpy(float) - spec.tick_size,
                      np.where(side_t < 0, df["High"].to_numpy(float) + spec.tick_size, np.nan))
    return rqe.RawSignals(
        side=np.r_[0.0, side_t[:-1]], entry_price=np.full(n, np.nan),
        stop_price=np.r_[np.nan, stop_t[:-1]], rr=0.0, exit_signal=np.zeros(n), max_bars=max_bars,
    )


WAVE2_STRATS: List[Tuple[str, Callable[..., rqe.RawSignals], dict]] = [
    ("CARVER_EWMAC_16_64",    gen_carver_ewmac,           dict(l_fast=16, l_slow=64, scalar=3.75, entry_th=5.0, stop_atr=3.0)),
    ("CARVER_EWMAC_32_128",   gen_carver_ewmac,           dict(l_fast=32, l_slow=128, scalar=2.65, entry_th=5.0, stop_atr=3.0)),
    ("CARVER_EWMAC_64_256",   gen_carver_ewmac,           dict(l_fast=64, l_slow=256, scalar=1.87, entry_th=5.0, stop_atr=3.0)),
    ("CARVER_NORMMOM_16_64",  gen_carver_normmom,         dict(l_fast=16, l_slow=64, scalar=4.12, entry_th=5.0, stop_atr=3.0)),
    ("CARVER_BREAKOUT_20",    gen_carver_breakout,        dict(lookback=20, scalar=0.6743, entry_th=8.0, stop_atr=2.5)),
    ("CARVER_BREAKOUT_40",    gen_carver_breakout,        dict(lookback=40, scalar=0.7037, entry_th=8.0, stop_atr=2.5)),
    ("CARVER_BREAKOUT_80",    gen_carver_breakout,        dict(lookback=80, scalar=0.7263, entry_th=8.0, stop_atr=2.5)),
    ("RASCHKE_HOLY_GRAIL",    gen_raschke_holy_grail,     dict(adx_th=30.0)),
    ("RASCHKE_THE_ANTI",      gen_raschke_the_anti,       dict(max_bars=4)),
    ("RASCHKE_TURTLE_SOUP1",  gen_raschke_turtle_soup_p1, dict(max_bars=6)),
    ("RASCHKE_PINBALL_D1",    gen_raschke_mom_pinball,    dict(max_bars=2)),
]

UNIVERSE = [
    ("ETHUSD",  "ETH-USD",   "crypto",          "ALLOWED"),
    ("BTCUSD",  "BTC-USD",   "crypto",          "ALLOWED*"),
    ("SOLUSD",  "SOL-USD",   "crypto",          "BENCH_ONLY"),
    ("XRPUSD",  "XRP-USD",   "crypto",          "BENCH_ONLY"),
    ("LTCUSD",  "LTC-USD",   "crypto",          "BENCH_ONLY"),
    ("USOIL",   "CL=F",      "energies",        "5k-OK"),
    ("UKOIL",   "BZ=F",      "energies",        "5k-OK"),
    ("XAUUSD",  "GC=F",      "precious_metals", "OVERSIZED"),
    ("XAGUSD",  "SI=F",      "precious_metals", "OVERSIZED"),
    ("NDX100",  "^NDX",      "equity_indices",  "5k-CHECK"),
    ("SPX500",  "^GSPC",     "equity_indices",  "5k-OK"),
    ("DJI30",   "^DJI",      "equity_indices",  "5k-CHECK"),
    ("GER40",   "^GDAXI",    "equity_indices",  "5k-OK"),
    ("STX50",   "^STOXX50E", "equity_indices",  "5k-OK"),
    ("FTSE100", "^FTSE",     "equity_indices",  "5k-OK"),
    ("JP225",   "^N225",     "equity_indices",  "OVERSIZED"),
    ("EURUSD",  "EURUSD=X",  "forex",           "5k-OK"),
    ("GBPUSD",  "GBPUSD=X",  "forex",           "5k-OK"),
    ("USDJPY",  "USDJPY=X",  "forex",           "5k-OK"),
    ("EURJPY",  "EURJPY=X",  "forex",           "5k-OK"),
    ("EURAUD",  "EURAUD=X",  "forex",           "5k-OK"),
    ("USDCAD",  "USDCAD=X",  "forex",           "5k-OK"),
    ("AUDUSD",  "AUDUSD=X",  "forex",           "5k-OK"),
    ("USDCHF",  "USDCHF=X",  "forex",           "5k-OK"),
    ("GBPJPY",  "GBPJPY=X",  "forex",           "5k-OK"),
    ("AUDCAD",  "AUDCAD=X",  "forex",           "5k-OK"),
    ("NZDUSD",  "NZDUSD=X",  "forex",           "5k-OK"),
]


def load_cached(ticker: str) -> pd.DataFrame | None:
    safe = ticker.replace("=", "_").replace("^", "IDX_").replace("-", "_")
    p = CACHE_DIR / f"{safe}_20y.parquet"
    if not p.exists():
        return None
    return rqe.normalize_ohlcv(pd.read_parquet(p), "D1")


def make_spec(sym: str, ac: str, crypto_swap: float = -15.0) -> rqe.InstrumentSpec:
    spec = rqe.default_instrument_spec(sym, ac)
    if ac == "crypto":
        return rqe.InstrumentSpec(**{**spec.__dict__, "swap_long": crypto_swap, "swap_short": crypto_swap})
    if ac == "forex" and not np.isfinite(spec.point_usd):
        return rqe.InstrumentSpec(**{**spec.__dict__, "point_usd": 100_000.0 * QUOTE_TO_USD.get(sym[3:6], 1.0)})
    if ac == "equity_indices":
        idx_pt = {"GER40": 1.08, "STX50": 1.08, "FTSE100": 1.27, "JP225": 1.0 / 150.0}.get(sym, 1.0)
        return rqe.InstrumentSpec(**{**spec.__dict__, "point_usd": idx_pt, "swap_mode": "interest_pct", "swap_long": -5.0, "swap_short": -5.0})
    return spec


def assert_all_causal():
    rng = np.random.default_rng(7)
    n, cut = 600, 420
    idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    c = 100.0 + np.cumsum(rng.normal(0.0, 1.5, n))
    c = np.maximum(c, 10.0)
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) + np.abs(rng.normal(0.5, 0.5, n))
    l = np.maximum(np.minimum(o, c) - np.abs(rng.normal(0.5, 0.5, n)), 1.0)
    df1 = pd.DataFrame(dict(Open=o, High=h, Low=l, Close=c, Volume=100.0, Spread=np.nan), index=idx)
    df2 = df1.copy()
    df2.iloc[cut:, :4] *= 3.7
    spec = make_spec("EURUSD", "forex")
    for name, fn, kw in WAVE2_STRATS:
        s1 = fn(df1, spec, "D1", {"D1": df1}, **kw)
        s2 = fn(df2, spec, "D1", {"D1": df2}, **kw)
        np.testing.assert_array_equal(s1.side[:cut], s2.side[:cut], err_msg=f"side leak in {name}")
        np.testing.assert_allclose(s1.stop_price[:cut], s2.stop_price[:cut], equal_nan=True, err_msg=f"stop leak in {name}")
        np.testing.assert_array_equal(s1.exit_signal[:cut], s2.exit_signal[:cut], err_msg=f"exit leak in {name}")
    print(f"CAUSALITY PASS: {len(WAVE2_STRATS)}/{len(WAVE2_STRATS)} Wave 2 rules verified zero-lookahead.", flush=True)


def run_eval(df: pd.DataFrame, spec: rqe.InstrumentSpec, name: str, fn: Callable, kw: dict,
             swap_mult: float) -> dict | None:
    sig = fn(df, spec, "D1", {"D1": df}, **kw)
    rb = rqe.simulate_single(df, spec, "D1", name, sig, rules=RULES, scenario=rqe.COST_SCENARIOS["base"])
    sc = rqe.CostScenario("w2_2x", 2.0, 2.0, 2.0, swap_mult, False)
    r2 = rqe.replay_stress_on_base_fills(rb, df, spec, "D1", sig, rules=RULES, scenario=sc)
    tr = r2.trades
    if not tr:
        return None
    rs = np.array([t.r_multiple for t in tr], float)
    l_rs = np.array([t.r_multiple for t in tr if t.side > 0], float)
    s_rs = np.array([t.r_multiple for t in tr if t.side < 0], float)
    nets = np.array([t.net_usd for t in tr], float)
    gp, gl = nets[nets > 0].sum(), -nets[nets < 0].sum()
    pf = float(gp / gl) if gl > 0 else 99.0
    drift = float(df["Close"].pct_change().dropna().mean())
    excess = []
    for t in tr:
        days = max(1, (pd.Timestamp(t.exit_time) - pd.Timestamp(t.entry_time)).days)
        rf = abs(t.entry_price - t.stop_price) / max(t.entry_price, 1e-12)
        excess.append(t.r_multiple - (t.side * drift * days) / max(rf, 1e-6))
    mid_idx = df.index[int(len(df) * 0.60)]
    is_r = sum(t.r_multiple for t in tr if pd.Timestamp(t.exit_time) < mid_idx)
    oos_r = sum(t.r_multiple for t in tr if pd.Timestamp(t.exit_time) >= mid_idx)
    yr: Dict[int, float] = {}
    for t in tr:
        y = pd.Timestamp(t.exit_time).year
        yr[y] = yr.get(y, 0.0) + t.r_multiple
    p_boot = rqe.week_block_bootstrap_pvalue(tr, n_boot=300, seed=42) if rs.mean() > 0 else 1.0
    swap_drag_r = float(sum(t.swap_usd / max(t.planned_risk_usd, 1e-9) for t in tr))
    avg_hold = float(np.mean([max(1, (pd.Timestamp(t.exit_time) - pd.Timestamp(t.entry_time)).days) for t in tr]))
    return dict(
        n=len(tr), mean_r=round(float(rs.mean()), 4), tot_r=round(float(rs.sum()), 2),
        win_pct=round(float(100.0 * (rs > 0).mean()), 1), pf=round(pf, 2),
        max_dd_pct=round(r2.max_dd_pct, 2), p_boot=round(p_boot, 4),
        long_n=len(l_rs), long_r=round(float(l_rs.sum()), 2),
        short_n=len(s_rs), short_r=round(float(s_rs.sum()), 2),
        drift_adj_r=round(float(np.mean(excess)), 4),
        is_r=round(is_r, 2), oos_r=round(oos_r, 2),
        green_yrs=f"{sum(v > 0 for v in yr.values())}/{len(yr)}",
        swap_drag_r=round(swap_drag_r, 2), avg_hold_days=round(avg_hold, 1),
        y2008=round(yr.get(2008, 0.0), 1), y2022=round(yr.get(2022, 0.0), 1),
        daily_ret_arr=r2.daily_returns.to_numpy(float),
        ann_factor=spec.trading_days_per_year,
    )


def main():
    assert_all_causal()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    rows: List[dict] = []
    daily_rets_map: List[Tuple[np.ndarray, float]] = []

    for idx, (sym, tk, ac, badge) in enumerate(UNIVERSE, 1):
        df = load_cached(tk)
        if df is None or len(df) < 400:
            continue
        t0 = time.time()
        spec = make_spec(sym, ac, crypto_swap=-15.0)
        sw_mult = 1.0 if ac == "crypto" else 2.0  # crypto already priced at -15%/yr (stress 2x spread=30bps)
        pos_cnt = 0
        for sname, fn, kw in WAVE2_STRATS:
            r = run_eval(df, spec, sname, fn, kw, swap_mult=sw_mult)
            if r is None:
                continue
            dr = r.pop("daily_ret_arr")
            af = r.pop("ann_factor")
            daily_rets_map.append((dr, af))
            if r["tot_r"] > 0:
                pos_cnt += 1
            rows.append(dict(
                symbol=sym, asset_class=ac, badge=badge, strategy=sname,
                years=f"{df.index[0].year}-{df.index[-1].year}", **r,
            ))
        print(f"[{idx:2d}/{len(UNIVERSE)}] {sym:7s} [{badge:10s}] ({time.time()-t0:.1f}s) -> {pos_cnt}/{len(WAVE2_STRATS)} positive", flush=True)

    m_trials = len(rows)
    pvals = [r["p_boot"] for r in rows]
    qs = rqe.adjust_pvalues_bhy(pvals)
    # Cross-trial Sharpe std for realistic DSR
    trial_srs = []
    for dr, _ in daily_rets_map:
        d = dr[np.isfinite(dr)]
        if len(d) > 10 and np.std(d, ddof=1) > 0:
            trial_srs.append(float(np.mean(d) / np.std(d, ddof=1)))
    sr_std = float(np.std(trial_srs, ddof=1)) if len(trial_srs) > 1 else None
    for r, q, (dr, af) in zip(rows, qs, daily_rets_map):
        r["p_bhy"] = round(float(q), 4)
        r["dsr"] = round(float(rqe.deflated_sharpe_ratio(dr, n_trials=m_trials, annual_factor=af, trial_sr_std=sr_std)), 4)

    # Extra crypto -30%/yr swap double-check for top Carver/Raschke candidates
    crypto_30 = []
    for sym, tk, ac, badge in UNIVERSE[:2]:  # ALLOWED crypto only
        df = load_cached(tk)
        spec30 = make_spec(sym, ac, crypto_swap=-30.0)
        for sname, fn, kw in WAVE2_STRATS:
            r30 = run_eval(df, spec30, sname, fn, kw, swap_mult=1.0)
            if r30 is None:
                continue
            r30.pop("daily_ret_arr"); r30.pop("ann_factor")
            if r30["tot_r"] > 0:
                crypto_30.append(dict(symbol=sym, badge=badge, strategy=sname, **r30))

    summary = dict(
        run_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S"),
        m_trials=m_trials, elapsed_s=round(time.time() - t_all, 1),
        rows=rows, allowed_crypto_30pct_swap_pos=crypto_30,
    )
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_DIR / "results.csv", index=False)

    ledger = ROOT / "output" / "trials_ledger.jsonl"
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(run_utc=summary["run_utc"], wave="wave2_book_rules", m_trials=m_trials)) + "\n")

    print(f"\nDONE in {summary['elapsed_s']}s | m_trials={m_trials}", flush=True)
    # Show summary by strategy
    print("\n=== BY STRATEGY (27 symbols, 2x cost) ===", flush=True)
    df_r = pd.DataFrame(rows)
    for strat, g in df_r.groupby("strategy"):
        pos_n = int((g["tot_r"] > 0).sum())
        both_n = int(((g["tot_r"] > 0) & (g["long_r"] > 0) & (g["short_r"] > 0) & (g["drift_adj_r"] > 0)).sum())
        print(f"  {strat:22s} | pos={pos_n:2d}/{len(g):2d} | bothL&S+dAdj={both_n:2d} | medMeanR={g['mean_r'].median():+.3f} | best={g.loc[g['mean_r'].idxmax(), 'symbol']}({g['mean_r'].max():+.3f}R)", flush=True)

    # Strict survivors: tot>0, long>0, short>0, drift_adj>0, is_r>0, oos_r>0, n>=30
    strict = [r for r in rows if r["n"] >= 30 and r["tot_r"] > 0 and r["long_r"] > 0 and r["short_r"] > 0 and r["drift_adj_r"] > 0 and r["is_r"] > 0 and r["oos_r"] > 0]
    strict.sort(key=lambda x: x["mean_r"], reverse=True)
    print(f"\n=== STRICT ALL-AROUND SURVIVORS (n>=30, Total>0, Long>0, Short>0, DriftAdj>0, IS>0, OOS>0): {len(strict)}/{m_trials} ===", flush=True)
    for r in strict:
        print(f"  * {r['symbol']:7s} [{r['badge']:10s}] {r['strategy']:21s} {r['years']} | n={r['n']:3d} meanR={r['mean_r']:+.3f} tot={r['tot_r']:+6.1f}R PF={r['pf']:.2f} green={r['green_yrs']} p={r['p_boot']:.3f} q={r['p_bhy']:.3f} dsr={r['dsr']:.2f} | L={r['long_r']:+6.1f} S={r['short_r']:+6.1f} dAdj={r['drift_adj_r']:+.3f} | IS={r['is_r']:+5.1f} OOS={r['oos_r']:+5.1f} swap={r['swap_drag_r']:.1f}R hold={r['avg_hold_days']}d", flush=True)

    top_all = sorted([r for r in rows if r["n"] >= 30 and r["tot_r"] > 0], key=lambda x: x["p_boot"])[:20]
    print(f"\n=== TOP 20 BY p_boot (n>=30, tot_r>0) ===", flush=True)
    for r in top_all:
        print(f"  {r['symbol']:7s} [{r['badge']:10s}] {r['strategy']:21s} | n={r['n']:3d} meanR={r['mean_r']:+.3f} tot={r['tot_r']:+6.1f}R PF={r['pf']:.2f} p={r['p_boot']:.3f} q={r['p_bhy']:.3f} dsr={r['dsr']:.2f} | L={r['long_r']:+6.1f} S={r['short_r']:+6.1f} dAdj={r['drift_adj_r']:+.3f} | IS={r['is_r']:+5.1f} OOS={r['oos_r']:+5.1f} swap={r['swap_drag_r']:.1f}R", flush=True)

    print(f"\n=== ALLOWED CRYPTO (BTCUSD, ETHUSD) POSITIVE AT -30%/yr SWAP ===", flush=True)
    for r in sorted(crypto_30, key=lambda x: x["mean_r"], reverse=True):
        print(f"  {r['symbol']:7s} [{r['badge']:10s}] {r['strategy']:21s} | n={r['n']:3d} meanR={r['mean_r']:+.3f} tot={r['tot_r']:+6.1f}R PF={r['pf']:.2f} p={r['p_boot']:.3f} | L={r['long_r']:+6.1f} S={r['short_r']:+6.1f} dAdj={r['drift_adj_r']:+.3f} | IS={r['is_r']:+5.1f} OOS={r['oos_r']:+5.1f} swap={r['swap_drag_r']:.1f}R", flush=True)


if __name__ == "__main__":
    main()
