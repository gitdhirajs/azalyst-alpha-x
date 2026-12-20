"""Exact, strictly causal (zero-lookahead) indicator & validation formulas
implemented directly from the verified book JSONs & pst-group/pysystemtrade."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd

BUSINESS_DAYS_IN_YEAR = 256.0
ROOT_BDAYS_IN_YEAR = 16.0


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - prev_close).abs()
    tr3 = (df["Low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder-style RMA ATR (standard MT5 reference; flagged as FundingPips adaptation)."""
    tr = true_range(df)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


# ---------------------------------------------------------------------------
# CARVER (Book 12 — pst-group/pysystemtrade exact implementations)
# ---------------------------------------------------------------------------


def carver_robust_daily_vol(
    daily_returns: pd.Series,
    days: int = 35,
    min_periods: int = 10,
    vol_abs_min: float = 1e-10,
    floor_min_quant: float = 0.05,
    floor_min_periods: int = 100,
    floor_days: int = 500,
) -> pd.Series:
    """Matches sysquant/estimators/vol.py::robust_daily_vol_given_price."""
    vol = daily_returns.ewm(adjust=True, span=days, min_periods=min_periods).std()
    vol = vol.clip(lower=vol_abs_min)
    vol_min = vol.rolling(min_periods=floor_min_periods, window=floor_days).quantile(
        floor_min_quant
    )
    vol_min = vol_min.ffill().fillna(0.0)
    return pd.concat([vol, vol_min], axis=1).max(axis=1)


def carver_mixed_vol_calc(
    close: pd.Series,
    days: int = 35,
    min_periods: int = 10,
    slow_vol_years: int = 10,
    proportion_of_slow_vol: float = 0.3,
    vol_abs_min: float = 1e-10,
) -> pd.Series:
    """Matches sysquant/estimators/vol.py::mixed_vol_calc with defaults.yaml params."""
    daily_ret = close.diff()
    fast_vol = carver_robust_daily_vol(
        daily_ret, days=days, min_periods=min_periods, vol_abs_min=vol_abs_min
    )
    slow_days = int(slow_vol_years * BUSINESS_DAYS_IN_YEAR)
    slow_vol = fast_vol.rolling(window=slow_days, min_periods=min_periods).mean()
    slow_vol = slow_vol.fillna(fast_vol)
    return (1.0 - proportion_of_slow_vol) * fast_vol + proportion_of_slow_vol * slow_vol


def carver_ewmac_raw(close: pd.Series, Lfast: int = 16, Lslow: int = 64) -> pd.Series:
    """Raw volatility-normalized EWMAC (systems/provided/rules/ewmac.py::ewmac)."""
    fast = close.ewm(span=Lfast, min_periods=1).mean()
    slow = close.ewm(span=Lslow, min_periods=1).mean()
    raw_cross = fast - slow
    vol = carver_mixed_vol_calc(close)
    return raw_cross / vol.replace(0.0, np.nan)


def carver_scale_and_cap(
    raw_forecast: pd.Series,
    forecast_scalar: float,
    cap: float = 20.0,
) -> pd.Series:
    """Scale forecast to target avg abs = 10 and hard cap at ±20 (CARVER_M03_R01/R02)."""
    return (raw_forecast * forecast_scalar).clip(lower=-cap, upper=cap)


def carver_vol_target_position(
    equity: float,
    percentage_vol_target: float,
    price_vol_daily: float,
    block_value: float,
    fx_rate: float = 1.0,
    forecast: float = 10.0,
    idm: float = 1.0,
    instrument_weight: float = 1.0,
) -> float:
    """Exact Carver subsystem/portfolio position formula (CARVER_M05_R01/R02, M06_R01)."""
    if price_vol_daily <= 0 or block_value <= 0 or fx_rate <= 0:
        return 0.0
    daily_cash_vol_target = (
        equity * (percentage_vol_target / 100.0)
    ) / ROOT_BDAYS_IN_YEAR
    instrument_value_vol = price_vol_daily * block_value * fx_rate
    vol_scalar = daily_cash_vol_target / instrument_value_vol
    return vol_scalar * (forecast / 10.0) * instrument_weight * idm


# ---------------------------------------------------------------------------
# THARP (Book 7 — 1998 1st Ed. exact formulas)
# ---------------------------------------------------------------------------


def tharp_r_multiple(
    entry: float, initial_stop: float, exit_price: float, side: str = "LONG"
) -> float:
    """THARP_CH06_R01: (Exit - Entry) / (Entry - Stop) for LONG (sign flipped for SHORT)."""
    risk = abs(entry - initial_stop)
    if risk <= 0:
        raise ValueError("Initial risk distance must be > 0")
    pnl = (exit_price - entry) if side.upper() == "LONG" else (entry - exit_price)
    return pnl / risk


def tharp_expectancy_r(r_multiples: list[float]) -> float:
    """THARP_CH06_R02: Mean R-multiple across closed trades."""
    if not r_multiples:
        return 0.0
    return float(np.mean(r_multiples))


def tharp_kama_constants(fast_n: int = 2, slow_n: int = 30) -> Dict[str, float]:
    """THARP_CH08_R10 (p. 226-227 exact constants: 2/3=0.66667, 2/31=0.06452, diff=0.60215)."""
    fast_sc = 2.0 / (fast_n + 1.0)
    slow_sc = 2.0 / (slow_n + 1.0)
    return {
        "fast_sc": fast_sc,
        "slow_sc": slow_sc,
        "sc_diff": fast_sc - slow_sc,
    }


def tharp_kama(
    close: pd.Series, er_n: int = 10, fast_n: int = 2, slow_n: int = 30
) -> pd.Series:
    """Perry Kaufman Adaptive Moving Average from THARP_CH08_R10 (zero lookahead)."""
    consts = tharp_kama_constants(fast_n, slow_n)
    direction = (close - close.shift(er_n)).abs()
    volatility = close.diff().abs().rolling(er_n).sum()
    er = (direction / volatility.replace(0.0, np.nan)).fillna(0.0).clip(0.0, 1.0)
    sc = (er * consts["sc_diff"] + consts["slow_sc"]) ** 2

    vals = close.to_numpy(dtype=float)
    sc_vals = sc.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    if len(vals) > er_n:
        out[er_n] = vals[er_n]
        for i in range(er_n + 1, len(vals)):
            out[i] = out[i - 1] + sc_vals[i] * (vals[i] - out[i - 1])
    return pd.Series(out, index=close.index)


def tharp_percent_risk_lots(
    equity: float,
    risk_pct: float,
    stop_distance_price: float,
    value_per_price_unit_per_lot: float,
) -> float:
    """THARP_CH12_R04 Model 3: Percent Risk position sizing (raw lots before rounding)."""
    if stop_distance_price <= 0 or value_per_price_unit_per_lot <= 0:
        return 0.0
    risk_cash = equity * (risk_pct / 100.0)
    risk_per_lot = stop_distance_price * value_per_price_unit_per_lot
    return risk_cash / risk_per_lot


# ---------------------------------------------------------------------------
# ELDER (Book 8 — 2014 exact formulas)
# ---------------------------------------------------------------------------


def elder_impulse(
    df: pd.DataFrame, ema_len: int = 13, fast: int = 12, slow: int = 26, sig: int = 9
) -> pd.Series:
    """ELDER_CH40_R01: GREEN (EMA rising & MACD-H rising), RED (both falling), BLUE (mixed)."""
    e = ema(df["Close"], ema_len)
    macd_line = ema(df["Close"], fast) - ema(df["Close"], slow)
    macd_sig = ema(macd_line, sig)
    macd_hist = macd_line - macd_sig

    ema_up = e > e.shift(1)
    ema_dn = e < e.shift(1)
    h_up = macd_hist > macd_hist.shift(1)
    h_dn = macd_hist < macd_hist.shift(1)

    state = pd.Series("BLUE", index=df.index, dtype="object")
    state.loc[ema_up & h_up] = "GREEN"
    state.loc[ema_dn & h_dn] = "RED"
    state.loc[
        e.isna() | macd_hist.isna() | e.shift(1).isna() | macd_hist.shift(1).isna()
    ] = "WAIT"
    return state


def elder_autoenvelope_bands(
    close: pd.Series, ema_len: int = 21, num_sd: float = 2.0
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Compatibility variant with population SD about the sample mean. See elder_channel_width for p. 172."""
    mid = ema(close, ema_len)
    sd_pop = close.rolling(ema_len).std(ddof=0)
    return mid - num_sd * sd_pop, mid, mid + num_sd * sd_pop


def elder_safezone_long(
    df: pd.DataFrame, lookback: int = 10, coeff: float = 2.0
) -> pd.Series:
    """ELDER_CH54_R01: Downside penetration noise stop below prior bar's low (2014 p. 220)."""
    dn_pen = (df["Low"].shift(1) - df["Low"]).clip(lower=0.0)
    pen_flag = (dn_pen > 0).astype(float)
    pen_sum = dn_pen.rolling(lookback).sum()
    pen_cnt = pen_flag.rolling(lookback).sum().replace(0.0, np.nan)
    avg_pen = (pen_sum / pen_cnt).fillna(0.0)
    raw_stop = df["Low"] - coeff * avg_pen
    # Trail upward strictly for the prior 3 bars (Elder never lowers long stop).
    return raw_stop.rolling(3, min_periods=1).max()


# ---------------------------------------------------------------------------
# PARDO (Book 11 — exact validation formulas)
# ---------------------------------------------------------------------------


def pardo_prom(
    avg_win: float,
    num_wins: int,
    avg_loss: float,
    num_losses: int,
    margin_required: float,
) -> float:
    """PARDO_CH09_R04 (p. 206): Pessimistic Return on Margin (%).
    Uses corrected A#LT = #LT + sqrt(#LT) (QA caught book top-formula print typo)."""
    if margin_required <= 0 or num_wins <= 0 or num_losses <= 0:
        return 0.0
    adj_wins = num_wins - math.sqrt(num_wins)
    adj_losses = num_losses + math.sqrt(num_losses)
    pess_gross_win = avg_win * adj_wins
    pess_gross_loss = abs(avg_loss) * adj_losses
    return ((pess_gross_win - pess_gross_loss) / margin_required) * 100.0


def pardo_wfe_pct(annualized_oos: float, annualized_is: float) -> float:
    """PARDO_CH11_R01: Walk-Forward Efficiency %."""
    if annualized_is == 0:
        return 0.0
    return (annualized_oos / annualized_is) * 100.0


def pardo_remaining_df_pct(
    n_bars: int, rules_and_params: int, fields_per_bar: int = 4, startup_bars: int = 0
) -> float:
    """PARDO_CH13_R02: Remaining Degrees of Freedom %."""
    total = n_bars * fields_per_bar
    if total <= 0:
        return 0.0
    used = rules_and_params + startup_bars * fields_per_bar
    return ((total - used) / total) * 100.0


# ---------------------------------------------------------------------------
# ARONSON (Book 10 — exact statistical formulas)
# ---------------------------------------------------------------------------


def aronson_detrended_return(positions: pd.Series, returns: pd.Series) -> pd.Series:
    """ARONSON_APP_R01: pos * (ret - ret.mean()) to remove secular drift bias."""
    return positions * (returns - returns.mean())


def aronson_expected_return(
    p_long: float, p_short: float, avg_daily_change: float
) -> float:
    """ARONSON_CH01_R09: ER = [p(L) * ADC] - [p(S) * ADC]."""
    return (p_long * avg_daily_change) - (p_short * avg_daily_change)


def aronson_standard_error(sample_std: float, n: int) -> float:
    """ARONSON_CH04_R03: SE = sigma_hat / sqrt(n)."""
    if n <= 0:
        return float("nan")
    return sample_std / math.sqrt(n)


def elder_channel_width(close, length=21):
    """Elder p. 172. Root mean squared deviations from the EMA at each bar."""
    return ((close - ema(close, length)) ** 2).rolling(length).mean() ** 0.5
