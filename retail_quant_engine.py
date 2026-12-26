"""Unified causal (zero-lookahead) retail quant research & verification engine for Azalyst Alpha X.

Scope: Retail intraday/swing completed bars only (M15, M30, H1, H4, D1).
No tick/HFT assumptions, no order placement, no silent promotion to live trading.
Reconciles known divergences across scanner.py, guards.py, alpha_lab/engine.py, and watch.py.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from indicators import atr, elder_channel_width, elder_impulse, ema

ALLOWED_TIMEFRAMES: Dict[str, int] = {"M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}
OHLC_COLS = ["Open", "High", "Low", "Close"]


# ---------------------------------------------------------------------------
# 1. Configuration, Cost Scenarios & Instrument Specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    asset_class: str  # forex | precious_metals | energies | equity_indices | crypto
    tick_size: float
    point: float
    contract_size: float
    min_lot: float
    lot_step: float
    max_lot: float
    leverage: float
    point_usd: float  # USD value of 1.0 full price unit per 1.0 lot (NaN if FX conversion required)
    quote_ccy: str = "USD"
    base_ccy: str = ""
    commission_rt_per_lot: float = 0.0
    crypto_fee_bps_rt: float = 0.0
    swap_long: float = 0.0
    swap_short: float = 0.0
    swap_mode: str = "points"  # points | interest_pct | usd_per_lot | disabled
    triple_swap_weekday: Optional[int] = 2  # Mon=0..Wed=2..Fri=4; None for crypto
    broker_margin_per_lot: Optional[float] = None
    min_stop_distance: float = 0.0

    @property
    def pip_size(self) -> float:
        if self.asset_class == "forex":
            return 0.01 if self.symbol.endswith("JPY") else 0.0001
        return self.tick_size * 10.0

    @property
    def trading_days_per_year(self) -> float:
        return 365.0 if self.asset_class == "crypto" else 256.0


@dataclass(frozen=True)
class CostScenario:
    name: str
    spread_mult: float = 1.0
    slippage_ticks_rt: float = 1.0
    commission_mult: float = 1.0
    swap_mult: float = 1.0
    allow_positive_swap: bool = False


COST_SCENARIOS: Dict[str, CostScenario] = {
    "base": CostScenario("base", 1.0, 1.0, 1.0, 1.0, False),
    "stress_2x": CostScenario("stress_2x", 2.0, 2.0, 2.0, 2.0, False),
    "stress_3x_news": CostScenario("stress_3x_news", 3.0, 3.0, 2.0, 3.0, False),
}

DEFAULT_CRYPTO_SPREAD_BPS: float = 15.0  # 0.15% realistic CFD crypto spread floor (scales with price)
DEFAULT_SPREAD_FLOOR_UNITS: Dict[str, float] = {
    "forex": 1.2,            # pips (conservative CFD floor when Spread==0/NaN)
    "precious_metals": 25.0, # ticks ($0.25/oz gold)
    "energies": 4.0,         # ticks ($0.04/bbl oil)
    "equity_indices": 1.5,   # index pts (overridden per symbol below)
    "crypto": 20.0,          # fallback ticks only when ref_price is omitted
}
SYMBOL_MIN_SPREAD_PRICE: Dict[str, float] = {
    "NDX100": 1.8, "DJI30": 3.0, "SPX500": 0.6, "GER40": 1.5, "JP225": 8.0, "STX50": 1.5, "FTSE100": 1.5,
}


def spread_floor_price(spec: InstrumentSpec, ref_price: Optional[float] = None) -> float:
    if spec.symbol in SYMBOL_MIN_SPREAD_PRICE:
        return SYMBOL_MIN_SPREAD_PRICE[spec.symbol]
    if spec.asset_class == "crypto" and ref_price is not None and math.isfinite(ref_price) and ref_price > 0:
        return max(spec.tick_size, (DEFAULT_CRYPTO_SPREAD_BPS / 10_000.0) * float(ref_price))
    units = DEFAULT_SPREAD_FLOOR_UNITS.get(spec.asset_class, 2.0)
    unit_px = spec.pip_size if spec.asset_class == "forex" else spec.tick_size
    return units * unit_px


@dataclass(frozen=True)
class AccountRules:
    size: float = 5000.0
    daily_pct: float = 5.0
    total_pct: float = 10.0
    target_pct: float = 8.0
    risk_pct: float = 0.25
    reduced_pct: float = 0.125
    reserve_pct: float = 0.25
    margin_fraction: float = 0.20
    annual_vol_pct: float = 4.0
    max_positions: int = 1
    max_per_currency: int = 1
    inactivity_days: int = 30
    min_trading_days: int = 3
    news_minutes: int = 5
    reset_hour_utc: int = 0
    sizing_mode: str = "min_lot_only"  # min_lot_only | risk_capped_scale
    use_reduced_risk: bool = True
    use_carver_cap: bool = True
    use_daily_room_cap: bool = True


def default_instrument_spec(symbol: str, asset_class: str) -> InstrumentSpec:
    """Conservative FundingPips-style defaults when live MT5 metadata is absent."""
    if asset_class == "forex":
        tick = 0.001 if symbol.endswith("JPY") else 0.00001
        return InstrumentSpec(
            symbol, asset_class, tick, tick, 100_000.0, 0.01, 0.01, 100.0, 30.0,
            point_usd=100_000.0 if symbol.endswith("USD") else float("nan"),  # require FX conversion for non-USD quote
            base_ccy=symbol[:3], quote_ccy=symbol[3:6],
            commission_rt_per_lot=10.0, swap_long=-5.0, swap_short=-5.0, swap_mode="points", triple_swap_weekday=2,
        )
    if asset_class == "precious_metals":
        silver = "XAG" in symbol
        tick = 0.001 if silver else 0.01
        c = 5000.0 if silver else 100.0
        return InstrumentSpec(
            symbol, asset_class, tick, tick, c, 0.01, 0.01, 50.0, 5.0, point_usd=c,
            base_ccy=symbol[:3], quote_ccy="USD",
            commission_rt_per_lot=10.0, swap_long=-15.0, swap_short=-10.0, swap_mode="points", triple_swap_weekday=2,
        )
    if asset_class == "crypto":
        tick = 0.0001 if any(k in symbol.upper() for k in ("XRP", "DOGE", "ADA", "TRX", "XLM")) else 0.01
        return InstrumentSpec(
            symbol, asset_class, tick, tick, 1.0, 0.01, 0.01, 50.0, 1.0, point_usd=1.0,
            base_ccy=symbol[:3], quote_ccy="USD",
            crypto_fee_bps_rt=4.0, swap_long=-10.0, swap_short=-10.0, swap_mode="interest_pct", triple_swap_weekday=None,
        )
    if asset_class == "energies":
        return InstrumentSpec(
            symbol, asset_class, 0.01, 0.01, 100.0, 0.01, 0.01, 50.0, 5.0, point_usd=100.0,
            quote_ccy="USD", swap_long=-8.0, swap_short=-8.0, swap_mode="points", triple_swap_weekday=4,
        )
    return InstrumentSpec(
        symbol, asset_class, 0.1, 0.1, 1.0, 0.1, 0.1, 50.0, 5.0, point_usd=1.0,
        quote_ccy="USD", swap_long=-5.0, swap_short=-5.0, swap_mode="points", triple_swap_weekday=4,
    )


# ---------------------------------------------------------------------------
# 2. Causal Data Validation, Resampling & Guards
# ---------------------------------------------------------------------------


def normalize_ohlcv(df: pd.DataFrame, timeframe: str, now_utc: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    if timeframe not in ALLOWED_TIMEFRAMES:
        raise ValueError(f"Disallowed retail timeframe {timeframe!r}; expected one of {sorted(ALLOWED_TIMEFRAMES)}")
    out = df.copy().rename(columns={c: c.title() for c in df.columns if c.lower() in {"open", "high", "low", "close", "volume", "spread", "tick_volume"}})
    for col in OHLC_COLS:
        if col not in out.columns:
            raise ValueError(f"Missing column {col}")
    if "Spread" not in out.columns:
        out["Spread"] = np.nan
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index, utc=True))
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")].dropna(subset=OHLC_COLS)
    if now_utc is not None:
        cutoff = pd.Timestamp(now_utc)
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff
        out = out[out.index + pd.Timedelta(minutes=ALLOWED_TIMEFRAMES[timeframe]) <= cutoff]
    if len(out) == 0:
        return out
    vals = out[OHLC_COLS].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals <= 0).any():
        raise ValueError("Non-finite or non-positive OHLC values")
    if (out["High"] < out[OHLC_COLS].max(axis=1)).any() or (out["Low"] > out[OHLC_COLS].min(axis=1)).any():
        raise ValueError("OHLC envelope violation (High < max or Low > min)")
    return out


def resample_causal(df: pd.DataFrame, src_tf: str, dst_tf: str, require_full_bucket: bool = True) -> pd.DataFrame:
    src_m, dst_m = ALLOWED_TIMEFRAMES[src_tf], ALLOWED_TIMEFRAMES[dst_tf]
    if dst_m < src_m or dst_m % src_m != 0:
        raise ValueError(f"Cannot cleanly aggregate {src_tf} -> {dst_tf}")
    if dst_m == src_m:
        return df.copy()
    rule = f"{dst_m}min" if dst_m < 1440 else "1D"
    resample_kw = dict(label="left", closed="left")
    if dst_m < 1440:
        resample_kw["origin"] = "epoch"
    grp = df.resample(rule, **resample_kw)
    agg_spec = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg_spec["Volume"] = "sum"
    if "Spread" in df.columns:
        agg_spec["Spread"] = "last"
    res = grp.agg(agg_spec).dropna(subset=OHLC_COLS)
    if require_full_bucket:
        counts = grp["Close"].count().reindex(res.index)
        first_t = df.index.to_series().resample(rule, **resample_kw).first().reindex(res.index)
        last_t = df.index.to_series().resample(rule, **resample_kw).last().reindex(res.index)
        res = res.loc[(counts == (dst_m // src_m)) & ((last_t - first_t) == pd.Timedelta(minutes=dst_m - src_m))].copy()
    return res


def asof_htf_series(htf_series: pd.Series, htf_tf: str, target_index: pd.DatetimeIndex) -> pd.Series:
    dur = pd.Timedelta(minutes=ALLOWED_TIMEFRAMES[htf_tf])
    available = htf_series.copy()
    available.index = pd.DatetimeIndex(available.index) + dur
    available = available[~available.index.duplicated(keep="last")].sort_index()
    return available.reindex(target_index, method="ffill")


def causal_spike_flags(close: pd.Series, max_mult: float = 8.0, min_history: int = 20, rel_floor: float = 1e-6) -> pd.Series:
    abs_ret = close.pct_change().abs()
    prior_med = abs_ret.shift(1).rolling(window=max(min_history, 96), min_periods=min_history).median()
    return (abs_ret > max_mult * prior_med.clip(lower=rel_floor)).fillna(False)


def symbol_currencies(symbol: str, asset_class: str) -> set[str]:
    s = symbol.upper().replace("=X", "")
    if asset_class in ("precious_metals", "energies", "crypto"):
        return {"USD"}
    if s in ("GER40", "STX50"):
        return {"EUR", "USD"}
    if s == "JP225":
        return {"JPY", "USD"}
    if s == "FTSE100":
        return {"GBP", "USD"}
    if s in ("SPX500", "NDX100", "DJI30"):
        return {"USD"}
    return {s[:3], s[3:6]} if len(s) >= 6 else {"USD"}


def check_news_strict(
    ts_utc: pd.Timestamp,
    symbol: str,
    asset_class: str,
    events: Optional[Sequence[dict]],
    window_minutes: int = 5,
    covered_currencies: Optional[Iterable[str]] = None,
) -> str:
    if not events:
        return "NO_CALENDAR"
    need = symbol_currencies(symbol, asset_class)
    if covered_currencies is not None:
        cov = {str(c).upper() for c in covered_currencies}
        if not need.issubset(cov) and "ALL" not in cov:
            return "NO_CALENDAR"
    need_all = need | {"ALL"}
    t = pd.Timestamp(ts_utc)
    t_dt = (t.tz_localize("UTC") if t.tzinfo is None else t).to_pydatetime()
    delta = timedelta(minutes=window_minutes)
    for ev in events:
        try:
            when = datetime.fromisoformat(str(ev["time_utc"]).replace("Z", "+00:00"))
            end = datetime.fromisoformat(str(ev.get("end_utc", ev["time_utc"])).replace("Z", "+00:00"))
            if not when.tzinfo or not end.tzinfo or end < when:
                return "NO_CALENDAR"
        except (KeyError, ValueError, TypeError):
            return "NO_CALENDAR"
        if str(ev.get("impact", "")).upper() in {"HIGH", "RED"} and str(ev.get("currency", "")).upper() in need_all:
            if when - delta <= t_dt <= end + delta:
                return "LOCKED"
    return "CLEAR"


# ---------------------------------------------------------------------------
# 3. Unified Prop-Firm Sizing & Risk Engine
# ---------------------------------------------------------------------------


def floor_lot(raw: float, step: float, min_lot: float, max_lot: float) -> float:
    from decimal import Decimal
    if not math.isfinite(raw) or raw <= 0 or step <= 0:
        return 0.0
    v, q = Decimal(str(min(raw, max_lot))), Decimal(str(step))
    lots = float((v // q) * q)
    return round(lots, 8) if lots + 1e-12 >= min_lot else 0.0


def roundtrip_fee_usd(spec: InstrumentSpec, price: float, point_usd: float, scenario: CostScenario) -> float:
    if spec.asset_class == "crypto":
        return (spec.crypto_fee_bps_rt / 10_000.0) * price * point_usd * scenario.commission_mult
    return spec.commission_rt_per_lot * scenario.commission_mult


def compute_overnight_swap_usd(
    spec: InstrumentSpec, side: int, entry_day_utc: pd.Timestamp, exit_day_utc: pd.Timestamp,
    price: float, point_usd: float, scenario: CostScenario,
) -> float:
    if spec.swap_mode == "disabled" or exit_day_utc <= entry_day_utc:
        return 0.0
    raw_rate = spec.swap_long if side > 0 else spec.swap_short
    rate = raw_rate if scenario.allow_positive_swap else min(0.0, raw_rate)
    if rate == 0.0:
        return 0.0
    cur, end, total_mult = entry_day_utc.normalize(), exit_day_utc.normalize(), 0
    while cur < end:
        if spec.triple_swap_weekday is None:
            total_mult += 1  # crypto trades 24/7
        elif cur.weekday() < 5:
            # Skip Sat/Sun because weekend carry is already bundled into triple_swap_weekday.
            total_mult += 3 if cur.weekday() == spec.triple_swap_weekday else 1
        cur += pd.Timedelta(days=1)
    if spec.swap_mode == "points":
        per_day_pnl = rate * spec.point * point_usd
    elif spec.swap_mode == "interest_pct":
        per_day_pnl = rate * (price * point_usd) / 36000.0
    elif spec.swap_mode == "usd_per_lot":
        per_day_pnl = rate
    else:
        return 0.0
    return -total_mult * per_day_pnl * scenario.swap_mult  # positive = cost


def size_position(
    equity: float, balance: float, daily_floor: float, free_margin: float, used_margin: float,
    entry_price: float, stop_price: float, spread_price: float, daily_vol: float,
    spec: InstrumentSpec, rules: AccountRules, scenario: CostScenario,
    point_usd_override: Optional[float] = None,
) -> Tuple[float, float, str]:
    point_usd = spec.point_usd if point_usd_override is None else point_usd_override
    if not math.isfinite(point_usd) or point_usd <= 0 or entry_price <= 0:
        return 0.0, 0.0, "invalid_point_usd"
    stop_dist = abs(entry_price - stop_price)
    if not math.isfinite(stop_dist) or stop_dist <= max(spec.tick_size, spec.min_stop_distance):
        return 0.0, 0.0, "invalid_stop_distance"
    bal_min = min(equity, balance)
    overall_floor = rules.size * (1.0 - rules.total_pct / 100.0)
    room = bal_min - max(daily_floor, overall_floor)
    if room <= 0:
        return 0.0, 0.0, "loss_floor_reached"
    if balance >= rules.size * (1.0 + rules.target_pct / 100.0):
        return 0.0, 0.0, "phase_target_reached"
    reserve = rules.size * rules.reserve_pct / 100.0
    capital = min(rules.size, bal_min)
    risk_pct = min(rules.risk_pct, rules.reduced_pct) if rules.use_reduced_risk else rules.risk_pct
    budget = min(capital * risk_pct / 100.0, room - reserve)
    if rules.use_daily_room_cap:
        budget = min(budget, (balance - overall_floor) * 0.10)
    if budget <= 0:
        return 0.0, 0.0, "no_risk_budget"
    slippage_price = spec.tick_size * scenario.slippage_ticks_rt
    loss_per_lot = (stop_dist + spread_price + slippage_price) * point_usd + roundtrip_fee_usd(spec, entry_price, point_usd, scenario)
    if not math.isfinite(loss_per_lot) or loss_per_lot <= 0:
        return 0.0, 0.0, "invalid_loss"
    tharp_cap = floor_lot(budget / loss_per_lot, spec.lot_step, spec.min_lot, spec.max_lot)
    if rules.use_carver_cap:
        if not math.isfinite(daily_vol) or daily_vol <= 0:
            return 0.0, loss_per_lot, "missing_daily_vol"
        daily_cash_vol = (capital * (rules.annual_vol_pct / 100.0)) / math.sqrt(spec.trading_days_per_year)
        carver_cap = floor_lot(daily_cash_vol / (daily_vol * point_usd), spec.lot_step, spec.min_lot, spec.max_lot)
    else:
        carver_cap = spec.max_lot
    margin_per_lot = max(spec.broker_margin_per_lot or 0.0, (entry_price * point_usd) / spec.leverage)
    avail_margin = min(rules.margin_fraction * free_margin, rules.margin_fraction * capital - used_margin)
    if avail_margin <= 0 or margin_per_lot <= 0:
        return 0.0, loss_per_lot, "margin_exhausted"
    margin_cap = floor_lot(avail_margin / margin_per_lot, spec.lot_step, spec.min_lot, spec.max_lot)
    max_allowed = min(tharp_cap, carver_cap, margin_cap)
    if max_allowed < spec.min_lot:
        return 0.0, loss_per_lot, "min_lot_exceeds_limit"
    lots = spec.min_lot if rules.sizing_mode == "min_lot_only" else max_allowed
    if math.ceil(lots * loss_per_lot * 100.0 - 1e-8) / 100.0 > budget + 1e-9:
        return 0.0, loss_per_lot, "rounded_loss_exceeds_budget"
    if lots * margin_per_lot > avail_margin + 1e-9:
        return 0.0, loss_per_lot, "margin_exceeded"
    return lots, loss_per_lot, "ok"


# ---------------------------------------------------------------------------
# 4. Causal Regime Tagging & Strategy Registry
# ---------------------------------------------------------------------------


def tag_market_stage(df: pd.DataFrame) -> pd.Series:
    c = df["Close"]
    e20 = ema(c, 20)
    slope = e20 - e20.shift(4)
    width = elder_channel_width(c, 21)
    q10 = width.rolling(40, min_periods=20).quantile(0.10)
    q85 = width.rolling(40, min_periods=20).quantile(0.85)
    stages = pd.Series("mixed", index=df.index, dtype="object")
    stages.loc[(c > e20) & (slope > 0)] = "trending_up"
    stages.loc[(c < e20) & (slope < 0)] = "trending_down"
    stages.loc[width <= q10] = "range_compression"
    stages.loc[width >= q85] = "high_vol_expansion"
    stages.loc[e20.isna() | slope.isna()] = "warmup"
    return stages


@dataclass
class RawSignals:
    side: np.ndarray
    entry_price: np.ndarray
    stop_price: np.ndarray
    rr: float
    exit_signal: np.ndarray
    max_bars: int = 0
    session_exit: bool = False
    ambiguous: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    is_resting_intrabar: bool = False


def _causal_grimes_failure_arrays(df: pd.DataFrame, lookback: int = 120) -> Tuple[np.ndarray, np.ndarray]:
    h, l, c = df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float)
    n = len(c)
    out, ext = np.zeros(n, dtype="i1"), np.full(n, np.nan)
    for sign, x in [(1, l), (-1, -h)]:
        y = sign * c
        stack: List[int] = []
        flag = np.zeros(n, dtype=bool)
        extreme = np.full(n, np.nan)
        for i in range(3, n):
            j = i - 2
            if x[j] < x[j - 1] and x[j] < x[j + 1]:
                stack.append(j)
            same = following = False
            while stack and x[i] < x[stack[-1]]:
                k = stack.pop()
                if i - k > lookback - 1 or y[i - 1] <= x[k]:
                    continue
                if y[i] > x[k]:
                    same = True
                elif i + 1 < n and y[i] < x[k] and y[i + 1] > x[k]:
                    following = True
            if same:
                flag[i] = True
                extreme[i] = np.fmin(extreme[i], x[i])
            if following:
                flag[i + 1] = True
                extreme[i + 1] = np.fmin(extreme[i + 1], min(x[i], x[i + 1]))
            if len(stack) > 2 * lookback:
                stack = [m for m in stack if m > i - lookback]
        out[flag] += sign
        ext[flag] = sign * extreme[flag]
    ext[out == 0] = np.nan
    return out, ext


def _htf_pair_for(tf: str) -> Tuple[str, str]:
    return {"M15": ("H1", "H4"), "M30": ("H1", "H4"), "H1": ("H4", "D1"), "H4": ("D1", "D1"), "D1": ("D1", "D1")}[tf]


def gen_grimes_failure_test(
    df: pd.DataFrame, spec: InstrumentSpec, timeframe: str, htf_frames: Dict[str, pd.DataFrame],
    lookback: int = 120, stop_buffer_atr: float = 0.10, rr: float = 2.0,
    htf_mode: str = "none", max_bars: int = 0,
) -> RawSignals:
    n = len(df)
    sig_t, ext_t = _causal_grimes_failure_arrays(df, lookback=lookback)
    atr14 = atr(df, 14).shift(1).to_numpy(float)
    buf = np.where(stop_buffer_atr > 0, stop_buffer_atr * atr14, spec.tick_size)
    sl_t = ext_t - sig_t * buf
    if htf_mode in ("elder_permit", "elder_strict"):
        h1_tf, h4_tf = _htf_pair_for(timeframe)
        if h1_tf in htf_frames and h4_tf in htf_frames:
            close_ts = df.index + pd.Timedelta(minutes=ALLOWED_TIMEFRAMES[timeframe])
            imp1 = asof_htf_series(elder_impulse(htf_frames[h1_tf]), h1_tf, close_ts).to_numpy()
            imp2 = asof_htf_series(elder_impulse(htf_frames[h4_tf]), h4_tf, close_ts).to_numpy()
            ok = np.zeros(n, dtype=bool)
            for s, allow in [(1, ("GREEN",) if htf_mode == "elder_strict" else ("GREEN", "BLUE")),
                             (-1, ("RED",) if htf_mode == "elder_strict" else ("RED", "BLUE"))]:
                ok |= (sig_t == s) & np.isin(imp1, allow) & np.isin(imp2, allow)
            sig_t = np.where(ok, sig_t, 0)
        else:
            sig_t = np.zeros(n, dtype="i1")
    elif htf_mode == "fade_extreme":
        e20, a_cur = ema(df["Close"], 20).to_numpy(), atr(df, 14).to_numpy()
        sig_t = np.where(
            ((sig_t == 1) & (df["Low"].to_numpy() < e20 - 1.5 * a_cur))
            | ((sig_t == -1) & (df["High"].to_numpy() > e20 + 1.5 * a_cur)),
            sig_t, 0,
        )
    return RawSignals(
        side=np.r_[0, sig_t[:-1]].astype(float), entry_price=np.full(n, np.nan),
        stop_price=np.r_[np.nan, sl_t[:-1]], rr=rr, exit_signal=np.zeros(n), max_bars=max_bars,
    )


def gen_raschke_id_nr4(
    df: pd.DataFrame, spec: InstrumentSpec, timeframe: str, htf_frames: Dict[str, pd.DataFrame],
    rr: float = 0.0, max_bars: int = 4, mode: str = "id_nr4", hv_ratio: float = 0.50, nr_window: int = 4,
    execution_mode: str = "close_confirmed",
) -> RawSignals:
    h, l, c = df["High"], df["Low"], df["Close"]
    rng = h - l
    inside = (h < h.shift(1)) & (l > l.shift(1))
    nr = rng < rng.shift(1).rolling(nr_window - 1).min()
    if mode == "id_nr4":
        cond = inside & nr
    elif mode == "hv_squeeze":
        ret = np.log(c).diff()
        cond = (ret.rolling(6).std() < hv_ratio * ret.rolling(100).std()) & (inside | nr)
    else:
        raise ValueError(f"Unknown mode {mode}")
    ok = cond.shift(1).eq(True).to_numpy()
    up, dn = (h.shift(1) + spec.tick_size).to_numpy(float), (l.shift(1) - spec.tick_size).to_numpy(float)
    if execution_mode == "close_confirmed":
        bc = c.to_numpy(float)
        sig_t = np.where(ok & (bc >= up), 1.0, np.where(ok & (bc <= dn), -1.0, 0.0))
        sl_t = np.where(sig_t > 0, dn, np.where(sig_t < 0, up, np.nan))
        return RawSignals(
            np.r_[0.0, sig_t[:-1]], np.full(len(df), np.nan), np.r_[np.nan, sl_t[:-1]],
            rr, np.zeros(len(df)), max_bars=max_bars,
        )
    if execution_mode != "intrabar_amb_drop":
        raise ValueError(f"Unknown execution_mode {execution_mode!r}")
    bh, bl, bo = h.to_numpy(float), l.to_numpy(float), df["Open"].to_numpy(float)
    hit_u, hit_d = ok & (bh >= up), ok & (bl <= dn)
    amb = hit_u & hit_d
    side = np.where(amb, 0.0, hit_u.astype(float) - hit_d.astype(float))
    entry = np.where(side > 0, np.maximum(bo, up), np.where(side < 0, np.minimum(bo, dn), np.nan))
    stop = np.where(side > 0, dn, np.where(side < 0, up, np.nan))
    return RawSignals(side, entry, stop, rr, np.zeros(len(df)), max_bars=max_bars, ambiguous=amb, is_resting_intrabar=True)


def gen_raschke_roc2(
    df: pd.DataFrame, spec: InstrumentSpec, timeframe: str, htf_frames: Dict[str, pd.DataFrame],
    diff_n: int = 2, stop_atr: float = 2.0,
) -> RawSignals:
    roc_slope = df["Close"].diff(diff_n).diff()
    turn_t = ((roc_slope > 0) & (roc_slope.shift(1) <= 0)).astype(int) - ((roc_slope < 0) & (roc_slope.shift(1) >= 0)).astype(int)
    side = np.r_[0, turn_t.to_numpy()[:-1]].astype(float)
    prev_atr = np.r_[np.nan, atr(df, 14).to_numpy(float)[:-1]]
    stop = np.where(side != 0, df["Open"].to_numpy(float) - side * stop_atr * prev_atr, np.nan)
    return RawSignals(side, np.full(len(df), np.nan), stop, 0.0, side.copy())


def gen_pardo_momentum_surge(
    df: pd.DataFrame, spec: InstrumentSpec, timeframe: str, htf_frames: Dict[str, pd.DataFrame],
    k_up: float = 0.55, k_dn: float = 0.75, range_n: int = 3, stop_atr: float = 2.0,
    execution_mode: str = "close_confirmed",
) -> RawSignals:
    mean_r = (df["High"] - df["Low"]).rolling(range_n).mean().shift(1).to_numpy(float)
    prev_c = df["Close"].shift(1).to_numpy(float)
    prev_atr = atr(df, 14).shift(1).to_numpy(float)
    up, dn = prev_c + k_up * mean_r, prev_c - k_dn * mean_r
    if execution_mode == "close_confirmed":
        bc = df["Close"].to_numpy(float)
        sig_t = np.where(bc >= up, 1.0, np.where(bc <= dn, -1.0, 0.0))
        side = np.r_[0.0, sig_t[:-1]]
        atr_shift = np.r_[np.nan, atr(df, 14).to_numpy(float)[:-1]]
        stop = np.where(side != 0, df["Open"].to_numpy(float) - side * stop_atr * atr_shift, np.nan)
        return RawSignals(side, np.full(len(df), np.nan), stop, 0.0, side.copy())
    if execution_mode != "intrabar_amb_drop":
        raise ValueError(f"Unknown execution_mode {execution_mode!r}")
    bh, bl, bo = df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Open"].to_numpy(float)
    hit_u, hit_d = bh >= up, bl <= dn
    amb = hit_u & hit_d
    side = np.where(amb, 0.0, hit_u.astype(float) - hit_d.astype(float))
    entry = np.where(side > 0, np.maximum(bo, up), np.where(side < 0, np.minimum(bo, dn), np.nan))
    stop = np.where(side != 0, entry - side * stop_atr * prev_atr, np.nan)
    return RawSignals(side, entry, stop, 0.0, side.copy(), ambiguous=amb, is_resting_intrabar=True)


def gen_lien_round_level(
    df: pd.DataFrame, spec: InstrumentSpec, timeframe: str, htf_frames: Dict[str, pd.DataFrame],
    atr_stretch: float = 1.5, offset_pips: float = 5.0, stop_pips: float = 20.0, rr: float = 2.0,
    execution_mode: str = "close_confirmed",
) -> RawSignals:
    pip = spec.pip_size
    step = 100.0 * pip
    p = df["Close"].shift(1).to_numpy(float)
    sma20 = df["Close"].rolling(20).mean().shift(1).to_numpy(float)
    a14 = atr(df, 14).shift(1).to_numpy(float)
    u, d = np.floor(p / step) * step - offset_pips * pip, np.ceil(p / step) * step + offset_pips * pip
    bo, bh, bl = df["Open"].to_numpy(float), df["High"].to_numpy(float), df["Low"].to_numpy(float)
    buy, sell = (p < sma20 - atr_stretch * a14) & (bl <= u), (p > sma20 + atr_stretch * a14) & (bh >= d)
    if execution_mode == "close_confirmed":
        bc = df["Close"].to_numpy(float)
        raw_t = np.where((p < sma20 - atr_stretch * a14) & (bl <= u) & (bc >= u), 1.0,
                         np.where((p > sma20 + atr_stretch * a14) & (bh >= d) & (bc <= d), -1.0, 0.0))
        bucket = df.index.normalize()
        attempts = pd.Series(raw_t != 0, index=df.index).groupby(bucket).cumsum().to_numpy()
        sig_t = np.where(attempts == 1, raw_t, 0.0)
        side = np.r_[0.0, sig_t[:-1]]
        stop = np.where(side != 0, bo - side * stop_pips * pip, np.nan)
        return RawSignals(side, np.full(len(df), np.nan), stop, rr, np.zeros(len(df)), session_exit=True)
    if execution_mode != "intrabar_amb_drop":
        raise ValueError(f"Unknown execution_mode {execution_mode!r}")
    amb = buy & sell
    side = np.where(amb, 0.0, buy.astype(float) - sell.astype(float))
    bucket = df.index.normalize()
    attempts = pd.Series(side != 0, index=df.index).groupby(bucket).cumsum().to_numpy()
    side = np.where(attempts == 1, side, 0.0)
    entry = np.where(side > 0, np.minimum(bo, u), np.where(side < 0, np.maximum(bo, d), np.nan))
    stop = np.where(side != 0, entry - side * stop_pips * pip, np.nan)
    return RawSignals(side, entry, stop, rr, np.zeros(len(df)), session_exit=True, ambiguous=amb, is_resting_intrabar=True)


def gen_random_null(
    df: pd.DataFrame, spec: InstrumentSpec, timeframe: str, htf_frames: Dict[str, pd.DataFrame],
    prob: float = 0.03, stop_atr: float = 2.0, rr: float = 2.0, seed: int = 20261225,
) -> RawSignals:
    sym_seed = int.from_bytes(hashlib.blake2b(f"{seed}:{spec.symbol}:{timeframe}".encode(), digest_size=8).digest(), "big")
    rng = np.random.default_rng(sym_seed)
    n = len(df)
    side = np.where(rng.random(n) < prob, rng.choice([-1.0, 1.0], size=n), 0.0)
    prev_atr = atr(df, 14).shift(1).to_numpy(float)
    stop = np.where(side != 0, df["Open"].to_numpy(float) - side * stop_atr * prev_atr, np.nan)
    return RawSignals(side, np.full(n, np.nan), stop, rr, np.zeros(n))


def _wrap_raschke(default_mode: str) -> Callable[..., RawSignals]:
    def _fn(df: pd.DataFrame, spec: InstrumentSpec, tf: str, htf: Dict[str, pd.DataFrame], **kw: object) -> RawSignals:
        mode = str(kw.pop("mode", default_mode))
        if mode != default_mode:
            raise ValueError(f"mode={mode!r} conflicts with registered {default_mode!r}")
        return gen_raschke_id_nr4(df, spec, tf, htf, mode=mode, **kw)  # type: ignore[arg-type]
    return _fn


STRATEGY_REGISTRY: Dict[str, Callable[..., RawSignals]] = {
    "GRIMES_FT": gen_grimes_failure_test,
    "RASCHKE_IDNR4": _wrap_raschke("id_nr4"),
    "RASCHKE_HV_SQUEEZE": _wrap_raschke("hv_squeeze"),
    "RASCHKE_ROC2": gen_raschke_roc2,
    "PARDO_SURGE": gen_pardo_momentum_surge,
    "LIEN_DOUBLE_ZERO": gen_lien_round_level,
    "NULL_RANDOM": gen_random_null,
}


# ---------------------------------------------------------------------------
# 5. Bid/Ask-Aware Retail Trade Simulator
# ---------------------------------------------------------------------------


@dataclass
class TradeRecord:
    symbol: str; timeframe: str; strategy: str; scenario: str; entry_time: str; exit_time: str
    side: int; stage: str; entry_price: float; stop_price: float; target_price: Optional[float]
    exit_price: float; exit_reason: str; lots: float; planned_risk_usd: float
    cost_usd: float; swap_usd: float; net_usd: float; r_multiple: float


@dataclass
class BacktestResult:
    symbol: str; timeframe: str; strategy: str; scenario: str; trades: List[TradeRecord]
    counts: Dict[str, int]; account_outcome: str; end_balance: float; max_dd_usd: float
    max_dd_pct: float; daily_returns: pd.Series; equity_curve: List[Tuple[str, float]]


def _estimate_carver_daily_vol(df: pd.DataFrame, timeframe: str, htf_frames: Dict[str, pd.DataFrame]) -> np.ndarray:
    if timeframe == "D1":
        return df["Close"].diff().ewm(span=35, min_periods=10, adjust=True).std().shift(1).to_numpy(float)
    d1 = htf_frames.get("D1")
    if d1 is not None and len(d1) >= 12:
        dv = d1["Close"].diff().ewm(span=35, min_periods=10, adjust=True).std()
        close_ts = df.index + pd.Timedelta(minutes=ALLOWED_TIMEFRAMES[timeframe])
        return asof_htf_series(dv, "D1", close_ts).shift(1).to_numpy(float)
    bars_per_day = max(1.0, 1440.0 / ALLOWED_TIMEFRAMES[timeframe])
    return (df["Close"].diff().ewm(span=35 * int(min(bars_per_day, 16)), min_periods=10, adjust=True).std().shift(1) * math.sqrt(bars_per_day)).to_numpy(float)


def simulate_single(
    df: pd.DataFrame, spec: InstrumentSpec, timeframe: str, strategy_name: str, sig: RawSignals,
    htf_frames: Optional[Dict[str, pd.DataFrame]] = None, rules: AccountRules = AccountRules(),
    scenario: CostScenario = COST_SCENARIOS["base"], events: Optional[Sequence[dict]] = None,
    covered_currencies: Optional[Iterable[str]] = None, start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None, default_spread_ticks: Optional[float] = None,
    enforce_account_stop: bool = False, forced_fills: Optional[Dict[int, float]] = None,
    use_spread_floors: bool = True,
) -> BacktestResult:
    htf = htf_frames or {}
    n, idx = len(df), df.index
    bo, bh, bl, bc = (df[k].to_numpy(float) for k in OHLC_COLS)
    raw_sp = df["Spread"].shift(1).to_numpy(float) * spec.point
    if use_spread_floors:
        if default_spread_ticks is not None:
            floor_px: np.ndarray | float = default_spread_ticks * spec.tick_size
        elif spec.asset_class == "crypto":
            prev_c = np.r_[bo[0], bc[:-1]]
            floor_px = np.maximum(spec.tick_size, (DEFAULT_CRYPTO_SPREAD_BPS / 10_000.0) * prev_c)
        else:
            floor_px = spread_floor_price(spec)
        sp = np.where(np.isfinite(raw_sp) & (raw_sp > 0), np.maximum(raw_sp, floor_px), floor_px) * scenario.spread_mult
    else:
        fb = (2.0 if default_spread_ticks is None else default_spread_ticks) * spec.tick_size
        sp = np.where(np.isfinite(raw_sp) & (raw_sp > 0), np.maximum(raw_sp, spec.tick_size), fb) * scenario.spread_mult
    stages = tag_market_stage(df).shift(1).fillna("warmup").to_numpy()
    spikes = causal_spike_flags(df["Close"]).shift(1).fillna(False).to_numpy()
    daily_vol = _estimate_carver_daily_vol(df, timeframe, htf)
    dates = (idx - pd.Timedelta(hours=rules.reset_hour_utc)).normalize()

    lo = 0 if start_ts is None else int(idx.searchsorted(pd.Timestamp(start_ts), side="left"))
    hi = n if end_ts is None else int(idx.searchsorted(pd.Timestamp(end_ts), side="left"))
    counts = dict(signals=0, ambiguous=0, busy=0, spike=0, news=0, size_skip=0, invalid=0, trades=0)
    trades: List[TradeRecord] = []
    balance = peak = rules.size
    max_dd = 0.0
    free_at = lo
    cur_day = None
    daily_floor = rules.size * (1.0 - rules.daily_pct / 100.0)
    overall_floor = rules.size * (1.0 - rules.total_pct / 100.0)
    last_trade_day = dates[lo] if lo < hi else None
    active_days = set()
    outcome = "open"
    day_pnl: Dict[pd.Timestamp, float] = {}
    eq_curve: List[Tuple[str, float]] = [(str(idx[lo]), balance)] if lo < hi else []

    for j in range(lo, hi):
        d = dates[j]
        if cur_day != d:
            cur_day = d
            daily_floor = math.ceil(balance * (1.0 - rules.daily_pct / 100.0) * 100.0 - 1e-8) / 100.0
        if enforce_account_stop and last_trade_day is not None and (d - last_trade_day).days > rules.inactivity_days:
            outcome = "inactive"
            break
        if forced_fills is not None:
            if j not in forced_fills:
                continue
        if sig.ambiguous.size == n and sig.ambiguous[j]:
            counts["ambiguous"] += 1
            continue
        s = int(sig.side[j])
        if s == 0:
            continue
        counts["signals"] += 1
        if forced_fills is None:
            if j < free_at:
                counts["busy"] += 1; continue
            if spikes[j]:
                counts["spike"] += 1; continue
            if events is not None and check_news_strict(idx[j], spec.symbol, spec.asset_class, events, rules.news_minutes, covered_currencies) != "CLEAR":
                counts["news"] += 1; continue
        p = bo[j] if not np.isfinite(sig.entry_price[j]) else float(sig.entry_price[j])
        sl = float(sig.stop_price[j])
        risk_dist = (p - sl) * s
        if not np.isfinite(p + sl + risk_dist) or risk_dist <= max(spec.tick_size, spec.min_stop_distance):
            counts["invalid"] += 1; continue
        tp = (p + s * risk_dist * sig.rr) if sig.rr > 0 else None
        if forced_fills is not None:
            lots = float(forced_fills[j])
            loss_per_lot = (risk_dist + float(sp[j]) + spec.tick_size * scenario.slippage_ticks_rt) * spec.point_usd + roundtrip_fee_usd(spec, p, spec.point_usd, scenario)
        else:
            lots, loss_per_lot, _ = size_position(balance, balance, daily_floor, balance, 0.0, p, sl, float(sp[j]), float(daily_vol[j]), spec, rules, scenario)
            if lots <= 0:
                counts["size_skip"] += 1; continue

        e, exit_px, reason, open_exit = hi - 1, bc[hi - 1], "cutoff", False
        slip_half = 0.5 * spec.tick_size * scenario.slippage_ticks_rt
        fill_adj = p + (sp[j] + slip_half if s > 0 else -slip_half)
        fee_est = roundtrip_fee_usd(spec, p, spec.point_usd, scenario) * lots
        swap_acc = 0.0
        prev_dk = dates[j]
        for k in range(j, hi):
            dk = dates[k]
            if dk > prev_dk:
                swap_acc += compute_overnight_swap_usd(spec, s, prev_dk, dk, p, spec.point_usd, scenario) * lots
                prev_dk = dk
            if dk != cur_day:
                cur_day = dk
                mark_px = bo[k] if s > 0 else (bo[k] + sp[k])
                anchor = max(balance, balance + (mark_px - fill_adj) * s * spec.point_usd * lots - fee_est - swap_acc)
                daily_floor = math.ceil(anchor * (1.0 - rules.daily_pct / 100.0) * 100.0 - 1e-8) / 100.0
            if k > j:
                if sig.max_bars > 0 and (k - j) >= sig.max_bars:
                    e, exit_px, reason, open_exit = k, bo[k], "time", True; break
                if sig.exit_signal[k] * s < 0:
                    e, exit_px, reason, open_exit = k, bo[k], "rule", True; break
                if sig.session_exit and dk > d:
                    e, exit_px, reason, open_exit = k, bo[k], "session", True; break
            if s > 0:
                adv_px, fav_px = bl[k], bh[k]
                stop_hit = adv_px <= sl
                tp_hit = (tp is not None) and (not (k == j and sig.is_resting_intrabar)) and (fav_px >= tp)
                eff_adv_fill = min(bo[k], sl) if k > j else sl
            else:
                adv_px, fav_px = bh[k] + sp[k], bl[k] + sp[k]
                stop_hit = adv_px >= sl
                tp_hit = (tp is not None) and (not (k == j and sig.is_resting_intrabar)) and (fav_px <= tp)
                eff_adv_fill = max(bo[k] + sp[k], sl) if k > j else sl
            worst_pnl = ((eff_adv_fill if stop_hit else adv_px) - fill_adj) * s * spec.point_usd * lots
            eq_low = balance + worst_pnl - fee_est - swap_acc
            max_dd = max(max_dd, peak - eq_low)
            if enforce_account_stop and eq_low <= max(overall_floor, daily_floor):
                outcome = "total_dd" if eq_low <= overall_floor else "daily_dd"
                e, exit_px, reason, open_exit = k, (eff_adv_fill if stop_hit else adv_px), "dd_breach", False; break
            if stop_hit:
                e, exit_px, reason, open_exit = k, eff_adv_fill, "stop", False; break
            if tp_hit:
                e, exit_px, reason, open_exit = k, tp, "target", False; break

        if reason in ("time", "rule", "session", "cutoff"):
            eff_exit = exit_px + (-slip_half if s > 0 else sp[e] + slip_half)
        elif reason == "stop":
            eff_exit = exit_px + (-slip_half if s > 0 else slip_half)
        else:
            eff_exit = exit_px
        fee_usd = roundtrip_fee_usd(spec, p, spec.point_usd, scenario) * lots
        swap_usd = compute_overnight_swap_usd(spec, s, dates[j], dates[e], p, spec.point_usd, scenario) * lots
        net_usd = (eff_exit - fill_adj) * s * spec.point_usd * lots - fee_usd - swap_usd
        total_cost_usd = (sp[j if s > 0 else e] + slip_half * (1.0 if reason == "target" else 2.0)) * spec.point_usd * lots + fee_usd + swap_usd
        planned_risk_usd = loss_per_lot * lots
        trades.append(TradeRecord(
            spec.symbol, timeframe, strategy_name, scenario.name, str(idx[j]), str(idx[e]), s, str(stages[j]),
            float(fill_adj), float(sl), float(tp) if tp is not None else None, float(eff_exit), reason,
            float(lots), float(planned_risk_usd), float(total_cost_usd), float(swap_usd), float(net_usd),
            float(net_usd / planned_risk_usd) if planned_risk_usd > 0 else 0.0,
        ))
        counts["trades"] += 1
        balance += net_usd
        peak = max(peak, balance)
        max_dd = max(max_dd, peak - balance)
        day_pnl[dates[e]] = day_pnl.get(dates[e], 0.0) + net_usd
        eq_curve.append((str(idx[e]), balance))
        active_days.add(dates[j])
        last_trade_day = dates[e]
        free_at = e + int(not open_exit)
        if enforce_account_stop:
            if outcome in ("daily_dd", "total_dd") or balance <= max(overall_floor, daily_floor):
                outcome = outcome if outcome != "open" else ("total_dd" if balance <= overall_floor else "daily_dd")
                break
            if balance >= rules.size * (1.0 + rules.target_pct / 100.0) and len(active_days) >= rules.min_trading_days:
                outcome = "target"; break

    if lo < hi:
        cal_days = (
            pd.date_range(dates[lo], dates[hi - 1], freq="D")
            if spec.asset_class == "crypto"
            else pd.DatetimeIndex(sorted(set(dates[lo:hi])))
        )
        dr = pd.Series([day_pnl.get(d, 0.0) / rules.size for d in cal_days], index=cal_days, dtype=float)
    else:
        dr = pd.Series(dtype=float)
    return BacktestResult(spec.symbol, timeframe, strategy_name, scenario.name, trades, counts, outcome,
                          float(balance), float(max_dd), float(100.0 * max_dd / rules.size), dr, eq_curve)


def replay_stress_on_base_fills(
    base_res: BacktestResult, df: pd.DataFrame, spec: InstrumentSpec, timeframe: str,
    sig: RawSignals, htf_frames: Optional[Dict[str, pd.DataFrame]] = None,
    rules: AccountRules = AccountRules(), scenario: CostScenario = COST_SCENARIOS["stress_2x"],
    start_ts: Optional[pd.Timestamp] = None, end_ts: Optional[pd.Timestamp] = None,
) -> BacktestResult:
    """Replay the exact base-run entry bars and lot sizes under a harsher cost scenario."""
    fill_map = {int(df.index.get_loc(pd.Timestamp(t.entry_time))): t.lots for t in base_res.trades}
    return simulate_single(
        df, spec, timeframe, base_res.strategy, sig, htf_frames, rules, scenario,
        start_ts=start_ts, end_ts=end_ts, forced_fills=fill_map,
    )


# ---------------------------------------------------------------------------
# 6. Anti-Overfitting Statistics, Verdicts & Matrix Runner
# ---------------------------------------------------------------------------


def purged_walk_forward_splits(
    index: pd.DatetimeIndex, train_days: int = 180, test_days: int = 90, step_days: int = 90, embargo_days: int = 3,
) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    if len(index) == 0:
        return []
    splits, t0, end = [], index[0], index[-1]
    while True:
        tr_end = t0 + pd.Timedelta(days=train_days)
        te_start = tr_end + pd.Timedelta(days=embargo_days)
        te_end = te_start + pd.Timedelta(days=test_days)
        if te_end > end + pd.Timedelta(days=1):
            break
        splits.append((t0, tr_end, te_start, te_end))
        t0 = t0 + pd.Timedelta(days=step_days)
    return splits


def deflated_sharpe_ratio(
    returns: Sequence[float], n_trials: int, annual_factor: float = 252.0,
    trial_sr_std: Optional[float] = None,
) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 10 or np.std(r, ddof=1) == 0:
        return 0.0
    sr = float(np.mean(r) / np.std(r, ddof=1))
    skew, kurt = float(sp_stats.skew(r)), float(sp_stats.kurtosis(r, fisher=False))
    m = max(1, int(n_trials))
    if m == 1:
        sr_star = 0.0
    else:
        euler = 0.5772156649
        z1, z2 = sp_stats.norm.ppf(1.0 - 1.0 / m), sp_stats.norm.ppf(1.0 - 1.0 / (m * math.e))
        sr_std = (1.0 / math.sqrt(max(1, t - 1))) if trial_sr_std is None else float(trial_sr_std)
        sr_star = sr_std * ((1.0 - euler) * z1 + euler * z2)
    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2)
    return float(sp_stats.norm.cdf(((sr - sr_star) * math.sqrt(t - 1)) / math.sqrt(denom_sq))) if denom_sq > 0 else 0.0


def adjust_pvalues_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    return [min(1.0, max(0.0, float(p)) * m) if math.isfinite(float(p)) else 1.0 for p in pvals]


def adjust_pvalues_bhy(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    p = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    m = len(p)
    if m == 0:
        return []
    c_m = sum(1.0 / k for k in range(1, m + 1))
    order = np.argsort(p)
    adj = np.array([min(1.0, p[order][i] * m * c_m / (i + 1)) for i in range(m)], dtype=float)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out.tolist()


def week_block_bootstrap_pvalue(trades: Sequence[TradeRecord], n_boot: int = 1000, seed: int = 7) -> float:
    if not trades:
        return 1.0
    df_t = pd.DataFrame([(pd.Timestamp(tr.entry_time).strftime("%G-%V"), tr.net_usd) for tr in trades], columns=["week", "net"])
    obs = float(df_t["net"].mean())
    if obs <= 0:
        return 1.0
    weeks = [g["net"].to_numpy(float) - obs for _, g in df_t.groupby("week")]
    if len(weeks) < 3:
        return 1.0
    rng = np.random.default_rng(seed)
    exceed = sum(np.concatenate([weeks[i] for i in rng.integers(0, len(weeks), size=len(weeks))]).mean() >= obs for _ in range(n_boot))
    return float((exceed + 1) / (n_boot + 1))


def assign_verdict(
    n_trades: int, net_usd: float, profit_factor: float, mean_r: float, max_dd_pct: float,
    dsr: float, p_adj: float, stress_2x_net: Optional[float] = None,
    plateau_frac: Optional[float] = None, min_trades: int = 30,
) -> Tuple[str, str]:
    if n_trades < min_trades:
        return "NEEDS_DATA", f"n={n_trades} < {min_trades}"
    if net_usd <= 0 or mean_r <= 0 or profit_factor <= 1.05:
        return "REJECT", "non_positive_or_weak_net_edge"
    if max_dd_pct >= 5.0:
        return "REJECT", f"dd_{max_dd_pct:.2f}pct_exceeds_5pct_daily_budget"
    if stress_2x_net is not None and stress_2x_net <= 0:
        return "REJECT", "fails_2x_cost_stress"
    if plateau_frac is not None and plateau_frac < 0.60:
        return "REJECT", f"fragile_parameter_plateau_{plateau_frac:.2f}"
    if dsr < 0.90 or p_adj > 0.05:
        return "NEEDS_DATA", f"insufficient_oos_significance(dsr={dsr:.2f},p_adj={p_adj:.3f})"
    return "PASS_FOR_PAPER_WATCH", "survives_costs_dd_plateau_and_multiple_testing"


def summarize_backtest(
    res: BacktestResult, n_trials: int = 1, stress_net_usd: Optional[float] = None,
    plateau_pass_frac: Optional[float] = None, annual_factor: float = 252.0,
) -> Dict:
    n = len(res.trades)
    if n == 0:
        return dict(
            symbol=res.symbol, timeframe=res.timeframe, strategy=res.strategy, scenario=res.scenario,
            n_trades=0, win_rate=0.0, profit_factor=0.0, net_usd=0.0, mean_r=0.0, std_r=0.0, sqn=0.0,
            max_dd_usd=res.max_dd_usd, max_dd_pct=res.max_dd_pct, sharpe=0.0, p_ttest=1.0, p_boot_week=1.0,
            dsr=0.0, stress_2x_net=stress_net_usd, plateau_frac=plateau_pass_frac,
            counts=res.counts, regime_net={}, verdict="NEEDS_DATA", verdict_reason="zero_eligible_trades",
        )
    nets = np.array([t.net_usd for t in res.trades], dtype=float)
    rs = np.array([t.r_multiple for t in res.trades], dtype=float)
    gp, gl = float(nets[nets > 0].sum()), float(-nets[nets < 0].sum())
    pf = gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0)
    mean_r = float(rs.mean())
    std_r = float(rs.std(ddof=1)) if n > 1 else 0.0
    sqn = (math.sqrt(min(n, 100)) * mean_r / std_r) if std_r > 0 else 0.0  # diagnostic (Tharp 2nd Ed.)
    p_ttest = float(sp_stats.ttest_1samp(rs, 0.0, alternative="greater").pvalue) if (n >= 2 and std_r > 0) else 1.0
    p_boot = week_block_bootstrap_pvalue(res.trades, n_boot=500, seed=42)
    dr = res.daily_returns.to_numpy(float)
    sharpe = float((dr.mean() / dr.std(ddof=1)) * math.sqrt(annual_factor)) if (len(dr) > 1 and dr.std(ddof=1) > 0) else 0.0
    dsr = deflated_sharpe_ratio(dr, n_trials=n_trials, annual_factor=annual_factor)
    regime_net: Dict[str, float] = {}
    for t in res.trades:
        regime_net[t.stage] = round(regime_net.get(t.stage, 0.0) + t.net_usd, 2)
    verdict, reason = assign_verdict(n, float(nets.sum()), pf, mean_r, res.max_dd_pct, dsr, p_boot, stress_net_usd, plateau_pass_frac)
    return dict(
        symbol=res.symbol, timeframe=res.timeframe, strategy=res.strategy, scenario=res.scenario,
        n_trades=n, win_rate=round(100.0 * float((nets > 0).mean()), 2), profit_factor=round(pf, 3),
        net_usd=round(float(nets.sum()), 2), mean_r=round(mean_r, 4), std_r=round(std_r, 4), sqn=round(sqn, 2),
        max_dd_usd=round(res.max_dd_usd, 2), max_dd_pct=round(res.max_dd_pct, 2), sharpe=round(sharpe, 3),
        p_ttest=round(p_ttest, 5), p_boot_week=round(p_boot, 5), dsr=round(dsr, 4),
        stress_2x_net=round(stress_net_usd, 2) if stress_net_usd is not None else None,
        plateau_frac=round(plateau_pass_frac, 3) if plateau_pass_frac is not None else None,
        counts=res.counts, regime_net=regime_net, verdict=verdict, verdict_reason=reason,
    )


def parameter_plateau_fraction(
    df: pd.DataFrame, spec: InstrumentSpec, timeframe: str, strategy_key: str, param_grid: Sequence[dict],
    htf_frames: Optional[Dict[str, pd.DataFrame]] = None, rules: AccountRules = AccountRules(),
    scenario: CostScenario = COST_SCENARIOS["stress_2x"], events: Optional[Sequence[dict]] = None,
    covered_currencies: Optional[Iterable[str]] = None, start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None,
) -> float:
    if not param_grid:
        return 0.0
    fn = STRATEGY_REGISTRY[strategy_key]
    return sum(
        len((r := simulate_single(
            df, spec, timeframe, strategy_key, fn(df, spec, timeframe, htf_frames or {}, **p),
            htf_frames, rules, scenario, events, covered_currencies, start_ts, end_ts,
        )).trades) > 0
        and (r.end_balance - rules.size) > 0
        for p in param_grid
    ) / len(param_grid)


def run_experiment_matrix(
    datasets: Dict[Tuple[str, str], Tuple[pd.DataFrame, InstrumentSpec, Dict[str, pd.DataFrame]]],
    configs: Sequence[Tuple[str, dict, Sequence[dict]]],
    rules: AccountRules = AccountRules(), output_dir: Optional[Path] = None,
    events: Optional[Sequence[dict]] = None, covered_currencies: Optional[Iterable[str]] = None,
    oos_split_ts: Optional[pd.Timestamp] = None,
) -> Dict:
    rows: List[Dict] = []
    m_trials = sum(max(1, 1 + len(grid)) for _ in datasets for _, _, grid in configs)
    for (sym, tf), (df, spec, htf) in sorted(datasets.items()):
        for strat_key, params, grid in configs:
            sig = STRATEGY_REGISTRY[strat_key](df, spec, tf, htf, **params)
            rb = simulate_single(df, spec, tf, strat_key, sig, htf, rules, COST_SCENARIOS["base"], events, covered_currencies, oos_split_ts)
            r2 = replay_stress_on_base_fills(rb, df, spec, tf, sig, htf, rules, COST_SCENARIOS["stress_2x"], oos_split_ts)
            r3 = replay_stress_on_base_fills(rb, df, spec, tf, sig, htf, rules, COST_SCENARIOS["stress_3x_news"], oos_split_ts)
            pf = parameter_plateau_fraction(df, spec, tf, strat_key, grid, htf, rules, COST_SCENARIOS["stress_2x"], events, covered_currencies, oos_split_ts) if grid else None
            row = summarize_backtest(rb, m_trials, r2.end_balance - rules.size, pf, spec.trading_days_per_year)
            row["stress_3x_net"] = round(r3.end_balance - rules.size, 2)
            row["params"] = params
            rows.append(row)
    pvals = [r["p_boot_week"] for r in rows]
    for r, pb, pq in zip(rows, adjust_pvalues_bonferroni(pvals), adjust_pvalues_bhy(pvals)):
        r["p_bonf"], r["p_bhy"] = round(pb, 5), round(pq, 5)
        r["verdict"], r["verdict_reason"] = assign_verdict(
            r["n_trades"], r["net_usd"], r["profit_factor"], r["mean_r"], r["max_dd_pct"],
            r["dsr"], pq, r["stress_2x_net"], r["plateau_frac"],
        )
    payload_hash = hashlib.sha256(
        json.dumps(dict(
            rules=asdict(rules), m_trials=m_trials, oos_split_ts=str(oos_split_ts),
            configs=[(k, p, list(g)) for k, p, g in configs],
            scenarios={k: asdict(v) for k, v in COST_SCENARIOS.items()},
            keys=sorted(f"{s}:{t}" for s, t in datasets),
        ), sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    summary = dict(config_hash=payload_hash, m_trials_including_grid=m_trials, account_rules=asdict(rules), rows=rows)
    if output_dir is not None:
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        (out / "verdicts.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        md = [
            f"# Retail Quant Engine Report (`{payload_hash}`)",
            f"- Total trials (incl. plateau grid): **{m_trials}**",
            f"- Sizing: `{rules.sizing_mode}`, capital `${rules.size:,.0f}`, daily DD `{rules.daily_pct}%`, reserve `{rules.reserve_pct}%`",
            "",
            "| Symbol | TF | Strategy | Trades | Win% | PF | Net USD | 2x Stress | 3x Stress | MaxDD% | SQN | DSR | p_BHY | Plateau | Verdict |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            pf_s = f"{r['plateau_frac']:.2f}" if r["plateau_frac"] is not None else "—"
            md.append(
                f"| {r['symbol']} | {r['timeframe']} | {r['strategy']} | {r['n_trades']} | {r['win_rate']:.1f} | "
                f"{r['profit_factor']:.2f} | {r['net_usd']:+.2f} | {r['stress_2x_net']:+.2f} | {r['stress_3x_net']:+.2f} | "
                f"{r['max_dd_pct']:.2f} | {r['sqn']:.2f} | {r['dsr']:.2f} | {r['p_bhy']:.3f} | {pf_s} | **{r['verdict']}** |"
            )
        (out / "report.md").write_text(chr(10).join(md) + chr(10), encoding="utf-8")
    return summary