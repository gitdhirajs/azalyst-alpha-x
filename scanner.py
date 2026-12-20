"""Strictly causal S/R zone detector, multi-timeframe regime table, and
active book-rule matcher referencing verified JSON citations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from indicators import (
    atr,
    elder_impulse,
    ema,
)


@dataclass
class SRZone:
    kind: str  # "SUPPORT" | "RESISTANCE"
    low: float
    high: float
    mid: float
    turns: int
    bars_ago: int


@dataclass
class RuleSignal:
    rule_id: str
    book_id: str
    citation: str
    codability: str
    direction: str  # "LONG" | "SHORT" | "INFO"
    label: str
    entry: float
    stop_loss: float
    target: float
    bar_index: int
    detail: str


def detect_causal_pivots(
    df: pd.DataFrame, left: int = 1, right: int = 1
) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """Return confirmed pivot highs and lows strictly causal at the end of `df`.
    A pivot at index `k` is confirmed only once `k + right < len(df)`."""
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    n = len(df)
    ph: List[Tuple[int, float]] = []
    pl: List[Tuple[int, float]] = []
    for k in range(left, n - right):
        w_h = highs[k - left : k + right + 1]
        w_l = lows[k - left : k + right + 1]
        if highs[k] >= w_h.max() and np.sum(w_h == highs[k]) == 1:
            ph.append((k, float(highs[k])))
        if lows[k] <= w_l.min() and np.sum(w_l == lows[k]) == 1:
            pl.append((k, float(lows[k])))
    return ph, pl


def _cluster_nearest_zone(
    pivots: List[Tuple[int, float]],
    price: float,
    atr_val: float,
    n_bars: int,
    kind: str,
) -> Optional[SRZone]:
    if not pivots or atr_val <= 0:
        return None
    tol = max(0.35 * atr_val, 1e-6)
    candidates = [
        p for p in pivots if (p[1] <= price if kind == "SUPPORT" else p[1] >= price)
    ]
    if not candidates:
        return None
    # Sort closest to current close price first.
    candidates.sort(key=lambda x: abs(x[1] - price))
    anchor_price = candidates[0][1]
    cluster = [p for p in candidates if abs(p[1] - anchor_price) <= tol]
    prices = [p[1] for p in cluster]
    low = min(prices)
    high = max(prices)
    # Give single-turn zones a thin readable band (±0.15 ATR).
    if high - low < 0.25 * atr_val:
        pad = 0.15 * atr_val
        low, high = anchor_price - pad, anchor_price + pad
    last_idx = max(p[0] for p in cluster)
    return SRZone(
        kind=kind,
        low=low,
        high=high,
        mid=(low + high) / 2.0,
        turns=len(cluster),
        bars_ago=(n_bars - 1) - last_idx,
    )


def find_sr_zones(
    df: pd.DataFrame, left: int = 1, right: int = 1
) -> Tuple[Optional[SRZone], Optional[SRZone]]:
    """Find nearest confirmed Support below close and Resistance above close."""
    if len(df) < left + right + 15:
        return None, None
    atr_series = atr(df, 14)
    atr_val = (
        float(atr_series.iloc[-1])
        if not np.isnan(atr_series.iloc[-1])
        else float((df["High"] - df["Low"]).median())
    )
    ph, pl = detect_causal_pivots(df, left=left, right=right)
    close = float(df["Close"].iloc[-1])
    sup = _cluster_nearest_zone(pl, close, atr_val, len(df), "SUPPORT")
    res = _cluster_nearest_zone(ph, close, atr_val, len(df), "RESISTANCE")
    return sup, res


def prior_session_hl(df: pd.DataFrame) -> Tuple[Optional[float], Optional[float]]:
    """Return previous completed UTC calendar day's Low and High."""
    if df.empty:
        return None, None
    dates = df.index.normalize()
    uniq = dates.unique().sort_values()
    if len(uniq) < 2:
        return None, None
    prev_day = uniq[-2]
    sub = df.loc[dates == prev_day]
    if sub.empty:
        return None, None
    return float(sub["Low"].min()), float(sub["High"].max())


def build_mtf_summary(
    htf: Dict[str, pd.DataFrame], primary_df: pd.DataFrame, digits: int = 5
) -> List[Dict]:
    """Build multi-timeframe rows matching the AUDCAD=X dark card layout."""
    label_map = [("H1", "1 hour"), ("H4", "4 hours"), ("D1", "Daily")]
    rows: List[Dict] = []
    for key, label in label_map:
        df = htf.get(key)
        if df is None or len(df) < 30:
            rows.append(
                {"tf": label, "sup": "—", "res": "—", "impulse": "—", "trend": "—"}
            )
            continue
        sup, res = find_sr_zones(df, left=1, right=1)
        imp = str(elder_impulse(df).iloc[-1])
        e20 = ema(df["Close"], 20)
        slope = float(e20.iloc[-1] - e20.iloc[-5]) if len(e20) >= 6 else 0.0
        trend = (
            "UP"
            if float(df["Close"].iloc[-1]) > float(e20.iloc[-1]) and slope > 0
            else (
                "DOWN"
                if float(df["Close"].iloc[-1]) < float(e20.iloc[-1]) and slope < 0
                else "RANGE"
            )
        )
        rows.append(
            {
                "tf": label,
                "sup": f"{sup.low:.{digits}f} – {sup.high:.{digits}f}" if sup else "—",
                "res": f"{res.low:.{digits}f} – {res.high:.{digits}f}" if res else "—",
                "impulse": imp,
                "trend": trend,
            }
        )

    # Prior UTC session row
    p_low, p_high = prior_session_hl(htf.get("H1", primary_df))
    rows.append(
        {
            "tf": "Prior session",
            "sup": f"{p_low:.{digits}f}" if p_low is not None else "—",
            "res": f"{p_high:.{digits}f}" if p_high is not None else "—",
            "impulse": "—",
            "trend": "UTC",
        }
    )
    return rows


def compression(daily):
    """Strict daily ID/NR4 and 6/100 HV. The log-return convention is local."""
    if daily is None or len(daily) < 4 or daily.attrs.get("fx_proxy"):
        return []
    ranges = daily.High - daily.Low
    inside = (
        daily.High.iloc[-1] < daily.High.iloc[-2]
        and daily.Low.iloc[-1] > daily.Low.iloc[-2]
    )
    nr4 = ranges.iloc[-1] < ranges.iloc[-4:-1].min()
    flags = ["RASCHKE_CH19_R01"] if inside and nr4 else []
    if len(daily) >= 101 and (inside or nr4):
        r = np.log(daily.Close).diff()
        if r.tail(6).std() < 0.5 * r.tail(100).std():
            flags.append("RASCHKE_CH20_R01")
    return flags


def permits(direction, states):
    return len(states) == 2 and all(
        v in (("BLUE", "GREEN") if direction == "LONG" else ("BLUE", "RED"))
        for v in states
    )


def scan_active_rules(df, rules_by_id, sup=None, res=None, lookback_bars=1):
    """Evaluate every candidate against structure known BEFORE its probe."""
    r = rules_by_id["GRIMES_CH06_R01"]
    if r.get("qa_status") != "scope_checked" or r["fx_gold_fit"] == "skip":
        return []
    out = []
    for i in range(max(30, len(df) - lookback_bars), len(df)):
        past = df.iloc[max(0, i - 120) : i]
        ph, pl = detect_causal_pivots(past, 1, 1)
        prev = past.Close.iloc[-1]
        row = df.iloc[i]
        # Require a fresh, unbroken level. A 0.10 ATR buffer and 2R are local.
        buffer = 0.10 * atr(past, 14).iloc[-1]
        if not np.isfinite(buffer) or buffer <= 0:
            continue
        candidates = []
        for sign, levels, series in [(1, pl, past.Low), (-1, ph, past.High)]:
            extreme = row.Low if sign == 1 else row.High
            for j, level in reversed(levels):
                if (
                    (prev - level) * sign <= 0
                    or (row.Close - level) * sign <= 0
                    or (extreme - level) * sign >= 0
                ):
                    continue
                if ((series.iloc[j + 1 :] - level) * sign < 0).any():
                    continue
                side = "LONG" if sign == 1 else "SHORT"
                stop = extreme - sign * buffer
                target = row.Close + 2 * (row.Close - stop)
                if min(target, stop) <= 0:
                    continue
                candidates.append(
                    RuleSignal(
                        r["rule_id"],
                        "GRIMES",
                        r["citation"],
                        r["codability"],
                        side,
                        "Failure test",
                        float(row.Close),
                        float(stop),
                        float(target),
                        i,
                        f"Close returned inside the swing at {level:.6g} after a failed break.",
                    )
                )
                break
        # Second-day variation, Fig 6.2. Rebuild levels as they were known
        # before the previous candle. The stop covers both extremes.
        before = past.iloc[:-1]
        hh, ll = detect_causal_pivots(before, 1, 1)
        for sign, pivots, series in [(1, ll, before.Low), (-1, hh, before.High)]:
            for j, level in reversed(pivots):
                if (
                    (before.Close.iloc[-1] - level) * sign <= 0
                    or (prev - level) * sign >= 0
                    or (row.Close - level) * sign <= 0
                ):
                    continue
                if ((series.iloc[j + 1 :] - level) * sign < 0).any():
                    continue
                side = "LONG" if sign == 1 else "SHORT"
                extreme = (
                    min(past.Low.iloc[-1], row.Low)
                    if sign == 1
                    else max(past.High.iloc[-1], row.High)
                )
                stop = extreme - sign * buffer
                target = row.Close + 2 * (row.Close - stop)
                if min(target, stop) <= 0:
                    continue
                candidates.append(
                    RuleSignal(
                        r["rule_id"],
                        "GRIMES",
                        r["citation"],
                        r["codability"],
                        side,
                        "Two-bar failure",
                        float(row.Close),
                        float(stop),
                        float(target),
                        i,
                        f"The next close returned across {level:.6g} after a break.",
                    )
                )
                break
        if candidates and len(set(s.direction for s in candidates)) == 1:
            out.append(max(candidates, key=lambda s: abs(s.stop_loss - s.entry)))
    return out[::-1]


def context(df, frames, rules):
    sup, res = find_sr_zones(df)
    signals = scan_active_rules(df, rules)
    states = [
        elder_impulse(frames[k]).iloc[-1]
        if k in frames and len(frames[k]) >= 40
        else "WAIT"
        for k in ["H1", "H4"]
    ]
    permitted = bool(signals and permits(signals[0].direction, states))
    flags = compression(frames.get("D1"))
    from indicators import elder_channel_width

    widths = elder_channel_width(df.Close)
    if (
        len(df) >= 60
        and widths.iloc[-1] > 0
        and widths.iloc[-1] <= widths.iloc[-40:].quantile(0.10)
    ):
        flags.append("ELDER_CH41_R02")
    return sup, res, signals, states, permitted, flags
