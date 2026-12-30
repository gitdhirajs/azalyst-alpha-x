"""Read-only M5 SMT + iFVG Forward Paper-Watch Logger (zero orders, zero lookahead).

Pre-registered watch pairs (locked 2026-12-31 — NO parameter tweaking!):
  1. XAUUSD (vs XAGUSD SMT) | NY pre10_4h (13:00-17:00 srv ref -> 17:00-20:00 entry, flat 22:45) | mid50 BE
  2. NDX100 (vs SPX500 SMT) | OR30        (16:30-17:00 srv ref -> 17:00-20:00 entry, flat 22:45) | mid50 BE

MT5 server clock is verified against NYSE 09:30 ET cash open volume spike = 16:30 server.
Only completed M5 bars are read (copy_rates_from_pos start=1).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MT5_LAKE = ROOT / "output" / "mt5_lake"
FORWARD_LOG_PATH = ROOT / "output" / "smt_ifvg_forward_log.jsonl"
FORWARD_START_DATE = "2026-12-31"


@dataclass(frozen=True)
class WatchPair:
    name: str
    main_sym: str
    ref_sym: str
    ref_start: int
    ref_end: int
    win_start: int
    win_end: int
    eod_exit: int
    main_point: float
    floor_bps_1x: float
    pt_usd_per_lot: float
    account_rule: str
    spread_mult: float = 2.0


SMT_WATCH_PAIRS: List[WatchPair] = [
    WatchPair(
        name="XAUUSD_NY_mid50",
        main_sym="XAUUSD",
        ref_sym="XAGUSD",
        ref_start=1300,
        ref_end=1700,
        win_start=1700,
        win_end=2000,
        eod_exit=2245,
        main_point=0.01,
        floor_bps_1x=1.2,
        pt_usd_per_lot=100.0,
        account_rule="ALLOWED_5K_MIN001",
    ),
    WatchPair(
        name="NDX100_OR30_mid50",
        main_sym="NDX100",
        ref_sym="SPX500",
        ref_start=1630,
        ref_end=1700,
        win_start=1700,
        win_end=2000,
        eod_exit=2245,
        main_point=0.01,
        floor_bps_1x=1.5,
        pt_usd_per_lot=20.0,
        account_rule="MONITOR_10K_MARGIN",
    ),
]


def load_completed_m5(symbol: str, point: float, floor_bps_1x: float, offline: bool = False, n_bars: int = 8000) -> Tuple[pd.DataFrame, str]:
    """Load strictly completed M5 bars (live MT5 start_pos=1, or local mt5_lake parquet fallback)."""
    df: Optional[pd.DataFrame] = None
    src = "MT5_LAKE"
    if not offline:
        try:
            import MetaTrader5 as mt5

            if mt5.initialize():
                try:
                    mt5.symbol_select(symbol, True)
                    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 1, n_bars)
                    if rates is not None and len(rates) >= 200:
                        raw = pd.DataFrame(rates)
                        idx = pd.DatetimeIndex(pd.to_datetime(raw["time"], unit="s", utc=True))
                        df = pd.DataFrame(
                            {
                                "Open": raw["open"].astype(float).to_numpy(),
                                "High": raw["high"].astype(float).to_numpy(),
                                "Low": raw["low"].astype(float).to_numpy(),
                                "Close": raw["close"].astype(float).to_numpy(),
                                "Volume": raw["tick_volume"].astype(float).to_numpy(),
                                "Spread": raw["spread"].astype(float).to_numpy(),
                            },
                            index=idx,
                        )
                        src = "MT5_LIVE"
                finally:
                    mt5.shutdown()
        except Exception:
            df = None

    if df is None:
        path = MT5_LAKE / f"{symbol}_M5.parquet"
        if not path.exists():
            raise FileNotFoundError(f"No live MT5 or cached M5 parquet for {symbol}")
        df = pd.read_parquet(path).tail(n_bars).copy()
        df.index = pd.to_datetime(df.index, utc=True)
        src = "MT5_LAKE"

    df = df[~df.index.duplicated(keep="last")].sort_index()
    raw_sp = df["Spread"].to_numpy(float) * point
    fl = df["Close"].to_numpy(float) * (floor_bps_1x / 10_000.0)
    df["sp_1x"] = np.maximum(raw_sp, fl)
    df["day"] = df.index.normalize()
    df["hm"] = df.index.hour * 100 + df.index.minute
    return df, src


def evaluate_smt_ifvg_pair(pair: WatchPair, main_df: pd.DataFrame, ref_df: pd.DataFrame, min_sl_bps: float = 1.5) -> Dict[str, Any]:
    """Run strictly causal completed-bar SMT + iFVG replay and report latest day status + trades."""
    common = main_df.index.intersection(ref_df.index)
    if len(common) < 60:
        return {"pair": pair.name, "status": "INSUFFICIENT_DATA", "trades": [], "today": None}

    m = main_df.loc[common]
    rf = ref_df.loc[common]
    days = sorted(m["day"].unique())
    trades: List[Dict[str, Any]] = []
    latest_day_state: Optional[Dict[str, Any]] = None

    for d in days:
        dm = m[m["day"] == d]
        dr = rf[rf["day"] == d]
        if len(dm) < 30:
            continue
        rm = dm[(dm["hm"] >= pair.ref_start) & (dm["hm"] < pair.ref_end)]
        rr = dr[(dr["hm"] >= pair.ref_start) & (dr["hm"] < pair.ref_end)]
        if len(rm) < 4 or len(rr) < 4:
            continue

        m_rh, m_rl = float(rm["High"].max()), float(rm["Low"].min())
        r_rh, r_rl = float(rr["High"].max()), float(rr["Low"].min())
        mid_m = 0.5 * (m_rh + m_rl)

        wm = dm[(dm["hm"] >= pair.win_start) & (dm["hm"] <= pair.eod_exit)]
        wr = dr[(dr["hm"] >= pair.win_start) & (dr["hm"] <= pair.eod_exit)]

        sw_m_hi = sw_r_hi = sw_m_lo = sw_r_lo = False
        hi_ext, lo_ext = m_rh, m_rl
        bull_fvg_lo: Optional[float] = None
        bear_fvg_hi: Optional[float] = None
        taken = False
        pos = 0
        ep = sl = tp = risk_u = 0.0
        be_moved = False
        entry_ts = ""
        day_trade: Optional[Dict[str, Any]] = None
        open_sig: Optional[Dict[str, Any]] = None

        if len(wm) >= 4:
            mo = wm["Open"].to_numpy(float)
            mh = wm["High"].to_numpy(float)
            ml = wm["Low"].to_numpy(float)
            mc = wm["Close"].to_numpy(float)
            msp = wm["sp_1x"].to_numpy(float) * pair.spread_mult
            rh = wr["High"].to_numpy(float)
            rl = wr["Low"].to_numpy(float)
            hm = wm["hm"].to_numpy(int)
            ts_idx = wm.index

            for i in range(2, len(mc)):
                if pos != 0:
                    sp = msp[i]
                    closed = False
                    xp = 0.0
                    why = ""
                    if pos == 1:
                        if ml[i] <= sl:
                            xp = min(mo[i], sl) - 0.5 * sp
                            closed = True
                            why = "be" if be_moved else "sl"
                        elif mh[i] >= tp:
                            xp = tp - 0.5 * sp
                            closed = True
                            why = "tp"
                        elif (not be_moved) and mh[i] >= ep + 0.5 * (tp - ep):
                            sl = ep
                            be_moved = True
                    else:
                        if mh[i] >= sl:
                            xp = max(mo[i], sl) + 0.5 * sp
                            closed = True
                            why = "be" if be_moved else "sl"
                        elif ml[i] <= tp:
                            xp = tp + 0.5 * sp
                            closed = True
                            why = "tp"
                        elif (not be_moved) and ml[i] <= ep - 0.5 * (ep - tp):
                            sl = ep
                            be_moved = True

                    if (not closed) and hm[i] >= pair.eod_exit:
                        xp = mc[i] - pos * 0.5 * sp
                        closed = True
                        why = "eod"

                    if closed:
                        net = (xp - ep) * pos
                        day_trade = {
                            "pair": pair.name,
                            "day": str(d.date()),
                            "entry_ts": entry_ts,
                            "exit_ts": str(ts_idx[i])[:16],
                            "side": "LONG" if pos == 1 else "SHORT",
                            "why": why,
                            "r": round(float(net / risk_u), 3),
                            "sl_pts": round(float(risk_u), 2),
                            "sl_usd_001": round(float(risk_u * pair.pt_usd_per_lot * 0.01), 2),
                        }
                        trades.append(day_trade)
                        pos = 0
                        break
                    continue

                if taken or hm[i - 1] > pair.win_end:
                    continue
                if mh[i - 1] > m_rh:
                    sw_m_hi = True
                    hi_ext = max(hi_ext, float(mh[i - 1]))
                if rh[i - 1] > r_rh:
                    sw_r_hi = True
                if ml[i - 1] < m_rl:
                    sw_m_lo = True
                    lo_ext = min(lo_ext, float(ml[i - 1]))
                if rl[i - 1] < r_rl:
                    sw_r_lo = True

                bear_smt = sw_m_hi != sw_r_hi
                bull_smt = sw_m_lo != sw_r_lo
                if i >= 3:
                    if mh[i - 3] < ml[i - 1]:
                        bull_fvg_lo = float(mh[i - 3])
                    if ml[i - 3] > mh[i - 1]:
                        bear_fvg_hi = float(ml[i - 3])

                sig = 0
                sl_c = 0.0
                cond_s = (sw_m_hi and bear_smt) or (bear_smt and sw_r_hi and not sw_m_hi)
                cond_l = (sw_m_lo and bull_smt) or (bull_smt and sw_r_lo and not sw_m_lo)
                if cond_s and bull_fvg_lo is not None and mc[i - 1] < bull_fvg_lo and mc[i - 1] < mo[i - 1]:
                    sig = -1
                    sl_c = max(hi_ext, float(mh[i - 1]))
                elif cond_l and bear_fvg_hi is not None and mc[i - 1] > bear_fvg_hi and mc[i - 1] > mo[i - 1]:
                    sig = 1
                    sl_c = min(lo_ext, float(ml[i - 1]))

                if sig != 0:
                    sp = msp[i]
                    ep = mo[i] + sig * 0.5 * sp
                    sl = sl_c + (-0.5 * sp if sig == 1 else 0.5 * sp)
                    dist = (ep - sl) * sig
                    if dist <= max(2.0 * sp, ep * min_sl_bps / 10_000.0) or dist / ep > 0.015:
                        continue
                    if (mid_m - ep) * sig < 1.0 * dist:
                        continue
                    tp = mid_m
                    risk_u = dist + sp
                    pos = sig
                    be_moved = False
                    taken = True
                    entry_ts = str(ts_idx[i])[:16]

            if pos != 0 and day_trade is None:
                open_sig = {
                    "side": "LONG" if pos == 1 else "SHORT",
                    "entry_ts": entry_ts,
                    "entry_px": round(float(ep), 2),
                    "sl_px": round(float(sl), 2),
                    "tp_mid50": round(float(tp), 2),
                    "be_moved": be_moved,
                    "sl_usd_001": round(float(risk_u * pair.pt_usd_per_lot * 0.01), 2),
                }

        bear_s = sw_m_hi != sw_r_hi
        bull_s = sw_m_lo != sw_r_lo
        smt_label = "BEAR+BULL_SMT" if (bear_s and bull_s) else ("BEAR_SMT" if bear_s else ("BULL_SMT" if bull_s else "NONE"))
        latest_day_state = {
            "day": str(d.date()),
            "ref_high": round(m_rh, 2),
            "ref_low": round(m_rl, 2),
            "mid50": round(mid_m, 2),
            "smt_state": smt_label,
            "open_paper": open_sig,
            "closed_today": day_trade,
        }

    sum_r = round(sum(t["r"] for t in trades), 2)
    return {
        "pair": pair.name,
        "main_sym": pair.main_sym,
        "ref_sym": pair.ref_sym,
        "account_rule": pair.account_rule,
        "last_bar": str(common[-1])[:16],
        "window_days": len(days),
        "n_trades": len(trades),
        "sum_r": sum_r,
        "win_pct": round(100.0 * sum(1 for t in trades if t["r"] > 0) / len(trades), 1) if trades else 0.0,
        "today": latest_day_state,
        "recent_trades": trades[-5:],
        "trades": trades,
    }


def _append_new_forward_trades(trades: List[Dict[str, Any]], start_date: str = FORWARD_START_DATE) -> int:
    seen = set()
    if FORWARD_LOG_PATH.exists():
        for line in FORWARD_LOG_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                seen.add((rec["pair"], rec["day"], rec["entry_ts"]))
    added = 0
    new_lines = []
    for t in trades:
        if t["day"] < start_date:
            continue
        key = (t["pair"], t["day"], t["entry_ts"])
        if key not in seen:
            seen.add(key)
            new_lines.append(json.dumps(t))
            added += 1
    if new_lines:
        FORWARD_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with FORWARD_LOG_PATH.open("a", encoding="utf-8") as f:
            for ln in new_lines:
                f.write(ln + "\n")
    return added


def run_smt_ifvg_watch(offline: bool = False, write_log: bool = True) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for pair in SMT_WATCH_PAIRS:
        main_df, src_m = load_completed_m5(pair.main_sym, pair.main_point, pair.floor_bps_1x, offline=offline)
        ref_pt = 0.001 if pair.ref_sym == "XAGUSD" else 0.01
        ref_bps = 4.0 if pair.ref_sym == "XAGUSD" else 1.5
        ref_df, src_r = load_completed_m5(pair.ref_sym, ref_pt, ref_bps, offline=offline)
        res = evaluate_smt_ifvg_pair(pair, main_df, ref_df)
        res["data_source"] = "MT5_LIVE" if (src_m == "MT5_LIVE" and src_r == "MT5_LIVE") else "MT5_LAKE"
        if write_log:
            res["new_forward_logged"] = _append_new_forward_trades(res["trades"])
        else:
            res["new_forward_logged"] = 0
        res.pop("trades", None)
        results.append(res)
    return results
