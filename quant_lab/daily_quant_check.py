"""Azalyst Alpha X — Daily Read-Only Quant Check & Paper-Watch Logger.

Zero auto-trading. Runs strictly on completed D1 bars (zero lookahead / zero repaint).
Evaluates the 3 verified FundingPips-SIM1 ETHUSD D1 rules (plus BTCUSD status monitor):
  1. ETHUSD D1 CARVER_BREAKOUT_40  (CARVER_M02_R03)
  2. ETHUSD D1 CARVER_BREAKOUT_20  (CARVER_M02_R03)
  3. ETHUSD D1 RASCHKE_THE_ANTI    (RASCHKE_CH09_R01)

Logs an immutable daily paper-watch snapshot to output/daily_journal.jsonl
and overwrites output/daily_status.json for easy review in chat every day.

Usage:
    python quant_lab/daily_quant_check.py             # live MT5 (fallback to cache if closed)
    python quant_lab/daily_quant_check.py --offline   # use cached parquet only
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import retail_quant_engine as rqe
import wave2_book_rules as w2
from indicators import atr

warnings.filterwarnings("ignore")

ACCOUNT_SIZE = 5000.0
DEFAULT_RISK_PCT = 1.0  # per active strategy leg (max 2% if B40 + ANTI align)
MARGIN_CAP_FRACTION = 0.20  # $1,000 cap on $5,000
INACTIVITY_WARN_DAYS = 25   # warn 5 days before FundingPips 30-day inactivity rule
FORWARD_CHECKPOINT_DATE = "2026-12-27"  # 3-4 month paper-watch start (no tweaking!)
REVIEW_TARGET_RANGE = "2027-03-27 to 2027-04-26"
JOURNAL_PATH = ROOT / "output" / "daily_journal.jsonl"
STATUS_PATH = ROOT / "output" / "daily_status.json"
MT5_CACHE = ROOT / "output" / "mt5_d1_cache"
MT5_LAKE = ROOT / "output" / "mt5_lake"
YAHOO_CACHE = ROOT / "output" / "yahoo_cache"

WATCH_LEGS = [
    ("ETHUSD", "TURTLE_55_20",       "ALLOWED",             0.25, "D1"),
    ("ETHUSD", "TURTLE_55_20",       "ALLOWED",             0.25, "H4"),
    ("ETHUSD", "TURTLE_S1_FILT",     "ALLOWED",             0.25, "D1"),
    ("ETHUSD", "QULLAMAGGIE",        "ALLOWED",             0.25, "D1"),
    ("ETHUSD", "CARVER_BREAKOUT_40", "ALLOWED",             0.75, "D1"),
    ("ETHUSD", "RASCHKE_THE_ANTI",   "ALLOWED",             0.75, "D1"),
    ("BTCUSD", "CARVER_BREAKOUT_40", "MONITOR_MARGIN_WALL", 1.00, "D1"),
]


def load_completed_bars(symbol: str, tf: str = "D1", offline: bool = False) -> Tuple[pd.DataFrame, rqe.InstrumentSpec, str, Dict[str, Any]]:
    """Return completed OHLCV bars for tf ('D1' or 'H4'), spec, source label, and live quote metadata."""
    meta: Dict[str, Any] = {"source": "cache", "tf": tf, "live_spread_bps": None, "margin_min_usd": None}
    if not offline:
        try:
            import MetaTrader5 as mt5
            tf_mt5 = mt5.TIMEFRAME_H4 if tf == "H4" else mt5.TIMEFRAME_D1
            if mt5.initialize():
                try:
                    mt5.symbol_select(symbol, True)
                    rates = mt5.copy_rates_from_pos(symbol, tf_mt5, 1, 600)
                    info = mt5.symbol_info(symbol)
                    tick = mt5.symbol_info_tick(symbol)
                    if rates is not None and len(rates) >= 120 and info is not None:
                        df = pd.DataFrame(rates)
                        idx = pd.DatetimeIndex(pd.to_datetime(df["time"], unit="s", utc=True))
                        df.index = idx.normalize() if tf == "D1" else idx
                        df = rqe.normalize_ohlcv(
                            df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "tick_volume": "Volume", "spread": "Spread"})
                            [["Open", "High", "Low", "Close", "Volume", "Spread"]],
                            tf,
                        )
                        bid = tick.bid if tick else 0.0
                        ask = tick.ask if tick else 0.0
                        sp_bps = ((ask - bid) / bid * 10_000.0) if (bid > 0 and ask >= bid) else None
                        m_min = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, symbol, info.volume_min, ask) if ask > 0 else None
                        pt_usd = float(info.trade_contract_size) if getattr(info, "currency_profit", "") == "USD" else 1.0
                        meta = {
                            "source": "MT5_LIVE",
                            "tf": tf,
                            "live_spread_bps": round(sp_bps, 2) if sp_bps is not None else None,
                            "margin_min_usd": round(m_min, 2) if m_min is not None else None,
                            "swap_long": info.swap_long,
                            "swap_short": info.swap_short,
                            "rollover3days": info.swap_rollover3days,
                        }
                        spec = rqe.InstrumentSpec(
                            symbol, "crypto", info.trade_tick_size, info.point, info.trade_contract_size,
                            info.volume_min, info.volume_step, info.volume_max, 1.0, point_usd=pt_usd,
                            base_ccy=symbol[:3], quote_ccy="USD", crypto_fee_bps_rt=4.0,
                            swap_long=min(0.0, info.swap_long), swap_short=min(0.0, info.swap_short),
                            swap_mode="interest_pct", triple_swap_weekday=None,
                            broker_margin_per_lot=(m_min / info.volume_min) if (m_min and info.volume_min > 0) else None,
                        )
                        return df, spec, "MT5_LIVE", meta
                finally:
                    mt5.shutdown()
        except Exception as exc:
            meta["mt5_error"] = str(exc)

    # Offline cache fallback (MT5 lake preferred, MT5 D1 cache / Yahoo backup)
    candidates = [(MT5_LAKE / f"{symbol}_{tf}.parquet", "MT5_LAKE")]
    if tf == "D1":
        candidates.append((MT5_CACHE / f"{symbol}_D1.parquet", "MT5_CACHE"))
        candidates.append((YAHOO_CACHE / f"{symbol[:3]}_USD_20y.parquet", "YAHOO_CACHE"))
    for path, lbl in candidates:
        if path.exists():
            df = rqe.normalize_ohlcv(pd.read_parquet(path), tf).tail(600)
            spec = rqe.default_instrument_spec(symbol, "crypto")
            spec = rqe.InstrumentSpec(**{**spec.__dict__, "swap_long": -18.0, "swap_short": 0.0})
            meta["source"] = lbl
            return df, spec, lbl, meta
    raise FileNotFoundError(f"No live MT5 or cached {tf} data available for {symbol}")


def load_completed_d1(symbol: str, offline: bool = False) -> Tuple[pd.DataFrame, rqe.InstrumentSpec, str, Dict[str, Any]]:
    return load_completed_bars(symbol, tf="D1", offline=offline)


def _gen_turtle_sig(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                    n_in: int = 55, n_out: int = 20, stop_atr: float = 2.5) -> rqe.RawSignals:
    c = df["Close"]
    a14 = atr(df, 14).shift(1).to_numpy(float)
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


def _gen_turtle_s1_filt_sig(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                            stop_atr: float = 2.0) -> rqe.RawSignals:
    c = df["Close"].to_numpy(float)
    o, h, l = df["Open"].to_numpy(float), df["High"].to_numpy(float), df["Low"].to_numpy(float)
    a = atr(df, 14).shift(1).to_numpy(float)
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


def _gen_qullamaggie_sig(df: pd.DataFrame, spec: rqe.InstrumentSpec, tf: str, htf: Dict,
                         stop_atr: float = 1.8) -> rqe.RawSignals:
    c = df["Close"]
    a20 = atr(df, 20)
    a14 = atr(df, 14).shift(1).to_numpy(float)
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


def evaluate_leg(df: pd.DataFrame, spec: rqe.InstrumentSpec, strategy: str, risk_pct: float,
                 account_size: float = ACCOUNT_SIZE, tf: str = "D1") -> Dict[str, Any]:
    """Evaluate latest completed bar signal, position state, sizing, and inactivity gap."""
    w2_map = {n: (fn, kw) for n, fn, kw in w2.WAVE2_STRATS}
    w2_map["TURTLE_55_20"] = (_gen_turtle_sig, dict(n_in=55, n_out=20, stop_atr=2.5))
    w2_map["TURTLE_S1_FILT"] = (_gen_turtle_s1_filt_sig, dict(stop_atr=2.0))
    w2_map["QULLAMAGGIE"] = (_gen_qullamaggie_sig, dict(stop_atr=1.8))
    fn, kw = w2_map[strategy]
    sig = fn(df, spec, tf, {tf: df}, **kw)

    last_bar_date = str(df.index[-1])[:16] if tf != "D1" else str(df.index[-1].date())
    last_close = float(df["Close"].iloc[-1])
    atr14 = float(atr(df, 14).iloc[-1])

    # Run clean single-leg simulation over the trailing window to determine current paper state
    rules = rqe.AccountRules(
        size=account_size, daily_pct=50.0, total_pct=90.0, target_pct=9999.0,
        risk_pct=risk_pct, reduced_pct=risk_pct, use_reduced_risk=False,
        reserve_pct=0.25, margin_fraction=MARGIN_CAP_FRACTION, use_carver_cap=False,
        use_daily_room_cap=True, sizing_mode="risk_capped_scale",
    )
    res = rqe.simulate_single(df, spec, tf, strategy, sig, rules=rules, scenario=rqe.COST_SCENARIOS["base"])
    last_signal_side = int(sig.side[-1])
    last_exit_sig = int(sig.exit_signal[-1])

    # Latest entry across all signal history for inactivity check
    nonzero_idx = np.flatnonzero(sig.side != 0)
    if len(nonzero_idx) > 0:
        last_sig_date = df.index[int(nonzero_idx[-1])]
        days_since_sig = int((df.index[-1] - last_sig_date).days)
        last_sig_str = str(last_sig_date.date())
    else:
        days_since_sig = 999
        last_sig_str = "none"

    # Compute exact indicator readings for plain-English context
    extra = ""
    if strategy == "TURTLE_55_20":
        hi55 = float(df["Close"].rolling(55).max().shift(1).iloc[-1])
        lo55 = float(df["Close"].rolling(55).min().shift(1).iloc[-1])
        hi20 = float(df["Close"].rolling(20).max().shift(1).iloc[-1])
        lo20 = float(df["Close"].rolling(20).min().shift(1).iloc[-1])
        extra = f"55[{lo55:.1f}..{hi55:.1f}] 20ex[{lo20:.1f}..{hi20:.1f}]"
        stop_dist = 2.5 * atr14
    elif strategy == "TURTLE_S1_FILT":
        hi20 = float(df["Close"].rolling(20).max().shift(1).iloc[-1])
        lo20 = float(df["Close"].rolling(20).min().shift(1).iloc[-1])
        hi10 = float(df["Close"].rolling(10).max().shift(1).iloc[-1])
        lo10 = float(df["Close"].rolling(10).min().shift(1).iloc[-1])
        extra = f"20[{lo20:.1f}..{hi20:.1f}] 10ex[{lo10:.1f}..{hi10:.1f}]"
        stop_dist = 2.0 * atr14
    elif strategy == "QULLAMAGGIE":
        r10 = float((df["High"].rolling(10).max() - df["Low"].rolling(10).min()).iloc[-1])
        r20p = float((df["High"].rolling(20).max() - df["Low"].rolling(20).min()).shift(10).iloc[-1])
        sma10 = float(df["Close"].rolling(10).mean().iloc[-1])
        tight_ratio = (r10 / r20p) if r20p > 0 else 9.9
        extra = f"flag={tight_ratio:.2f}x(<0.75) sma10={sma10:.1f}"
        stop_dist = 1.8 * atr14
    elif strategy.startswith("CARVER_BREAKOUT"):
        lb = kw["lookback"]
        rmax = df["Close"].rolling(lb).max()
        rmin = df["Close"].rolling(lb).min()
        rmid = 0.5 * (rmax + rmin)
        raw = 40.0 * ((df["Close"] - rmid) / (rmax - rmin).replace(0.0, np.nan))
        sm = max(lb // 4, 1)
        fc = float((raw.ewm(span=sm, min_periods=max(1, sm // 2), adjust=True).mean() * kw["scalar"]).clip(-20, 20).iloc[-1])
        extra = f"forecast={fc:+.1f} (entry +/-{kw['entry_th']:.0f}, exit 0)"
        stop_dist = 2.5 * atr14
    else:
        k, d = w2.slow_stochastic(df, 7, 4, 10)
        extra = f"K={k.iloc[-1]:.1f}(dK={k.diff().iloc[-1]:+.1f}) D={d.iloc[-1]:.1f}(dD={d.diff().iloc[-1]:+.1f})"
        stop_dist = max(float(df["High"].iloc[-1] - df["Low"].iloc[-1]), 1.5 * atr14)

    # Proposed lot size if a signal fired today (purely informational — zero orders!)
    stop_px = last_close - (last_signal_side if last_signal_side != 0 else 1) * stop_dist
    spread_px = rqe.spread_floor_price(spec, ref_price=last_close)
    lots, loss_per_lot, size_why = rqe.size_position(
        account_size, account_size, account_size * 0.95, account_size, 0.0,
        last_close, stop_px, spread_px, atr14, spec, rules, rqe.COST_SCENARIOS["base"],
    )
    est_risk_usd = round(lots * loss_per_lot, 2) if lots > 0 else 0.0
    est_margin_usd = round(lots * last_close * spec.point_usd / spec.leverage, 2) if lots > 0 else 0.0

    # Determine action label
    if last_signal_side > 0:
        action = "NEW_LONG_PAPER" if size_why == "ok" else f"LONG_BLOCKED({size_why})"
    elif last_signal_side < 0:
        action = "NEW_SHORT_PAPER" if size_why == "ok" else f"SHORT_BLOCKED({size_why})"
    elif last_exit_sig != 0:
        action = f"EXIT_{'LONG' if last_exit_sig < 0 else 'SHORT'}_CHECK"
    else:
        action = "NO_TRADE"

    # Last closed paper trade summary
    last_trade = None
    if res.trades:
        lt = res.trades[-1]
        last_trade = {
            "entry": lt.entry_time[:10], "exit": lt.exit_time[:10],
            "side": "LONG" if lt.side > 0 else "SHORT",
            "net_usd": round(lt.net_usd, 2), "r": round(lt.r_multiple, 2),
        }

    return {
        "symbol": spec.symbol,
        "tf": tf,
        "strategy": strategy,
        "risk_pct": risk_pct,
        "last_bar_date": last_bar_date,
        "last_close": round(last_close, 2),
        "atr14": round(atr14, 2),
        "action": action,
        "indicator": extra,
        "last_signal_date": last_sig_str,
        "days_since_signal": days_since_sig,
        "proposed_lots": lots,
        "est_risk_usd": est_risk_usd,
        "est_margin_usd": est_margin_usd,
        "size_status": size_why,
        "last_paper_trade": last_trade,
    }


def run_daily_check(offline: bool = False, write_log: bool = True) -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cache: Dict[Tuple[str, str], Tuple[pd.DataFrame, rqe.InstrumentSpec, str, Dict[str, Any]]] = {}
    leg_reports: List[Dict[str, Any]] = []
    meta_by_sym: Dict[str, Dict[str, Any]] = {}

    for sym, strat, rule_tag, risk_pct, tf in WATCH_LEGS:
        key = (sym, tf)
        if key not in cache:
            cache[key] = load_completed_bars(sym, tf=tf, offline=offline)
            meta_by_sym[f"{sym}_{tf}"] = cache[key][3]
        df, spec, src, _ = cache[key]
        rep = evaluate_leg(df, spec, strat, risk_pct, tf=tf)
        rep["account_rule"] = rule_tag
        rep["data_source"] = src
        leg_reports.append(rep)

    # Check combined inactivity gap & stale-bar age across primary ALLOWED ETHUSD legs
    eth_primary_days = min(r["days_since_signal"] for r in leg_reports if r["symbol"] == "ETHUSD")
    inactivity_warning = eth_primary_days >= INACTIVITY_WARN_DAYS
    today_utc = datetime.now(timezone.utc).date()
    cp_dt = datetime.strptime(FORWARD_CHECKPOINT_DATE, "%Y-%m-%d").date()
    days_elapsed = max(0, (today_utc - cp_dt).days)
    stale_bars = []
    for r in leg_reports:
        bar_dt = datetime.strptime(r["last_bar_date"][:10], "%Y-%m-%d").date()
        age_days = (today_utc - bar_dt).days
        r["bar_age_days"] = age_days
        r["stale_bar"] = age_days > 2
        if r["stale_bar"]:
            stale_bars.append(f"{r['symbol']}_{r['tf']}({r['last_bar_date']}, {age_days}d old)")

    try:
        from quant_lab.smt_ifvg_watch import run_smt_ifvg_watch
        smt_watch = run_smt_ifvg_watch(offline=offline, write_log=write_log)
    except Exception as exc:
        smt_watch = [{"pair": "SMT_WATCH", "error": str(exc)}]

    report = {
        "checked_utc": now_utc,
        "account_size_usd": ACCOUNT_SIZE,
        "mode": "PAPER_WATCH_ONLY_NO_ORDERS",
        "forward_checkpoint_start": FORWARD_CHECKPOINT_DATE,
        "forward_days_elapsed": days_elapsed,
        "review_target_window": REVIEW_TARGET_RANGE,
        "eth_days_since_any_signal": eth_primary_days,
        "inactivity_warning": inactivity_warning,
        "stale_bar_warning": bool(stale_bars),
        "stale_bars": stale_bars,
        "broker_meta": meta_by_sym,
        "legs": leg_reports,
        "smt_ifvg_watch": smt_watch,
    }

    if write_log:
        JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATUS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        with JOURNAL_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "checked_utc": now_utc,
                "legs": [{k: r[k] for k in ("symbol", "tf", "strategy", "last_bar_date", "last_close", "action", "indicator", "proposed_lots", "est_risk_usd")} for r in leg_reports],
            }) + "\n")

    return report


def print_briefing(report: Dict[str, Any]) -> None:
    print(f"=== Azalyst Alpha X | Daily Quant Briefing ({report['checked_utc']}) ===")
    print(f"Mode: {report['mode']} | Account: ${report['account_size_usd']:,.0f}")
    if "forward_checkpoint_start" in report:
        print(f"Forward Paper-Watch: Day {report['forward_days_elapsed']} since {report['forward_checkpoint_start']} (3-4mo review: {report['review_target_window']})")
    if report["inactivity_warning"]:
        print(f"WARNING: {report['eth_days_since_any_signal']} days since last ETHUSD signal (FundingPips inactivity limit = 30d!)")
    if report.get("stale_bar_warning"):
        print(f"STALE BAR WARNING: {', '.join(report['stale_bars'])} — verify broker feed before acting!")
    for r in report["legs"]:
        tf = r.get("tf", "D1")
        print(
            f"  {r['symbol']:6s} {tf:2s} [{r['account_rule']:19s}] {r['strategy']:18s} | "
            f"bar={r['last_bar_date']} ({r['data_source']}) close={r['last_close']:.2f} | "
            f"{r['action']:20s} | {r['indicator']} | "
            f"lot={r['proposed_lots']} risk=${r['est_risk_usd']:.2f} margin=${r['est_margin_usd']:.2f} | "
            f"lastSig={r['days_since_signal']}d ago"
        )
    if report.get("smt_ifvg_watch"):
        print("  --- M5 SMT + iFVG Forward Paper-Watch (READ-ONLY, experimental n=12-25) ---")
        for w in report["smt_ifvg_watch"]:
            if "error" in w:
                print(f"  {w['pair']:20s} ERROR: {w['error']}")
                continue
            td = w.get("today") or {}
            status = (
                f"OPEN_{td['open_paper']['side']}@{td['open_paper']['entry_px']}"
                if td.get("open_paper")
                else (
                    f"CLOSED_{td['closed_today']['side']}({td['closed_today']['r']:+.2f}R,{td['closed_today']['why']})"
                    if td.get("closed_today")
                    else "NO_SIGNAL"
                )
            )
            print(
                f"  {w['pair']:18s} [{w['account_rule']:18s}] bar={w['last_bar']} ({w['data_source']}) | "
                f"day={td.get('day')} ref[{td.get('ref_low')}..{td.get('ref_high')}] mid50={td.get('mid50')} smt={td.get('smt_state')} | "
                f"{status} | trail={w['n_trades']}tr {w['sum_r']:+.1f}R ({w['win_pct']:.0f}%)"
            )
    print(f"Saved -> {STATUS_PATH}")


def main():
    ap = argparse.ArgumentParser(description="Daily read-only paper-watch check (zero orders)")
    ap.add_argument("--offline", action="store_true", help="Skip MT5 and read local parquet cache")
    ap.add_argument("--no-log", action="store_true", help="Do not append to daily_journal.jsonl")
    args = ap.parse_args()
    rep = run_daily_check(offline=args.offline, write_log=not args.no_log)
    print_briefing(rep)


if __name__ == "__main__":
    main()
