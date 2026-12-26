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
JOURNAL_PATH = ROOT / "output" / "daily_journal.jsonl"
STATUS_PATH = ROOT / "output" / "daily_status.json"
MT5_CACHE = ROOT / "output" / "mt5_d1_cache"
YAHOO_CACHE = ROOT / "output" / "yahoo_cache"

WATCH_LEGS = [
    ("ETHUSD", "CARVER_BREAKOUT_40", "ALLOWED", 1.00),
    ("ETHUSD", "CARVER_BREAKOUT_20", "ALLOWED", 0.50),
    ("ETHUSD", "RASCHKE_THE_ANTI",   "ALLOWED", 1.00),
    ("BTCUSD", "CARVER_BREAKOUT_40", "MONITOR_MARGIN_WALL", 1.00),
]


def load_completed_d1(symbol: str, offline: bool = False) -> Tuple[pd.DataFrame, rqe.InstrumentSpec, str, Dict[str, Any]]:
    """Return completed D1 OHLCV, spec, source label, and live quote metadata."""
    meta: Dict[str, Any] = {"source": "cache", "live_spread_bps": None, "margin_min_usd": None}
    if not offline:
        try:
            import MetaTrader5 as mt5
            if mt5.initialize():
                try:
                    mt5.symbol_select(symbol, True)
                    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_D1, 1, 600)
                    info = mt5.symbol_info(symbol)
                    tick = mt5.symbol_info_tick(symbol)
                    if rates is not None and len(rates) >= 120 and info is not None:
                        df = pd.DataFrame(rates)
                        df.index = pd.DatetimeIndex(pd.to_datetime(df["time"], unit="s", utc=True)).normalize()
                        df = rqe.normalize_ohlcv(
                            df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "tick_volume": "Volume", "spread": "Spread"})
                            [["Open", "High", "Low", "Close", "Volume", "Spread"]],
                            "D1",
                        )
                        bid = tick.bid if tick else 0.0
                        ask = tick.ask if tick else 0.0
                        sp_bps = ((ask - bid) / bid * 10_000.0) if (bid > 0 and ask >= bid) else None
                        m_min = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, symbol, info.volume_min, ask) if ask > 0 else None
                        meta = {
                            "source": "MT5_LIVE",
                            "live_spread_bps": round(sp_bps, 2) if sp_bps is not None else None,
                            "margin_min_usd": round(m_min, 2) if m_min is not None else None,
                            "swap_long": info.swap_long,
                            "swap_short": info.swap_short,
                            "rollover3days": info.swap_rollover3days,
                        }
                        spec = rqe.InstrumentSpec(
                            symbol, "crypto", info.trade_tick_size, info.point, info.trade_contract_size,
                            info.volume_min, info.volume_step, info.volume_max, 1.0, point_usd=1.0,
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

    # Offline cache fallback (MT5 cache preferred, Yahoo cache backup)
    candidates = [
        (MT5_CACHE / f"{symbol}_D1.parquet", "MT5_CACHE"),
        (YAHOO_CACHE / f"{symbol[:3]}_USD_20y.parquet", "YAHOO_CACHE"),
    ]
    for path, lbl in candidates:
        if path.exists():
            df = rqe.normalize_ohlcv(pd.read_parquet(path), "D1").tail(600)
            spec = rqe.default_instrument_spec(symbol, "crypto")
            spec = rqe.InstrumentSpec(**{**spec.__dict__, "swap_long": -18.0, "swap_short": 0.0})
            meta["source"] = lbl
            return df, spec, lbl, meta
    raise FileNotFoundError(f"No live MT5 or cached D1 data available for {symbol}")


def evaluate_leg(df: pd.DataFrame, spec: rqe.InstrumentSpec, strategy: str, risk_pct: float,
                 account_size: float = ACCOUNT_SIZE) -> Dict[str, Any]:
    """Evaluate latest completed bar signal, position state, sizing, and inactivity gap."""
    w2_map = {n: (fn, kw) for n, fn, kw in w2.WAVE2_STRATS}
    fn, kw = w2_map[strategy]
    sig = fn(df, spec, "D1", {"D1": df}, **kw)

    last_bar_date = str(df.index[-1].date())
    last_close = float(df["Close"].iloc[-1])
    atr14 = float(atr(df, 14).iloc[-1])

    # Run clean single-leg simulation over the trailing window to determine current paper state
    rules = rqe.AccountRules(
        size=account_size, daily_pct=50.0, total_pct=90.0, target_pct=9999.0,
        risk_pct=risk_pct, reduced_pct=risk_pct, use_reduced_risk=False,
        reserve_pct=0.25, margin_fraction=MARGIN_CAP_FRACTION, use_carver_cap=False,
        use_daily_room_cap=True, sizing_mode="risk_capped_scale",
    )
    res = rqe.simulate_single(df, spec, "D1", strategy, sig, rules=rules, scenario=rqe.COST_SCENARIOS["base"])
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
    if strategy.startswith("CARVER_BREAKOUT"):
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
    cache: Dict[str, Tuple[pd.DataFrame, rqe.InstrumentSpec, str, Dict[str, Any]]] = {}
    leg_reports: List[Dict[str, Any]] = []
    meta_by_sym: Dict[str, Dict[str, Any]] = {}

    for sym, strat, rule_tag, risk_pct in WATCH_LEGS:
        if sym not in cache:
            cache[sym] = load_completed_d1(sym, offline=offline)
            meta_by_sym[sym] = cache[sym][3]
        df, spec, src, _ = cache[sym]
        rep = evaluate_leg(df, spec, strat, risk_pct)
        rep["account_rule"] = rule_tag
        rep["data_source"] = src
        leg_reports.append(rep)

    # Check combined inactivity gap & stale-bar age across primary ALLOWED ETHUSD legs
    eth_primary_days = min(r["days_since_signal"] for r in leg_reports if r["symbol"] == "ETHUSD")
    inactivity_warning = eth_primary_days >= INACTIVITY_WARN_DAYS
    today_utc = datetime.now(timezone.utc).date()
    stale_bars = []
    for r in leg_reports:
        bar_dt = datetime.strptime(r["last_bar_date"], "%Y-%m-%d").date()
        age_days = (today_utc - bar_dt).days
        r["bar_age_days"] = age_days
        r["stale_bar"] = age_days > 2
        if r["stale_bar"]:
            stale_bars.append(f"{r['symbol']}({r['last_bar_date']}, {age_days}d old)")

    report = {
        "checked_utc": now_utc,
        "account_size_usd": ACCOUNT_SIZE,
        "mode": "PAPER_WATCH_ONLY_NO_ORDERS",
        "eth_days_since_any_signal": eth_primary_days,
        "inactivity_warning": inactivity_warning,
        "stale_bar_warning": bool(stale_bars),
        "stale_bars": stale_bars,
        "broker_meta": meta_by_sym,
        "legs": leg_reports,
    }

    if write_log:
        JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATUS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        with JOURNAL_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "checked_utc": now_utc,
                "legs": [{k: r[k] for k in ("symbol", "strategy", "last_bar_date", "last_close", "action", "indicator", "proposed_lots", "est_risk_usd")} for r in leg_reports],
            }) + "\n")

    return report


def print_briefing(report: Dict[str, Any]) -> None:
    print(f"=== Azalyst Alpha X | Daily Quant Briefing ({report['checked_utc']}) ===")
    print(f"Mode: {report['mode']} | Account: ${report['account_size_usd']:,.0f}")
    if report["inactivity_warning"]:
        print(f"WARNING: {report['eth_days_since_any_signal']} days since last ETHUSD signal (FundingPips inactivity limit = 30d!)")
    if report.get("stale_bar_warning"):
        print(f"STALE BAR WARNING: {', '.join(report['stale_bars'])} — verify broker feed before acting!")
    for r in report["legs"]:
        print(
            f"  {r['symbol']:6s} [{r['account_rule']:19s}] {r['strategy']:18s} | "
            f"bar={r['last_bar_date']} ({r['data_source']}) close={r['last_close']:.2f} | "
            f"{r['action']:20s} | {r['indicator']} | "
            f"lot={r['proposed_lots']} risk=${r['est_risk_usd']:.2f} margin=${r['est_margin_usd']:.2f} | "
            f"lastSig={r['days_since_signal']}d ago"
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
