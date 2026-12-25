"""FundingPips prop-firm risk, drawdown, bad-tick, SL-lock & news-window guards."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional

from indicators import tharp_percent_risk_lots


@dataclass
class GuardStatus:
    daily_loss_ok: bool
    daily_loss_used_pct: float
    daily_loss_limit_pct: float
    daily_loss_headroom_pct: float
    news_status: str  # "CLEAR" | "LOCKED" | "NO_CALENDAR"
    news_detail: str
    spike_detected: bool
    overall_ok: bool


def evaluate_daily_drawdown(
    day_open_balance: float,
    day_open_equity: float,
    current_equity: float,
    daily_limit_pct: float = 5.0,
    self_cap_pct: float = 2.0,
) -> Dict[str, float | bool]:
    """FundingPips calculates daily loss limit from higher of opening balance or equity."""
    base = max(day_open_balance, day_open_equity)
    if base <= 0:
        return {
            "ok": False,
            "used_pct": 100.0,
            "limit_pct": self_cap_pct,
            "headroom_pct": 0.0,
        }
    used_pct = max(0.0, ((base - current_equity) / base) * 100.0)
    effective_cap = min(daily_limit_pct, self_cap_pct)
    return {
        "ok": used_pct < effective_cap,
        "used_pct": round(used_pct, 2),
        "limit_pct": round(effective_cap, 2),
        "headroom_pct": round(max(0.0, effective_cap - used_pct), 2),
    }


def check_news_window(
    now_utc: datetime,
    symbol: str,
    calendar_path: Optional[Path] = None,
    window_minutes: int = 10,
) -> Dict[str, str]:
    """Check red-folder news window (±10 min for CPI/NFP/FOMC/high-impact events).
    Never fakes CLEAR if no calendar file is supplied."""
    if calendar_path is None or not Path(calendar_path).exists():
        return {
            "status": "NO_CALENDAR",
            "detail": f"No news calendar loaded (check ±{window_minutes}m CPI/NFP/FOMC manually)",
        }

    sym_upper = symbol.upper().replace("=X", "")
    # Extract 3-letter currencies for FX/Gold symbols.
    currencies = (
        {"USD"}
        if "XAU" in sym_upper or "GOLD" in sym_upper
        else {sym_upper[:3], sym_upper[3:6]}
    )
    try:
        events = json.loads(Path(calendar_path).read_bytes())
        if not events or not isinstance(events, list):
            raise ValueError()
        for e in events:
            when = datetime.fromisoformat(e["time_utc"])
            end = datetime.fromisoformat(e.get("end_utc", e["time_utc"]))
            if (
                not when.tzinfo
                or not end.tzinfo
                or end < when
                or not e["currency"]
                or not e["impact"]
            ):
                raise ValueError()
    except (OSError, TypeError, ValueError, KeyError):
        return dict(status="NO_CALENDAR", detail="Invalid news coverage")
    now_aware = now_utc if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
    delta = timedelta(minutes=window_minutes)

    if sym_upper in ("GER40", "STX50"):
        currencies = {"EUR", "USD"}
    elif sym_upper == "JP225":
        currencies = {"JPY", "USD"}
    elif sym_upper == "FTSE100":
        currencies = {"GBP", "USD"}
    elif sym_upper in ("SPX500", "NDX100", "DJI30", "USOIL", "UKOIL"):
        currencies = {"USD"}
    currencies.add("ALL")
    for ev in events:
        impact = str(ev.get("impact", "")).upper()
        ccy = str(ev.get("currency", "")).upper()
        if impact not in {"HIGH", "RED"} or ccy not in currencies:
            continue
        ev_time = datetime.fromisoformat(str(ev["time_utc"]).replace("Z", "+00:00"))
        end = datetime.fromisoformat(
            str(ev.get("end_utc", ev["time_utc"])).replace("Z", "+00:00")
        )
        if ev_time - delta <= now_aware <= end + delta:
            return {
                "status": "LOCKED",
                "detail": f"{ccy} {ev.get('title', 'High-impact event')} @ {ev_time.strftime('%H:%M UTC')}",
            }
    return {
        "status": "CLEAR",
        "detail": f"No high-impact {'/'.join(sorted(currencies))} news within ±{window_minutes}m",
    }


def check_bad_tick_spike(df_returns, max_price_spike: float = 8.0) -> bool:
    """Local data quality heuristic. Flag bar if |return| > max_price_spike * median(|return|)."""
    abs_ret = df_returns.dropna().abs()
    if len(abs_ret) < 20:
        return False
    med = float(abs_ret.iloc[:-1].median())
    if med <= 0:
        floor = max(float(abs_ret.iloc[:-1].quantile(0.95)), 1e-6)
        return bool(float(abs_ret.iloc[-1]) > max_price_spike * floor)
    return bool(float(abs_ret.iloc[-1]) > max_price_spike * med)


def douglas_sl_modify_allowed(
    side: str,
    entry: float,
    current_sl: float,
    proposed_sl: float,
    t2_filled: bool = False,
) -> Dict[str, bool | str]:
    """Douglas OrderModify SL lock guard (Ch 1 p. 22 / Ch 11 pp. 131, 134-136):
    - Never widen SL away from entry.
    - Never tighten SL prematurely closer to entry before T2 fill (unless already >= BE)."""
    s = side.upper()
    if s == "LONG":
        if proposed_sl < current_sl:
            return {
                "allowed": False,
                "reason": "Blocked: widening LONG stop-loss violates fixed-risk rule",
            }
        if proposed_sl > current_sl and proposed_sl < entry and not t2_filled:
            return {
                "allowed": False,
                "reason": "Blocked: premature LONG SL tightening before T2 fill",
            }
    else:
        if proposed_sl > current_sl:
            return {
                "allowed": False,
                "reason": "Blocked: widening SHORT stop-loss violates fixed-risk rule",
            }
        if proposed_sl < current_sl and proposed_sl > entry and not t2_filled:
            return {
                "allowed": False,
                "reason": "Blocked: premature SHORT SL tightening before T2 fill",
            }
    return {"allowed": True, "reason": "Allowed"}


def safe_lot_size(
    equity: float,
    risk_pct: float,
    entry: float,
    stop_loss: float,
    symbol: str,
    lot_step: float = 0.01,
    min_lot: float = 0.01,
) -> Dict[str, float]:
    """Approximate contract pip/unit value for FX & Gold when MT5 tick_value isn't queried."""
    sym = symbol.upper().replace("=X", "")
    stop_dist = abs(entry - stop_loss)
    if stop_dist <= 0 or equity <= 0:
        return {"lots": 0.0, "risk_usd": 0.0, "value_per_unit": 0.0}

    # Standard lot size: FX = 100,000 units; Gold (XAUUSD) = 100 oz.
    if "XAU" in sym or "GOLD" in sym:
        value_per_unit = 100.0
    elif sym.endswith("USD"):
        value_per_unit = 100_000.0
    elif sym.startswith("USD") and entry > 0:
        value_per_unit = 100_000.0 / entry
    else:
        raise ValueError("Broker conversion required")
    raw_lots = tharp_percent_risk_lots(equity, risk_pct, stop_dist, value_per_unit)
    # Guard against IEEE-754 drift (e.g., 1.1000 - 1.0980 -> 24.999999999999975 * 0.01).
    floored = math.floor((raw_lots / lot_step) + 1e-9) * lot_step
    lots = round(max(0.0, floored), 2)
    if 0 < lots < min_lot:
        lots = 0.0
    return {
        "lots": lots,
        "risk_usd": round(lots * stop_dist * value_per_unit, 2),
        "value_per_unit": round(value_per_unit, 2),
    }


def evaluate_all_guards(
    equity: float,
    day_open_balance: float,
    day_open_equity: float,
    symbol: str,
    returns_series,
    now_utc: datetime,
    calendar_path: Optional[Path] = None,
    daily_limit_pct: float = 5.0,
    self_cap_pct: float = 2.0,
) -> GuardStatus:
    dd = evaluate_daily_drawdown(
        day_open_balance=day_open_balance,
        day_open_equity=day_open_equity,
        current_equity=equity,
        daily_limit_pct=daily_limit_pct,
        self_cap_pct=self_cap_pct,
    )
    news = check_news_window(now_utc, symbol, calendar_path=calendar_path)
    spike = check_bad_tick_spike(returns_series)
    overall = bool(dd["ok"]) and news["status"] == "CLEAR" and not spike
    return GuardStatus(
        daily_loss_ok=bool(dd["ok"]),
        daily_loss_used_pct=float(dd["used_pct"]),
        daily_loss_limit_pct=float(dd["limit_pct"]),
        daily_loss_headroom_pct=float(dd["headroom_pct"]),
        news_status=news["status"],
        news_detail=news["detail"],
        spike_detected=spike,
        overall_ok=overall,
    )


def refresh_calendar(url, path, now):
    """Refresh weekly feed hourly. Never clear on stale or partial coverage."""
    import requests

    try:
        if not path.exists() or now.timestamp() - path.stat().st_mtime >= 3600:
            r = requests.get(url, timeout=9)
            r.raise_for_status()
            source = r.json()
            if not isinstance(source, list) or not source:
                raise ValueError()
            events = [
                dict(
                    currency=e["country"],
                    impact=e["impact"],
                    title=e["title"],
                    time_utc=datetime.fromisoformat(e["date"])
                    .astimezone(timezone.utc)
                    .isoformat(),
                )
                for e in source
            ]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(events))
            tmp.replace(path)
        events = json.loads(path.read_bytes())
        times = [datetime.fromisoformat(e["time_utc"]) for e in events]
        if min(times) <= now - timedelta(minutes=10) and max(times) >= now + timedelta(
            minutes=10
        ):
            return path
    except (OSError, ValueError, KeyError, TypeError, requests.RequestException):
        pass
    return None


def read_snapshot(path, now, profile):
    try:
        d = json.loads(path.read_bytes())
        if (
            not profile
            or d.get("profile") != profile
            or not 0 <= now.timestamp() - d["asof"] <= 150
            or now.timestamp() >= d["reset_at"]
        ):
            return {}
        if not all(
            math.isfinite(d[k]) and d[k] > 0
            for k in ["daily_anchor", "balance", "equity"]
        ):
            return {}
        return d
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}


def lot_cap(value, step, minimum, maximum):
    from decimal import Decimal

    if not math.isfinite(value) or value <= 0 or step <= 0:
        return 0.0
    v = Decimal(str(min(value, maximum)))
    q = Decimal(str(step))
    n = float((v // q) * q)
    return n if n >= minimum else 0.0


def assess(
    symbol,
    asset,
    signal,
    states_ok,
    returns,
    vol,
    now,
    calendar,
    account,
    cfg,
    live_quote=None,
):
    from indicators import carver_vol_target_position

    news = check_news_window(now, symbol, calendar, cfg["news_minutes"])
    spike = check_bad_tick_spike(returns)
    g = dict(
        news=news["status"],
        detail=news["detail"],
        spike=spike,
        dd="DD UNKNOWN",
        reason="MT5 snapshot unavailable",
        risk=None,
        tharp=None,
        carver=None,
        lot=None,
        permitted=states_ok,
    )

    def hold(reason):
        g["reason"] = reason
        return g

    if not account:
        return g
    try:
        base = account["daily_anchor"]
        bal = min(account["equity"], account["balance"])
        floor = max(
            math.ceil(base * (1 - cfg["daily_pct"] / 100) * 100 - 1e-8) / 100,
            cfg["size"] * (1 - cfg["total_pct"] / 100),
        )
        room = bal - floor
        g["dd"] = f"Room ${room:,.2f}"
        if room <= 0:
            return hold("Loss floor reached")
        if account["busy"] is not False:
            return hold("Exposure or pending order")
        if account["balance"] >= cfg["size"] * (1 + cfg["target_pct"] / 100):
            return hold("Check phase target")
        if not signal:
            return hold("No new setup")
        if not states_ok:
            return hold("Impulse veto or missing data")
        if news["status"] != "CLEAR" or spike:
            return hold("Check news or data spike")
        q = account["contracts"][symbol].copy()
        if live_quote:
            q.update(live_quote)
        if not -3 <= now.timestamp() - q["timestamp"] <= 150:
            return hold("Stale broker quote")
        if (
            not all(
                math.isfinite(q[k]) and q[k] > 0
                for k in (
                    "bid",
                    "ask",
                    "margin",
                    "step",
                    "min_lot",
                    "max_lot",
                    "contract",
                    "point_usd",
                )
            )
            or q["bid"] > q["ask"]
        ):
            raise ValueError()
        mid = (q["bid"] + q["ask"]) / 2
        width = abs(signal.entry - signal.stop_loss)
        if (
            abs(mid - signal.entry) > min(width * 0.25, mid * 0.005)
            or width <= q["min_distance"]
        ):
            return hold("Check broker basis")
        capital = min(cfg["size"], bal)
        # A reversal is always treated as reduced risk.
        budget = min(
            capital * min(cfg["risk_pct"], cfg["reduced_pct"]) / 100,
            room - cfg["size"] * cfg["reserve_pct"] / 100,
        )
        if cfg.get("open_risk_pct") is not None:
            budget = min(
                budget,
                cfg["size"] * cfg["open_risk_pct"] / 100 - account["open_risk_usd"],
            )
        fee = (
            10
            if asset in ("forex", "precious_metals")
            else (
                0.0004 * max(mid, signal.entry) * q["point_usd"]
                if asset == "crypto"
                else 0
            )
        )
        cost = (width + abs(mid - signal.entry) + q["ask"] - q["bid"]) * q[
            "point_usd"
        ] + fee
        minimum = q["min_lot"]
        cap = lambda n: lot_cap(n, q["step"], minimum, q["max_lot"])
        if not math.isfinite(vol) or vol <= 0:
            return hold("Missing daily volatility")
        g.update(
            tharp=cap(budget / cost),
            carver=cap(
                carver_vol_target_position(
                    capital, cfg["annual_vol_pct"], vol, q["point_usd"]
                )
            ),
        )
        margin = max(
            q["margin"] * max(1, signal.entry / mid),
            max(mid, signal.entry) * q["point_usd"] / cfg["leverage"][asset],
        )
        limit = cfg["margin_fraction"]
        if not all(
            math.isfinite(account[k]) and account[k] >= 0
            for k in ("free_margin", "used_margin")
        ):
            raise ValueError()
        available = min(
            limit * account["free_margin"], limit * capital - account["used_margin"]
        )
        loss = math.ceil(minimum * cost * 100 - 1e-8) / 100
        if (
            loss > budget
            or min(g["tharp"], g["carver"]) < minimum
            or minimum * margin > available
        ):
            return hold("Minimum exceeds risk or margin")
        g.update(lot=minimum, risk=loss, reason="Minimum only • confirm on MT5")
        return g
    except (
        KeyError,
        TypeError,
        ValueError,
        ZeroDivisionError,
        OverflowError,
        AttributeError,
    ):
        return hold("Incomplete broker details")
