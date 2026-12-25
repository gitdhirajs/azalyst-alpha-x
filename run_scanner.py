"""Manual review only. No order management or trading API."""

import argparse, json, os, sqlite3, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests
from data_feed import fetch, UNIVERSE, ROOT, completed, OHLC
from scanner import context, build_mtf_summary
from rules_loader import active_library
from market_stage import market_context
from card_renderer import render_scanner_card
from guards import assess, read_snapshot, refresh_calendar


def validate_mention():
    user = os.environ.get("ALPHA_DISCORD_USER_ID", "").strip()
    if not (user.isascii() and user.isdecimal() and 17 <= len(user) <= 20):
        raise ValueError("Private Discord user ID required")
    return user


def tagged_payload(body):
    user = validate_mention()
    if not body.startswith("**AZALYST ALPHA X  •  ") or not body.splitlines()[
        0
    ].endswith(("CONFIRMED BUY**", "CONFIRMED SELL**")):
        raise ValueError("Only confirmed alerts can be sent")
    return {
        "content": f"<@{user}> {body}",
        "allowed_mentions": {"parse": [], "users": [user]},
    }


def broker_pack(symbol, snapshot, now, folder, reference):
    if not reference and symbol in snapshot.get("frames", {}):
        frames = {}
        for key, mins in [("M15", 15), ("H1", 60), ("H4", 240), ("D1", 1440)]:
            data = snapshot["frames"][symbol][key]
            df = pd.DataFrame(data, columns=["time", *OHLC])
            df.index = pd.to_datetime(df.pop("time"), unit="s", utc=True)
            frames[key] = completed(df, now, mins)
        return frames.pop("M15"), frames, "MT5 LIVE  /  " + symbol, None
    return fetch(symbol, now, folder, reference)


def can_confirm(symbol, source, states, sig, guard, account, close, now):
    if (
        not sig
        or source != "MT5 LIVE  /  " + symbol
        or sig.direction not in ("LONG", "SHORT")
    ):
        return False
    aligned = "GREEN" if sig.direction == "LONG" else "RED"
    if list(states) != [aligned, aligned] or not guard.get("permitted"):
        return False
    if guard["news"] != "CLEAR" or guard["spike"] or guard["dd"] == "DD UNKNOWN":
        return False
    if not guard.get("lot") or not 0 < (guard.get("risk") or 0) <= 10:
        return False
    return (
        account.get("busy") is False
        and 0 <= now.timestamp() - account.get("asof", 0) <= 150
        and now.timestamp() < account.get("reset_at", 0)
        and 0 <= (now - close).total_seconds() < 900
    )


def post(hook, body, png):
    if not hook.startswith("https://discord.com/api/webhooks/"):
        raise ValueError("Invalid endpoint")
    with png.open("rb") as f:
        r = requests.post(
            hook,
            params={"wait": "true"},
            data={"payload_json": json.dumps(tagged_payload(body))},
            files={"files[0]": (png.name, f, "image/png")},
            timeout=(5, 25),
            allow_redirects=False,
        )
    if r.status_code != 200:
        raise RuntimeError("Discord response " + str(r.status_code))
    msg = r.json()
    if not msg.get("id") or not msg.get("attachments"):
        raise RuntimeError("Missing receipt")
    return {k: msg[k] for k in ("id", "channel_id")}


def deliver(db, key, hook, body, png):
    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS alerts(key TEXT PRIMARY KEY, receipt TEXT)"
        )
        if not con.execute(
            "INSERT OR IGNORE INTO alerts VALUES(?, 'pending')", (key,)
        ).rowcount:
            return "duplicate"
        con.commit()
        try:
            receipt = post(hook, body, png)
        except RuntimeError as exc:
            if str(exc) == "Discord response 429":
                con.execute("DELETE FROM alerts WHERE key=?", (key,))
                con.commit()
            raise
        con.execute(
            "UPDATE alerts SET receipt=? WHERE key=?", (json.dumps(receipt), key)
        )
        return receipt


def is_fresh(frame, now, age):
    close = frame.index[-1] + pd.Timedelta(minutes=15)
    return (
        0 <= (now - close).total_seconds() <= age * 60
        and len(frame) >= 70
        and (
            frame.index[-3:].to_series().diff().dropna() == pd.Timedelta(minutes=15)
        ).all()
    )


def inspect(symbol, pack, now, cfg, rules, calendar, account, folder, preview=False):
    df, frames, source, quote = pack
    close = df.index[-1] + pd.Timedelta(minutes=15)
    # This cutoff is also applied on replay. Closed higher frames only.
    frames = {
        k: v.loc[v.index + pd.Timedelta(minutes=m) <= close]
        for k, m in [("H1", 60), ("H4", 240), ("D1", 1440)]
        if (v := frames.get(k)) is not None
    }
    sup, res, signals, states, allowed, flags = context(df, frames, rules)
    sig = signals[0] if signals else None
    fresh = is_fresh(df, now, cfg["max_age_minutes"])
    valid_frames = all(
        len(frames.get(k, [])) >= 40
        and close - frames[k].index[-1] <= pd.Timedelta(hours=h)
        for k, h in [("H1", 3), ("H4", 10), ("D1", 100)]
    )
    allowed = allowed and valid_frames
    ticker, asset = UNIVERSE[symbol]
    digits = (
        3
        if symbol.endswith("JPY")
        else 5
        if asset == "forex"
        else 3
        if symbol == "XAGUSD"
        else 2
    )
    vol = (
        frames["D1"]
        .Close.diff()
        .ewm(span=35, min_periods=10, adjust=True)
        .std()
        .iloc[-1]
        if len(frames.get("D1", []))
        else float("nan")
    )
    g = assess(
        symbol,
        asset,
        sig,
        allowed,
        df.Close.pct_change(),
        vol,
        now.to_pydatetime(),
        calendar,
        account if fresh else {},
        cfg,
        quote,
    )
    if not fresh:
        g["reason"] = "Old close • review only"
    if not valid_frames:
        g["reason"] = "Check higher timeframes"
    status = (
        "closed_or_stale"
        if not fresh
        else "quiet"
        if not sig
        else "impulse_or_data_veto"
        if not allowed
        else "spike"
        if g["spike"]
        else "news_lock"
        if g["news"] == "LOCKED"
        else "watch"
    )
    confirmed = status == "watch" and can_confirm(
        symbol, source, states, sig, g, account, close, now
    )
    if confirmed:
        status = "confirmed"
        g["confirmed"] = True
    market = market_context(df, signals, states, flags, digits, valid_frames)
    result = {
        "market": market,
        "symbol": symbol,
        "source": source,
        "close_utc": close.isoformat(),
        "status": status,
        "news": g["news"],
        "risk": g["reason"],
        "states": states,
        "flags": flags,
    }
    if not preview and status not in ("watch", "confirmed"):
        return result
    png = folder / f"{symbol}_M15_card.png"
    if frames.get("D1", pd.DataFrame()).attrs.get("fx_proxy"):
        source += "  /  D1 FX proxy"
    if not fresh:
        source = "HISTORICAL  /  " + source
    render_scanner_card(
        df,
        symbol,
        "M15",
        source,
        sup,
        res,
        build_mtf_summary(frames, df, digits),
        signals,
        g,
        cfg["size"],
        cfg["reduced_pct"],
        png,
        digits,
        flags,
        cfg["annual_vol_pct"],
        cfg["stage"],
        cfg["plan"],
        market=market,
    )
    result["card"] = png.name
    if not sig:
        return result
    title = (
        ("CONFIRMED BUY" if sig.direction == "LONG" else "CONFIRMED SELL")
        if confirmed
        else sig.direction + " WATCH"
    )
    lines = [
        f"**AZALYST ALPHA X  •  {symbol} M15  •  {title}**",
        f"{source}  •  {close:%d %b %Y %H:%M} UTC",
        f"Market stage • {market['stage']}",
        f"{sig.detail}  H1 / H4 Impulse  {' / '.join(states)}",
        f"Close {sig.entry:.{digits}f}  |  SL {sig.stop_loss:.{digits}f}  |  TP {sig.target:.{digits}f}  |  2R gross",
        f"{g['dd']}  •  "
        + (
            {
                "NO_CALENDAR": "CHECK NEWS",
                "CLEAR": "No listed event in window",
                "LOCKED": "NEWS LOCK",
            }[g["news"]]
        )
        + "  •  "
        + g["reason"],
    ]
    if g["lot"]:
        lines.append(
            f"Minimum {g['lot']} lots  •  estimated risk ${g['risk']:.2f}. Confirm costs, exposure and margin."
        )
    if ticker == "GC=F" and "YAHOO" in source:
        lines.append("Gold futures proxy. Spot XAUUSD may differ.")
    lines += ["Grimes Ch 6 pp. 150–153  •  Elder Ch 40 pp. 162–166"]
    for flag in flags:
        lines.append(
            ("Elder" if flag.startswith("ELDER") else "Raschke & Connors")
            + "  •  "
            + rules[flag]["citation"]
        )
    lines.append(
        "Manual review only. Local stop buffer and 2R target. Confirm prices, news and risk on the broker dashboard."
    )
    result.update(
        key=f"{symbol}-M15-{close.isoformat()}-{sig.rule_id}-{sig.direction}",
        message="\n".join(lines),
    )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("symbols", nargs="*")
    cli.add_argument("--send", action="store_true")
    cli.add_argument("--preview", action="store_true")
    cli.add_argument("--reference", action="store_true")
    cli.add_argument("--calendar", type=Path)
    cli.add_argument("--out", type=Path, default=ROOT / "output")
    args = cli.parse_args()
    symbols = args.symbols or list(UNIVERSE)
    if set(symbols) - UNIVERSE.keys():
        cli.error("Unknown instrument")
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((ROOT / "profile.json").read_bytes())
    rules = active_library()
    now = pd.Timestamp.now(tz="UTC")
    cal = args.calendar or refresh_calendar(
        cfg["calendar_url"], folder / "events.json", now
    )
    hook = os.environ.get("ALPHA_DISCORD_WEBHOOK", "")
    if args.send and (args.reference or args.preview):
        cli.error("Reference and preview modes never send alerts")
    if args.send and not hook:
        cli.error("Private webhook missing")
    if args.send:
        validate_mention()
    snapshot_path = Path(
        os.environ.get("ALPHA_SNAPSHOT", str(Path.home() / ".config/fp-swing-mt5.json"))
    )
    profile = os.getenv("ALPHA_PROFILE")
    snapshot = read_snapshot(snapshot_path, now, profile)
    rows = []
    if args.send and (
        not snapshot
        or snapshot.get("busy") is not False
        or not snapshot.get("contracts")
    ):
        # Read-only reference context remains available, but cannot be posted.
        args.reference = True
    with ThreadPoolExecutor(max_workers=3 if args.reference else 1) as pool:
        jobs = {
            pool.submit(
                broker_pack, s, snapshot, now, folder / "cache", args.reference
            ): s
            for s in sorted(
                symbols, key=lambda sym: sym not in snapshot.get("frames", {})
            )
        }
        for future in as_completed(jobs):
            sym = jobs[future]
            try:
                pack = future.result()
                current = pd.Timestamp.now(tz="UTC")
                acct = (
                    snapshot
                    if 0 <= current.timestamp() - snapshot.get("asof", 0) <= 150
                    else {}
                )
                result = inspect(
                    sym,
                    pack,
                    current,
                    cfg,
                    rules,
                    cal,
                    acct,
                    folder,
                    args.preview,
                )
                if result["status"] == "confirmed" and args.send:
                    # Recheck freshness after rendering. Do not mix two snapshots.
                    check = pd.Timestamp.now(tz="UTC")
                    latest = read_snapshot(snapshot_path, check, profile)
                    if (
                        not latest
                        or latest.get("asof") != acct.get("asof")
                        or latest.get("contracts", {}).get(sym)
                        != acct.get("contracts", {}).get(sym)
                        or latest.get("busy") is not False
                        or not -3
                        <= check.timestamp() - latest["contracts"][sym]["timestamp"]
                        <= 150
                        or (check - pd.Timestamp(result["close_utc"])).total_seconds()
                        >= 900
                    ):
                        result["status"] = "expired"
                        rows.append(result)
                        continue
                    result["delivery"] = deliver(
                        folder / "alerts.sqlite",
                        result["key"],
                        hook,
                        result["message"],
                        folder / result["card"],
                    )
                    time.sleep(1)
            except Exception as exc:
                # Network errors can include secret URLs. Log only the exception class.
                result = {"symbol": sym, "status": "error", "error": type(exc).__name__}
                if not args.send and os.getenv("ALPHA_DEBUG"):
                    raise
            rows.append(result)
            print(sym, result["status"], result.get("error", ""), flush=True)
    report = dict(
        started=now.isoformat(),
        finished=pd.Timestamp.now(tz="UTC").isoformat(),
        rows=rows,
    )
    tmp = folder / "last.tmp"
    tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
    tmp.replace(folder / "last.json")
    if any(r["status"] == "error" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
