"""Read-only MT5 paper monitor. The research shortlist is an observation list."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import CFG, OUT, UNIVERSE, atr, grimes, qty, turn
from .extra import geometry

WATCHLIST = json.loads(Path(__file__).with_name("watchlist.json").read_bytes())
BOARD = OUT / "Current watch.html"
EVENTS = OUT / "Paper events.jsonl"


class Capture:
    def __init__(self, t):
        self.t = t

    def closed(self, key, f, z, label, why, stop, **kw):
        self.result = (int(z.iloc[-1]), float(stop[-1]), why)


def test_signal(key, tf, f, tick):
    if key.startswith("RASCHKE_S14") or key.startswith("RASCHKE_S15"):
        cap = Capture(tick)
        geometry(cap, f, tf, [int(key.split(".")[0][-2:])])
        return cap.result
    if key.startswith("GRIMES"):
        z, sl, why = grimes(f, tick)[int(key.split(".")[0][-2:])]
        return int(z.iloc[-1]), float(sl.iloc[-1]), why
    if key == "RASCHKE_S05":
        return (
            int(turn(f.close.diff(2)).iloc[-1]),
            None,
            "Two-session change reverses slope",
        )
    raise ValueError(key)


def brackets(f):
    mean = (f.high - f.low).tail(3).mean()
    return float(f.close.iloc[-1] + 0.55 * mean), float(f.close.iloc[-1] - 0.75 * mean)


def roc_threshold(c):
    return float(c.iloc[-2] + c.iloc[-1] - c.iloc[-3])


def shape_watch(f, key, fmt):
    if key.startswith("RASCHKE_S14"):
        for side in [1, -1]:
            x = f.low if side > 0 else -f.high
            pivots = np.flatnonzero((x.shift() < x.shift(2)) & (x.shift() < x)) - 1
            if len(pivots) < 2:
                continue
            i, j = pivots[-2:]
            k = len(f) - 1
            d = x.iloc[i] - x.iloc[j]
            move = x.iloc[j] - x.iloc[k]
            if (
                d > 0
                and 0.5 * d <= move <= 2 * d
                and 2 <= k - j <= 1.5 * (j - i)
                and 2 <= j - i <= 1.5 * (k - j)
                and x.iloc[k] < x.iloc[k - 1]
            ):
                level = fmt(side * x.iloc[k])
                return (
                    "WATCH",
                    f"Possible third {'low' if side > 0 else 'high'} at {level}. Next bar must finish with its {'low above' if side > 0 else 'high below'} {level}. A touch or break cancels this pivot.",
                )
        return (
            "WAIT",
            "Needs three descending swing lows or ascending swing highs with similar spacing. The bar after the third extreme must confirm the turn.",
        )
    if key.startswith("RASCHKE_S15"):
        return (
            "WAIT",
            "Needs four alternating pivots, then a sweep and a close back through the line joining pivots 1 and 3. An overshoot alone is insufficient.",
        )
    if key == "GRIMES_S01.D1":
        return (
            "WAIT",
            "Needs a confirmed swing breach, then a close back inside on that day or the next. A sustained breakout cancels the reversal.",
        )
    if key == "GRIMES_S05.M30":
        return (
            "WAIT",
            "Needs a momentum reversal, a small countertrend bar and a close beyond that bar. An unfinished candle cannot confirm it.",
        )
    threshold = roc_threshold(f.close)
    up = f.close.diff(2).diff().iloc[-1] <= 0
    return (
        "WATCH",
        f"The next D1 close must be {'above' if up else 'below'} {fmt(threshold)} to turn two-day momentum {'up' if up else 'down'}. Otherwise there is no reversal.",
    )


def analyse(s, tf, key, frame, quote, digits, tick, intraday=None):
    f = frame.iloc[:-1]
    current = frame.iloc[-1]
    fmt = lambda x: f"{x:.{digits}f}"
    result = dict(
        symbol=s,
        tf=tf,
        model=key,
        status="WAIT",
        price=fmt(quote),
        closed_bar=str(f.index[-1])[:16],
        time=str(frame.index[-1])[:16],
        side=0,
        lines=[],
        note="",
        bars=f.tail(38)[["open", "high", "low", "close"]].values.tolist(),
    )
    if key == "PARDO_S02":
        up, dn = brackets(f)
        result["lines"] = [up, dn]
        result["status"] = "WATCH"
        result["stop_distance"] = float(2 * atr(f).iloc[-1])
        result["note"] = (
            f"Today’s upper trigger is {fmt(up)} and lower trigger is {fmt(dn)}. First touch determines direction. The other trigger cancels. Reset next session."
        )
        if (
            intraday is None
            or intraday.empty
            or intraday.index[0].normalize() != frame.index[-1].normalize()
            or abs(intraday.open.iloc[0] - current.open) > tick
        ):
            result.update(
                status="DATA GAP",
                note="Cannot check today’s order of touches. No trigger issued.",
            )
            return result
        candidates = intraday[(intraday.high >= up) | (intraday.low <= dn)]
        if not candidates.empty:
            first = candidates.iloc[0]
            side = int(first.high >= up) - int(first.low <= dn)
            result.update(time=str(first.name)[:16], side=side)
            if not side:
                result.update(
                    status="AMBIGUOUS",
                    note="Both boundaries were touched in the same M15 interval. Skip.",
                )
                return result
            level = up if side > 0 else dn
            fill = max(first.open, level) if side > 0 else min(first.open, level)
            stop = fill - side * 2 * atr(f).iloc[-1]
            result.update(
                status="TOUCHED",
                ref_entry=float(fill),
                ref_stop=float(stop),
                note=f"{'Upper' if side > 0 else 'Lower'} level {fmt(level)} touched first in the {str(first.name)[11:16]} M15 interval. Opposite order canceled. Model stop at first touch {fmt(stop)}. No late entry. Reset next session.",
            )
        elif current.high >= up or current.low <= dn:
            result.update(
                status="DATA GAP",
                note="Daily and intraday bars disagree on a boundary. Suppressed.",
            )
        return result
    side, sl, why = test_signal(key, tf, f, tick)
    if not side:
        result["status"], result["note"] = shape_watch(f, key, fmt)
        return result
    p = float(current.open)
    if sl is None:
        sl = p - side * 2 * atr(f).iloc[-1]
    if (p - sl) * side <= 0 or not np.isfinite(sl):
        result.update(
            status="INVALID", note="The new bar opened beyond the reference stop. Skip."
        )
        return result
    rr = 1.0 if key in ("GRIMES_S01", "GRIMES_S10") else 2.0
    target = None if key == "RASCHKE_S05" else p + rr * (p - sl)
    stop_hit = current.low <= sl if side > 0 else current.high >= sl
    target_hit = (
        False
        if target is None
        else (current.high >= target if side > 0 else current.low <= target)
    )
    status = "EXPIRED" if stop_hit or target_hit else "MATCH"
    result.update(
        side=side,
        status=status,
        ref_entry=float(p),
        ref_stop=float(sl),
        lines=[sl] + ([target] if target is not None else []),
        note=f"Closed-bar {'bullish' if side > 0 else 'bearish'} pattern. Reference open {fmt(p)}, invalidation {fmt(sl)}. "
        + (
            f"Model target {fmt(target)}."
            if target is not None
            else "Exit on the opposite momentum turn."
        )
        + (
            " A level already traded. Skip."
            if status == "EXPIRED"
            else " Review only. The entry open has passed."
        ),
    )
    return result


def risk_gate(row, m, q):
    if row["status"] == "WATCH" and row.get("stop_distance"):
        plans = []
        for entry, sign in zip(row["lines"], [1, -1]):
            item = dict(
                status="TOUCHED",
                symbol=row["symbol"],
                ref_entry=entry,
                ref_stop=entry - sign * row["stop_distance"],
                note="",
            )
            risk_gate(item, m, q)
            plans.append(item)
        if any(p["status"] == "DATA GAP" for p in plans):
            row.update(
                status="DATA GAP", note="No reliable tick value for risk sizing."
            )
        elif all(p["status"] == "BLOCKED" for p in plans):
            row["status"] = "BLOCKED"
            row["note"] += (
                f" Both sides fail sizing. Minimum {m.volume_min:g} lot risks about ${plans[0]['min_risk']:.2f} at the upper level."
            )
        else:
            row["note"] += (
                " Estimated paper size at current spread, upper / lower in lots: "
                + " / ".join(
                    f"{item['paper_lots']:g}" if item["paper_lots"] else "blocked"
                    for item in plans
                )
                + ". Recheck on touch."
            )
        return
    if row["status"] not in ("MATCH", "TOUCHED"):
        return
    unit = m.trade_tick_value_loss / m.trade_tick_size if m.trade_tick_size else 0
    entry = row["ref_entry"]
    stop = row["ref_stop"]
    if not np.isfinite(unit) or unit <= 0 or q.ask < q.bid:
        row.update(status="DATA GAP", note="Missing tick value. No risk estimate.")
        return
    asset = UNIVERSE[row["symbol"]][1]
    fee = (
        10
        if asset in ("forex", "precious_metals")
        else 0.0004 * entry * unit
        if asset == "crypto"
        else 0
    )
    loss = (abs(entry - stop) + (q.ask - q.bid) + m.trade_tick_size) * unit + fee
    margin = entry * unit / CFG["leverage"][asset]
    lots = qty(
        5000,
        loss,
        margin,
        dict(
            volume_min=m.volume_min, volume_step=m.volume_step, volume_max=m.volume_max
        ),
    )
    row.update(paper_lots=lots, min_risk=loss * m.volume_min)
    if not lots:
        row["status"] = "BLOCKED"
        row["note"] += (
            f" Minimum {m.volume_min:g} lot risks about ${loss * m.volume_min:.2f} at the model entry. Fails the $10 risk or 20% margin check."
        )
    else:
        row["note"] += (
            f" Historical entry estimate at current spread: {lots:g} lots, ${loss * lots:.2f} planned risk. No late entry."
        )


def snapshot(mt):
    now = time.time()
    reference = mt.symbol_info_tick("EURUSD")
    if reference is None:
        raise RuntimeError("EURUSD broker clock unavailable")
    shift = round((reference.time - now) / 3600)
    if shift not in (2, 3) or abs(reference.time - now - shift * 3600) > 180:
        raise RuntimeError(
            "Broker clock stale or unsupported. Run during active market hours."
        )
    selected = pd.DataFrame(WATCHLIST["models"])
    rows = []
    for x in selected.itertuples():
        s = x.symbol
        tf = x.tf
        key = x.model
        try:
            q = mt.symbol_info_tick(s)
            m = mt.symbol_info(s)
            if (
                not q
                or not m
                or q.bid <= 0
                or abs(q.time - (time.time() + shift * 3600)) > 180
            ):
                raise ValueError("Stale quote or session closed")

            def load(label, n):
                for attempt in range(4):
                    raw = mt.copy_rates_from_pos(
                        s, getattr(mt, "TIMEFRAME_" + label), 0, n
                    )
                    length = {"D1": 86400, "M30": 1800, "H1": 3600, "M15": 900}[label]
                    if (
                        raw is not None
                        and len(raw) >= 100
                        and 0 <= q.time - int(raw[-1]["time"]) < length
                    ):
                        break
                    time.sleep(0.45)
                else:
                    raise ValueError("History is stale. Trigger suppressed.")
                if raw is None or len(raw) < 100:
                    raise ValueError("Bar history unavailable")
                a = pd.DataFrame(raw)
                a.index = pd.to_datetime(a.pop("time"), unit="s")
                if not a.index.is_unique or not a.index.is_monotonic_increasing:
                    raise ValueError("Invalid timestamps")
                return a

            frame = load(tf, 440)
            duration = {"D1": 86400, "M30": 1800, "H1": 3600}[tf]
            if not 0 <= q.time - frame.index[-1].value // 10**9 < duration:
                raise ValueError("Quote and bar clocks disagree")
            intraday = (
                load("M15", 160).loc[frame.index[-1] :] if key == "PARDO_S02" else None
            )
            row = analyse(
                s, tf, key, frame, q.bid, m.digits, m.trade_tick_size, intraday
            )
            risk_gate(row, m, q)
            row["quote_time"] = str(pd.Timestamp(q.time, unit="s"))[:19]
            rows.append(row)
        except (ValueError, IndexError, KeyError, TypeError) as exc:
            rows.append(
                dict(
                    symbol=s,
                    tf=tf,
                    model=key,
                    status="DATA GAP",
                    price="—",
                    note=str(exc),
                    bars=[],
                    lines=[],
                    side=0,
                )
            )
    return rows, shift


def chart(row):
    if not row["bars"]:
        return ""
    a = np.array(row["bars"])
    lo = min([a[:, 2].min()] + row["lines"])
    hi = max([a[:, 1].max()] + row["lines"])
    y = lambda val: 12 + 115 * (hi - val) / (hi - lo or 1)
    parts = [
        '<svg viewBox="0 0 400 142" aria-label="Completed candles"><rect width="400" height="142" fill="#0b1826"/>'
    ]
    for i, (o, h, l, c) in enumerate(a):
        x = i * 10 + 14
        color = "#46d7b5" if c >= o else "#f07a83"
        parts.append(
            f'<path d="M{x} {y(h)}V{y(l)}" stroke="{color}"/><rect x="{x - 3}" y="{min(y(c), y(o))}" width="6" height="{max(1, abs(y(c) - y(o)))}" fill="{color}"/>'
        )
    for v in row["lines"]:
        parts.append(
            f'<path d="M0 {y(v)}H400" stroke="#eaca81" stroke-dasharray="4 5"/>'
        )
    return "".join(parts) + "</svg>"


def save(rows, shift, loop):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    OUT.mkdir(exist_ok=True, parents=True)
    cards = []
    seen = set()
    if EVENTS.exists():
        for line in EVENTS.read_text(encoding="utf8").splitlines():
            if line.strip():
                seen.add(json.loads(line)["id"])
    new = 0
    for r in sorted(
        rows,
        key=lambda x: [
            "MATCH",
            "TOUCHED",
            "WATCH",
            "BLOCKED",
            "EXPIRED",
            "WAIT",
            "INVALID",
            "AMBIGUOUS",
            "DATA GAP",
        ].index(x["status"]),
    ):
        rule = WATCHLIST["references"][r["model"].split(".")[0]]
        name = rule["name"]
        side = {0: "", 1: " · bullish", -1: " · bearish"}[r["side"]]
        if r["status"] in ["MATCH", "TOUCHED"]:
            identity = "|".join([r["symbol"], r["model"], r["time"], str(r["side"])])
            if identity not in seen:
                with EVENTS.open("a", encoding="utf8") as f:
                    f.write(json.dumps(dict(id=identity, seen=stamp, **r)) + "\n")
                seen.add(identity)
                new += 1
                r["new_event"] = True
        parts = [
            f"<article><div><b>{r['symbol']} · {r['tf']}</b><em>{r['status']}{side}</em></div>",
            f"<h2>{escape(name)}</h2>",
            chart(r),
            f"<p>{escape(r['note'])}</p>",
        ]
        if r.get("quote_time"):
            parts.append(
                f"<small>Bid {r['price']} · {r['quote_time']} broker time<br>Last closed candle opened {r['closed_bar']}</small>"
            )
        parts.append(
            f"<details><summary>{escape(r['model'])} · book reference</summary>{escape(rule['citation'])}</details></article>"
        )
        cards.append("".join(parts))
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Alpha X · Paper watch</title>
    <style>body{background:#071320;color:#e8f0ff;font:15px/1.5 Segoe UI,Arial;margin:22px auto;max-width:1180px;padding:0 18px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:16px}article{border:1px solid #283a54;background:#102136;border-radius:13px;padding:18px}div{display:flex;justify-content:space-between}h1{margin-bottom:0;font-size:28px}h2{font-size:17px;min-height:40px}b,a{color:#52dfbf}em{color:#f7cd7c;font-style:normal;font-weight:600}small,summary{color:#a3bed9}summary{cursor:pointer}details{margin-top:10px;font-size:13px}svg{width:100%}p{min-height:44px}#stale{color:#ffa08f}</style>"""
    if loop:
        html += '<meta http-equiv="refresh" content="45">'
    evidence = (
        ' · <a href="Explorer.html">Historical evidence</a>'
        if (OUT / "Explorer.html").is_file()
        else ""
    )
    html += (
        f'<b>AZALYST &nbsp; / &nbsp; ALPHA X &nbsp; · &nbsp; MT5 PAPER WATCH</b><h1>Shortlisted patterns</h1><div id="age"></div><strong id="stale"></strong><p>FundingPips MT5 · Broker UTC+{shift} · {len(rows)} models on {len(set(x["symbol"] for x in rows))} instruments{evidence}<br>Watch means conditions are pending. Match means the last completed candle qualified. Touched marks a prior price crossing. Charts omit the forming bar. Blocked means the paper sizing check failed. No live positions checked.</p><main>'
        + "".join(cards)
        + "</main>"
    )
    html += f"""<script>const date=new Date('{stamp}');document.getElementById('age').textContent='Snapshot taken '+date.toLocaleString();function age(){{if(Date.now()-date>180000)document.getElementById('stale').textContent='STALE SNAPSHOT · Re-run the MT5 watch before interpreting these levels.'}}age();setInterval(age,5000);</script></html>"""
    tmp = BOARD.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf8")
    tmp.replace(BOARD)
    (OUT / "Current watch.json").write_text(
        json.dumps(dict(at=stamp, broker_offset=shift, rows=rows), allow_nan=False),
        encoding="utf8",
    )
    return new


def main():
    import MetaTrader5 as mt
    import psutil

    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    path = r"C:\Program Files\MetaTrader 5\terminal64.exe"
    first = True
    while True:
        if not any(
            (p.info["exe"] or "").casefold() == path.casefold()
            for p in psutil.process_iter(["exe"])
        ):
            raise SystemExit("Open your FundingPips MT5 terminal first.")
        if not mt.initialize(path=path, timeout=9000):
            raise SystemExit("MT5 unavailable")
        try:
            account = mt.account_info()
            if (
                not account
                or "FundingPips" not in account.server
                or account.currency != "USD"
                or not mt.terminal_info().connected
            ):
                raise SystemExit("FundingPips USD terminal is not connected.")
            rows, shift = snapshot(mt)
        finally:
            mt.shutdown()
        new = save(rows, shift, args.watch)
        if first and args.open:
            os.startfile(BOARD)
        if new and args.watch and not first:
            import winsound

            winsound.MessageBeep()
        if first or new:
            for r in rows:
                if first or r.get("new_event"):
                    print(r["symbol"], r["tf"], r["status"], r["note"], flush=True)
        if not args.watch:
            return
        first = False
        time.sleep(60)


if __name__ == "__main__":
    main()
