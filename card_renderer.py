"""Compact chart and evidence card. No interactive backend or browser required."""

from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import pandas as pd
from indicators import ema

BG = "#09121e"
PANEL = "#101e2f"
TEXT = "#edf5ff"
SUB = "#92abc3"
GRID = "#26394c"
UP = "#44e0ba"
DN = "#ff7885"
GOLD = "#f6c56b"
SKY = "#77baff"


@lru_cache(None)
def font(size, bold):
    files = [
        "C:/Windows/Fonts/" + ("segoeuib" if bold else "segoeui") + ".ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
    ]
    return ImageFont.truetype(next(f for f in files if Path(f).exists()), size * 2)


def render_scanner_card(
    df,
    symbol,
    timeframe,
    data_source,
    sup,
    res,
    mtf_rows,
    signals,
    guard,
    equity,
    risk_pct,
    output_path,
    digits=5,
    flags=(),
    vol_pct=4,
    stage="Phase 1",
    plan="2-Step Standard Swing",
    market=None,
):
    extra = 215 if market else 0
    canvas = Image.new("RGB", (2800, 2320 + extra * 2), BG)
    d = ImageDraw.Draw(canvas)

    def write(x, y, v, size=20, color=TEXT, bold=False, anchor="lm", width=None):
        v = str(v)
        while (
            width and size > 12 and d.textlength(v, font=font(size, bold)) > width * 2
        ):
            size -= 1
        d.text((x * 2, y * 2), v, font=font(size, bold), fill=color, anchor=anchor)

    def rect(x, y, r, b, col=PANEL, radius=0):
        d.rounded_rectangle((x * 2, y * 2, r * 2, b * 2), radius * 2, fill=col)

    def line(x, y, r, b, c, w=1):
        d.line((x * 2, y * 2, r * 2, b * 2), fill=c, width=int(w * 2))

    if not isinstance(guard, dict):
        guard = dict(
            news=guard.news_status,
            spike=guard.spike_detected,
            dd="DD UNKNOWN",
            reason="Account not connected",
        )
    sig = signals[0] if signals else None
    fmt = lambda p: f"{p:.{digits}f}"
    state = "WATCH  /  " + sig.direction if sig else "NO NEW SETUP"
    if sig and guard.get("confirmed"):
        state = "CONFIRMED BUY" if sig.direction=="LONG" else "CONFIRMED SELL"
    tint = (UP if sig.direction == "LONG" else DN) if sig else SUB
    write(40, 35, "AZALYST   /   ALPHA X", 21, UP, True)
    write(1360, 35, data_source, 20, GOLD, True, "rm", 735)
    write(40, 90, symbol.replace("=X", "") + "   " + timeframe, 41, TEXT, True)
    write(480, 91, state, 24, tint, True)
    close_time = df.index[-1] + pd.Timedelta(minutes=15)
    write(
        1360,
        90,
        close_time.strftime("%d %b %Y    %H:%M UTC") + "   /   CLOSE",
        20,
        SUB,
        False,
        "rm",
    )
    rect(32, 135, 1368, 601, PANEL, 15)
    write(58, 165, "PRICE ACTION", 18, SUB, True)
    write(272, 165, "EMA 20", 18, SKY, True)
    write(414, 165, "Support", 18, UP, True)
    write(541, 165, "Resistance", 18, DN, True)
    write(1341, 165, "LAST    " + fmt(df.Close.iloc[-1]), 22, TEXT, True, "rm")
    bars = df.tail(70)
    ma = ema(df.Close, 20).tail(len(bars))
    levels = (
        [("SL", sig.stop_loss, DN), ("REF", sig.entry, TEXT), ("TP", sig.target, UP)]
        if sig
        else [("LAST", df.Close.iloc[-1], TEXT)]
    )
    values = [bars.Low.min(), bars.High.max(), ma.min(), ma.max()] + [
        v for _, v, _ in levels
    ]
    lo, hi = min(values), max(values)
    pad = max((hi - lo) * 0.085, 1e-7)
    lo -= pad
    hi += pad
    y = lambda v: round(549 - (v - lo) * 349 / (hi - lo))
    x = lambda i: round(66 + i * 1079 / max(1, len(bars) - 1))
    for zone, col in [(sup, "#133b3a"), (res, "#402738")]:
        if zone and zone.high >= lo and zone.low <= hi:
            rect(55, max(200, y(zone.high)), 1165, min(549, y(zone.low)), col)
    for v in np.linspace(lo, hi, 6):
        line(55, y(v), 1165, y(v), GRID)
        if min(abs(y(v) - y(a)) for _, a, _ in levels) > 26:
            write(1341, y(v), fmt(v), 16, SUB, False, "rm")
    for i in range(0, len(bars), 13):
        line(x(i), 200, x(i), 549, GRID)
        write(x(i), 573, bars.index[i].strftime("%H:%M"), 16, SUB, False, "mm")
    for i, row in enumerate(bars.itertuples()):
        col = UP if row.Close >= row.Open else DN
        top, bot = sorted((y(row.Close), y(row.Open)))
        line(x(i), y(row.High), x(i), y(row.Low), col, 1.4)
        rect(x(i) - 4, top, x(i) + 4, max(bot, top + 1), col)
        if i:
            line(x(i - 1), y(ma.iloc[i - 1]), x(i), y(ma.iloc[i]), SKY, 1.7)
    tags = []
    for label, price, col in sorted(levels, key=lambda z: -z[1]):
        yy = y(price)
        for xx in range(55, 1165, 15):
            line(xx, yy, xx + 8, yy, col)
        tags.append([max(yy, tags[-1][0] + 32 if tags else 205), yy, label, price, col])
    for i in reversed(range(len(tags))):
        tags[i][0] = min(tags[i][0], 544 if i == len(tags) - 1 else tags[i + 1][0] - 32)
    for pos, yy, label, price, col in tags:
        line(1165, yy, 1180, pos, col)
        rect(1180, pos - 14, 1347, pos + 14, col, 5)
        write(1264, pos, label + "  " + fmt(price), 17, BG, True, "mm", 158)
    if market:
        rect(32, 616, 1368, 816, PANEL, 15)
        write(58, 650, "M15   /   MARKET STAGE", 17, UP, True)
        write(314, 649, market["stage"], 25, TEXT, True, width=735)
        write(1341, 650, "CONTEXT ONLY", 16, GOLD, True, "rm")
        write(58, 691, market["evidence"], 20, SUB, width=1270)
        line(58, 714, 1341, 714, GRID)
        for j, item in enumerate(market["scenarios"][:2]):
            y0 = 743 + 42 * j
            write(58, y0, item["label"].split(" · ")[-1], 19, TEXT, True, width=190)
            write(261, y0, item["source"], 16, SKY, width=185)
            write(461, y0, item["condition"], 18, TEXT, width=701)
            veto = item["filter"] == "Impulse veto"
            write(1341, y0, item["filter"], 17, DN if veto else GOLD, True, "rm", 162)
        if not market["scenarios"]:
            write(58, 755, "No matching pattern on this close. Daily filters are evaluated separately.", 20, SUB)
    rect(32, 616 + extra, 1368, 832 + extra, PANEL, 15)
    for n, (k, v) in enumerate(
        zip(
            ("TIMEFRAME", "SUPPORT", "RESISTANCE", "IMPULSE", "TREND"),
            (58, 297, 635, 982, 1190),
        )
    ):
        write(v, 646 + extra, k, 17, SUB, True)
    for j, row in enumerate(mtf_rows[:4]):
        yy = 687 + extra + j * 38
        for k, x0, span in zip(
            ("tf", "sup", "res", "impulse", "trend"),
            (58, 297, 635, 982, 1190),
            (212, 310, 310, 180, 150),
        ):
            val = row[k]
            color = {"UP": UP, "DOWN": DN, "GREEN": UP, "RED": DN, "BLUE": SKY}.get(
                val, TEXT
            )
            write(x0, yy, val, 21, color, k in ["tf", "impulse"], width=span)
    rect(32, 847 + extra, 1368, 1007 + extra, PANEL, 15)
    write(
        57, 878 + extra, f"{plan}   /   {stage}   /   ${equity:,.0f}", 21, TEXT, True, width=650
    )
    news = {"CLEAR": "NO EVENT IN WINDOW", "LOCKED": "NEWS LOCK"}.get(
        guard["news"], "CHECK NEWS"
    )
    write(
        1329,
        878 + extra,
        guard["dd"] + "    /    " + news + ("    /    SPIKE" if guard["spike"] else ""),
        19,
        DN if guard["news"] == "LOCKED" or guard["spike"] else GOLD,
        True,
        "rm",
        605,
    )

    def lots(k):
        return (
            "—"
            if guard.get(k) is None
            else f"{guard[k]:.3f}".rstrip("0").rstrip(".") + " lots"
        )

    rr = abs(sig.target - sig.entry) / abs(sig.entry - sig.stop_loss) if sig else None
    for xpos, label, v in [
        (58, "REFERENCE R:R", f"1 : {rr:.1f}" if rr else "—"),
        (314, f"THARP  /  {risk_pct:g}%", lots("tharp")),
        (595, f"CARVER  /  {vol_pct:g}% VOL", lots("carver")),
        (894, "MINIMUM ONLY", lots("lot")),
        (1152, "EST. LOSS", f"${guard['risk']:.2f}" if guard.get("risk") else "—"),
    ]:
        write(xpos, 928 + extra, label, 16, SUB, True)
        write(xpos, 971 + extra, v, 25, TEXT, True)
    info = [
        "Grimes • " + sig.label if sig else "No confirmed entry",
        "Elder • " + ("No veto" if guard.get("permitted") else "Check impulse"),
    ]
    info += [
        {
            "ELDER_CH41_R02": "M15 • Narrow band",
            "RASCHKE_CH19_R01": "D1 • ID/NR4",
            "RASCHKE_CH20_R01": "D1 • HV squeeze",
        }[f]
        for f in flags
    ]
    write(40, 1043 + extra, "     /     ".join(info), 20, SKY, True, width=825)
    write(1358, 1043 + extra, guard["reason"], 19, GOLD, True, "rm", 477)
    write(
        40,
        1087 + extra,
        "Grimes pp. 15–18, 150–153    •    Elder pp. 162–166    •    Tharp pp. 292–296    •    Carver positionsizing.py L163–203, 479–495",
        17,
        SUB,
        width=1315,
    )
    note = "Manual review only   /   Local overlay uses 0.10 ATR beyond the sweep and 2R before costs."
    if any(f.startswith("RASCHKE") for f in flags):
        note += "   Raschke & Connors pp. 109–110, 115."
    if "ELDER_CH41_R02" in flags:
        note += "   Elder p. 172."
    write(40, 1124 + extra, note, 17, SUB, width=1315)
    result = Path(output_path)
    result.parent.mkdir(exist_ok=True, parents=True)
    canvas.resize((1400, 1160 + extra), Image.Resampling.LANCZOS).save(result)
    return result
