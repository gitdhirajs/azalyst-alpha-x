"""Rebuild independent native timeframe replays from local exports."""

import json
import os
import sys

import numpy as np
import pandas as pd

from indicators import tharp_kama

from .engine import (
    DAY,
    DB,
    UNIVERSE,
    Study,
    agg,
    atr,
    both,
    completed,
    cross,
    dm,
    ema,
    first,
    getraw,
    grimes,
    hist,
    imp,
    ma,
    pick,
    rsi,
    turn,
)


def directional(b, d):
    c = d.close
    h = d.high
    l = d.low
    v = atr(d)
    r = h - l
    t = b.t

    def prev(x):
        return x.shift().to_numpy(dtype=float)[b.di]

    H, L, C, V = map(prev, (h, l, c, v))

    def flip(key, z, why, kind="adapted", ex=None, **kw):
        b.closed(
            key, d, z, "D1", why, rr=0, exit=z if ex is None else ex, grade=kind, **kw
        )

    for i, (z, sl, why) in grimes(d, t).items():
        if i == 3:
            continue
        b.closed(
            f"GRIMES_S{i:02d}.D1", d, z, "D1", why, stop=sl, rr=1 if i in [1, 10] else 2
        )
    w = agg(b.a, "W-MON")
    wc = w.close
    prior = completed(hist(wc).diff(), d.index, "7D")
    st = 100 * (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min())
    b.orders(
        "ELDER_S01",
        np.where(prev((prior > 0) & (st < 30)) == 1, H + t, np.nan),
        np.where(prev((prior < 0) & (st > 70)) == 1, L - t, np.nan),
        "W1+D1",
        "Completed weekly histogram slope, raw 14 stochastic 30/70, prior extreme entry and opposite stop",
        L - t,
        H + t,
        grade="proxy",
    )
    for f, ht, name, delta in [
        (d, w, "W1+D1", "7D"),
        (agg(b.a, "1h"), agg(b.a, "4h"), "H4+H1", "4h"),
        (agg(b.a, "4h"), d, "D1+H4", "1D"),
    ]:
        top = completed(imp(ht.close), f.index, delta)
        low = imp(f.close)
        state = low.where(top == low, 0)
        b.closed(
            "ELDER_S02." + name,
            f,
            first(state),
            name,
            "Both impulse colors agree, exit on loss of either color",
            rr=0,
            exit=-state.where(state != 0, np.nan)
            .ffill()
            .shift()
            .where(state == 0, 0)
            .fillna(0)
            + state,
        )
        u = completed(ema(ht.close, 20).diff(), f.index, delta)
        z, sl, _ = grimes(f, t)[3]
        b.closed(
            "GRIMES_S03." + name,
            f,
            z.where(z * u > 0, 0),
            name,
            "Prior higher EMA20 slope, lower EMA trend, compressed two-bar shelf within .15 ATR and close through, opposite shelf stop",
            stop=sl,
        )
    mid = ema(c, 22)
    band = ((c - mid) / mid).abs().rolling(100).quantile(0.95).shift() * mid
    flip(
        "ELDER_S03",
        first(both(c < mid - band, c > mid + band)),
        "EMA22 envelope fitted to 95% of prior 100 closes, mean exit",
        "proxy",
        np.sign(mid - c),
    )
    force = ema(c.diff() * d.tick_volume, 2)
    slope = ema(c, 13).diff()
    flip(
        "ELDER_S05",
        first(both((slope > 0) & (force < 0), (slope < 0) & (force > 0))),
        "EMA13 trend and opposite EMA2 force using broker tick volume, exit on slope reversal",
        "proxy",
        np.sign(slope),
    )
    tail = both(
        (l < l.shift().rolling(20).min())
        & (np.minimum(d.open, c) - l > r * 0.5)
        & (r > 2 * r.shift()),
        (h > h.shift().rolling(20).max())
        & (h - np.maximum(d.open, c) > r * 0.5)
        & (r > 2 * r.shift()),
    )
    b.closed(
        "ELDER_S06",
        d,
        tail,
        "D1",
        "20-day extreme with wick over half the range and twice prior range, midpoint stop",
        stop=(h + l) / 2,
    )
    for k, n in [(40, 13), (55, 21), (100, 21)]:
        low = prev(l.rolling(n).min())
        high = prev(h.rolling(n).max())
        b.orders(
            f"THARP_S03.{k}",
            prev(h.rolling(k).max()) + t,
            prev(l.rolling(k).min()) - t,
            "D1",
            f"{k}-day break and {n}-session opposite channel ratchet",
            low,
            high,
            rr=0,
            trail=(low, high),
        )
    a5 = prev(atr(d, 5))
    b.orders(
        "THARP_S04",
        C + 0.7 * a5,
        C - 0.7 * a5,
        "D1",
        "System 3, prior close +/- 0.7 ATR5, 0.4 ATR5 stop and 0.6 ATR5 target",
        distance=0.4 * a5,
        rr=1.5,
    )
    p, q, _ = dm(d, 18)
    event = prev(cross(p - q))
    b.orders(
        "THARP_S05",
        np.where(event > 0, H + t, np.nan),
        np.where(event < 0, L - t, np.nan),
        "D1",
        "DI18 cross then one-day break of prior bar, 3 ATR10 risk",
        distance=3 * prev(atr(d, 10)),
    )
    x, y, z = ma(c, 4), ma(c, 9), ma(c, 18)
    flip(
        "THARP_S06",
        first(both((x > z) & (y > z), (x < z) & (y < z))),
        "SMA4 and SMA9 vs SMA18, exit on opposite 4/9 ordering",
        ex=np.sign(x - y),
    )
    k = tharp_kama(c)
    f = 0.1 * k.diff().rolling(20).std()
    flip(
        "THARP_S07",
        first(both(k.diff() > f, k.diff() < -f)),
        "KAMA10/2/30 change vs 0.1 times 20-change sample deviation",
        "proxy",
    )
    low = l.shift().rolling(20).min()
    high = h.shift().rolling(20).max()
    z = both((l < low) & (c > low), (h > high) & (c < high))
    b.closed(
        "THARP_S09",
        d,
        z,
        "D1",
        "Failed 20-day break, extreme stop, trailing 3 ATR10",
        stop=pick(z, l - t, h + t),
        rr=0,
        trail=(C - 3 * prev(atr(d, 10)), C + 3 * prev(atr(d, 10))),
    )
    z = np.random.default_rng(714 + list(UNIVERSE).index(b.s)).choice([-1, 1], len(c))
    tr = 3 * ema(np.maximum(h, c.shift()) - np.minimum(l, c.shift()), 10)
    b.closed(
        "THARP_S02",
        d,
        z,
        "D1",
        "Seeded random direction, 3 EMA10 true range trailing stop",
        distance=tr,
        rr=0,
        grade="control",
        trail=(C - prev(tr), C + prev(tr)),
    )
    for k, x, y, span in [("02", 0.55, 0.75, 3), ("03", 1.25, 1.45, 1)]:
        rng = prev(ma(r, span))
        b.orders(
            "PARDO_S" + k,
            C + x * rng,
            C - y * rng,
            "D1",
            f"Prior close +{x}/-{y} x {span}-session mean range, opposite level or 2 ATR14",
            distance=2 * V,
            rr=0,
            reverse=True,
            grade="transfer",
        )
    m = ma(c, 10) - ma(c, 30)
    flip(
        "PARDO_S04",
        both((m > 0) & (m.shift() < 0), (m < 0) & (m.shift() > 0)),
        "Strict 10/30 SMA crossover",
        "transfer",
    )
    ew = (ema(c, 16) - ema(c, 64)) / c.diff().ewm(span=32).std()
    mx = c.rolling(40).max()
    mn = c.rolling(40).min()
    for k, x, name in [
        ("01", ew, "EWMAC16/64 divided by EWM32 change volatility"),
        (
            "02",
            ema((c - (mx + mn) / 2) / (mx - mn), 10),
            "40-day midpoint range position EMA10",
        ),
        ("03", ew.diff(16), "16-day change in scaled EWMAC16/64"),
    ]:
        flip(
            "CARVER_S" + k,
            cross(x),
            name + " zero cross, signal component only",
            "proxy",
        )
    if b.s != "SPX500":
        return
    flip("ARONSON_S01", cross(c - ma(c, 50)), "S&P CFD versus 50-day SMA", "benchmark")

    def states(z):
        return first(z.replace(0, np.nan).ffill().fillna(0))

    for n in (3, 5, 8, 12, 18, 27, 41, 61, 91, 137, 205):
        z = states(both(c > c.shift().rolling(n).max(), c < c.shift().rolling(n).min()))
        for sign, label in [(1, "TT"), (-1, "TI")]:
            flip(
                f"ARONSON_S02.{label}{n}",
                sign * z,
                f"{n} close breakout, polarity {sign}",
                "benchmark",
            )
    for window in (15, 30, 60):
        x = (c * 4 + c.shift() * 3 + c.shift(2) * 2 + c.shift(3)) / 10
        top = x.rolling(window).max()
        bot = x.rolling(window).min()
        val = 100 * (x - bot) / (top - bot).replace(0, np.nan)
        for offset in (10, 20):
            y = val.shift()
            u = 50 + offset
            lower = 50 - offset
            events = [
                (y >= lower) & (val < lower),
                (y <= lower) & (val > lower),
                (y <= u) & (val > u),
                (y >= u) & (val < u),
            ]
            single = sum(m.astype(int) for m in events) == 1
            for i, (a0, b0) in enumerate(
                [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            ):
                for flag in (0, 1):
                    z = states(
                        both(events[a0] & single, events[b0] & single) * (1 - 2 * flag)
                    )
                    flip(
                        f"ARONSON_S03.E{i + 1 + 6 * flag}.{window}.{offset}",
                        z,
                        f"LMA4 normalized close {window}, offset {offset}, crossings {a0}/{b0}, inverse {flag}",
                        "benchmark",
                    )
    r = rsi(c, 2)
    bull = c > ma(c, 200)
    for code, cond, ex, why in [
        ("03", r < 5, c > ma(c, 5), "RSI2 below 5, SMA5 exit"),
        ("04.35", r.rolling(2).sum() < 35, r > 65, "2 RSI2 sum below 35"),
        ("04.50", r.rolling(2).sum() < 50, r > 65, "2 RSI2 sum below 50"),
        ("04.40", r.rolling(2).sum() < 40, r > 65, "2 RSI2 sum below 40"),
        (
            "05",
            c == c.rolling(7).min(),
            c == c.rolling(7).max(),
            "7 close low, 7 close high exit",
        ),
        ("10.A", r.rolling(3).sum() < 45, r > 65, "3 RSI2 sum below 45"),
        ("10.B", rsi(c, 3).rolling(2).sum() < 45, r > 65, "2 RSI3 sum below 45"),
    ]:
        flip(
            "CONNORS_S" + code,
            (bull & cond).astype(int),
            "Above SMA200, " + why + (", exit RSI2 >65" if "sum" in why else ""),
            "transfer",
            -ex.astype(int),
        )
    flip(
        "CONNORS_S11",
        -((c < ma(c, 200)) & (c.diff().gt(0).rolling(4).sum() == 4)).astype(int),
        "Below SMA200 after four up closes, SMA5 exit",
        "transfer",
        (c < ma(c, 5)).astype(int),
    )
    b.closed(
        "CONNORS_S06",
        d,
        (
            bull
            & (c.diff() < 0)
            & (((d.index.day >= 24) & (d.index.day <= 30)) | (d.index.day == 1))
        ).astype(int),
        "D1",
        "Calendar bias component above SMA200 on down close, days 24 to 30 or 1",
        days=5,
        rr=0,
        grade="proxy",
    )


MAJORS = {"EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDJPY", "USDCAD", "USDCHF"}
STREAK = {"EURUSD", "GBPUSD", "USDJPY", "EURJPY", "GBPJPY", "CHFJPY", "GBPCHF"}


def anti(b, f, tf):
    c, h, l = f.close, f.high, f.low
    k = ma(
        100 * (c - l.rolling(7).min()) / (h.rolling(7).max() - l.rolling(7).min()), 4
    )
    z = turn(k)
    b.closed(
        "RASCHKE_S06." + tf,
        f,
        z * ((z * ma(k, 10).diff() > 0) & (z * k.diff().shift(2) < 0)),
        tf,
        "7/4/10 stochastic hook after two opposing bars, four sessions or intraday close",
        days=4 if tf == "D1" else -1,
    )


def intraday(b, d):
    a = b.a
    t = b.t
    ix = b.idx
    di = b.di
    order = b.orders
    c, l, h = d.close, d.low, d.high
    r = h - l

    def prev(x):
        return x.shift().to_numpy(dtype=float)[di]

    def seen(x):
        return (
            pd.Series(x, index=ix)
            .groupby(di)
            .cummax()
            .groupby(di)
            .shift(fill_value=False)
            .to_numpy()
        )

    def filt(x):
        return prev(x) == 1

    def when(ok, x):
        return np.where(ok, x, np.nan)

    def span(x):
        return x.groupby(di).cummax().groupby(di).ffill().to_numpy()

    H, L, C = prev(h), prev(l), prev(c)
    O = d.open.to_numpy()[di]
    lo = -span(-a.low.groupby(di).shift())
    hi = span(a.high.groupby(di).shift())

    def ras(k, u, v, why, left=lo - t, right=hi + t, days=2):
        order(
            f"RASCHKE_S{k:02d}",
            u,
            v,
            "D1+intraday",
            why,
            left,
            right,
            days=days,
            grade="proxy",
        )

    F = prev(l.rolling(20).min())
    T = prev(h.rolling(20).max())
    ras(
        1,
        when((prev(l.rolling(3).min()) > F) & seen(b.l < F), F + 5 * t),
        when((prev(h.rolling(3).max()) < T) & seen(b.h > T), T - 5 * t),
        "Turtle Soup, 20-day extreme at least four days ago, reclaim by five ticks on a later M15 bar",
    )
    f = l.shift().rolling(20).min()
    g = h.shift().rolling(20).max()
    ras(
        2,
        when(filt((l < f) & (c <= f) & (l.shift().rolling(2).min() > f)), prev(f)),
        when(filt((h > g) & (c >= g) & (h.shift().rolling(2).max() < g)), prev(g)),
        "Plus One next session reclaim",
        np.fmin(lo, L) - t,
        np.fmax(hi, H) + t,
    )
    pos = (c - l) / r
    op = (d.open - l) / r
    ras(
        3,
        when(filt((pos <= 0.2) & (op >= 0.8)) & seen(b.l <= L - 5 * t), L),
        when(filt((pos >= 0.8) & (op <= 0.2)) & seen(b.h >= H + 5 * t), H),
        "80/20, five tick sweep then later return, broker session",
        days=-1,
    )
    early = b.ts < b.ts[b.first][di] + 3600
    pin = prev(rsi(c.diff(), 3))
    top = span(a.high.where(early))
    bottom = -span(-a.low.where(early))
    ras(
        4,
        when(~early & (pin < 30), top + t),
        when(~early & (pin > 70), bottom - t),
        "RSI3 of changes below 30 or above 70, first hour break",
        bottom - t,
        top + t,
    )
    z = turn(c.diff(2))
    b.closed(
        "RASCHKE_S05",
        d,
        z,
        "D1",
        "Two-period change slope reversal, opposite exit",
        exit=z,
        rr=0,
    )
    anti(b, d, "D1")
    hour = agg(a, "1h")
    for frame, label in [(hour, "H1"), (d, "D1")]:
        p, q, ad = dm(frame, 14)
        e = ema(frame.close, 20)
        trend = (ad > 30) & (ad.diff() > 0)
        ok = (trend & (p > q)).shift().eq(True) & (frame.low <= e) & (frame.close >= e)
        sell = (
            (trend & (p < q)).shift().eq(True) & (frame.high >= e) & (frame.close <= e)
        )

        def back(x):
            return x.shift().reindex(ix, method="ffill").to_numpy()

        order(
            "RASCHKE_S07." + label,
            back(frame.high.where(ok)) + t,
            back(frame.low.where(sell)) - t,
            label,
            "Rising ADX14 >30, EMA20 touch, break on next bar. First per session",
            back(frame.low) - t,
            back(frame.high) + t,
            grade="proxy",
        )
    p, q, _ = dm(d, 28)
    ad = dm(d, 12)[2]
    long = filt((ad > 30) & (p > q))
    short = filt((ad > 30) & (p < q))
    ras(
        8,
        when((O < L) & long, L),
        when((O > H) & short, H),
        "ADX12 >30, DI28 gap and return",
        days=-1,
    )
    ras(
        9,
        when((O < C) & (O >= L) & long, C + t),
        when((O > C) & (O <= H) & short, C - t),
        "ADX12 >30, DI28 non-gap opening weakness, reclaim prior close",
        days=-1,
    )
    buy = h.where(h < l.shift())
    sell = l.where(l > h.shift())
    u = buy.copy()
    v = sell.copy()
    for k in (1, 2):
        u = u.fillna(buy.shift(k).where(h.rolling(k).max() <= buy.shift(k)))
        v = v.fillna(sell.shift(k).where(l.rolling(k).min() >= sell.shift(k)))
    ras(
        11,
        prev(u) + t,
        prev(v) - t,
        "Unfilled gap, first break in three days",
        L - t,
        H + t,
    )
    inside = (l > l.shift()) & (h < h.shift())
    nr = r < r.shift().rolling(3).min()
    ret = np.log(c).diff()
    hv = (ret.rolling(6).std() < 0.5 * ret.rolling(100).std()) & (inside | nr)
    for k, cond, why in [
        (18, inside & nr, "ID/NR4"),
        (19, hv, "HV6 < half HV100 plus inside or NR4"),
    ]:
        order(
            f"RASCHKE_S{k}",
            when(filt(cond), H + t),
            when(filt(cond), L - t),
            "D1",
            why + ", one tick break, opposite stop",
            L - t,
            H + t,
            days=4,
        )
    if b.s in ["XAUUSD", "SPX500"]:
        fr, tf = (agg(a, "30min"), "M30") if b.s == "XAUUSD" else (a, "M15")
        v = atr(fr)
        top = fr.high.shift().rolling(4).max()
        bottom = fr.low.shift().rolling(4).min()
        spike = (fr.close - fr.open).shift(5)
        ledge = (top - bottom) < v
        z = both(
            ledge & (spike < -2 * v.shift(6)) & (fr.close > top),
            ledge & (spike > 2 * v.shift(6)) & (fr.close < bottom),
        )
        b.closed(
            "RASCHKE_S12." + tf,
            fr,
            z,
            tf,
            "Spike body >2 ATR, four bar shelf <1 ATR, opposite close break, shelf stop",
            stop=pick(z, bottom - t, top + t),
            days=-1,
        )
    for fr, tf, keys in [(a, "M15", [1, 9, 10]), (agg(a, "30min"), "M30", [5])]:
        opts = grimes(fr, t)
        for i in keys:
            z, sl, why = opts[i]
            b.closed(
                f"GRIMES_S{i:02d}." + tf,
                fr,
                z,
                tf,
                why.replace("day", "bar"),
                stop=sl,
                rr=1 if i in [1, 10] else 2,
                days=-1,
            )
    if not b.fx:
        return
    pip = b.pip
    if b.s == "GBPUSD":
        win = ix.hour == 8
        later = ix.hour >= 9
        top = span(a.high.where(win))
        bottom = -span(-a.low.where(win))
        order(
            "LIEN_S03",
            when(seen(later & (b.l <= bottom - 25 * pip)), top + 10 * pip),
            when(seen(later & (b.h >= top + 25 * pip)), bottom - 10 * pip),
            "M15",
            "08 broker hour as 01 NY, 25 pip sweep then 10 pip opposite break, 20 pip stop",
            distance=20 * pip,
            days=-1,
        )
    two = filt(inside & inside.shift())
    top = prev(h.shift()) + 10 * pip
    bottom = prev(l.shift()) - 10 * pip
    order(
        "LIEN_S04",
        when(two, top),
        when(two, bottom),
        "D1",
        "Two inside days, first inside bar +/-10 pip bracket, opposite stop",
        bottom,
        top,
    )
    for label, check in [
        ("D1", prev(dm(d, 14)[2])),
        ("H1", dm(hour, 14)[2].shift().reindex(ix, method="ffill").to_numpy()),
    ]:
        arm = ix.floor("h")

        def later(x):
            return (
                pd.Series(x, index=ix)
                .groupby(arm)
                .max()
                .groupby(arm.unique().normalize())
                .cummax()
                .groupby(arm.unique().normalize())
                .shift(fill_value=False)
                .reindex(arm)
                .to_numpy()
            )

        order(
            "LIEN_S05." + label,
            when((check < 35) & later(b.l <= L - 15 * pip), H + 15 * pip),
            when((check < 35) & later(b.h >= H + 15 * pip), L - 15 * pip),
            label + " ADX + H1",
            "ADX14 <35, prior day sweep then opposite break 15 pips in later hour, 30 pip stop",
            distance=30 * pip,
            days=-1,
        )
    if b.s in MAJORS:

        def shake(high, low):
            extreme = (
                high.where(high > high.shift().rolling(20).max()).shift().ffill(limit=2)
            )
            rev = extreme.where(low < low.shift().rolling(2).min())
            return prev(rev.ffill(limit=2)) + 9 * pip, prev(
                low.where(rev.notna()).ffill(limit=2)
            ) - pip

        up, sl = shake(h, l)
        down, sh = shake(-l, -h)
        order(
            "LIEN_S06",
            up,
            -down,
            "D1",
            "20-day extreme, reverse within three days then recross within three +9 pips, reversal extreme stop",
            sl,
            -sh,
        )
    ad = dm(d, 14)[2]
    lines = [ma(c, k) for k in [10, 20, 50, 100, 200]]
    state = sum(np.sign(x - y) for x, y in zip(lines, lines[1:])) / 4
    z = state.where(
        (state.abs() == 1)
        & (state.shift(5) != state.shift(6))
        & (state.rolling(6).sum() == 6 * state)
        & (ad.diff().shift(5) > 0),
        0,
    )
    b.closed(
        "LIEN_S08",
        d,
        z,
        "D1",
        "Perfect order intact after five bars, ADX14 rising at formation, exit on loss of alignment",
        stop=pick(z, l.shift(5), h.shift(5)),
        exit=(
            state.where(state.abs() == 1, 0)
            - np.sign(state.shift()).where(state.abs() != 1, 0)
        ).fillna(0),
        rr=0,
    )
    if b.s in STREAK:
        n = 8 if b.s in ["GBPJPY", "CHFJPY", "GBPCHF"] else 7
        streak = np.sign(c - d.open).rolling(n).sum()
        b.closed(
            "LIEN_S13",
            d,
            both(streak == -n, streak == n),
            "D1",
            f"{n} same-color candles, fade at broker open, 30 pip stop",
            distance=30 * pip,
            days=1,
            grade="adapted",
        )
    roundlevel(b, a, "M15")


def roundlevel(b, f, tf):
    pip = b.pip
    step = 100 * pip
    p = f.close.shift()
    m = ma(f.close, 20).shift()
    v = atr(f).shift()
    u = np.floor(p / step) * step - 5 * pip
    d = np.ceil(p / step) * step + 5 * pip
    j = b.idx.get_indexer(f.index, method="backfill")
    z = np.zeros(b.n)
    px = np.full(b.n, np.nan)
    # Level stays active for one signal bar, fill only at limit or better.
    low = (p < m - 1.5 * v) & (f.low <= u)
    high = (p > m + 1.5 * v) & (f.high >= d)
    side = both(low, high)
    z[j] = side
    px[j] = pick(side, np.minimum(f.open, u), np.maximum(f.open, d))
    b.sim(
        "LIEN_S02." + tf,
        z,
        tf,
        "Prior close 1.5 ATR from SMA20, limit five pips beyond round 100, 20 pip stop. Omit CPI/NFP/FOMC days",
        price=px,
        distance=20 * pip,
        days=-1,
        block=True,
    )


def execute(s, base):
    a = getraw(s, base)
    if a is None:
        raise ValueError(s)
    b = Study(s, a, base)
    cols = ["open", "high", "low", "close"]
    if base == "M15":
        d = pd.read_parquet(DAY / (s + ".D1.pq"))
        d.index = d.index.normalize().as_unit("ns")
        v = agg(a, "1D")
        assert d.index.equals(v.index) and np.allclose(
            d[cols], v[cols], rtol=0, atol=1e-7
        ), s
        directional(b, d)
        intraday(b, d)
    else:
        ref = getraw(s, "M15").loc["2026":]
        v = agg(a, "15min").loc["2026":]
        assert ref.index.equals(v.index) and np.allclose(
            ref[cols], v[cols], rtol=0, atol=1e-7
        ), s
        from .short import short

        short(b)
    return b, len(v)


def main():
    DB.mkdir(parents=True, exist_ok=True)
    base = sys.argv[1]
    for sym in sys.argv[2:] or UNIVERSE:
        target = DB / f"{sym}.{base}.json"
        if target.exists() and os.getenv("RESUME"):
            continue
        b, n = execute(sym, base)
        data = dict(
            symbol=sym,
            base=base,
            verified=n,
            records=b.results,
            models=b.catalog,
            trades=b.trades,
        )
        target.with_suffix(".tmp").write_text(
            json.dumps(data, allow_nan=False, separators=(",", ":"))
        )
        target.with_suffix(".tmp").replace(target)
        print(sym, base, len(b.catalog), len(b.trades), flush=True)


if __name__ == "__main__":
    main()
