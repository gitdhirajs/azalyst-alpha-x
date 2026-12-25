"""Intraday experiments. Session-specific Brooks patterns use the S&P CFD only."""

import numpy as np
import pandas as pd

from .engine import agg, atr, both, cross, ema, first, grimes, hist, ma, pick
from .run import MAJORS, anti


def doubles(b, f):
    pip = b.pip
    step = 100 * pip

    def prev(x):
        return x.shift().reindex(b.idx, method="ffill").to_numpy()

    p = prev(f.close)
    m = prev(ma(f.close, 20))
    v = prev(atr(f))
    u = np.floor(p / step) * step - 5 * pip
    d = np.ceil(p / step) * step + 5 * pip
    z = ((p < m - 1.5 * v) & (b.l <= u)).astype(int) - (
        (p > m + 1.5 * v) & (b.h >= d)
    ).astype(int)
    fired_in_bucket = (
        pd.Series((z != 0).astype(int), index=b.idx)
        .groupby(b.idx.floor("10min"))
        .cumsum()
    )
    z[(z != 0) & (fired_in_bucket.to_numpy() > 1)] = 0
    px = pick(z, np.minimum(b.o, u), np.maximum(b.o, d))
    b.sim(
        "LIEN_S02.M10",
        z,
        "M10",
        "Prior close 1.5 ATR from SMA20, limit five pips beyond round 100, 20 pip stop, omit major US event days",
        price=px,
        distance=20 * pip,
        days=-1,
        block=True,
    )


def short(b):
    f = b.a
    t = b.t
    pip = b.pip
    c, h, l, o = f.close, f.high, f.low, f.open
    anti(b, f, "M5")
    if b.fx:
        doubles(b, agg(f, "10min"))
    if b.s in MAJORS:
        a = ema(c, 20)
        m = ma(c, 100)
        d = hist(c)
        flip = cross(d)
        top = np.maximum(a, m)
        bottom = np.minimum(a, m)

        def recent(ok, n):
            return ok.rolling(n).max() == 1

        buy = (
            (c > top + 15 * pip)
            & recent((c < bottom).shift(fill_value=False), 15)
            & recent(flip > 0, 5)
            & (d > 0)
        )
        sell = (
            (c < bottom - 15 * pip)
            & recent((c > top).shift(fill_value=False), 15)
            & recent(flip < 0, 5)
            & (d < 0)
        )
        z = first(both(buy, sell))
        b.closed(
            "LIEN_S12",
            f,
            z,
            "M5",
            "Opposite side of both averages in prior 15 bars, 15 pip clearance beyond both and histogram flip in five bars, signal extreme stop then EMA20 +/-15 pip trail",
            stop=pick(z, l - t, h + t),
            rr=0,
            trail=(
                (a.shift() - 15 * pip).to_numpy(),
                (a.shift() + 15 * pip).to_numpy(),
            ),
        )
    for n in [6]:
        z, sl, why = grimes(f, t)[n]
        b.closed(
            f"GRIMES_S{n:02d}.M5",
            f,
            z,
            "M5",
            why.replace("day", "bar"),
            stop=sl,
            days=-1,
        )
    # One-bar resting stop entries following a completed pattern, mirrored.
    opts = {}
    v = atr(f)
    e = ema(c, 20)
    clock = f.index.hour * 60 + f.index.minute
    us = (clock >= 990) & (clock < 1380)
    for sign in [1, -1]:
        H = h if sign > 0 else -l
        L = l if sign > 0 else -h
        C = sign * c
        O = sign * o
        M = sign * e

        def add(k, ok, why, stop=None, entry=None):
            if k not in opts:
                opts[k] = [[], why]
            trigger = (H + t if entry is None else entry).shift()
            hit = ok.shift(fill_value=False) & (H >= trigger)
            if k in [2, 4, 9, 10, 11, 12, 13]:
                hit &= us
            sl = (L - t if stop is None else stop).shift()
            opts[k][0].append(
                (
                    hit.to_numpy(),
                    np.maximum(O, trigger).to_numpy() * sign,
                    sl.to_numpy() * sign,
                )
            )

        trend = (C > M) & (M > M.shift(5))
        bull = (C > O) & (C > (H + L) / 2)
        pull = (L <= M) & (C >= M)
        high1 = (H > H.shift()) & (H.shift() <= H.shift(2))
        high2 = (
            (high1.shift(2) | high1.shift(3) | high1.shift(4)) & (H < H.shift()) & pull
        )
        add(
            1,
            trend & high2,
            "H2/L2 approximation, earlier attempt 2 to 4 bars back, return to EMA20 and next-bar stop entry",
        )
        add(
            3,
            bull
            & ((np.minimum(O, C) - L) >= (H - L) / 3)
            & (L < L.shift().rolling(8).min()),
            "Reversal body above midpoint, wick >=1/3 at eight-bar extreme",
        )
        add(
            5,
            bull
            & (M < M.shift(10))
            & (C > M)
            & (L <= M)
            & (C.shift().rolling(5).max() > M)
            & (C.shift(6) < M.shift(6)),
            "EMA20 break and retest as trend-line approximation, bullish reversal",
        )
        add(
            6,
            bull
            & (C.shift() < M.shift())
            & (M < M.shift(10))
            & ((O - C).shift() > 2 * v.shift(2))
            & (L >= L.shift())
            & (H <= H.shift()),
            "Exhaustion component, 10-bar EMA decline, oversized two ATR opposite body then inside reversal",
        )
        add(
            7,
            ((L.diff().shift() > 0).rolling(5).sum() == 5) & (L < L.shift()) & (C > M),
            "Five higher lows, first poke below prior low in uptrend",
        )
        floor = L.shift().rolling(30).min()
        ceiling = H.shift().rolling(30).max()
        add(
            8,
            (abs(M - M.shift(15)) < 0.5 * v)
            & (L < floor)
            & (C > floor)
            & bull
            & ((C < O).shift().rolling(2).sum() == 2),
            "Flat EMA20 over 15 bars, two-bar drop then reversal back through 30-bar floor",
        )
        add(
            14,
            bull
            & (L < floor)
            & ((floor - L) < 0.3 * v)
            & (M < M.shift(8))
            & (floor < floor.shift(8)),
            "Shrinking downside extension under 0.3 ATR at falling 30-bar low and reversal, channel geometry omitted",
        )
        if b.s != "SPX500":
            continue
        day = f.index.normalize()
        opening = O.where(clock == 990).groupby(day).ffill()
        top = H.where(us & (clock < 1025)).groupby(day).cummax().groupby(day).ffill()
        bottom = L.where(us & (clock < 1025)).groupby(day).cummin().groupby(day).ffill()
        adr = (
            (H.where(us).groupby(day).max() - L.where(us).groupby(day).min())
            .rolling(20)
            .mean()
            .shift()
            .reindex(day)
            .set_axis(f.index)
        )
        add(
            2,
            us & trend & high2 & (C - opening > 0.5 * adr),
            "US strong trend over half ADR20 and H2 pullback",
        )
        add(
            4,
            (clock >= 1020)
            & (clock < 1050)
            & (top - bottom < adr / 3)
            & (C < top)
            & (C > bottom),
            "Seven-bar US open range <1/3 ADR20, break during next half hour",
            bottom - t,
            top + t,
        )
        add(
            9,
            us
            & trend
            & pull
            & ((C - O).where(us).shift().rolling(9, min_periods=1).max() > 2 * v)
            & bull,
            "US spike over two ATR in last nine bars then EMA20 pullback",
        )
        add(
            10,
            (clock > 1025)
            & (clock < 1200)
            & ((top - bottom) / adr).between(1 / 3, 0.5)
            & (C > top)
            & (C.shift() > top)
            & bull
            & (C.shift(2) <= top),
            "US 1/3 to half ADR opening range break with follow-through",
        )
        prior = C.where(clock == 1375).ffill()
        add(
            11,
            (clock == 990) & (O > prior + v) & bull & (O - L < 0.2 * (H - L)),
            "US opening gap over ATR, first bar opens near low",
        )
        add(
            12,
            (clock >= 1170)
            & (clock < 1375)
            & (C.shift() < opening)
            & (C - O > 2 * v.shift())
            & (C > H.shift().rolling(10).max()),
            "Midday reversal from below US open, two ATR impulse through ten bars",
        )
        add(
            13,
            (clock >= 1230)
            & (clock < 1375)
            & (floor > opening)
            & (ceiling - floor < 0.3 * adr)
            & (L < floor)
            & (C > floor),
            "US afternoon rising day, false break of 30-bar range under 30% ADR20",
        )
    for k, (pair, why) in opts.items():
        (buy, up, low), (sell, dn, high) = pair
        z = buy.astype(int) - sell.astype(int)
        # End US cash-session patterns at the first 23:00 broker bar when present.
        timed = k in [2, 4, 9, 10, 11, 12, 13]
        release = (
            b.idx.searchsorted(b.idx.normalize() + pd.Timedelta(hours=23))
            if timed
            else None
        )
        b.sim(
            f"BROOKS_S{k:02d}",
            z,
            "M5",
            why,
            price=pick(z, up, dn),
            stop=pick(z, low, high),
            days=-1,
            release=release,
            ambiguous=np.flatnonzero(buy & sell),
        )
