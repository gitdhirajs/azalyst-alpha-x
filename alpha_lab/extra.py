"""Additional technical pattern studies with explicit geometric assumptions."""

import json
import sys

import numpy as np
import pandas as pd

from .engine import (
    DAY,
    DB,
    UNIVERSE,
    Study,
    agg,
    atr,
    both,
    completed,
    ema,
    getraw,
    hist,
    ma,
    pick,
)


def elder(f):
    x = hist(f.close)
    states = []
    for side in (1, -1):
        val = x * side
        low = f.low if side == 1 else -f.high
        groups = (val > 0).cumsum()
        trough = val.where(val < 0).groupby(groups).cummin()
        floor = low.where(val < 0).groupby(groups).cummin()
        depth = trough.ffill().where(val > 0).ffill()
        prior = floor.ffill().where(val > 0).ffill()
        ok = (
            (val.diff() > 0)
            & (val.shift() == trough.shift())
            & (val.shift() < 0)
            & (val < 0)
            & (trough >= depth * 0.5)
            & (floor < prior)
        )
        ok &= ok.groupby(groups).cumsum() == 1
        states.append((ok, floor * side))
    z = both(states[0][0], states[1][0])
    return z, pick(z, states[0][1], states[1][1])


def geometry(b, f, label, numbers):
    for num in numbers:
        legs = []
        for s in [1, -1]:
            H = f.high if s > 0 else -f.low
            L = f.low if s > 0 else -f.high
            C = s * f.close
            if num == 13:
                lo = L.shift(2).rolling(5).min()
                hi = H.shift(2).rolling(5).max()
                ok = (
                    (hi - lo < 1.6 * atr(f).shift(2))
                    & (C.shift() < lo)
                    & (C > (lo + hi) / 2)
                )
                stop = np.minimum(L.shift(), L)
                why = "Five-bar ledge below 1.6 ATR, break then midpoint reclaim"
            elif num == 14:
                pivot = (L.shift() < L.shift(2)) & (L.shift() < L)
                j = np.flatnonzero(pivot)
                x = L.to_numpy()[j - 1]
                diff = np.diff(j)
                depth = -np.diff(x)
                valid = (
                    (diff[1:] >= 2)
                    & (diff[:-1] >= 2)
                    & (diff[1:] <= 1.5 * diff[:-1])
                    & (diff[:-1] <= 1.5 * diff[1:])
                    & (depth[1:] > 0)
                    & (depth[:-1] > 0)
                    & (depth[1:] <= 2 * depth[:-1])
                    & (depth[:-1] <= 2 * depth[1:])
                )
                ok = pd.Series(False, index=f.index)
                ok.iloc[j[2:][valid]] = True
                stop = L.shift()
                why = "Three descending confirmed troughs, spacing ratio <=1.5 and depth ratio <=2. One-bar confirmation"
            else:
                # At bar i only pivots strictly before i are confirmed.
                bottom = (L.shift() < L.shift(2)) & (L.shift() < L)
                top = (H.shift() > H.shift(2)) & (H.shift() > H)
                swing = both(bottom, top)
                piv = np.flatnonzero(swing)
                directions = swing.to_numpy()[piv]
                p = piv - 1
                ok = pd.Series(False, index=f.index)
                l = L.to_numpy()
                h = H.to_numpy()
                c = C.to_numpy()
                for i in (
                    np.flatnonzero(
                        (directions[3:] == -1)
                        & (directions[2:-1] == 1)
                        & (directions[1:-2] == -1)
                        & (directions[:-3] == 1)
                    )
                    + 3
                ):
                    a, q, r, u = p[i - 3 : i + 1]
                    if not (l[r] < l[a] < h[u] < h[q]):
                        continue
                    end = min(
                        len(f),
                        u + 1 + 2 * (u - r),
                        piv[i + 1] + 1 if i + 1 < len(piv) else len(f),
                    )
                    slope = (l[r] - l[a]) / (r - a)
                    for j in range(u + 1, end):
                        level = l[a] + slope * (j - a)
                        if l[j] <= level < c[j]:
                            ok.iloc[j] = True
                            break
                stop = L
                why = "Alternating four pivots, lower low and lower high above point one. Intrabar sweep and reclaim 1-3 ray before next pivot. Fixed 2R replaces dynamic EPA"
            legs.append((ok, s * (stop - b.t)))
        z = both(legs[0][0], legs[1][0])
        b.closed(
            f"RASCHKE_S{num}.{label}",
            f,
            z,
            label,
            why,
            stop=pick(z, legs[0][1], legs[1][1]),
            days=0 if label == "D1" else -1,
        )


def channel(b, f, tf):
    def back(x):
        return x.shift().reindex(b.idx, method="ffill").to_numpy()

    h = back(f.high.rolling(20).max())
    l = back(f.low.rolling(20).min())
    pip = 10 * b.pip
    ok = (h - l < 4 * back(atr(f))) & (h - l >= 2 * pip)
    upper = h + pip
    lower = l - pip
    # Target height converted to a multiple of the actual stop distance.
    buy = ok & (b.h >= upper)
    sell = ok & (b.l <= lower)
    # A channel is armed once. Do not keep buying the same D1 breakout on M15.
    group = np.cumsum(
        np.r_[True, (h[1:] != h[:-1]) | (l[1:] != l[:-1]) | (ok[1:] != ok[:-1])]
    )
    attempts = pd.Series(buy | sell).groupby(group).cumsum().to_numpy()
    z = (buy.astype(int) - sell.astype(int)) * (attempts == 1)
    px = pick(z, np.maximum(b.o, upper), np.minimum(b.o, lower))
    sl = pick(z, h - pip, l + pip)
    with np.errstate(invalid="ignore", divide="ignore"):
        rr = 2 * (h - l) / np.abs(px - sl)
    b.sim(
        "LIEN_S07." + tf,
        z,
        tf,
        "20-bar horizontal channel under four ATR and >=20 pips, offset and inside stop 10 pips, target twice height. One fill per unchanged channel",
        price=px,
        stop=sl,
        rr=rr,
        days=0 if tf == "D1" else -1,
        ambiguous=np.flatnonzero(buy & sell & (attempts == 1)),
    )


def more(b):
    a = b.a
    if b.base == "M5":
        geometry(b, a, "M5", [15])
        if b.fx:
            channel(b, a, "M5")
        return
    d = pd.read_parquet(DAY / (b.s + ".D1.pq"))
    d.index = d.index.normalize().as_unit("ns")
    h = agg(a, "1h")
    half = agg(a, "30min")
    c = d.close
    for f, label, numbers in [
        (d, "D1", [13, 14, 15]),
        (h, "H1", [14, 15]),
        (half, "M30", [14]),
    ]:
        geometry(b, f, label, numbers)
    for f, label in [(d, "D1"), (agg(a, "W-MON"), "W1")]:
        z, sl = elder(f)
        b.closed(
            "ELDER_S04." + label,
            f,
            z,
            label,
            "MACD histogram lobes divided by zero crossing, shallower by half, lower price, first upturn, mirrored for short",
            stop=sl - z * b.t,
        )
    hi = d.high.rolling(5).max()
    lo = d.low.rolling(5).min()
    ok = (hi - lo) <= 0.6 * (d.high.rolling(50).max() - d.low.rolling(50).min())

    def prev(x):
        return x.shift().to_numpy()[b.di]

    for rr in [10, 20]:
        b.orders(
            "THARP_S10." + str(rr),
            prev(hi.where(ok)) + b.t,
            prev(lo.where(ok)) - b.t,
            "D1",
            "5/50 range ratio <=0.6, five-day break, opposite stop, fresh attempt next session only",
            prev(lo) - b.t,
            prev(hi) + b.t,
            rr=rr,
            grade="proxy",
        )
    if not b.fx:
        return
    for f, tf in [(a, "M15"), (half, "M30"), (d, "D1")]:
        channel(b, f, tf)
    direction = both(
        (c > ma(c, 200)) & (ma(c, 20) > ma(c, 100)),
        (c < ma(c, 200)) & (ma(c, 20) < ma(c, 100)),
    )
    side = completed(direction, h.index, "1D")
    high = h.high.shift().rolling(48).max()
    low = h.low.shift().rolling(48).min()
    u = high - 0.76 * (high - low)
    v = low + 0.76 * (high - low)
    z = both(
        (side > 0) & (h.low < u) & (h.close > u) & (h.close > h.open),
        (side < 0) & (h.high > v) & (h.close < v) & (h.close < h.open),
    )
    b.closed(
        "LIEN_S01",
        h,
        z,
        "D1+H1",
        "D1 SMA200 and 20/100 alignment, 76% retracement of 48-hour range reclaimed, signal extreme stop",
        stop=pick(z, h.low - b.t, h.high + b.t),
    )
    if b.s == "USDJPY":
        dow = getraw("DJI30", "M15")
        start = dow.open[dow.index.strftime("%H:%M") == "16:30"]
        finish = dow.close[dow.index.strftime("%H:%M") == "19:15"]
        gain = (
            finish.set_axis(finish.index.normalize())
            / start.set_axis(start.index.normalize())
            - 1
        )
        avg = ma(h.close, 100)
        level = h.high.shift().rolling(4).max()
        z = (
            (h.index.hour >= 20)
            & (gain.reindex(h.index.normalize()).to_numpy() >= 0.0077)
            & (h.close.shift() <= avg.shift())
            & (h.close > avg)
            & (h.close > level)
        )
        b.closed(
            "LIEN_S23",
            h,
            z.astype(int),
            "H1",
            "DJI30 16:30 to 19:30 broker gain >=0.77%, USDJPY cross SMA100 and four-hour high. Long example only",
            stop=h.low - b.t,
            days=1,
        )
    if b.s == "EURUSD":
        z = both(
            (d.low < d.low.shift().rolling(30).min())
            & (d.low > d.low.shift().rolling(30).min() - 0.3 * atr(d))
            & (c > d.open)
            & (ema(c, 20).diff(8) < 0),
            (d.high > d.high.shift().rolling(30).max())
            & (d.high < d.high.shift().rolling(30).max() + 0.3 * atr(d))
            & (c < d.open)
            & (ema(c, 20).diff(8) > 0),
        )
        b.closed(
            "BROOKS_S14.D1",
            d,
            z,
            "D1",
            "EURUSD stairs component, reversal after extension under 0.3 ATR at a 30-session extreme against EMA20 slope",
            stop=pick(z, d.low - b.t, d.high + b.t),
        )


if __name__ == "__main__":
    for s in sys.argv[1:] or UNIVERSE:
        for base in ["M15", "M5"]:
            b = Study(s, getraw(s, base), base)
            more(b)
            target = DB / f"{s}.{base}.extra.json"
            target.with_suffix(".tmp").write_text(
                json.dumps(
                    dict(
                        symbol=s,
                        base=base,
                        verified=0,
                        records=b.results,
                        models=b.catalog,
                        trades=b.trades,
                    ),
                    allow_nan=False,
                    separators=(",", ":"),
                )
            )
            target.with_suffix(".tmp").replace(target)
            print(s, base, len(b.trades), flush=True)
