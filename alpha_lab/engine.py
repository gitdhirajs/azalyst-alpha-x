"""Offline historical scanner. All timestamps use the saved broker clock."""

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "private/study/prices"
DAY = ROOT / "private/v2/screen"
OUT = ROOT / "booksjson/Alpha X native study"
DB = ROOT / "private/alpha_native"
UNIVERSE = json.loads((ROOT / "instruments.json").read_bytes())
CFG = json.loads((ROOT / "profile.json").read_bytes())
assert (
    len(UNIVERSE),
    CFG["size"],
    CFG["daily_pct"],
    CFG["total_pct"],
    CFG["target_pct"],
) == (41, 5000, 5, 10, 8)
SOURCES = {
    s["strategy_id"]: s
    for f in sorted((ROOT / "booksjson/Research").glob("*_strategies.json"))
    for s in json.loads(f.read_bytes())["strategies"]
}
START = pd.Timestamp("2025-01-01")
SPLIT = pd.Timestamp("2026-01-01")
END = pd.Timestamp("2026-12-01")


def getraw(s, tf):
    p = RAW / f"{s}_{tf}.parquet"
    if not p.exists():
        p = ROOT / "private/native_bars" / p.name
    if not p.exists():
        return None
    a = pd.read_parquet(p)
    a.index = pd.DatetimeIndex(pd.to_datetime(a.pop("time"), unit="s")).as_unit("ns")
    a = a.loc["2024-01-01":"2026-11-30"]
    assert a.index.is_unique and a.index.is_monotonic_increasing
    assert (a.low <= a[["open", "close"]].min(axis=1)).all() and (
        a.high >= a[["open", "close"]].max(axis=1)
    ).all()
    return a


def agg(a, f):
    return (
        a.resample(f, label="left", closed="left")
        .agg(
            dict(
                open="first",
                high="max",
                low="min",
                close="last",
                spread="last",
                tick_volume="sum",
            )
        )
        .dropna()
    )


@lru_cache(maxsize=8)
def rates(s):
    a = getraw(s, "M15")
    return a.open


def usd_rate(ccy, idx):
    if ccy == "USD":
        return np.ones(len(idx))
    direct = ccy + "USD" in UNIVERSE
    q = rates(ccy + "USD" if direct else "USD" + ccy).reindex(
        idx, method="ffill", tolerance=pd.Timedelta("4d")
    )
    return (q if direct else 1 / q).to_numpy()


def both(u, d):
    return u.fillna(False).astype("int8") - d.fillna(False).astype("int8")


def ema(x, n):
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def ma(x, n):
    return x.rolling(n).mean()


def atr(a, n=14):
    c = a.close.shift()
    return (
        (np.maximum(a.high, c).fillna(a.high) - np.minimum(a.low, c).fillna(a.low))
        .ewm(alpha=1 / n, adjust=False, min_periods=n)
        .mean()
    )


def rsi(x, n):
    d = x.diff()
    return (
        100
        * d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
        / d.abs()
        .ewm(alpha=1 / n, adjust=False, min_periods=n)
        .mean()
        .replace(0, np.nan)
    )


def hist(c):
    m = ema(c, 12) - ema(c, 26)
    return m - ema(m, 9)


def imp(c):
    m = hist(c).diff()
    v = ema(c, 13).diff()
    return both((m > 0) & (v > 0), (m < 0) & (v < 0))


def first(x):
    return x.where(x.ne(x.shift()), 0)


def cross(x):
    return both((x > 0) & (x.shift() <= 0), (x < 0) & (x.shift() >= 0))


def turn(x):
    return cross(x.diff())


def dm(a, n):
    u = a.high.diff()
    d = -a.low.diff()
    sm = lambda x: x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    p = sm(u.where((u > d) & (u > 0), 0))
    q = sm(d.where((d > u) & (d > 0), 0))
    return p, q, sm(100 * (p - q).abs() / (p + q).replace(0, np.nan))


def completed(x, idx, delta):
    return x.set_axis(x.index + pd.Timedelta(delta)).reindex(idx, method="ffill")


def pick(side, left, right):
    return np.where(np.asarray(side) > 0, left, right)


def daylocks(ix):
    events = json.loads((ROOT / "private/study/events.json").read_bytes())
    v = []
    for k, dates in events.items():
        for d in dates:
            v.append(
                pd.to_datetime(d, format="%Y%m%d" if k == "fomc" else "%m%d%Y")
                + pd.Timedelta(minutes=1260 if k == "fomc" else 930)
            )
    return ix.normalize().isin(pd.DatetimeIndex(v).normalize())


def qty(balance, loss, margin, m, budget=10):
    # Never round up to a minimum which exceeds the cap.
    step = m["volume_step"]
    cap = min(budget, 0.002 * balance, (balance - 4500) * 0.10)
    if cap <= 0 or loss <= 0 or margin <= 0 or not math.isfinite(loss + margin):
        return 0.0
    raw = min(cap / loss, 0.20 * balance / margin, m["volume_max"])
    if raw + 1.0e-10 < m["volume_min"]:
        return 0.0
    return round(
        m["volume_min"] + math.floor((raw - m["volume_min"]) / step + 1.0e-9) * step, 8
    )


class Study:
    def __init__(self, s, a, base):
        self.s = s
        self.a = a
        self.base = base
        self.idx = a.index
        self.m = m = json.loads((RAW / f"{s}.json").read_bytes())
        self.asset = asset = UNIVERSE[s][1]
        self.fx = asset == "forex"
        self.t = m["trade_tick_size"]
        self.pip = 0.01 if s.endswith("JPY") else 0.0001
        self.o, self.h, self.l, self.c = [
            a[x].to_numpy(float) for x in ("open", "high", "low", "close")
        ]
        self.sp = np.maximum(self.t, a.spread.shift().to_numpy() * m["point"])
        self.u = m["trade_contract_size"] * usd_rate(m["currency_profit"], self.idx)
        self.n = len(a)
        self.di = pd.factorize(self.idx.normalize())[0]
        self.first = np.flatnonzero(~self.idx.normalize().duplicated())
        self.last = np.r_[self.first[1:] - 1, self.n - 1]
        self.lev = CFG["leverage"][asset]
        self.fee = 10.0 if asset in ("forex", "precious_metals") else 0.0
        self.results = []
        self.catalog = {}
        self.trades = []
        self.stages = []
        self.ts = self.idx.as_unit("ns").asi8 // 10**9
        self.news = daylocks(self.idx)
        self.date = self.ts // 86400
        self.day = self.date[self.first]

    def arr(self, x):
        return np.broadcast_to(np.asarray(x, float), (self.n,))

    def closed(
        self,
        key,
        frame,
        side,
        label,
        desc,
        stop=None,
        distance=None,
        rr=2.0,
        exit=None,
        days=0,
        bars=0,
        grade="proxy",
        block=False,
        trail=None,
    ):
        # An event on a completed signal bar is tradable on the next available bar.
        ix_pos = self.idx.get_indexer(frame.index, method="backfill")
        assert (ix_pos >= 0).all(), "Signal timestamp exceeds dataset end"
        ix = self.idx[ix_pos]
        assert ix.is_unique

        def advance(x):
            y = pd.Series(np.broadcast_to(np.asarray(x, float), (len(ix),)), index=ix)
            return y.shift().reindex(self.idx).to_numpy()

        z = advance(side)
        if distance is None and stop is None:
            distance = 2 * atr(frame)
        if bars:
            release = np.full(self.n, self.n)
            ix2 = self.idx.get_indexer(ix)
            assert (ix2 >= 0).all()
            release[ix2[:-bars]] = ix2[bars:]
        else:
            release = None
        self.sim(
            key,
            z,
            label,
            desc,
            stop=advance(stop) if stop is not None else None,
            distance=advance(distance) if distance is not None else None,
            rr=rr,
            exit=advance(exit) if exit is not None else None,
            days=days,
            release=release,
            grade=grade,
            block=block,
            trail=trail,
        )

    def orders(
        self,
        key,
        up,
        dn,
        label,
        desc,
        sl_long=None,
        sl_short=None,
        distance=None,
        rr=2.0,
        days=0,
        grade="adapted",
        block=False,
        reverse=False,
        trail=None,
    ):
        up = self.arr(up)
        dn = self.arr(dn)
        hit1 = self.h >= up
        hit2 = self.l <= dn
        j = np.flatnonzero(hit1 | hit2)
        j = j[np.r_[True, np.diff(self.di[j]) != 0]] if j.size else j
        z = np.zeros(self.n)
        z[j] = hit1[j].astype(int) - hit2[j].astype(int)
        # Simultaneous first hits have no identifiable order, so discard the day.
        price = pick(z, np.maximum(self.o, up), np.minimum(self.o, dn))
        sl = pick(z, sl_long, sl_short) if sl_long is not None else None
        self.sim(
            key,
            z,
            label,
            desc,
            price=price,
            stop=sl,
            distance=distance,
            rr=rr,
            days=days,
            grade=grade,
            block=block,
            reverse=(up, dn) if reverse else None,
            ambiguous=j[z[j] == 0],
            trail=trail,
        )

    def sim(
        self,
        key,
        z,
        label,
        desc,
        price=None,
        stop=None,
        distance=None,
        rr=2.0,
        exit=None,
        days=0,
        release=None,
        grade="proxy",
        block=False,
        reverse=None,
        ambiguous=(),
        trail=None,
    ):
        sid = key.split(".")[0]
        assert sid in SOURCES and key not in self.catalog
        self.catalog[key] = dict(
            source=sid,
            tf=label,
            logic=desc,
            kind=grade,
            rr=rr if np.isscalar(rr) else "variable",
            days=days,
            close_rule="opposite or neutral"
            if exit is not None
            else "reverse"
            if reverse
            else "fixed",
            trailing=trail is not None,
            timed_bars=release is not None,
        )
        m = self.m
        z = np.nan_to_num(z)
        candidates = np.flatnonzero(z)
        px = self.o if price is None else self.arr(price)
        if stop is not None:
            stop = self.arr(stop)
        else:
            distance = self.arr(distance)
        if exit is not None:
            exits = {s: np.flatnonzero(exit * s < 0) for s in [-1, 1]}
        for begin, end in [(START, SPLIT), (SPLIT, END)]:
            lo, hi = self.idx.searchsorted([begin, end])
            if self.base == "M5" and begin.year == 2025:
                continue
            if hi == lo:
                continue
            scope = candidates[(candidates >= lo) & (candidates < hi)]
            counts = Counter(
                signals=len(scope), ambiguous=sum(int(lo <= j < hi) for j in ambiguous)
            )
            free = lo
            balance = 5000
            for j in scope:
                if j < free:
                    counts["busy"] += 1
                    continue
                if block and self.news[j]:
                    counts["news"] += 1
                    continue
                s = int(z[j])
                assert abs(s) == 1
                p = px[j]
                u = self.u[j]
                d = self.di[j]
                risk = (p - stop[j]) * s if stop is not None else distance[j]
                if not np.isfinite(risk + p + u) or risk < max(
                    self.t, m["point"] * m["trade_stops_level"]
                ):
                    counts["invalid"] += 1
                    continue
                sl = p - s * risk
                ratio = rr if np.isscalar(rr) else rr[j]
                tp = p + s * risk * ratio if ratio else None
                fee = (
                    self.fee
                    + self.t * u
                    + (0.0004 * p * u if self.asset == "crypto" else 0.0)
                )
                loss = (risk + self.sp[j]) * u + fee
                margin = p * u / self.lev
                size = qty(balance, loss, margin, m)
                if not size:
                    counts["size_skip"] += 1
                    continue
                e = hi - 1
                reason = "cutoff"
                open_exit = False
                value = self.c[e]
                if days == -1 and self.last[d] < hi:
                    e = self.last[d]
                    reason = "session"
                    value = self.c[e]

                def earlier(k):
                    return k < e or k == e and not open_exit

                if (
                    days > 0
                    and d + days < len(self.first)
                    and earlier(self.first[d + days])
                ):
                    e = self.first[d + days]
                    value = self.o[e]
                    open_exit = True
                    reason = "time"
                if release is not None and earlier(release[j]):
                    e = release[j]
                    value = self.o[e]
                    open_exit = True
                    reason = "time"
                if exit is not None:
                    out = exits[s]
                    q = out.searchsorted(j + 1)
                    if q < len(out) and earlier(out[q]):
                        e = out[q]
                        value = self.o[e]
                        open_exit = True
                        reason = "rule"
                last = e - int(open_exit)
                bid_bad = self.l if s == 1 else self.h
                bad = self.l if s == 1 else self.h + self.sp
                good = self.h if s == 1 else self.l + self.sp

                def find(x, start):
                    return start + x.argmax() if x.any() else self.n + 1

                if trail is not None:
                    tr = trail[0 if s > 0 else 1][j : last + 1] * s
                    tr = np.fmax.accumulate(np.fmax(sl * s, tr))
                    st = find(bad[j : last + 1] * s <= tr, j)
                else:
                    st = find((bad[j : last + 1] - sl) * s <= 0, j)
                # A resting stop entry can cross its target only after entry in the same direction.
                win = (
                    find((good[j : last + 1] - tp) * s >= 0, j) if ratio else self.n + 1
                )
                if win == j and sid == "LIEN_S02" and (self.c[j] - tp) * s < 0:
                    win = find((good[j + 1 : last + 1] - tp) * s >= 0, j + 1)
                rev = self.n + 1
                if reverse and self.last[d] < last:
                    k = self.last[d] + 1
                    level = reverse[1 if s > 0 else 0]
                    rev = find((bad[k : last + 1] - level[k : last + 1]) * s <= 0, k)
                if min(st, win, rev) <= last:
                    e = min(st, win, rev)
                    open_exit = False
                    if e == st:
                        reason = "stop"
                        value = sl if trail is None else s * tr[e - j]
                    elif e == rev:
                        reason = "reverse"
                        value = level[e]
                    else:
                        reason = "target"
                        value = tp
                    if e != win or e == st or e == rev:
                        if s == 1:
                            value = min(self.o[e], value) if e > j else value
                        else:
                            # Trigger/level is Ask; convert back to Bid because `cost` adds `self.sp[e]`.
                            value = (
                                max(self.o[e], value - self.sp[e])
                                if e > j
                                else value - self.sp[e]
                            )
                    elif s == -1:
                        # Convert Ask target trigger back to Bid because `cost` adds `self.sp[e]`.
                        value -= self.sp[e]
                free = e + int(not open_exit)
                # No retrospective range after a stop or open exit. Charge adverse swaps only.
                carry = 0.0
                path = []
                for day in range(d, self.di[e] + 1):
                    k = max(j, self.first[day])
                    r = min(e, self.last[day])
                    if day > d:
                        rate = min(0.0, m["swap_long" if s > 0 else "swap_short"])
                        mult = 3 if (self.day[day - 1] + 3) % 7 == 2 else 1
                        carry -= (
                            mult
                            * rate
                            * self.u[k]
                            * ({1: m["point"], 5: p / 36000}.get(m["swap_mode"], 0.0))
                        )
                    cost = fee + carry + self.sp[j if s == 1 else k] * self.u[k]
                    opening = 0 if k == j else (self.o[k] - p) * s * self.u[k] - cost
                    trim = int(r == e and (open_exit or reason in ("stop", "reverse")))
                    worst = min(0.0, (value - p) * s) if r == e else 0.0
                    if r + 1 - trim > k:
                        ext = bid_bad[k : r + 1 - trim]
                        worst = min(
                            worst, ((ext.min() if s > 0 else ext.max()) - p) * s
                        )
                    path.append(
                        [
                            int(self.date[k]),
                            round(float(opening), 5),
                            round(float(worst * self.u[k] - cost), 5),
                        ]
                    )
                cost = fee + carry + self.sp[j if s == 1 else e] * self.u[e]
                net = (value - p) * s * self.u[e] - cost
                assert np.isfinite(net)
                balance += size * net
                self.trades.append(
                    [
                        key,
                        int(self.ts[j]),
                        int(self.ts[e]),
                        s,
                        float(p),
                        float(sl),
                        float(tp) if ratio else None,
                        float(value),
                        reason,
                        size,
                        float(loss),
                        float(margin),
                        float(cost),
                        float(net),
                        path,
                    ]
                )
                counts["trades"] += 1
            self.results.append(dict(model=key, year=begin.year, **counts))


avg = ma


def failure(a):
    # At each probe keep the newest confirmed unbroken level on each side.
    h, l, c = [a[k].to_numpy() for k in ["high", "low", "close"]]
    n = len(c)
    out = np.zeros(n, dtype="i1")
    ext = np.full(n, np.nan)
    for side, x in [(1, l), (-1, -h)]:
        y = side * c
        stack = []
        flag = np.zeros(n, dtype=bool)
        extreme = np.full(n, np.nan)
        for i in range(3, n):
            j = i - 2
            if x[j] < x[j - 1] and x[j] < x[j + 1]:
                stack.append(j)
            same = following = False
            while stack and x[i] < x[stack[-1]]:
                k = stack.pop()
                if i - k > 119 or y[i - 1] <= x[k]:
                    continue
                if y[i] > x[k]:
                    same = True
                elif i + 1 < n and y[i] < x[k] and y[i + 1] > x[k]:
                    following = True
            if same:
                flag[i] = True
                extreme[i] = np.fmin(extreme[i], x[i])
            if following:
                flag[i + 1] = True
                extreme[i + 1] = min(x[i], x[i + 1])
            # discard ancient levels without inspecting future prices
            if len(stack) > 240:
                stack = [j for j in stack if j > i - 120]
        out[flag] += side
        ext[flag] = side * extreme[flag]
    return out, ext


def grimes(d, tick):
    c = d.close
    h = d.high
    l = d.low
    atr14 = atr(d)
    mid = ema(c, 20)
    opts = {}

    def record(key, cond, stop, side, why):
        if key not in opts:
            opts[key] = [
                pd.Series(0, index=c.index),
                pd.Series(np.nan, index=c.index),
                why,
            ]
        z, sl, _ = opts[key]
        z += cond.fillna(False).astype(int) * side
        sl.loc[cond.fillna(False)] = stop.loc[cond.fillna(False)]

    g, x = failure(d)
    opts[1] = [
        pd.Series(g, index=c.index),
        pd.Series(x, index=c.index) - g * tick,
        "Confirmed swing breach, same or next close reclaim. One tick beyond excursion.",
    ]
    for side in [1, -1]:
        C = side * c
        H = h if side > 0 else -l
        L = l if side > 0 else -h
        M = side * mid
        T = atr14
        trend = (M > M.shift(4)) & (C > M)

        def reg(i, cond, low, why):
            record(i, cond, (low - tick) * side, side, why)

        low3 = L.shift().rolling(3).min()
        high3 = H.shift().rolling(3).max()
        rng = H - L
        reg(
            2,
            trend
            & (C.shift() < C.shift(2))
            & (L < low3)
            & (C > low3)
            & (C > side * d.open),
            L,
            "Rising EMA20, pullback and bullish reclaim of three-bar support.",
        )
        equal = (H.shift() - H.shift(2)).abs() <= 0.15 * T.shift()
        reg(
            3,
            trend
            & equal
            & (rng.shift() < T.shift())
            & (rng.shift(2) < T.shift(2))
            & (C > H.shift().rolling(2).max()),
            L.shift().rolling(2).min(),
            "Same-timeframe alternative p. 164. Two compressed highs within 0.15 ATR, close above both.",
        )
        A = H.shift(4)
        B = L.shift(3)
        P = H.shift(2)
        D = L.shift()
        ratio = (P - D) / (A - B).replace(0, np.nan)
        reg(
            4,
            trend.shift(4).eq(True)
            & (B < A)
            & (P > B)
            & (P < A)
            & (D < B)
            & ratio.between(0.75, 1.33)
            & (C > H.shift()),
            D,
            "Four-session ABCD proxy, CD/AB 0.75 to 1.33 then close above D high.",
        )
        mac = avg(C, 3) - avg(C, 10)
        reverse = (
            (M.shift(3) < M.shift(7))
            & (C.diff(2) > 1.25 * T)
            & (mac > mac.shift().rolling(10).max())
        )
        reg(
            5,
            reverse.shift(2).eq(True)
            & (C.shift() < C.shift(2))
            & (rng.shift() < T.shift())
            & (C > H.shift()),
            L.shift().rolling(2).min(),
            "Anti proxy. Two-day change above 1.25 ATR after falling EMA, new 10-bar MACD high, small dip then break.",
        )
        height = H.shift().rolling(20).max() - L.shift().rolling(20).min()
        reg(
            6,
            ((high3 - low3) < 0.25 * height)
            & (high3 >= H.shift().rolling(20).max() - 0.15 * T)
            & (L < low3)
            & (C > low3)
            & (C < high3),
            L,
            "Three-day base near 20-day resistance under 25% of range, spring into base.",
        )
        burst = (C > H.shift().rolling(20).max()) & (rng >= 1.2 * avg(rng.shift(), 20))
        reg(
            7,
            burst.shift(2).eq(True)
            & (C.shift() < C.shift(2))
            & (rng.shift() < rng.shift(2))
            & (C > H.shift()),
            L.shift(),
            "20-day expansion break at 1.2 times average range, one smaller down day then break.",
        )
        floor = L.shift().rolling(20).min()
        reg(
            8,
            (C.shift(3) < floor.shift(3))
            & (C.shift(2) > H.shift(3))
            & (C.shift() < C.shift(2))
            & (C > H.shift()),
            L.shift().rolling(3).min(),
            "Failed 20-day downside break, reversal through high, pullback and resumption.",
        )
        impulse = (C.diff() > 2 * T.shift()) & (C >= H - 0.2 * rng)
        reg(
            9,
            impulse.shift(2).eq(True)
            & (L.shift() > H.shift(2) - rng.shift(2) * 0.25)
            & (rng.shift() < rng.shift(2) * 0.33)
            & (C > H.shift()),
            L.shift(),
            "One-bar thrust over 2 ATR, one tight day in top quarter then close beyond flag.",
        )
        reg(
            10,
            (C < M - 2.25 * T) & (C.shift() >= M.shift() - 2.25 * T.shift()),
            C - 2 * T,
            "First close outside EMA20 minus 2.25 ATR14, mean reversion leg. Common 1R exit for comparison.",
        )
        reg(
            11,
            (turn(mac) > 0) & (avg(mac, 16) > 0) & (mac < 0),
            C - 2 * T,
            "3/10/16 hook B, positive slow line and fast below zero.",
        )
    return opts
