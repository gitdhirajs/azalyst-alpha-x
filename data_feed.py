"""Read-only prices. Use one source for all timeframes of a symbol."""

import json, os
from pathlib import Path
import pandas as pd
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
UNIVERSE = json.loads((ROOT / "instruments.json").read_bytes())
OHLC = ["Open", "High", "Low", "Close"]


def completed(frame, now, minutes):
    df = frame[OHLC].sort_index().dropna()
    df = df[~df.index.duplicated(keep="last")]
    df = df[df.index + pd.Timedelta(minutes=minutes) <= now]
    if (
        len(df) < 4
        or not np.isfinite(df.values).all()
        or (df <= 0).any().any()
        or (df.High < df.max(axis=1)).any()
        or (df.Low > df.min(axis=1)).any()
    ):
        raise ValueError("Incomplete or invalid prices")
    return df


def four_hours(h):
    groups = h.resample("4h", origin="epoch")
    result = groups.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    # Label by actual first open (e.g. 13:30) so as-of filtering never
    # admits a half-hour aligned exchange bar early.
    first = h.index.to_series().resample("4h", origin="epoch").first()
    last = h.index.to_series().resample("4h", origin="epoch").last()
    match = (groups.size() == 4) & ((last - first) == pd.Timedelta(hours=3))
    result = result.loc[match].copy()
    result.index = pd.DatetimeIndex(first[match])
    return result


def yahoo(ticker, interval, period):
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + ticker
    r = requests.get(
        url,
        params={"interval": interval, "range": period, "includePrePost": "false"},
        timeout=(4, 12),
        headers={"User-Agent": "Mozilla/5.0"},
    )
    r.raise_for_status()
    v = r.json()["chart"]["result"][0]
    df = pd.DataFrame(
        v["indicators"]["quote"][0],
        index=pd.to_datetime(v["timestamp"], unit="s", utc=True),
    )
    df.columns = df.columns.str.title()
    # Yahoo may append an arbitrary-time live quote after the regular intervals.
    # A provider may timestamp a delayed final bar at the beginning of
    # an interval still in progress as of the latest provider quote.
    if interval == "15m" and v.get("meta", {}).get("regularMarketTime"):
        provider = pd.Timestamp(v["meta"]["regularMarketTime"], unit="s", tz="UTC")
        df = df[
            df.index + pd.Timedelta(minutes=15) <= provider + pd.Timedelta(seconds=1)
        ]
    return df[df.index.second == 0]


def reference(symbol, now, cache=None):
    ticker = UNIVERSE[symbol][0]

    def get(tf, interval, period, mins):
        path = cache / (symbol + "-" + tf + ".json") if cache else None
        if (
            path
            and path.exists()
            and int(path.stat().st_mtime // (mins * 60))
            == int(now.timestamp() // (mins * 60))
        ):
            c = json.loads(path.read_bytes())
            return pd.DataFrame(
                c["values"], columns=OHLC, index=pd.to_datetime(c["time"], utc=True)
            )
        data = yahoo(ticker, interval, period)
        if mins < 1440:
            data = data[data.index.minute % 15 == 0]
        if mins == 1440 and UNIVERSE[symbol][1] == "forex":
            # Yahoo daily FX has inconsistent snapshots. Keep O/C, enclose them
            # in the displayed range, flag the whole proxy, suppress affected setups.
            data = data.dropna(subset=OHLC).copy()
            data["High"] = data[["Open", "High", "Close"]].max(axis=1)
            data["Low"] = data[["Open", "Low", "Close"]].min(axis=1)
        df = completed(data, now, mins)
        if path:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(
                json.dumps(
                    {
                        "values": df.values.tolist(),
                        "time": df.index.astype(str).tolist(),
                    }
                )
            )
        return df

    df = get("M15", "15m", "5d", 15)
    cutoff = min(now, df.index[-1] + pd.Timedelta(minutes=15))
    h = completed(
        get(
            "H1-3mo" if symbol == "JP225" else "H1",
            "60m",
            "3mo" if symbol == "JP225" else "1mo",
            60,
        ),
        cutoff,
        60,
    )
    d = completed(get("D1", "1d", "1y", 1440), cutoff, 1440)
    if UNIVERSE[symbol][1] == "forex":
        d.attrs["fx_proxy"] = True
    return (
        df,
        {"H1": h, "H4": four_hours(h), "D1": d},
        "YAHOO REFERENCE  /  " + ticker,
        None,
    )


def fetch_mt5(symbol, now):
    import MetaTrader5 as m

    if not m.initialize():
        raise RuntimeError("Terminal offline")
    try:
        info = m.symbol_info(symbol)
        tick = m.symbol_info_tick(symbol)
        off = int(os.getenv("MT5_SERVER_OFFSET_SECONDS", "0"))
        if not info or not tick or not -3 <= now.timestamp() - tick.time + off <= 150:
            raise ValueError("Quote stale")
        frames = {}
        for name, tf, minutes in [
            ("M15", m.TIMEFRAME_M15, 15),
            ("H1", m.TIMEFRAME_H1, 60),
            ("H4", m.TIMEFRAME_H4, 240),
            ("D1", m.TIMEFRAME_D1, 1440),
        ]:
            bars = m.copy_rates_from_pos(symbol, tf, 1, 350)
            f = pd.DataFrame(bars)
            f.index = pd.to_datetime(f.time - off, unit="s", utc=True)
            f.columns = f.columns.str.title()
            frames[name] = completed(f, now, minutes)
        quote = dict(
            bid=tick.bid,
            ask=tick.ask,
            timestamp=tick.time - off,
            min_lot=info.volume_min,
            max_lot=info.volume_max,
            step=info.volume_step,
            contract=info.trade_contract_size,
            min_distance=info.trade_stops_level * info.point,
            point_usd=(info.trade_tick_value_loss or info.trade_tick_value)
            / info.trade_tick_size,
        )
        return frames.pop("M15"), frames, "MT5 LIVE  /  " + symbol, quote
    finally:
        m.shutdown()


def fetch(symbol, now, cache=None, force_reference=False):
    if not force_reference:
        try:
            return fetch_mt5(symbol, now)
        except (
            ImportError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            ZeroDivisionError,
            AttributeError,
        ):
            pass
    return reference(symbol, now, cache)
