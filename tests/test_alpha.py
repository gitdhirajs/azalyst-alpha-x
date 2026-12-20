import json
import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timezone, timedelta
from run_scanner import inspect, deliver, is_fresh
from data_feed import completed, four_hours, UNIVERSE, ROOT
from guards import assess, read_snapshot, check_news_window, lot_cap
from scanner import compression, permits, scan_active_rules, detect_causal_pivots
from rules_loader import active_library
from test_golden_qa import _make_ohlcv

RULES = active_library()
CFG = json.loads((ROOT / "profile.json").read_bytes())
NOW = datetime(2026, 12, 21, 17, 0, tzinfo=timezone.utc)


def sample():
    f = _make_ohlcv(100, 13)
    f["Low"] = 1.099
    f["High"] = 1.105
    f["Open"] = f["Close"] = 1.102
    f.iloc[-6, f.columns.get_loc("Low")] = 1.098
    f.iloc[-1, :4] = [1.099, 1.103, 1.097, 1.101]
    return f


def test_grimes_failure():
    f = sample()
    (s,) = scan_active_rules(f, RULES)
    assert s.direction == "LONG" and s.entry == 1.101
    assert s.stop_loss == pytest.approx(
        1.097 - 0.1 * __import__("indicators").atr(f.iloc[:-1]).iloc[-1]
    )
    assert s.target - s.entry == pytest.approx(2 * (s.entry - s.stop_loss))
    f.loc[f.index[-1], "Close"] = 1.098
    assert not scan_active_rules(f, RULES)


def test_grimes_mirror():
    f = sample()
    f["High"], f["Low"] = 3 - f.Low, 3 - f.High
    f["Close"], f["Open"] = 3 - f.Close, 3 - f.Open
    (s,) = scan_active_rules(f, RULES)
    assert s.direction == "SHORT" and s.stop_loss > 1.903 and s.target < s.entry


def test_pivot_confirmation_and_ties():
    f = sample()
    assert not detect_causal_pivots(f.iloc[:-5])[1]
    assert detect_causal_pivots(f.iloc[:-4])[1] == [(94, 1.098)]
    f.iloc[-5, 2] = 1.098
    assert not detect_causal_pivots(f)[1]


def test_future_mutation_full_replay():
    f = sample()
    future = _make_ohlcv(30, 18)
    future.index = f.index[-1] + pd.timedelta_range("15min", periods=30, freq="15min")
    all_bars = pd.concat([f, future])

    def old(frame):
        return [
            s
            for s in scan_active_rules(frame, RULES, lookback_bars=50)
            if s.bar_index < len(f)
        ]

    expected = old(all_bars)
    assert len(expected) == 1
    all_bars.iloc[100:, :4] *= 10
    assert old(all_bars) == expected


def test_id_nr4():
    f = sample().tail(4).copy()
    f.iloc[-1, :4] = [1.101, 1.104, 1.100, 1.103]
    assert compression(f) == ["RASCHKE_CH19_R01"]
    f.iloc[-1, 1] = f.High.iloc[-2]
    assert not compression(f)


def test_hv_and_either():
    f = _make_ohlcv(120)
    f["Close"] = 100 + np.arange(120) % 2
    f.iloc[-8:, 3] = 100
    f["High"] = 102
    f["Low"] = 98
    f.iloc[-1, 1] = 101
    assert compression(f) == ["RASCHKE_CH20_R01"]
    f.iloc[-1, 1] = 102
    assert not compression(f)


@pytest.mark.parametrize(
    "side,a,b,expected",
    [
        ("LONG", "BLUE", "RED", False),
        ("SHORT", "GREEN", "RED", False),
        ("LONG", "GREEN", "BLUE", True),
        ("SHORT", "RED", "BLUE", True),
        ("SHORT", "WAIT", "BLUE", False),
    ],
)
def test_impulse(side, a, b, expected):
    assert permits(side, [a, b]) == expected


def test_candle_cutoff_and_gap():
    df = sample()
    assert completed(df, df.index[-1], 15).index[-1] == df.index[-2]
    assert not is_fresh(df, df.index[-1] + pd.Timedelta(minutes=39), 22)
    h = df.iloc[:8].copy()
    h.index = pd.date_range("2026-01-01", periods=8, freq="h", tz="UTC")
    assert len(four_hours(h.drop(h.index[0]))) == 1


def test_risk_and_vol(tmp_path):
    s = scan_active_rules(sample(), RULES)[0]
    s.entry = 1.1
    s.stop_loss = 1.098
    q = dict(
        bid=1.1,
        ask=1.1,
        min_lot=0.01,
        max_lot=5,
        step=0.01,
        margin=3700,
        point_usd=100000,
        contract=100000,
        min_distance=0,
        timestamp=NOW.timestamp(),
    )
    a = dict(
        equity=5000,
        balance=5000,
        daily_anchor=5000,
        free_margin=5000,
        used_margin=0,
        busy=False,
        contracts={"EURUSD": q},
    )
    cal = tmp_path / "events.json"
    cal.write_text(
        json.dumps([dict(currency="JPY", impact="High", time_utc=NOW.isoformat())])
    )

    def g():
        return assess(
            "EURUSD", "forex", s, True, pd.Series([0.001] * 20), 0.005, NOW, cal, a, CFG
        )

    # $6.25 / ($200 + $10) and ($5000 x 4% / 16) / ($.005 x 100000).
    assert g()["tharp"] == 0.02 and g()["carver"] == 0.02 and g()["lot"] == 0.01
    assert g()["risk"] == pytest.approx(2.10)
    a["busy"] = True
    assert g()["lot"] is None
    a.update(busy=False, daily_anchor=5300)
    assert g()["reason"] == "Loss floor reached"
    a["daily_anchor"] = 5000
    cal.unlink()
    assert g()["lot"] is None and g()["news"] == "NO_CALENDAR"


def test_snapshot_and_calendar(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("{}")
    assert not read_snapshot(p, NOW, "x")
    for text in ("[]", "{", "[{}]"):
        p.write_text(text)
        assert check_news_window(NOW, "XAUUSD", p)["status"] == "NO_CALENDAR"
    p.write_text(
        json.dumps(
            [
                dict(
                    time_utc=(NOW + timedelta(minutes=7)).isoformat(),
                    impact="HIGH",
                    currency="USD",
                )
            ]
        )
    )
    assert check_news_window(NOW, "XAUUSD", p, 5)["status"] == "CLEAR"
    assert check_news_window(NOW, "XAUUSD", p, 10)["status"] == "LOCKED"


def test_delivery_once(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(
        "run_scanner.post", lambda *args: sent.append(1) or {"id": "123"}
    )
    for _ in range(2):
        deliver(tmp_path / "state.sqlite", "key", "mock", "msg", "card")
    assert sent == [1]


def test_runtime_scope():
    assert len(UNIVERSE) == 41 and UNIVERSE["XAUUSD"][0] == "GC=F"
    assert len(RULES) == 10 and all(row["verified_scope"] for row in RULES.values())
    assert lot_cap(0.00499, 0.001, 0.001, 1) == 0.004


def test_grimes_second_bar():
    f = sample()
    f.iloc[-2, :4] = [1.100, 1.102, 1.095, 1.096]
    f.iloc[-1, :4] = [1.096, 1.102, 1.096, 1.101]
    (sig,) = scan_active_rules(f, RULES)
    assert (
        sig.label == "Two-bar failure"
        and sig.stop_loss < 1.095
        and sig.direction == "LONG"
    )
    assert not scan_active_rules(f.iloc[:-1], RULES)


def test_elder_ema_residuals():
    from indicators import elder_channel_width

    a = pd.Series([10.0, 12.0, 14.0, 16.0])
    # EMA3 = 10, 11, 12.5, 14.25
    assert elder_channel_width(a, 3).iloc[-1] == pytest.approx(
        ((1 + 1.5**2 + 1.75**2) / 3) ** 0.5
    )
    b = pd.concat([a, pd.Series([1000.0])], ignore_index=True)
    assert elder_channel_width(b, 3).iloc[3] == elder_channel_width(a, 3).iloc[-1]


def test_blocked_news_and_stale_feed(tmp_path):
    h = sample()
    h.index = pd.date_range(end=NOW - timedelta(hours=1), periods=len(h), freq="h")
    df = sample()
    df.index = pd.date_range(
        end=NOW - timedelta(minutes=15), periods=len(df), freq="15min"
    )
    fs = {"H1": h, "H4": h.shift(0), "D1": h.shift(0)}
    for k in fs:
        fs[k].loc[:, "Close"] = 1.1
    cal = tmp_path / "news.json"
    cal.write_text(
        json.dumps([dict(currency="USD", impact="HIGH", time_utc=NOW.isoformat())])
    )
    pack = (df, fs, "YAHOO REFERENCE", None)
    blocked = inspect("EURUSD", pack, pd.Timestamp(NOW), CFG, RULES, cal, {}, tmp_path)
    assert blocked["status"] in ("spike", "news_lock") and blocked["news"] == "LOCKED"
    assert "card" not in blocked
    late = inspect(
        "EURUSD",
        pack,
        pd.Timestamp(NOW) + pd.Timedelta(hours=2),
        CFG,
        RULES,
        None,
        {},
        tmp_path,
    )
    assert late["status"] == "closed_or_stale" and "card" not in late
