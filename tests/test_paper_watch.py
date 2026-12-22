"""Synthetic paper watch tests that run without a terminal or private inputs."""

import pandas as pd
import pytest


def bars(n=12):
    index = pd.date_range("2026-01-05", freq="15min", periods=n)
    return pd.DataFrame(
        dict(open=1.0, high=1.0002, low=0.9998, close=1.0, spread=2, tick_volume=10),
        index=index,
    )


def test_pardo_excludes_forming_bar_and_blocks_oversize():
    import types
    from alpha_lab.watch import analyse, risk_gate

    f = bars(40)
    f.index = pd.date_range("2026-01-01", periods=40)
    intraday = f.tail(1)
    row = analyse("USDCAD", "D1", "PARDO_S02", f, 1, 5, 0.00001, intraday)
    assert row["status"] == "WATCH"
    assert row["lines"][0] == pytest.approx(1.00022)
    info = types.SimpleNamespace(
        trade_tick_value_loss=1,
        trade_tick_size=0.00001,
        volume_min=0.01,
        volume_step=0.01,
        volume_max=1,
    )
    row["stop_distance"] = 0.011
    risk_gate(row, info, types.SimpleNamespace(ask=1.00002, bid=1.0))
    assert row["status"] == "BLOCKED"
    f.iloc[-1, 1:3] = [1.02, 0.98]
    row = analyse("USDCAD", "D1", "PARDO_S02", f, 1, 5, 0.00001, f.tail(1))
    assert row["status"] == "AMBIGUOUS"


def test_no_duplicate_event(tmp_path, monkeypatch):
    import alpha_lab.watch as w

    monkeypatch.setattr(w, "BOARD", tmp_path / "board.html")
    monkeypatch.setattr(w, "OUT", tmp_path)
    monkeypatch.setattr(w, "EVENTS", tmp_path / "events.jsonl")
    row = dict(
        model="RASCHKE_S05",
        symbol="EURCHF",
        tf="D1",
        status="MATCH",
        side=1,
        time="2026-01-02",
        bars=[],
        note="test",
    )
    assert w.save([row], 2, False) == 1
    assert w.save([row], 2, False) == 0
    assert w.save([dict(row, status="BLOCKED", time="2026-01-03")], 2, False) == 0
    assert len(w.EVENTS.read_text().splitlines()) == 1


def test_public_watchlist(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import alpha_lab.watch as w
    import time

    assert len(w.WATCHLIST["models"]) == 8
    assert len({x["symbol"] for x in w.WATCHLIST["models"]}) == 6
    monkeypatch.setattr(w, "BOARD", tmp_path / "board.html")
    monkeypatch.setattr(w, "OUT", tmp_path)
    monkeypatch.setattr(w, "EVENTS", tmp_path / "events.jsonl")
    now = int(time.time()) + 7200

    class Feed:
        TIMEFRAME_M15 = 900
        TIMEFRAME_M30 = 1800
        TIMEFRAME_H1 = 3600
        TIMEFRAME_D1 = 86400

        def symbol_info_tick(self, s):
            return SimpleNamespace(bid=1.0, ask=1.00002, time=now)

        def symbol_info(self, s):
            return SimpleNamespace(
                digits=5,
                trade_tick_value_loss=1.0,
                trade_tick_size=0.00001,
                volume_min=0.01,
                volume_step=0.01,
                volume_max=1,
            )

        def copy_rates_from_pos(self, s, tf, start, n):
            f = bars(n)
            f["time"] = [now // tf * tf - i * tf for i in reversed(range(n))]
            return f.to_records(index=False)

    rows, shift = w.snapshot(Feed())
    assert len(rows) == 8 and shift == 2
    assert all(r["status"] in ("WATCH", "WAIT", "BLOCKED") for r in rows)
    assert w.save(rows, shift, False) == 0
    text = w.BOARD.read_text(encoding="utf8")
    assert text.count("<article>") == 8 and "Explorer.html" not in text
    assert not w.EVENTS.exists()
