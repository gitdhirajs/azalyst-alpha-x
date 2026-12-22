"""Offline tests for Alpha X. Skip outside the private research workspace."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

if not (
    Path(__file__).resolve().parents[1] / "private/study/prices/EURUSD.json"
).exists():
    pytest.skip("Requires the local MT5 research exports", allow_module_level=True)
from alpha_lab.engine import Study, completed, failure, qty
from alpha_lab.extra import channel, elder
from alpha_lab.report import META, trial


def bars(n=12):
    index = pd.date_range("2026-01-05", freq="15min", periods=n)
    return pd.DataFrame(
        dict(open=1.0, high=1.0002, low=0.9998, close=1.0, spread=2, tick_volume=10),
        index=index,
    )


def test_lots():
    m = META["EURUSD"]
    assert qty(5000, 1001, 1000, m) == 0
    assert qty(5000, 333, 1000, m) == 0.03
    assert qty(5000, 1, 100001, m) == 0
    assert qty(4500, 10, 100, m) == 0


def test_stop_first_and_next_open():
    f = bars()
    f.iloc[2, 1:3] = [1.005, 0.995]
    b = Study("EURUSD", f, "M15")
    z = np.zeros(len(f))
    z[1] = 1
    b.closed("GRIMES_S01", f, z, "M15", "test", distance=0.001)
    assert len(b.trades) == 1
    trade = b.trades[0]
    assert trade[1] == b.ts[2] and trade[2] == b.ts[2] and trade[8] == "stop"
    assert trade[9] * trade[10] <= 10


def test_gap_loss_exceeds_planned():
    f = bars()
    f.iloc[3, :4] = [0.99, 0.991, 0.989, 0.99]
    b = Study("EURUSD", f, "M15")
    z = np.zeros(len(f))
    z[2] = 1
    b.sim("GRIMES_S01", z, "M15", "test", distance=0.001)
    trade = b.trades[0]
    assert trade[7] == 0.99 and trade[9] * trade[13] < -10


def test_ambiguous_order_discarded():
    b = Study("EURUSD", bars(), "M15")
    b.orders("THARP_S04", 1.0001, 0.9999, "D1", "test", distance=0.001)
    assert not b.trades and b.results[0]["ambiguous"] == 1


def test_no_early_weekly_context():
    f = bars()
    w = pd.Series([8], index=[f.index[0]])
    assert completed(w, f.index, "7D").isna().all()
    assert completed(w, f.index + pd.Timedelta("7D"), "7D").eq(8).all()


def test_no_second_attempt_same_channel():
    f = bars(25)
    f["high"] = 1.0011
    f["low"] = 0.9989
    f.loc[f.index[20] :, "high"] = 1.003
    b = Study("EURUSD", f, "M15")
    channel(b, f, "M15")
    # First expansion replaces the channel. Further bars never reach the next level.
    assert b.results[0]["signals"] == 1


def test_pivot_causality():
    f = bars(500)
    rng = np.random.default_rng(821)
    f[["open", "high", "low", "close"]] += rng.normal(0, 0.001, 500).cumsum()[:, None]
    for detect in [failure, elder]:
        x = np.asarray(detect(f)[0])
        for n in [60, 152, 211, 355]:
            np.testing.assert_array_equal(x[:n], np.asarray(detect(f.iloc[:n])[0]))


def test_challenge():
    assert trial([], 0, 30)[0]["result"] == "inactive"

    def trade(day, net, worst):
        t = day * 86400
        return (
            [
                "sample",
                t,
                t + 900,
                1,
                1,
                0.9,
                1.2,
                1.2,
                "target",
                0.1,
                100,
                1000,
                1,
                net,
                [[day, 0, worst]],
            ],
            "EURUSD",
        )

    assert trial([trade(0, 100, -2500)], 0, 90)[0]["result"] == "drawdown"
    assert trial([trade(0, 4100, -10)], 0, 5)[0]["result"] == "open"
    outcome, _ = trial([trade(j, 1400, -10) for j in range(3)], 0, 90)
    assert outcome["result"] == "target" and outcome["elapsed"] == 3
