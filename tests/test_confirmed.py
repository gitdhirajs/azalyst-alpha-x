"""Offline confirmation and Discord gating. No outbound network calls."""

from types import SimpleNamespace
import json

import pandas as pd
import pytest
import run_scanner as rs
from test_alpha import CFG, RULES, NOW, sample


@pytest.mark.parametrize(
    "side,color,word", [("LONG", "GREEN", "BUY"), ("SHORT", "RED", "SELL")]
)
def test_gate_and_personal_mention(side, color, word, monkeypatch):
    now = pd.Timestamp(NOW)
    sig = SimpleNamespace(direction=side)
    guard = dict(
        news="CLEAR", dd="Room $200", spike=False, permitted=True, lot=0.01, risk=4.0
    )
    acct = dict(asof=now.timestamp() - 20, busy=False, reset_at=now.timestamp() + 3600)

    def gate(source="MT5 LIVE  /  EURUSD", states=None, g=None, a=None, age=120):
        return rs.can_confirm(
            "EURUSD",
            source,
            states or [color, color],
            sig,
            g or guard,
            a or acct,
            now - pd.Timedelta(seconds=age),
            now,
        )

    assert gate()
    assert not gate(source="YAHOO REFERENCE  /  EURUSD=X")
    assert not gate(states=[color, "BLUE"])
    assert not gate(age=900)
    for override in [
        dict(busy=True),
        dict(asof=now.timestamp() - 151),
        dict(reset_at=now.timestamp()),
    ]:
        assert not gate(a={**acct, **override})
    for override in [
        dict(news="LOCKED"),
        dict(news="NO_CALENDAR"),
        dict(spike=True),
        dict(lot=None),
        dict(risk=10.01),
        dict(dd="DD UNKNOWN"),
    ]:
        assert not gate(g={**guard, **override})
    uid = "123456789012345678"
    monkeypatch.setenv("ALPHA_DISCORD_USER_ID", uid)
    title = "**AZALYST ALPHA X  •  EURUSD M15  •  "
    payload = rs.tagged_payload(title + "CONFIRMED " + word + "**\n@everyone")
    assert payload["content"].startswith("<@" + uid + "> ")
    assert payload["allowed_mentions"] == {"parse": [], "users": [uid]}
    with pytest.raises(ValueError):
        rs.tagged_payload(title + side + " WATCH**")
    monkeypatch.delenv("ALPHA_DISCORD_USER_ID")
    with pytest.raises(ValueError):
        rs.tagged_payload(title + "CONFIRMED " + word + "**")


def test_broker_replay_and_duplicate(tmp_path, monkeypatch):
    now = pd.Timestamp(NOW)
    df = sample()
    df.index = pd.date_range(
        end=now - pd.Timedelta(minutes=15), periods=len(df), freq="15min"
    )
    df.iloc[:-7, 3] = [1.101 if k % 2 else 1.102 for k in range(len(df) - 7)]
    frames = {"M15": df}
    for key, hours in [("H1", 1), ("H4", 4), ("D1", 24)]:
        x = sample()
        x.index = pd.date_range(
            end=now - pd.Timedelta(hours=hours), periods=len(x), freq=f"{hours}h"
        )
        x["Close"] = [1.099 + i * i * 0.0000004 for i in range(len(x))]
        frames[key] = x
    native = {
        k: [
            [int(t.timestamp()), *row]
            for t, row in zip(v.index, v[rs.OHLC].values.tolist())
        ]
        for k, v in frames.items()
    }
    q = dict(
        bid=1.101,
        ask=1.10102,
        min_lot=0.01,
        max_lot=5,
        step=0.01,
        margin=3700,
        point_usd=100000,
        contract=100000,
        min_distance=0,
        timestamp=now.timestamp(),
    )
    account = dict(
        profile="offline",
        asof=now.timestamp(),
        reset_at=now.timestamp() + 3600,
        contracts={"EURUSD": q},
        frames={"EURUSD": native},
        busy=False,
        balance=5000,
        equity=5000,
        daily_anchor=5000,
        free_margin=5000,
        used_margin=0,
    )
    cal = tmp_path / "offline.json"
    cal.write_text(
        json.dumps([dict(time_utc=now.isoformat(), currency="JPY", impact="High")])
    )
    pack = rs.broker_pack("EURUSD", account, now, tmp_path, False)
    result = rs.inspect("EURUSD", pack, now, CFG, RULES, cal, account, tmp_path)
    assert result["status"] == "confirmed", result
    assert "CONFIRMED BUY" in result["message"]
    assert (
        rs.inspect("EURUSD", pack, now, CFG, RULES, cal, {}, tmp_path)["status"]
        == "watch"
    )
    sent = []
    monkeypatch.setenv("ALPHA_DISCORD_USER_ID", "123456789012345678")

    def mockpost(*args, **kw):
        sent.append(json.loads(kw["data"]["payload_json"]))
        return SimpleNamespace(
            status_code=200, json=lambda: dict(id="1", channel_id="2", attachments=[{}])
        )

    monkeypatch.setattr(rs.requests, "post", mockpost)
    for _ in range(2):
        rs.deliver(
            tmp_path / "db",
            result["key"],
            "https://discord.com/api/webhooks/test",
            result["message"],
            tmp_path / result["card"],
        )
    assert len(sent) == 1 and sent[0]["content"].startswith(
        "<@123456789012345678> **AZALYST"
    )
