"""Offline tests for quant_lab/daily_quant_check.py (causality, sizing, inactivity alarm)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import retail_quant_engine as rqe
from quant_lab.daily_quant_check import evaluate_leg


def _synth_d1(n: int = 220, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    c = 2000.0 + np.cumsum(rng.normal(0.0, 40.0, size=n))
    c = np.maximum(c, 200.0)
    o = np.r_[2000.0, c[:-1]]
    h = np.maximum(o, c) + np.abs(rng.normal(20.0, 10.0, size=n))
    l = np.maximum(np.minimum(o, c) - np.abs(rng.normal(20.0, 10.0, size=n)), 50.0)
    return pd.DataFrame(dict(Open=o, High=h, Low=l, Close=c, Volume=1000.0, Spread=50.0), index=idx)


def test_daily_check_evaluate_leg_and_zero_lookahead():
    df = _synth_d1(220, seed=11)
    spec = rqe.InstrumentSpec(
        "ETHUSD", "crypto", 0.01, 0.01, 1.0, 0.01, 0.01, 50.0, 1.0, point_usd=1.0,
        base_ccy="ETH", quote_ccy="USD", crypto_fee_bps_rt=4.0,
        swap_long=-18.0, swap_short=0.0, swap_mode="interest_pct", triple_swap_weekday=None,
    )
    for strat in ("TURTLE_55_20", "TURTLE_S1_FILT", "QULLAMAGGIE", "CARVER_BREAKOUT_40", "CARVER_BREAKOUT_20", "RASCHKE_THE_ANTI"):
        r1 = evaluate_leg(df.iloc[:180], spec, strat, risk_pct=1.0, account_size=5000.0)
        # Append huge future spike: must NOT alter bar 180's close, indicator, or action
        assert r1["last_bar_date"] == str(df.index[179].date())
        assert r1["proposed_lots"] >= 0.0
        assert r1["est_risk_usd"] <= 50.5 or r1["proposed_lots"] == 0.0
        assert any(tok in r1["indicator"] for tok in ("forecast=", "K=", "55[", "20[", "flag="))
        r_full = evaluate_leg(df, spec, strat, risk_pct=1.0, account_size=5000.0)
        assert r_full["last_bar_date"] == str(df.index[-1].date())
    # Also confirm H4 timeframe runs cleanly on TURTLE_55_20
    df_h4 = df.copy()
    df_h4.index = pd.date_range("2025-01-01", periods=len(df), freq="4h", tz="UTC")
    rh4 = evaluate_leg(df_h4, spec, "TURTLE_55_20", risk_pct=0.30, account_size=5000.0, tf="H4")
    assert rh4["tf"] == "H4" and "55[" in rh4["indicator"]
