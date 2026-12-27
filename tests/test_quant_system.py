"""Tests for unified quant_system.py shared-account portfolio simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import quant_system as qs
import retail_quant_engine as rqe


def _make_leg(sym: str, closes: list[float], side_idx: int, stop_dist: float, leverage: float = 100.0) -> tuple:
    n = len(closes)
    idx = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    c = np.array(closes, float)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + 5.0
    l = np.maximum(np.minimum(o, c) - 5.0, 1.0)
    df = pd.DataFrame(dict(Open=o, High=h, Low=l, Close=c, Volume=100.0, Spread=50.0), index=idx)
    side = np.zeros(n); side[side_idx] = 1.0
    stop = np.full(n, np.nan); stop[side_idx] = o[side_idx] - stop_dist
    sig = rqe.RawSignals(side, np.full(n, np.nan), stop, 0.0, np.zeros(n), max_bars=10)
    spec = rqe.InstrumentSpec(
        sym, "crypto", 0.01, 0.01, 1.0, 0.01, 0.01, 500.0, leverage, point_usd=1.0,
        base_ccy=sym[:3], quote_ccy="USD", crypto_fee_bps_rt=4.0,
        swap_long=-18.0, swap_short=0.0, swap_mode="interest_pct", triple_swap_weekday=None,
    )
    return qs.LegConfig(sym, "CARVER_BREAKOUT_40", 1.0), df, spec, sig


def test_prop_mode_blocks_disallowed_crypto():
    leg = _make_leg("SOLUSD", [100.0] * 20, 2, 10.0)
    rules = qs.PORTFOLIO_PRESETS["prop5k"][0]
    with pytest.raises(ValueError):
        qs.simulate_shared_portfolio([leg], rules, rqe.COST_SCENARIOS["base"], enforce_prop_crypto_gate=True)


def test_shared_portfolio_enforces_open_risk_cap_and_dd_stop():
    # 3 simultaneous legs each wanting 1.0% risk, but max_open_risk_pct=2.0% -> 3rd must be skipped!
    prices = [1500.0] * 20
    legs = [
        _make_leg("ETHUSD", prices, 2, 100.0),
        (qs.LegConfig("ETHUSD", "CARVER_BREAKOUT_20", 1.0), *_make_leg("ETHUSD", prices, 2, 100.0)[1:]),
        (qs.LegConfig("ETHUSD", "RASCHKE_THE_ANTI", 1.0), *_make_leg("ETHUSD", prices, 2, 100.0)[1:]),
    ]
    rules = qs.PORTFOLIO_PRESETS["prop5k"][0]
    res = qs.simulate_shared_portfolio(legs, rules, rqe.COST_SCENARIOS["base"], max_open_risk_pct=2.1, enforce_prop_crypto_gate=True)
    assert res["counts"]["entries"] == 2 and res["counts"]["skipped_open_risk"] == 1

    # Overnight gap-down open (Open=500 < stop=1450) must trigger daily/total DD breach
    crash = [1500.0, 1500.0, 1500.0, 1500.0, 500.0, 500.0, 500.0]
    cfg_c, df_c, spec_c, sig_c = _make_leg("ETHUSD", crash, 2, 50.0)
    df_c.iloc[4, df_c.columns.get_loc("Open")] = 500.0
    res_dd = qs.simulate_shared_portfolio([(cfg_c, df_c, spec_c, sig_c)], rules, rqe.COST_SCENARIOS["base"], enforce_account_stop=True, enforce_prop_crypto_gate=True)
    assert res_dd["outcome"] in ("daily_dd", "total_dd")


def test_turtle_55_20_is_causal_and_preset_valid():
    cfg, df, spec, _ = _make_leg("ETHUSD", [1000.0 + i * 2.0 for i in range(90)], 2, 20.0)
    sig_full = qs.gen_turtle(df, spec, "D1", {"D1": df})
    # Mutating future bars must NOT change earlier signals (zero lookahead!)
    df_mut = df.copy()
    df_mut.iloc[75:, df_mut.columns.get_loc("Close")] = 5000.0
    sig_mut = qs.gen_turtle(df_mut, spec, "D1", {"D1": df_mut})
    assert np.allclose(sig_full.side[:75], sig_mut.side[:75], equal_nan=True)
    assert np.allclose(sig_full.exit_signal[:75], sig_mut.exit_signal[:75], equal_nan=True)
    assert "prop5k_turtle" in qs.PORTFOLIO_PRESETS
    tfs = {l.tf for l in qs.PORTFOLIO_PRESETS["prop5k_turtle"][2]}
    assert tfs == {"D1", "H4"}


def test_3champ_rules_are_causal_and_preset_valid():
    _, df, spec, _ = _make_leg("ETHUSD", [1000.0 + i * 3.0 + (i % 7) * 5.0 for i in range(110)], 2, 20.0)
    df_mut = df.copy()
    df_mut.iloc[95:, df_mut.columns.get_loc("Close")] = 9000.0
    for fn in (qs.gen_turtle_s1_filt, qs.gen_qullamaggie):
        s1 = fn(df, spec, "D1", {"D1": df})
        s2 = fn(df_mut, spec, "D1", {"D1": df_mut})
        assert np.allclose(s1.side[:95], s2.side[:95], equal_nan=True)
        assert np.allclose(s1.exit_signal[:95], s2.exit_signal[:95], equal_nan=True)
    assert "prop5k_3champ" in qs.PORTFOLIO_PRESETS
    assert len(qs.PORTFOLIO_PRESETS["prop5k_3champ"][2]) == 4
