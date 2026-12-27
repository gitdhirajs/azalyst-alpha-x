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


def test_mixed_d1_h4_marks_d1_leg_on_intraday_bars():
    # Bug #1 regression: D1 long leg entered on day 0 at 1500 must NOT disappear on H4 04:00..20:00 bars!
    d1_idx = pd.date_range("2025-01-01", periods=4, freq="D", tz="UTC")
    d1_df = pd.DataFrame(
        dict(Open=[1500.0]*4, High=[1510.0]*4, Low=[1490.0]*4, Close=[1500.0]*4, Volume=100.0, Spread=0.0),
        index=d1_idx,
    )
    h4_idx = pd.date_range("2025-01-01", periods=24, freq="4h", tz="UTC")
    h4_c = np.full(24, 1500.0)
    h4_o = np.full(24, 1500.0)
    # Day 2 intraday dip at 08:00 UTC to 1420 (well above stop 1350 -> must appear in equity_curve!)
    h4_o[8] = 1480.0; h4_c[8] = 1420.0
    h4_l = np.minimum(h4_o, h4_c) - 1.0
    h4_h = np.maximum(h4_o, h4_c) + 1.0
    h4_df = pd.DataFrame(
        dict(Open=h4_o, High=h4_h, Low=h4_l, Close=h4_c, Volume=50.0, Spread=0.0),
        index=h4_idx,
    )
    spec = rqe.InstrumentSpec(
        "ETHUSD", "crypto", 0.01, 0.01, 1.0, 0.01, 0.01, 500.0, 100.0, point_usd=1.0,
        base_ccy="ETH", quote_ccy="USD", crypto_fee_bps_rt=0.0,
        swap_long=0.0, swap_short=0.0, swap_mode="disabled", triple_swap_weekday=None,
    )
    d1_side = np.zeros(4); d1_side[0] = 1.0
    d1_stop = np.full(4, np.nan); d1_stop[0] = 1350.0
    d1_sig = rqe.RawSignals(d1_side, np.full(4, np.nan), d1_stop, 0.0, np.zeros(4), max_bars=10)
    h4_sig = rqe.RawSignals(np.zeros(24), np.full(24, np.nan), np.full(24, np.nan), 0.0, np.zeros(24), max_bars=10)
    rules = rqe.AccountRules(
        size=5000.0, daily_pct=5.0, total_pct=10.0, target_pct=9999.0,
        risk_pct=1.0, reduced_pct=1.0, use_reduced_risk=False,
        reserve_pct=0.0, margin_fraction=0.50, use_carver_cap=False,
        use_daily_room_cap=False, sizing_mode="risk_capped_scale",
        inactivity_days=30, min_trading_days=1,
    )
    sc = rqe.CostScenario("zero", 0.0, 0.0, 0.0, 0.0, False)
    res = qs.simulate_shared_portfolio(
        [
            (qs.LegConfig("ETHUSD", "TURTLE_55_20", 1.0, tf="D1"), d1_df, spec, d1_sig),
            (qs.LegConfig("ETHUSD", "TURTLE_55_20", 0.0, tf="H4"), h4_df, spec, h4_sig),
        ],
        rules, sc, max_open_risk_pct=2.0,
    )
    # Bar 8 (2025-01-02 08:00) must reflect the unrealized loss on the D1 leg (~ -80 * lots)
    eq_bar8 = res["equity_curve"][8][1]
    assert eq_bar8 < 4980.0
    assert res["max_dd_pct"] > 0.4


def test_daily_floor_stays_anchored_and_no_stop_double_count():
    # Bug #2 regression: realized intraday loss on H4 must NOT drag daily_floor downward!
    # Also verifies a single 3% stop-out is NOT double-counted as 6% (no false daily_dd breach).
    idx = pd.date_range("2025-01-01", periods=12, freq="4h", tz="UTC")
    o = np.full(12, 1500.0)
    h = np.full(12, 1505.0)
    l = np.full(12, 1495.0)
    c = np.full(12, 1500.0)
    # Bar 2 (day 1, 08:00): hit stop at 1350 -> loss ~$150 (3% on $5k)
    l[2] = 1340.0
    spec = rqe.InstrumentSpec(
        "ETHUSD", "crypto", 0.01, 0.01, 1.0, 0.01, 0.01, 500.0, 100.0, point_usd=1.0,
        base_ccy="ETH", quote_ccy="USD", crypto_fee_bps_rt=0.0,
        swap_long=0.0, swap_short=0.0, swap_mode="disabled", triple_swap_weekday=None,
    )
    side = np.zeros(12); side[1] = 1.0
    stop = np.full(12, np.nan); stop[1] = 1350.0
    sig = rqe.RawSignals(side, np.full(12, np.nan), stop, 0.0, np.zeros(12), max_bars=10)
    rules = rqe.AccountRules(
        size=5000.0, daily_pct=5.0, total_pct=10.0, target_pct=9999.0,
        risk_pct=3.0, reduced_pct=3.0, use_reduced_risk=False,
        reserve_pct=0.0, margin_fraction=0.50, use_carver_cap=False,
        use_daily_room_cap=False, sizing_mode="risk_capped_scale",
        inactivity_days=30, min_trading_days=1,
    )
    sc = rqe.CostScenario("zero", 0.0, 0.0, 0.0, 0.0, False)
    res = qs.simulate_shared_portfolio(
        [(qs.LegConfig("ETHUSD", "TURTLE_55_20", 3.0, tf="H4"), pd.DataFrame(dict(Open=o, High=h, Low=l, Close=c, Volume=50.0, Spread=0.0), index=idx), spec, sig)],
        rules, sc, max_open_risk_pct=5.0, enforce_account_stop=True,
    )
    # Must NOT breach 5% daily DD (true loss is ~3%, NOT double-counted 6%!)
    assert res["outcome"] == "open"
    day1, day2 = res["daily_equity_curve"][0], res["daily_equity_curve"][1]
    assert day1["daily_floor"] == pytest.approx(4750.0, abs=0.05)  # stayed anchored at 5000 * 0.95!
    assert day1["day_drop_pct"] == pytest.approx(3.0, abs=0.1)
    assert day2["daily_floor"] < 4750.0  # resets cleanly on day 2 from lower day-open balance
