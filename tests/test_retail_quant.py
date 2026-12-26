"""Comprehensive pytest suite for Azalyst Alpha X unified retail quant engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import retail_quant_engine as rqe


def _synth_ohlcv(
    n: int = 300, freq: str = "15min", seed: int = 101, start_px: float = 1.1000,
    vol: float = 0.0005, drift: float = 0.0, spread_pts: float = 8.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-05 00:00", periods=n, freq=freq, tz="UTC")
    c = np.maximum(start_px + np.cumsum(rng.normal(drift, vol, size=n)), start_px * 0.2)
    o = np.r_[start_px, c[:-1]]
    h = np.maximum(o, c) + np.abs(rng.normal(vol * 0.6, vol * 0.3, size=n))
    l = np.maximum(np.minimum(o, c) - np.abs(rng.normal(vol * 0.6, vol * 0.3, size=n)), 1e-6)
    return pd.DataFrame(dict(Open=o, High=h, Low=l, Close=c, Volume=100.0, Spread=spread_pts), index=idx)


EURUSD = rqe.default_instrument_spec("EURUSD", "forex")
BTCUSD = rqe.default_instrument_spec("BTCUSD", "crypto")
SPX500 = rqe.default_instrument_spec("SPX500", "equity_indices")


def test_disallowed_timeframe_rejected():
    df = _synth_ohlcv(30, "5min")
    with pytest.raises(ValueError):
        rqe.normalize_ohlcv(df, "M5")
    with pytest.raises(ValueError):
        rqe.normalize_ohlcv(df, "TICK")


def test_resample_drops_incomplete_buckets_and_asof_is_strict():
    df = _synth_ohlcv(14, "15min")
    h1_full = rqe.resample_causal(df.iloc[2:], "M15", "H1", require_full_bucket=True)
    assert list(h1_full.index.strftime("%H:%M")) == ["01:00", "02:00"]
    ser = rqe.asof_htf_series(h1_full["Close"], "H1", df.index)
    assert pd.isna(ser.loc["2026-01-05 01:45:00+00:00"])
    assert ser.loc["2026-01-05 02:00:00+00:00"] == pytest.approx(h1_full.loc["2026-01-05 01:00:00+00:00", "Close"])


def test_ohlc_envelope_and_forming_bar_cutoff():
    df = _synth_ohlcv(10, "15min")
    clean = rqe.normalize_ohlcv(df, "M15", now_utc=df.index[-1])
    assert clean.index[-1] == df.index[-2]
    bad = df.copy()
    bad.iloc[3, bad.columns.get_loc("High")] = bad.iloc[3]["Low"] - 0.001
    with pytest.raises(ValueError):
        rqe.normalize_ohlcv(bad, "M15")


def test_spike_guard_no_false_positive_on_flat_plus_one_tick():
    idx = pd.date_range("2026-01-05", periods=40, freq="15min", tz="UTC")
    c = pd.Series(1.1000, index=idx)
    c.iloc[-1] = 1.100001
    assert not rqe.causal_spike_flags(c, max_mult=8.0, rel_floor=1e-6).iloc[-1]
    c.iloc[-1] = 1.1020
    assert bool(rqe.causal_spike_flags(c, max_mult=8.0, rel_floor=1e-6).iloc[-1])


def test_news_strict_checks_currency_coverage():
    ts = pd.Timestamp("2026-01-05 13:30:00Z")
    eur_only = [dict(currency="EUR", impact="HIGH", title="ECB", time_utc="2026-01-06T12:00:00Z")]
    assert rqe.check_news_strict(ts, "USDJPY", "forex", eur_only, 5, covered_currencies=["EUR"]) == "NO_CALENDAR"
    assert rqe.check_news_strict(ts, "BTCUSD", "crypto", eur_only, 5, covered_currencies=["EUR"]) == "NO_CALENDAR"
    usd_ev = [dict(currency="USD", impact="HIGH", title="CPI", time_utc="2026-01-05T13:33:00Z")]
    assert rqe.check_news_strict(ts, "BTCUSD", "crypto", usd_ev, 5, covered_currencies=["USD"]) == "LOCKED"
    assert rqe.check_news_strict(ts + pd.Timedelta(minutes=15), "EURUSD", "forex", usd_ev, 5, covered_currencies=["EUR", "USD"]) == "CLEAR"


def test_crypto_fee_uses_point_usd_not_contract_size():
    s1 = rqe.InstrumentSpec("BTCUSD", "crypto", 0.01, 0.01, 1.0, 0.01, 0.01, 10.0, 1.0, 1.0, crypto_fee_bps_rt=4.0)
    s2 = rqe.InstrumentSpec("BTCUSD", "crypto", 0.01, 0.01, 10.0, 0.01, 0.01, 10.0, 1.0, 1.0, crypto_fee_bps_rt=4.0)
    assert rqe.roundtrip_fee_usd(s1, 90_000.0, 1.0, rqe.COST_SCENARIOS["base"]) == pytest.approx(36.0)
    assert rqe.roundtrip_fee_usd(s1, 90_000.0, 1.0, rqe.COST_SCENARIOS["base"]) == rqe.roundtrip_fee_usd(s2, 90_000.0, 1.0, rqe.COST_SCENARIOS["base"])


def test_lien_double_zero_no_np_roll_wraparound_and_no_same_bar_tp():
    df = _synth_ohlcv(50, "15min", seed=12, start_px=1.1010, vol=0.0002, spread_pts=5.0)
    df.iloc[:24, :4] = 1.1050
    df.iloc[24, :4] = [1.1020, 1.1025, 1.1001, 1.1002]
    df.iloc[25, df.columns.get_loc("Low")] = 1.0990
    df.iloc[25, df.columns.get_loc("High")] = 1.1050
    df.iloc[25, df.columns.get_loc("Close")] = 1.1040
    df.iloc[-1, :4] = [1.1000, 1.1010, 1.0980, 1.1005]
    sig_full = rqe.gen_lien_round_level(df, EURUSD, "M15", {})
    sig_trunc = rqe.gen_lien_round_level(df.iloc[:30], EURUSD, "M15", {})
    assert sig_full.side[0] == 0.0
    np.testing.assert_array_equal(sig_full.side[:30], sig_trunc.side)
    res = rqe.simulate_single(df, EURUSD, "M15", "LIEN_DOUBLE_ZERO", sig_full, scenario=rqe.COST_SCENARIOS["base"])
    for tr in res.trades:
        if tr.entry_time == str(df.index[25]) and tr.exit_reason == "target":
            assert tr.exit_time != tr.entry_time


def test_short_stop_uses_ask_high_not_bid_high():
    idx = pd.date_range("2026-01-05 00:00", periods=5, freq="15min", tz="UTC")
    df = pd.DataFrame(dict(
        Open=[1.1000] * 5, High=[1.1002, 1.1002, 1.1019, 1.1002, 1.1002],
        Low=[1.0998, 1.0998, 1.0995, 1.0998, 1.0998], Close=[1.1000] * 5,
        Volume=100.0, Spread=20.0,  # 20 pts = 0.00020 -> Ask high = 1.1021 >= SL 1.1020
    ), index=idx)
    sig = rqe.RawSignals(np.array([0., -1., 0., 0., 0.]), np.full(5, np.nan), np.array([np.nan, 1.1020, np.nan, np.nan, np.nan]), 2.0, np.zeros(5))
    res = rqe.simulate_single(df, EURUSD, "M15", "TEST_SHORT", sig, rules=rqe.AccountRules(use_carver_cap=False))
    assert len(res.trades) == 1 and res.trades[0].exit_reason == "stop" and res.trades[0].exit_time == str(idx[2])


def test_non_usd_quote_fx_default_refuses_silent_100k():
    usdjpy = rqe.default_instrument_spec("USDJPY", "forex")
    assert math.isnan(usdjpy.point_usd)
    lots, _, why = rqe.size_position(5000, 5000, 4750, 5000, 0, 150.0, 149.8, 0.01, 1.0, usdjpy, rqe.AccountRules(), rqe.COST_SCENARIOS["base"])
    assert lots == 0.0 and why == "invalid_point_usd"


@pytest.mark.parametrize("strat_key", list(rqe.STRATEGY_REGISTRY.keys()))
def test_all_strategies_strictly_causal(strat_key):
    df = _synth_ohlcv(260, "1h", seed=33, start_px=1.1000, vol=0.0012)
    htf = {"H4": rqe.resample_causal(df, "H1", "H4"), "D1": rqe.resample_causal(df, "H1", "D1")}
    cut = 180
    df_mut = df.copy(); df_mut.iloc[cut:, :4] *= 3.5
    htf_mut = {"H4": rqe.resample_causal(df_mut, "H1", "H4"), "D1": rqe.resample_causal(df_mut, "H1", "D1")}
    kw = {"htf_mode": "elder_permit"} if strat_key == "GRIMES_FT" else {}
    s1 = rqe.STRATEGY_REGISTRY[strat_key](df, EURUSD, "H1", htf, **kw)
    s2 = rqe.STRATEGY_REGISTRY[strat_key](df_mut, EURUSD, "H1", htf_mut, **kw)
    np.testing.assert_array_equal(s1.side[:cut], s2.side[:cut])
    np.testing.assert_allclose(s1.stop_price[:cut], s2.stop_price[:cut], equal_nan=True)
    np.testing.assert_allclose(s1.entry_price[:cut], s2.entry_price[:cut], equal_nan=True)
    pd.testing.assert_series_equal(rqe.tag_market_stage(df).iloc[:cut], rqe.tag_market_stage(df_mut).iloc[:cut])
    pd.testing.assert_series_equal(rqe.causal_spike_flags(df["Close"]).iloc[:cut], rqe.causal_spike_flags(df_mut["Close"]).iloc[:cut])


def test_sizing_modes_carver_calendar_and_no_round_up():
    r_min, r_sc = rqe.AccountRules(sizing_mode="min_lot_only"), rqe.AccountRules(sizing_mode="risk_capped_scale")
    l_min, _, w1 = rqe.size_position(5000, 5000, 4750, 5000, 0, 1.1000, 1.0980, 0.00002, 0.005, EURUSD, r_min, rqe.COST_SCENARIOS["base"])
    l_sc, _, w2 = rqe.size_position(5000, 5000, 4750, 5000, 0, 1.1000, 1.0980, 0.00002, 0.005, EURUSD, r_sc, rqe.COST_SCENARIOS["base"])
    assert (w1, l_min, w2, l_sc) == ("ok", 0.01, "ok", 0.02)
    l_blk, _, wb = rqe.size_position(4764, 4764, 4750, 4764, 0, 1.1000, 1.0980, 0.00002, 0.005, EURUSD, r_min, rqe.COST_SCENARIOS["base"])
    assert (l_blk, wb) == (0.0, "min_lot_exceeds_limit")
    assert BTCUSD.trading_days_per_year == 365.0 and EURUSD.trading_days_per_year == 256.0
    wed, thu, fri, sat = (pd.Timestamp(d, tz="UTC") for d in ("2026-01-07", "2026-01-08", "2026-01-09", "2026-01-10"))
    assert rqe.compute_overnight_swap_usd(EURUSD, 1, wed, thu, 1.1, 100_000, rqe.COST_SCENARIOS["base"]) == pytest.approx(3 * rqe.compute_overnight_swap_usd(EURUSD, 1, thu, fri, 1.1, 100_000, rqe.COST_SCENARIOS["base"]))
    assert rqe.compute_overnight_swap_usd(SPX500, 1, fri, sat, 5000.0, 1.0, rqe.COST_SCENARIOS["base"]) == pytest.approx(3 * rqe.compute_overnight_swap_usd(SPX500, 1, thu, fri, 5000.0, 1.0, rqe.COST_SCENARIOS["base"]))
    assert rqe.compute_overnight_swap_usd(BTCUSD, 1, wed, thu, 90_000.0, 1.0, rqe.COST_SCENARIOS["base"]) == pytest.approx(rqe.compute_overnight_swap_usd(BTCUSD, 1, thu, fri, 90_000.0, 1.0, rqe.COST_SCENARIOS["base"]))
    # Full week Mon->Mon FX charges 7 nights (not 9); Fri->Mon index charges 3 (not 5)
    mon, next_mon = pd.Timestamp("2026-01-05", tz="UTC"), pd.Timestamp("2026-01-12", tz="UTC")
    assert rqe.compute_overnight_swap_usd(EURUSD, 1, mon, next_mon, 1.1, 100_000, rqe.COST_SCENARIOS["base"]) == pytest.approx(7 * rqe.compute_overnight_swap_usd(EURUSD, 1, thu, fri, 1.1, 100_000, rqe.COST_SCENARIOS["base"]))
    assert rqe.compute_overnight_swap_usd(SPX500, 1, fri, next_mon, 5000.0, 1.0, rqe.COST_SCENARIOS["base"]) == pytest.approx(3 * rqe.compute_overnight_swap_usd(SPX500, 1, thu, fri, 5000.0, 1.0, rqe.COST_SCENARIOS["base"]))


def test_gap_through_stop_triggers_daily_dd_breach():
    idx = pd.date_range("2026-01-05 00:00", periods=6, freq="1h", tz="UTC")
    df = pd.DataFrame(dict(
        Open=[1.1, 1.1, 1.1, 0.8, 0.8, 0.8], High=[1.1005, 1.1005, 1.1005, 0.801, 0.801, 0.801],
        Low=[1.0995, 1.0995, 1.0995, 0.799, 0.799, 0.799], Close=[1.1, 1.1, 1.1, 0.8, 0.8, 0.8],
        Volume=100.0, Spread=5.0,
    ), index=idx)
    sig = rqe.RawSignals(np.array([0., 1., 0., 0., 0., 0.]), np.full(6, np.nan), np.array([np.nan, 1.098, np.nan, np.nan, np.nan, np.nan]), 2.0, np.zeros(6))
    res = rqe.simulate_single(df, EURUSD, "H1", "GAP_TEST", sig, rules=rqe.AccountRules(use_carver_cap=False), enforce_account_stop=True)
    assert res.account_outcome in ("daily_dd", "total_dd") and res.trades[0].net_usd < -250.0


def test_cost_stress_monotonically_reduces_pnl():
    df = _synth_ohlcv(500, "1h", seed=77, start_px=1.1000, vol=0.0010, spread_pts=10.0)
    sig = rqe.gen_random_null(df, EURUSD, "H1", {}, prob=0.08, seed=7)
    rb = rqe.simulate_single(df, EURUSD, "H1", "NULL_RANDOM", sig, rules=rqe.AccountRules(use_carver_cap=False), scenario=rqe.COST_SCENARIOS["base"])
    r2 = rqe.simulate_single(df, EURUSD, "H1", "NULL_RANDOM", sig, rules=rqe.AccountRules(use_carver_cap=False), scenario=rqe.COST_SCENARIOS["stress_2x"])
    r3 = rqe.simulate_single(df, EURUSD, "H1", "NULL_RANDOM", sig, rules=rqe.AccountRules(use_carver_cap=False), scenario=rqe.COST_SCENARIOS["stress_3x_news"])
    assert len(rb.trades) >= 10 and rb.end_balance >= r2.end_balance >= r3.end_balance


def test_purged_walk_forward_enforces_embargo_gap():
    idx = pd.date_range("2025-01-01", periods=500, freq="D", tz="UTC")
    splits = rqe.purged_walk_forward_splits(idx, train_days=180, test_days=60, step_days=60, embargo_days=5)
    assert len(splits) >= 4
    for tr_s, tr_e, te_s, te_e in splits:
        assert tr_s < tr_e < te_s < te_e and (te_s - tr_e) >= pd.Timedelta(days=5)


def test_dsr_bonferroni_bhy_properties():
    r = np.random.default_rng(1).normal(0.0005, 0.005, size=250)
    assert rqe.deflated_sharpe_ratio(r, 1) >= rqe.deflated_sharpe_ratio(r, 50) >= rqe.deflated_sharpe_ratio(r, 500)
    raw = [0.001, 0.02, 0.04, 0.50]
    assert rqe.adjust_pvalues_bonferroni(raw) == pytest.approx([0.004, 0.08, 0.16, 1.0])
    bhy = rqe.adjust_pvalues_bhy(raw)
    assert all(q >= p and 0.0 <= q <= 1.0 for p, q in zip(raw, bhy)) and bhy[0] <= bhy[1] <= bhy[2] <= bhy[3]


def test_verdict_tree_rejects_fragile_and_cost_failing():
    assert rqe.assign_verdict(10, 50, 2.0, 0.5, 1.0, 0.99, 0.001, 30, 0.9)[0] == "NEEDS_DATA"
    assert rqe.assign_verdict(60, 50, 2.0, 0.5, 1.0, 0.99, 0.001, -5.0, 0.9)[0] == "REJECT"
    assert rqe.assign_verdict(60, 50, 2.0, 0.5, 1.0, 0.99, 0.001, 20.0, 0.3)[0] == "REJECT"
    assert rqe.assign_verdict(60, 50, 2.0, 0.5, 5.5, 0.99, 0.001, 20.0, 0.9)[0] == "REJECT"
    assert rqe.assign_verdict(60, 50, 2.0, 0.5, 1.5, 0.70, 0.001, 20.0, 0.9)[0] == "NEEDS_DATA"
    assert rqe.assign_verdict(60, 50, 2.0, 0.5, 1.5, 0.96, 0.01, 20.0, 0.8)[0] == "PASS_FOR_PAPER_WATCH"


def test_matrix_runner_end_to_end_outputs(tmp_path):
    df_h1 = _synth_ohlcv(900, "1h", seed=202, start_px=1.1000, vol=0.0012, spread_pts=6.0)
    df_d1 = rqe.resample_causal(df_h1, "H1", "D1")
    datasets = {
        ("EURUSD", "H1"): (df_h1, EURUSD, {"H4": rqe.resample_causal(df_h1, "H1", "H4"), "D1": df_d1}),
        ("EURUSD", "D1"): (df_d1, EURUSD, {"D1": df_d1}),
    }
    configs = [
        ("GRIMES_FT", dict(lookback=120, rr=1.0, stop_buffer_atr=0.10), [dict(lookback=80, rr=1.0), dict(lookback=160, rr=1.0)]),
        ("PARDO_SURGE", dict(k_up=0.55, k_dn=0.75, range_n=3, stop_atr=2.0), [dict(k_up=0.50, k_dn=0.70), dict(k_up=0.60, k_dn=0.80)]),
        ("NULL_RANDOM", dict(prob=0.05, seed=99), []),
    ]
    out = rqe.run_experiment_matrix(datasets, configs, rules=rqe.AccountRules(use_carver_cap=False), output_dir=tmp_path)
    assert out["m_trials_including_grid"] == 14 and len(out["rows"]) == 6
    assert (tmp_path / "verdicts.json").exists() and (tmp_path / "results.csv").exists()
    assert "Total trials (incl. plateau grid): **14**" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_close_confirmed_eliminates_amb_drop_bias():
    df = _synth_ohlcv(2500, "1h", seed=404, start_px=20000.0, vol=15.0, drift=0.0, spread_pts=2.0)
    spec = rqe.InstrumentSpec("NDX100", "equity_indices", 0.1, 0.1, 1.0, 0.1, 0.1, 50.0, 5.0, 1.0)
    sig_causal = rqe.gen_raschke_id_nr4(df, spec, "H1", {}, mode="id_nr4")
    assert sig_causal.ambiguous.size == 0
    assert not sig_causal.is_resting_intrabar
    res_causal = rqe.simulate_single(df, spec, "H1", "IDNR4_CAUSAL", sig_causal, rules=rqe.AccountRules(use_carver_cap=False))
    assert res_causal.counts["ambiguous"] == 0
    sig_pardo = rqe.gen_pardo_momentum_surge(df, spec, "H1", {})
    assert sig_pardo.ambiguous.size == 0
    assert not sig_pardo.is_resting_intrabar


def test_p1_shortlist_registry_spread_floor_stress_replay_and_null_seed():
    import json
    from pathlib import Path

    # #1: forward_watch_shortlist.json params must NOT crash registries with TypeError
    import wave2_book_rules as w2
    w2_map = {name: fn for name, fn, _ in w2.WAVE2_STRATS}
    sl = json.loads(Path("forward_watch_shortlist.json").read_text(encoding="utf-8"))
    assert sl["crypto_account_restriction"]["allowed_symbols"] == ["ETHUSD", "BTCUSD"]
    df = _synth_ohlcv(260, "1h", seed=505, start_px=20000.0, vol=20.0, spread_pts=0.0)
    df = df[df.index.dayofweek < 5]
    ndx = rqe.InstrumentSpec("NDX100", "equity_indices", 0.1, 0.1, 1.0, 0.1, 0.1, 50.0, 5.0, 1.0)
    for leg in sl["primary_paper_watch"]:
        spec = rqe.default_instrument_spec(leg["symbol"], leg["asset_class"])
        if leg["strategy"] in rqe.STRATEGY_REGISTRY:
            sig = rqe.STRATEGY_REGISTRY[leg["strategy"]](df, spec, leg["timeframe"], {}, **leg["params"])
        elif leg["strategy"] in w2_map:
            sig = w2_map[leg["strategy"]](df, spec, leg["timeframe"], {}, **w2.WAVE2_STRATS[[n for n, _, _ in w2.WAVE2_STRATS].index(leg["strategy"])][2])
        else:
            raise AssertionError(f"Unknown strategy {leg['strategy']}")
        assert len(sig.side) == len(df)
    with pytest.raises(ValueError):
        rqe.STRATEGY_REGISTRY["RASCHKE_IDNR4"](df, ndx, "H1", {}, mode="hv_squeeze")

    # #2: replay_stress_on_base_fills keeps exact base trade count and stress_2x <= base
    assert rqe.COST_SCENARIOS["stress_2x"].swap_mult == 2.0
    sig_r = rqe.gen_random_null(df, ndx, "H1", {}, prob=0.10, seed=11)
    rb = rqe.simulate_single(df, ndx, "H1", "NULL_RANDOM", sig_r, rules=rqe.AccountRules(use_carver_cap=False))
    r2 = rqe.replay_stress_on_base_fills(rb, df, ndx, "H1", sig_r, rules=rqe.AccountRules(use_carver_cap=False), scenario=rqe.COST_SCENARIOS["stress_2x"])
    assert len(r2.trades) == len(rb.trades) and r2.end_balance <= rb.end_balance + 1e-9

    # #3: Spread==0 uses realistic symbol/asset spread floor (1.8 pts NDX100, 1.2 pips FX, 15 bps crypto)
    assert rqe.spread_floor_price(ndx) == pytest.approx(1.8)
    assert rqe.spread_floor_price(EURUSD) == pytest.approx(0.00012)
    xrp = rqe.default_instrument_spec("XRPUSD", "crypto")
    assert rqe.spread_floor_price(xrp, ref_price=0.50) == pytest.approx(0.00075)
    assert rqe.spread_floor_price(BTCUSD, ref_price=90_000.0) == pytest.approx(135.0)

    # #5: Non-crypto daily_returns excludes Sat/Sun zero-padding rows
    assert all(d.weekday() < 5 for d in rb.daily_returns.index)

    # #7: Independent per-symbol NULL_RANDOM seeds
    s_a = rqe.gen_random_null(df, ndx, "H1", {}, prob=0.10, seed=20261225)
    s_b = rqe.gen_random_null(df, SPX500, "H1", {}, prob=0.10, seed=20261225)
    assert not np.array_equal(s_a.side, s_b.side)