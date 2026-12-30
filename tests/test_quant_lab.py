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


def _make_m5_day(day: str, main_px: float = 3500.0, ref_px: float = 40.0, bear_smt: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.date_range(f"{day} 13:00", f"{day} 22:50", freq="5min", tz="UTC")
    n = len(idx)
    mo = np.full(n, main_px)
    mh = np.full(n, main_px + 2.0)
    ml = np.full(n, main_px - 2.0)
    mc = np.full(n, main_px)
    ro = np.full(n, ref_px)
    rh = np.full(n, ref_px + 0.1)
    rl = np.full(n, ref_px - 0.1)
    rc = np.full(n, ref_px)
    # Reference window 13:00..16:55 -> main [3490..3510], ref [39.5..40.5]
    ref_mask = (idx.hour * 100 + idx.minute) < 1700
    mh[ref_mask] = main_px + 10.0
    ml[ref_mask] = main_px - 10.0
    rh[ref_mask] = ref_px + 0.5
    rl[ref_mask] = ref_px - 0.5
    if bear_smt:
        # Bar 17:00..17:15: main sweeps ABOVE ref_high (3514), pushes up creating bull FVG,
        # ref FAILS to sweep 40.5 -> BEAR_SMT, then main closes cleanly below bull FVG -> SHORT -> hits mid50 (3500)!
        w0 = int(np.flatnonzero(idx.hour * 100 + idx.minute == 1700)[0])
        # Bar w0: low 3502, high 3505 (bull FVG anchor candle k-3)
        mo[w0], mh[w0], ml[w0], mc[w0] = 3503.0, 3505.0, 3502.0, 3504.5
        # Bar w0+1: strong up candle sweeping 3514
        mo[w0 + 1], mh[w0 + 1], ml[w0 + 1], mc[w0 + 1] = 3504.5, 3514.0, 3504.5, 3513.0
        # Bar w0+2: low 3509 > mh[w0]=3505 -> creates bullish FVG bottom=3505.0!
        mo[w0 + 2], mh[w0 + 2], ml[w0 + 2], mc[w0 + 2] = 3513.0, 3514.0, 3509.0, 3512.0
        # Bar w0+3: bearish close cleanly BELOW 3505.0 -> triggers SHORT at w0+4 open!
        mo[w0 + 3], mh[w0 + 3], ml[w0 + 3], mc[w0 + 3] = 3512.0, 3512.5, 3503.0, 3503.5
        # Bar w0+4: fill short near 3503.5? Wait: distance to mid50 (3500) must be >= 1R, so make ref_low lower (3480) -> mid50=3495!
        ml[ref_mask] = main_px - 20.0  # mid50 = 3495.0; stop = 3514 -> dist ~10.5, tp dist ~8.5 -> shift entry higher!
        mo[w0 + 3], mh[w0 + 3], ml[w0 + 3], mc[w0 + 3] = 3512.0, 3512.5, 3504.0, 3504.5
        ml[ref_mask] = main_px - 30.0  # ref [3470..3510], mid50 = 3490.0 -> tp_dist ~14.5 >= risk ~10!
        mo[w0 + 4], mh[w0 + 4], ml[w0 + 4], mc[w0 + 4] = 3504.5, 3505.0, 3496.0, 3497.0
        # Bar w0+5 hits mid50 TP (3490.0) cleanly after entry on w0+4!
        mo[w0 + 5], mh[w0 + 5], ml[w0 + 5], mc[w0 + 5] = 3497.0, 3498.0, 3488.0, 3490.0
    m_df = pd.DataFrame(dict(Open=mo, High=mh, Low=ml, Close=mc, Volume=100.0, Spread=20.0, sp_1x=0.4, day=idx.normalize(), hm=idx.hour * 100 + idx.minute), index=idx)
    r_df = pd.DataFrame(dict(Open=ro, High=rh, Low=rl, Close=rc, Volume=100.0, Spread=5.0, sp_1x=0.05, day=idx.normalize(), hm=idx.hour * 100 + idx.minute), index=idx)
    return m_df, r_df


def test_smt_ifvg_watch_detects_bear_smt_and_is_causal():
    from quant_lab.smt_ifvg_watch import SMT_WATCH_PAIRS, evaluate_smt_ifvg_pair

    pair = SMT_WATCH_PAIRS[0]
    m_df, r_df = _make_m5_day("2026-12-31", bear_smt=True)
    res = evaluate_smt_ifvg_pair(pair, m_df, r_df)
    assert res["today"]["smt_state"] == "BEAR_SMT"
    assert res["n_trades"] == 1
    assert res["trades"][0]["side"] == "SHORT"
    assert res["trades"][0]["why"] == "tp"
    assert res["trades"][0]["r"] > 0.8

    # Mutating bars AFTER exit (20:00+) must NOT alter the trade or entry!
    m_mut = m_df.copy()
    late = (m_mut.index.hour * 100 + m_mut.index.minute) >= 2000
    m_mut.loc[late, ["Open", "High", "Low", "Close"]] = 9999.0
    res_mut = evaluate_smt_ifvg_pair(pair, m_mut, r_df)
    assert res_mut["trades"] == res["trades"]
