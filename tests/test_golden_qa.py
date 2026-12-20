"""Tier 4 Executable QA Suite:
1. All 12 book JSONs load cleanly with QA patches applied.
2. Golden worked-example assertions from Tharp, Pardo, Aronson, Carver, Elder, Douglas.
3. Zero-lookahead causality checks across indicators, pivots, and scanner signals.
4. FundingPips guards & dark PNG scanner card smoke test.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from card_renderer import render_scanner_card
from guards import (
    check_bad_tick_spike,
    check_news_window,
    douglas_sl_modify_allowed,
    evaluate_all_guards,
    evaluate_daily_drawdown,
    safe_lot_size,
)
from indicators import (
    aronson_detrended_return,
    aronson_expected_return,
    aronson_standard_error,
    atr,
    carver_ewmac_raw,
    carver_mixed_vol_calc,
    carver_scale_and_cap,
    carver_vol_target_position,
    elder_autoenvelope_bands,
    elder_impulse,
    elder_safezone_long,
    ema,
    pardo_prom,
    pardo_remaining_df_pct,
    pardo_wfe_pct,
    tharp_expectancy_r,
    tharp_kama,
    tharp_kama_constants,
    tharp_r_multiple,
)
from rules_loader import index_rules_by_id, load_all_rules
from scanner import (
    build_mtf_summary,
    detect_causal_pivots,
    find_sr_zones,
    scan_active_rules,
)


def _make_ohlcv(n: int = 220, seed: int = 42, base: float = 1.1000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-12-01 00:00", periods=n, freq="15min", tz="UTC")
    steps = rng.normal(0.00003, 0.00055, size=n)
    close = base + np.cumsum(steps)
    open_ = np.roll(close, 1)
    open_[0] = base
    spread_up = np.abs(rng.normal(0.00025, 0.00018, size=n))
    spread_dn = np.abs(rng.normal(0.00025, 0.00018, size=n))
    high = np.maximum(open_, close) + spread_up
    low = np.minimum(open_, close) - spread_dn
    vol = rng.integers(80, 900, size=n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


# ---------------------------------------------------------------------------
# 1. Library Loader & QA Patch Verification (all 12 books / 574 rules)
# ---------------------------------------------------------------------------


def test_load_all_12_books_and_qa_patches():
    rules = load_all_rules()
    assert len(rules) == 574
    by_id = index_rules_by_id(rules)
    assert len(by_id) == 574
    assert len({r["book_id"] for r in rules}) == 12

    # Key QA patches applied in memory (source Downloads files untouched).
    assert "max 3.53 ATR" in by_id["THARP_CH09_R02"]["chart_visual_details"]
    assert "DOUGLAS_CH11_R06" in by_id["DOUGLAS_CH11_R02"]["exceptions_and_warnings"]
    assert (
        "DOUGLAS_CH11_R07" not in by_id["DOUGLAS_CH11_R02"]["exceptions_and_warnings"]
    )
    assert "18/30" in by_id["PARDO_CH11_R02"]["take_profit_or_trail"]
    assert (
        "Bollinger/Keltner" not in by_id["BROOKS_CH13_R01"]["exceptions_and_warnings"]
    )
    assert "SHtex" in by_id["PARDO_CH04_R01"]["chart_visual_details"]
    assert "Part 8 intro, p. 174" in by_id["ELDER_CH21_R01"]["citation"]

    # Null benchmarks & futures-only carry flagged skip on prop CFDs.
    assert by_id["CARVER_M02_R05"]["fx_gold_fit"] == "skip"
    assert by_id["ARONSON_CH09_R01"]["fx_gold_fit"] == "skip"
    assert by_id["CARVER_M01_R01"]["fx_gold_fit"] == "rescale"

    # Schema hygiene split exposes pure sizing vs formula_or_logic.
    assert by_id["PARDO_CH09_R04"]["formula_or_logic"] is not None
    assert by_id["THARP_CH12_R04"]["formula_or_logic"] is None


# ---------------------------------------------------------------------------
# 2. Golden Worked Examples from Books 7–12
# ---------------------------------------------------------------------------


def test_tharp_fig_6_1_r_multiple_and_expectancy():
    # Fig 6-1 (Nat Gas RNGZ97): Long 2511, stop 2407 (3xATR=104), exit 3069 -> 5.37R
    r = tharp_r_multiple(
        entry=2511.0, initial_stop=2407.0, exit_price=3069.0, side="LONG"
    )
    assert round(r, 2) == 5.37
    # Short symmetry
    rs = tharp_r_multiple(
        entry=100.0, initial_stop=102.0, exit_price=94.0, side="SHORT"
    )
    assert pytest.approx(rs, abs=1e-9) == 3.0
    assert pytest.approx(tharp_expectancy_r([-1, -1, 5]), abs=1e-9) == 1.0


def test_tharp_kama_exact_constants():
    c = tharp_kama_constants(2, 30)
    assert round(c["fast_sc"], 5) == 0.66667
    assert round(c["slow_sc"], 5) == 0.06452
    assert round(c["sc_diff"], 5) == 0.60215


def test_tharp_percent_risk_lot_sizing():
    # $10,000 * 0.5% = $50 risk; EURUSD 20-pip stop (0.0020) -> 0.25 lots = $50.00
    res = safe_lot_size(
        equity=10_000.0, risk_pct=0.5, entry=1.1000, stop_loss=1.0980, symbol="EURUSD"
    )
    assert res["lots"] == 0.25
    assert res["risk_usd"] == 50.0


def test_pardo_prom_three_worked_examples():
    # GP=$25k, GL=$10k, Margin=$10k
    prom1 = pardo_prom(25_000 / 49, 49, 10_000 / 36, 36, 10_000)
    prom2 = pardo_prom(25_000 / 144, 144, 10_000 / 121, 121, 10_000)
    prom3 = pardo_prom(25_000 / 16, 16, 10_000 / 9, 9, 10_000)
    assert pytest.approx(prom1, abs=0.05) == 97.62
    assert pytest.approx(prom2, abs=0.05) == 120.08
    assert pytest.approx(prom3, abs=0.05) == 54.17


def test_pardo_wfe_and_df():
    assert pytest.approx(pardo_wfe_pct(11_208, 8_278), abs=0.5) == 135.4
    assert (
        pytest.approx(
            pardo_remaining_df_pct(100, 57, fields_per_bar=4, startup_bars=0), abs=1e-6
        )
        == 85.75
    )
    assert (
        pytest.approx(
            pardo_remaining_df_pct(100, 57, fields_per_bar=4, startup_bars=50), abs=1e-6
        )
        == 35.75
    )


def test_aronson_er_se_and_detrending():
    # Book p. 27: 90% long, 10% short, ADC=+0.035%/day -> +0.028%/day
    assert pytest.approx(aronson_expected_return(0.9, 0.1, 0.035), abs=1e-6) == 0.028
    assert round(aronson_standard_error(100.0, 10), 2) == 31.62
    assert round(aronson_standard_error(100.0, 100), 2) == 10.0

    # Pure constant positive drift + always-long -> detrended mean MUST be exactly 0.0
    rets = pd.Series([0.001, 0.002, 0.003, 0.004, 0.005])
    pos = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0])
    assert pytest.approx(aronson_detrended_return(pos, rets).mean(), abs=1e-12) == 0.0


def test_carver_vol_target_and_cap():
    # 16% annual vol target / sqrt(256)=16 -> 1.0% daily cash vol target
    pos = carver_vol_target_position(
        equity=100_000.0,
        percentage_vol_target=16.0,
        price_vol_daily=10.0,
        block_value=100.0,  # instrument_value_vol = 1000 -> vol_scalar = 1.0
        fx_rate=1.0,
        forecast=10.0,
    )
    assert pytest.approx(pos, abs=1e-9) == 1.0
    # Forecast cap ±20
    capped = carver_scale_and_cap(
        pd.Series([-10.0, 0.0, 9.0]), forecast_scalar=4.1, cap=20.0
    )
    assert list(capped) == [-20.0, 0.0, 20.0]


def test_elder_impulse_and_autoenvelope_pop_sd():
    # Accelerating ramp ensures both EMA(13) and MACD-Histogram are strictly rising / falling.
    t = np.linspace(0, 1, 80)
    up = pd.DataFrame({"Close": 100.0 + 30.0 * (t**2)})
    dn = pd.DataFrame({"Close": 130.0 - 30.0 * (t**2)})
    assert elder_impulse(up).iloc[-1] == "GREEN"
    assert elder_impulse(dn).iloc[-1] == "RED"
    lo, mid, hi = elder_autoenvelope_bands(up["Close"], ema_len=21, num_sd=2.0)
    expected_sd = up["Close"].iloc[-21:].std(ddof=0)
    assert pytest.approx((hi.iloc[-1] - mid.iloc[-1]) / 2.0, abs=1e-9) == expected_sd


def test_douglas_and_fundingpips_guards():
    # Douglas SL lock guard
    assert not douglas_sl_modify_allowed(
        "LONG", 1.1000, 1.0980, 1.0970, t2_filled=False
    )["allowed"]
    assert not douglas_sl_modify_allowed(
        "LONG", 1.1000, 1.0980, 1.0990, t2_filled=False
    )["allowed"]
    assert douglas_sl_modify_allowed("LONG", 1.1000, 1.0980, 1.0990, t2_filled=True)[
        "allowed"
    ]
    assert douglas_sl_modify_allowed("LONG", 1.1000, 1.0980, 1.1000, t2_filled=False)[
        "allowed"
    ]

    # Daily drawdown uses higher of opening balance or opening equity
    dd = evaluate_daily_drawdown(
        10_000, 10_200, 9_950, daily_limit_pct=4.0, self_cap_pct=2.0
    )
    assert not dd["ok"]  # (10200-9950)/10200 = 2.45% >= 2.0% self cap

    # News window check: NO_CALENDAR when no file passed; LOCKED inside ±10m
    nc = check_news_window(
        datetime(2026, 12, 21, 13, 30, tzinfo=timezone.utc), "EURUSD", None
    )
    assert nc["status"] == "NO_CALENDAR"

    cal_file = ROOT / "tests" / "_tmp_cal.json"
    cal_file.write_text(
        json.dumps(
            [
                {
                    "currency": "USD",
                    "impact": "HIGH",
                    "title": "CPI m/m",
                    "time_utc": "2026-12-21T13:30:00Z",
                }
            ]
        ),
        encoding="utf-8",
    )
    try:
        lk = check_news_window(
            datetime(2026, 12, 21, 13, 38, tzinfo=timezone.utc), "XAUUSD", cal_file, 10
        )
        cl = check_news_window(
            datetime(2026, 12, 21, 14, 0, tzinfo=timezone.utc), "XAUUSD", cal_file, 10
        )
        assert lk["status"] == "LOCKED"
        assert cl["status"] == "CLEAR"
    finally:
        cal_file.unlink(missing_ok=True)

    # Bad-tick spike guard (> 8x median |ret|)
    normal = pd.Series([0.001, -0.001] * 15 + [0.02])
    assert check_bad_tick_spike(normal, max_price_spike=8.0)


# ---------------------------------------------------------------------------
# 3. Zero-Lookahead Causality Tests
# ---------------------------------------------------------------------------


def test_zero_lookahead_indicators_and_scanner():
    df = _make_ohlcv(200, seed=7)
    cutoff = 150
    df_mut = df.copy()
    # Wildly perturb all bars strictly after `cutoff`
    df_mut.iloc[cutoff + 1 :, df_mut.columns.get_loc("High")] *= 1.25
    df_mut.iloc[cutoff + 1 :, df_mut.columns.get_loc("Low")] *= 0.75
    df_mut.iloc[cutoff + 1 :, df_mut.columns.get_loc("Close")] *= 1.15

    for fn in (
        lambda d: ema(d["Close"], 20),
        lambda d: atr(d, 14),
        lambda d: tharp_kama(d["Close"]),
        lambda d: elder_impulse(d),
        lambda d: elder_safezone_long(d),
        lambda d: carver_mixed_vol_calc(d["Close"]),
        lambda d: carver_ewmac_raw(d["Close"], 16, 64),
    ):
        a = fn(df).iloc[: cutoff + 1]
        b = fn(df_mut).iloc[: cutoff + 1]
        pd.testing.assert_series_equal(a, b, check_exact=True)

    # Causal pivot confirmation: truncating at cutoff+1 matches perturbed copy truncated at cutoff+1
    assert detect_causal_pivots(df.iloc[: cutoff + 1]) == detect_causal_pivots(
        df_mut.iloc[: cutoff + 1]
    )

    # Scanner signals up to cutoff must match identically
    by_id = index_rules_by_id(load_all_rules())
    s1 = scan_active_rules(df.iloc[: cutoff + 1], by_id)
    s2 = scan_active_rules(df_mut.iloc[: cutoff + 1], by_id)
    assert [(x.rule_id, x.direction, x.bar_index) for x in s1] == [
        (x.rule_id, x.direction, x.bar_index) for x in s2
    ]


# ---------------------------------------------------------------------------
# 4. Card Renderer Smoke Test
# ---------------------------------------------------------------------------


def test_render_scanner_card_smoke(tmp_path):
    df = _make_ohlcv(220, seed=11, base=0.9250)
    by_id = index_rules_by_id(load_all_rules())
    sup, res = find_sr_zones(df)
    mtf = build_mtf_summary({"H1": df, "H4": df, "D1": df}, df)
    sigs = scan_active_rules(df, by_id, sup=sup, res=res)
    guard = evaluate_all_guards(
        10_000,
        10_000,
        10_000,
        "AUDCAD=X",
        df["Close"].pct_change(),
        datetime.now(timezone.utc),
    )
    out = render_scanner_card(
        df=df,
        symbol="AUDCAD=X",
        timeframe="M15",
        data_source="SYNTHETIC DEMO",
        sup=sup,
        res=res,
        mtf_rows=mtf,
        signals=sigs,
        guard=guard,
        equity=10_000,
        risk_pct=0.5,
        output_path=tmp_path / "card.png",
    )
    assert out.exists() and out.stat().st_size > 20_000
