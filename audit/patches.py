"""Corrections to copies only. Wording is for research, never executable."""

import re
from schema import QA_PATCHES, SKIP_ON_PROP_CFD

LEAK = re.compile(r"\b(?:MT5|Funding.?Pips|MetaTrader\s*5)\b", re.I)
sizing = set(
    """GRIMES_CH08_R04 GRIMES_CH09_R01 LIEN_CH08_R02 VOLMAN_CH16_R01 BROOKS_CH00_R11 BROOKS_CH08_R04 BROOKS_CH16_R05 THARP_CH02_R02 THARP_CH02_R06 THARP_CH03_R01 THARP_CH12_R02 THARP_CH12_R03 THARP_CH12_R04 THARP_CH12_R05 THARP_CH12_R06 ELDER_CH09_R01 ELDER_CH50_R01 ELDER_CH51_R01 ELDER_CH52_R01 DOUGLAS_CH03_R01 DOUGLAS_CH11_R02 ARONSON_CH01_R02 ARONSON_CH09_R02 PARDO_CH05_R04 PARDO_CH05_R08 PARDO_CH05_R09 CARVER_M05_R01 CARVER_M05_R02 CARVER_M05_R03 CARVER_M05_R04 CARVER_M06_R01 CARVER_M07_R01""".split()
)
sizing.update(
    "GRIMES_CH06_R02 GRIMES_CH06_R03 GRIMES_CH06_R05 GRIMES_CH06_R06 GRIMES_CH06_R07 GRIMES_CH06_R08 GRIMES_CH08_R01 GRIMES_CH10_R01 LIEN_CH04_R01 BROOKS_CH02_R07 BROOKS_CH07_R01 BROOKS_CH11_R01 ELDER_CH19_R01".split()
)
sizing.update(f"LIEN_CH09_R{n:02d}" for n in range(2, 12))
reviewed = {
    "ELDER_CH41_R02": "RMS of 21 deviations from EMA and quiet-market context, p. 172",
    "GRIMES_CH06_R01": "Same-bar or following-bar failure test, close and extreme only, pp. 150–152",
    "GRIMES_CH01_R02": "First-order pivot, pp. 15–16",
    "RASCHKE_CH19_R01": "ID/NR4 condition only, pp. 109–110",
    "RASCHKE_CH20_R01": "HV(6)/HV(100) and inside OR NR4, p. 115",
    "THARP_CH12_R04": "Percent-risk unit formula, pp. 292–293",
    "ELDER_CH40_R01": "EMA and histogram slopes, two-screen veto, pp. 162–166",
    "CARVER_M05_R01": "Annual budget divided by 16",
    "CARVER_M01_R01": "Simple EW volatility, 35 days and 10 observations",
    "CARVER_M05_R02": "Cash risk per price unit and volatility scalar",
}


def clean(x):
    i = x["rule_id"]
    b = i.split("_")[0]
    changes = []
    errors = []

    def replace(a, z):
        keys = [k for k, v in x.items() if isinstance(v, str) and a in v]
        if keys:
            for k in keys:
                x[k] = x[k].replace(a, z)
            changes.append(f"{', '.join(keys)} | {a} → {z}")

    def put(k, v, why):
        if x[k] != v:
            x[k] = v
            changes.append(k + " | " + why)

    def note(t):
        x["fundingpips_notes"] += " " + t
        changes.append(t)

    p = QA_PATCHES.get(i, {})
    if "replace_pair" in p:
        replace(*p["replace_pair"])
    if "qa_note" in p and "replace_pair" not in p:
        errors.append(p["qa_note"])
    if i == "GRIMES_CH06_R06":
        put("citation", x["citation"] + "; Ch 5, p. 124", "Base height context")
        replace("(<25% of parent range height", "(often <25% of parent range height")
    if i == "GRIMES_CH06_R08":
        replace(
            "exit at least 50%+ of position at 1R",
            "consider exiting more than half at the first target",
        )
    if i == "GRIMES_CH12_R01":
        put("citation", x["citation"] + "; Ch 11, p. 357", "Sample-size context")
        replace("(one-tailed t-test p-value < 0.05)", "(t-test illustration on p. 392)")
        note("One-tailed p < 0.05 is a research policy, not a book mandate.")
    if i == "LIEN_CH09_R02":
        replace("—calibrate via backtest (e.g., >= 1.5–2 ATR away from SMA20)", "")
        note("1.5–2 ATR away from SMA20 is a proposed calibration only.")
    if i == "VOLMAN_CH15_R01":
        replace(
            "**3× to 13× normal active pace** (normal ~120 bars/hr -> >= 360 bars/hr)",
            "(examples around 3× and 13× the earlier pace)",
        )
        note(
            "360 bars per hour would be a locally derived example, not an absolute news cutoff."
        )
    if i == "CONNORS_CH13_R01":
        replace("; invert for shorts (`close < SMA(5)` or `RSI(2) < 35/30/25`)", "")
        note(
            "RSI(2) 35/30/25 for shorts is an extrapolation. Table p. 114 tests long exits."
        )
    if i == "CONNORS_CH08_R01":
        put("citation", x["citation"] + "; Ch 13, p. 114", "Separate dynamic exits")
    if i == "LIEN_CH09_R08":
        replace("ADX(14) > 20 and rising", "ADX rising, ideally above 20")
        replace("Enter at market/open on candle", "Evaluate entry on candle")
        note(
            "ADX period 14 and entry at the open are conventions, not specified on p. 139."
        )
    if i == "LIEN_CH06_R01":
        put(
            "entry_trigger",
            "Assess direction and magnitude of correlation before combining exposures. Opposite positions in positively related pairs can offset each other, with spread costs still payable.",
            "No universal 0.70 veto on pp. 75–80",
        )
        note("An absolute correlation filter at 0.70 would be a local choice.")
    if i == "GRIMES_CH04_R02":
        put(
            "entry_trigger",
            "Repeated tests with progressively weaker rejection warn of a possible break. The third test is a warning in the illustrated example, not a fixed limit.",
            "Scope to pp. 110–111",
        )
    if i == "GRIMES_CH06_R01":
        replace("Mandatory Reentry Rule", "Strong reentry preference")
    if i == "CARVER_M03_R05":
        replace("ForecastCombine._cap_combined_forecast", "_cap_combined_forecast")
    if i == "BROOKS_CH00_R01":
        for k in (
            "invalidation_stop_loss",
            "take_profit_or_trail",
            "exceptions_and_warnings",
            "entry_trigger",
            "market_regime_filter",
        ):
            x["fundingpips_notes"] += " " + x[k]
            put(
                k,
                None,
                "Pip definition only. Quoting conventions and order logic are local.",
            )
        x["entry_trigger"] = (
            "Treat a pip as the FX tick for this terminology. Ignore extra fractional digits."
        )
        x["market_regime_filter"] = "FX quote conventions"
    if i == "BROOKS_CH08_R03":
        put(
            "position_sizing_math",
            "The body growing from 2 to 4 ticks in a 6-tick bar illustrates a strong close. No fixed minimum.",
            "Remove 0.67 cutoff",
        )
    if b == "BROOKS":
        for k, v in list(x.items())[:-1]:
            if "ADR(14)" in str(v):
                put(k, v.replace("ADR(14)", "ADR(n)"), "Leave lookback unspecified")
                note("14 sessions is an implementation choice only.")
    if i == "THARP_CH04_R04":
        replace("0.25 to 0.35", "0.25")
        replace("+12.5R", "+10.33R net before costs")
        errors.append(
            "Recalculation with the stated $0.75 risk gives 13.33R gross and 10.33R after three 1R losses."
        )
    if i == "THARP_CH07_R03":
        put(
            "position_sizing_math",
            "Open and close near opposite extremes. No fixed body ratio.",
            "Remove 0.65",
        )
    if i == "THARP_CH07_R07":
        replace(" (or Nov 1–May 1 seasonal window)", "")
        replace(" (or May 1)", "")
        put("citation", x["citation"] + "; Ch 8, p. 226", "Separate seasonal example")
        put(
            "exceptions_and_warnings",
            x["exceptions_and_warnings"]
            + " November 1 to May 1 is a separate Ch 8 example.",
            "Scope",
        )
    if i == "THARP_CH08_R06":
        replace(" (252-day)", "")
        note("252 sessions is a convention.")
    if i == "THARP_CH11_R02":
        note("Local cost filter only. " + x["take_profit_or_trail"])
        put("take_profit_or_trail", None, "Remove 2× cost filter")
    if i == "ELDER_CH54_R01":
        replace("High[t-1] + coeff_dn", "High[t] + coeff_dn")
    if i == "ELDER_CH54_R02":
        replace("recent_lows", "recent_cluster_swing_lows")
        replace("recent_highs", "recent_cluster_swing_highs")
        errors.append(
            "Fig 54.1 right uses B without the previous peak A. Sorting all four highs gives A as second, so define the recent cluster before sorting."
        )
    if i == "ELDER_CH54_R04":
        replace("0.60 * target_profit", "lock_trigger * target_profit")
        note("Choose lock_trigger in advance. The $600 illustration is not a rule.")
    if i == "DOUGLAS_CH11_R02":
        replace("133-134", "133-135")
        put(
            "position_sizing_math",
            "For scale-outs, use a quantity divisible by 3 or 4 according to the split. Three contracts or 300 shares are examples.",
            "Scope to exercise, PDF 135",
        )
    if i == "PARDO_CH04_R01":
        replace("RSleix", "RSIeix")
    if i == "PARDO_CH06_R02":
        replace("O=351/etc., ", "")
    if i == "PARDO_CH08_R03":
        replace(
            "drop duplicate if r near +1.0",
            "reject one if r = +1. No cutoff specified for 0.5 < r < 1.0",
        )
    if i == "PARDO_CH11_R02":
        replace(
            "18/30 (60.0% in Table 11.1; prose p. 256 misstates 19/30 / 63%)",
            "18/30 (60.0% over 15 years)",
        )
        errors.append(
            "Table 11.1 covers 15 years and has 18 positive windows. Prose gives 13 years and 19 positives."
        )
    if i == "ARONSON_CH06_R01":
        replace("p>0.45", "p≈0.45")
    if i == "ARONSON_CH05_R08":
        put(
            "entry_trigger",
            "For large normal samples the standard error of the mean is about 79.8% of that of the median. Symmetry alone does not ensure this ratio.",
            "Correct normal approximation",
        )
    if i == "ARONSON_CH08_R09":
        replace("6.05% -> 15.38", "6.05% -> 16.53")
    if i == "ARONSON_CH06_R03":
        replace("bias ≈18%", "bias ≈9.2% in Fig 6.45 (prose ≈18%)")
    if i == "ARONSON_CH06_R07":
        put(
            "entry_trigger",
            """White's Reality Check, pp. 325–326. (1) Retain all rule returns by date. (2) Resample T dates with replacement. (3) Use these same dates for all rules. (4) Center using each original mean. (5) Average adjusted returns by rule. (6) Keep the largest mean. (7) Repeat steps 2–6, e.g. 500+ times. (8) Form the null distribution. (9) Compare with the tested return. (10) Report the fraction strictly exceeding it.""",
            "Align steps including strict exceedance",
        )
        replace("max_boot >= best_rule_mean", "max_boot > best_rule_mean")
    if i in {"ARONSON_CH08_R07", "ARONSON_CH08_R08"}:
        put("citation", x["citation"] + "; p. 418", "Table 8.2")
    if i == "LIEN_CH09_R04":
        errors.append(
            "Fig 9.14. 0.6634 minus 0.6579 is 55 pips. A 90-pip move is 1.64R, not 2R."
        )
    if i == "RASCHKE_CH08_R01":
        errors.append(
            "Worksheet p. 43 uses today minus two sessions ago. The sentence before the worksheet describes subtraction in the opposite order."
        )
    if i == "CONNORS_CH12_R03":
        errors.append(
            "p. 104 uses two days of RSI(3). p. 103 and Fig 12.7 use three days of RSI(2). Do not select one backtest by assumption."
        )
    if i == "CONNORS_CH13_R01":
        put(
            "chart_visual_details",
            "p. 114, 63,101 trades per row. Mean % / win %. Hold 1,3,5 days 0.61/56, 1.76/60, 1.97/59. Seven-day high 2.05/58. Close above MA5, MA10 2.65/70, 2.80/69. RSI2 above 65,70,75 gives 2.76/70, 2.83/70, 2.93/69.",
            "Transcribed nine rows",
        )
    if i == "RASCHKE_CH20_R01":
        note(
            "Log returns and standard deviation convention require independent validation. The appendix is absent from this copy."
        )
    for k, v in list(x.items()):
        if k == "fundingpips_notes" or not LEAK.search(str(v)):
            continue
        x["fundingpips_notes"] += f"\nOriginal implementation context ({k}): " + v
        a = re.sub(
            r" ?(?:FundingPips adaptation:|FundingPips:|For FundingPips|On FundingPips).*",
            "",
            v,
            flags=re.I,
        )
        a = re.sub(
            r" \(MT5 reports tick volume only\)| or meet FundingPips target economics| alongside MT5|, unavailable in standard FX MT5| if automated alongside MT5| \(see FundingPips override below\)",
            "",
            a,
        )
        a = a.replace("automated Python/MT5 model execute", "model identify").replace(
            "MT5 scanner outputs", "system results"
        )
        a = LEAK.sub("platform", a)
        put(
            k,
            a.strip() or "See implementation notes.",
            "Separate platform-specific wording",
        )
    m = x["position_sizing_math"]
    x["formula_or_logic"] = None if i in sizing else m
    if i not in sizing:
        x["position_sizing_math"] = None
    if i == "BROOKS_CH18_R07":
        x["position_sizing_math"], x["formula_or_logic"] = m.split("; ", 1)
    if i == "THARP_CH08_R01":
        x["formula_or_logic"], x["position_sizing_math"] = m.split("; ", 1)
    if i == "BROOKS_CH23_R04" and "Lots =" in str(m):
        x["formula_or_logic"], x["position_sizing_math"] = m.split("; ", 1)
    role = {
        "entry_setup": "scanner_signal",
        "trend_filter": "scanner_signal",
        "execution_guard": "guardrail",
        "exit_rule": "guardrail",
        "macro_news_filter": "guardrail",
        "risk_sizing": "risk_math",
    }[x["category"]]
    if b in ("PARDO", "ARONSON") and i not in sizing:
        role = "validation_gate"
    if i in ("ARONSON_CH03_R04", "ARONSON_CH09_R01"):
        role = "null_benchmark"
    skip = (
        i in SKIP_ON_PROP_CFD
        or b == "CONNORS"
        or i in ("RASCHKE_CH21_R01", "THARP_CH07_R07", "ELDER_CH44_R01")
        or (b == "ARONSON" and "_CH08_" in i)
    )
    fit = (
        "skip"
        if skip
        else "rescale"
        if b in ("VOLMAN", "RASCHKE", "CARVER", "BROOKS", "LIEN")
        else "direct"
    )
    x.update(
        qa_patches=changes,
        author_errata=errors,
        rule_role=role,
        fx_gold_fit=fit,
        verified_scope=reviewed.get(i),
    )
    return x
