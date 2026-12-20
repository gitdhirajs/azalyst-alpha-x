"""Schema and scoped corrections for the 12 source collections."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

RULE_INPUTS = Path(__file__).resolve().parents[1] / "rules" / "raw"

BOOK_FILES: List[Tuple[str, List[str]]] = [
    ("GRIMES", ["GRIMES.json"]),
    ("LIEN", ["LIEN.json"]),
    ("VOLMAN", ["VOLMAN.json"]),
    ("RASCHKE", ["RASCHKE.json"]),
    ("CONNORS", ["CONNORS.json"]),
    ("BROOKS", ["BROOKS_part1.json", "BROOKS_part2.json"]),
    ("THARP", ["THARP.json"]),
    ("ELDER", ["ELDER.json"]),
    ("DOUGLAS", ["DOUGLAS.json"]),
    ("ARONSON", ["ARONSON_part1.json", "ARONSON_part2.json"]),
    ("PARDO", ["PARDO.json"]),
    ("CARVER", ["CARVER.json"]),
]

EXPECTED_KEYS = [
    "rule_id",
    "book_title",
    "citation",
    "category",
    "codability",
    "instruments_timeframes",
    "market_regime_filter",
    "entry_trigger",
    "invalidation_stop_loss",
    "take_profit_or_trail",
    "position_sizing_math",
    "chart_visual_details",
    "exceptions_and_warnings",
    "fundingpips_notes",
]

# Non-destructive in-memory patches from source review (Books 6-11).
QA_PATCHES: Dict[str, Dict[str, str]] = {
    "THARP_CH09_R02": {
        "replace_pair": (
            "max 3.36 ATR",
            "max 3.53 ATR (QA-corrected from Table 9-1 row 5/20/87: 1,875 / 531 = 3.531)",
        ),
        "qa_note": "Corrected Table 9-1 max loser MAE from 3.36 to 3.53 ATR.",
    },
    "DOUGLAS_CH11_R02": {
        "replace_pair": ("DOUGLAS_CH11_R07", "DOUGLAS_CH11_R06"),
        "qa_note": "Fixed broken cross-reference DOUGLAS_CH11_R07 -> DOUGLAS_CH11_R06.",
    },
    "PARDO_CH11_R02": {
        "replace_pair": (
            "19/30 (63%)",
            "18/30 (60.0% in Table 11.1; prose p. 256 misstates 19/30 / 63%)",
        ),
        "qa_note": "Corrected Table 11.1 positive OOS window count from 19/30 to 18/30.",
    },
    "PARDO_CH04_R01": {
        "replace_pair": ("SHex", "SHtex"),
        "qa_note": "Fixed Fig 4.1 label SHex -> SHtex.",
    },
    "PARDO_CH02_R01": {
        "replace_pair": ("Preface (p. 3)", "Introduction (p. 3)"),
        "qa_note": "Fixed front-matter section label.",
    },
    "ARONSON_CH06_R01": {
        "replace_pair": ("p > 0.45", "p ≈ 0.45"),
        "qa_note": "Aligned probability phrasing with p. 278.",
    },
    "ARONSON_CH05_R08": {
        "qa_note": "Source book typo (p. 245): SE(mean) is ~20.2% smaller (~80% OF) SE(median), not 80% smaller.",
    },
    "ARONSON_CH08_R09": {
        "qa_note": "Source book typo (p. 417): 1/6.05 * 100 = 16.53, not 15.38.",
    },
    "ARONSON_CH06_R03": {
        "qa_note": "Source book discrepancy (p. 312): Fig 6.45 shows ~9.2% bias vs text ~18%.",
    },
    "BROOKS_CH13_R01": {
        "replace_pair": (" (Bollinger/Keltner)", ""),
        "qa_note": "Removed unattributed gloss not present in Brooks PDF.",
    },
    "BROOKS_CH01_R02": {
        "replace_pair": ("around 12:30", "around 12:00-12:15"),
        "qa_note": "Adjusted Fig 1.1 peak timestamp from visual render.",
    },
    "BROOKS_CH24_R02": {
        "replace_pair": ("EMA20 TL break", "bull TL break"),
        "qa_note": "Aligned with Brooks p. 418 wording.",
    },
    "ELDER_CH21_R01": {
        "replace_pair": ("Ch 42, p. 174", "Part 8 intro, p. 174"),
        "qa_note": "Corrected Part-intro citation label.",
    },
    "ELDER_CH47_R01": {
        "replace_pair": ("Ch 42, p. 174", "Part 8 intro, p. 174"),
        "qa_note": "Corrected Part-intro citation label.",
    },
    "ELDER_CH38_R01": {
        "replace_pair": (
            "Ch 38, pp. 150-154",
            "Part 7 intro, pp. 150-151; Ch 38, pp. 151-154",
        ),
        "qa_note": "Corrected Part-intro citation label.",
    },
}

# Rules flagged by QA / domain fit as unsuitable for live prop-firm FX/Gold CFD alerts.
SKIP_ON_PROP_CFD = {
    "CARVER_M02_R05",  # futures carry
    "CARVER_M02_R06",  # relative carry
    "CARVER_M02_R07",  # mr_wings (short-gamma)
    "CARVER_M02_R08",  # cross-sectional MR
    "CARVER_M02_R10",  # neg_skew
    "CARVER_M03_R03",  # a_param amplification
    "CARVER_M05_R04",  # full compounding
    "CARVER_M06_R03",  # SLSQP one_period
    "ARONSON_CH03_R04",  # null benchmark H&S
    "ARONSON_CH09_R01",  # 6,402 S&P 500 null benchmark
}
