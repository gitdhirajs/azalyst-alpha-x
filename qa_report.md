# Azalyst Alpha X | Rule audit

**Structural checks pass for 574 records. Full semantic sign-off remains open.** Only the ten narrowly defined components in [scopes.json](audit/scopes.json) may inform runtime calculations. That approval excludes surrounding claims, performance statistics and suggested adaptations. No strategy profitability was tested. The scanner is a reference monitor.

## Evidence and limits

[Rule ledger](audit/rules.json) gives every ID, mapped PDF pages, source word overlap, unmatched numeric tokens, original platform mentions, patch and errata counts. Overlap is a screening aid. Matches do not prove attribution. A missing token can be OCR, rounding, an index, a derived value or an invented threshold. 441 rows have at least one such token. The narrower [threshold scan](audit/thresholds.json) found 1,006 comparisons. 799 numeric magnitudes appear literally, 33 may require scaling and 174 across 93 rules require inspection. This includes spelled-out numbers, reciprocal thresholds, chart-only prices and OCR misses. Magnitude matches alone cannot verify an operator or its meaning. The local evidence viewer (`private/review.html`) pairs each field with ranked source passages. Local private/fields contains the cited evidence, normalized rule and field-by-field candidate discrepancies for each ID. Only structured rule records and review metadata are distributed. Source PDFs and page extracts stay local. [Source hashes](audit/sources.json) pin the inputs.

Checked source arrays, duplicate keys, ordered 14-field schema, required types and nullability, six categories, two codability values, ID patterns, per-file counts, repeated IDs, exact duplicate payloads, numbering within represented groups, explicit cross-references and page bounds. No duplicate payloads, bounds failures or within-group gaps. Douglas 11.2 had the only unresolved ID, now fixed. Separated 36 platform mentions at field level across the raw records, including four Aronson fields. No extra fifth literal MT5 or FundingPips field was found in Aronson. Sizing and generic logic have independent fields. Six conflicts are recorded in [the policy map](audit/conflicts.json). Tags describe research applicability, never permission to alert.

| Source | Records | PDF position from printed p | Changed rows¹ | Numeric review |
|---|---:|---|---:|---:|
| Grimes |40|+16|6|38|
| Lien |19|+16|7|17|
| Volman |13|+9|1|13|
| Raschke / Connors |18|+4|2|16|
| Connors / Alvarez |12|+6 through 72, +4 for 75–80, +2 from 83|5|11|
| Brooks |152|+30, Roman front matter direct|13|104|
| Tharp |67|floor((p+20)/2)|6|50|
| Elder |60|+16|6|43|
| Douglas |14|PDF numbers only, ignore TOC offsets|1|8|
| Aronson |72|+16|10|54|
| Pardo |64|+33|5|47|
| Carver |43|53 files, 161 ranges, 122 symbols|18|40|

¹ 80 rows received field patches, excluding schema normalization, tagging and standalone errata. Every rule has qa_status, qa_patches and author_errata. 757 pages rendered at 150 dpi from books 1–5 (266, 164, 140, 90, 97). Selected visual checks include Grimes 6.1/6.2 and 12.4, Lien 9.16/9.23, Volman 7.3, Street Smarts worksheet and 20.1, Connors pp. 62, 76, 104, 114. Text screening covers all rules including qualitative items. The supplied errata were known in advance. This was not a blinded second-reader review of every claim or every rendered page.

## Primary books and re-extraction queue

- **Grimes** has all eight chapter 6 templates. First-order pivots need the next bar. The failure test can close back inside on the probe or next bar. The monitor recognizes both variants and measures the furthest excursion. A third test warns of weakening rejection without a universal veto. Separate the chapter 10 trade failures and climaxes, chapter 11 stress and journal review (347–372, especially 367–372), and chapter 12 control charts. Chapter 11 p. 357 gives sample-size examples. A 5% significance cutoff is local. The base height on p. 124 and the first partial on p. 186 are illustrations.
- **Lien** covers 11 chapter 9 strategies. ADX above 20 is a preference in the Perfect Order list. A 14-period setting and the ±0.70 correlation veto are local choices. The EUR/GBP example at 0.6634 and 0.6579 risks 55 pips, making 90 pips about 1.64R. Extract relative strength, carry and leverage (165–180), equity links (200–205), portfolio practice (207–214), and individual currency drivers (215–272). Moved the proposed 1.5–2 ATR calibration into local notes. Keep historic news responses, session clocks and correlations contextual.
- **Volman** covers DD, FB, SB, BB, RB, IRB and ARB, plus exits, skips and volume. Re-extract the business and probability discussion in chapters 3 and 5, signal-bar selection, unequal doji extremes, squeeze variants and early scratches. At 10 won versus 6 lost the frictionless break-even rate is 37.5%. The 360 bars per hour veto is an extrapolation. A 70-tick setup cannot be reconstructed from M15 OHLC.
- **Street Smarts** covers Turtle Soup and Plus One, 80–20, Pinball, two-period ROC, Anti, Grail, Gapper, Whiplash, three-day gaps, three subjective climax patterns, Wolfe, morning and larger news reversals, contraction and historical volatility. Split chapters 14 and 17–18 and review news context in 16 and preparation in 23. The appendix statistics listed from p. 203 are absent. Worksheet pivot is 588.25 − 586.70 + 583.85 = 585.40. Preserve Anti 7/4/10, Grail ADX14 above 30 rising with EMA20, Gapper ADX12 with DI28, and the distinction between ID AND NR4 versus HV6/HV100 below 0.5 with ID OR NR4. The log-return estimator is a scanner convention.
- **Connors** p. 62 gives RSI(2) below 5 above MA200 with exit above MA5, 49 signals, 83.6%, 522.92 points. Double 7 p. 76 reports 153 trades, 80.4%, 122.36 points. Checked VIX RSI, TRIN and cumulative results (92, 90 and 78 trades). Preserve the RSI(3) × 2 days vs RSI(2) × 3 days discrepancy. Added nine exit results for 63,101 trades. Inverted short RSI exits are extrapolations. Split combined VIX and short setups. Inspect page-number jumps 73–74 and 81–82 against another copy before inferring lost content. Equity outcomes remain excluded from FX.

## Residual corrections

- Brooks now separates quote conventions, illustrative 4/6 body size and ADR lookback from the source. Repaired figure time, channel gloss and trend-line wording.
- Tharp now uses 1,875 / 531 = 3.53 ATR, 25% in the example, 10.33R net on the stated cattle numbers, no 0.65 candle requirement, and a separate Ch 8 seasonal citation. Cost multiple and 252 sessions are implementation notes.
- Elder uses the current high in the short formula, recent swing clusters for Nic and a configurable lock threshold. Corrected three introductory references. Prior-peak inclusion changes the Nic ranking.
- Douglas now points to R06 and PDF 135 / TOC 189 for thirds or quarters. The stop lock is advisory.
- Aronson now has approximate p of 0.45, corrected WRC step order, strict exceedance, table p. 418, a normal-sample SE reduction of 20.2%, 16.53 reciprocal and the 9.2% vs 18% discrepancy.
- Pardo Table 11.1 independently counts 18/30 positive half-years over 15 years. Repaired SHtex, RSIeix and Introduction. Removed O=351. No cutoff specified for 0.5 < r < 1.
- Carver revision bbf5cf8. Verified paths, line bounds and Python definitions, including the registry assignment. Fixed the module-level _cap_combined_forecast incorrectly qualified as a class method. Exclude carry, relative carry, wings, cross-sectional MR, negative skew, full compounding, amplification and one-period optimizer from live CFD signals.

## Configuration scope

The [example profile](profile.json) defines the model inputs used by the scanner tests. They are local configuration values. Actual contract terms, reset times, fees, restrictions and account status require independent verification. See the [operating guide](README.md#account-and-news-checks) for the effect of missing data.
