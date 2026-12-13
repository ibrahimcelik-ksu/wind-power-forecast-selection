# Larger-GRU robustness check — fixed protocol

Written 2026-12-09, before any result of the larger model was computed. Nothing below is changed after results are seen.

## Question
Does the main external conclusion (both wind-speed rules have a higher one-hour MAE than continuous use of the same
model) still hold when the GRU has more capacity and more training data?

## Model (only these three settings differ from the paper's external GRU)
- Hidden width 32 instead of 8.
- Up to 20 training epochs instead of 10 (checkpoint with the lowest validation MAE, as before).
- Training sample of 12,288 histories per site-year instead of 6,144 (same balanced sampler, same eligibility).
Everything else is unchanged: inputs, normalization, absolute loss, Adam settings, batch 192, seeds 17/41/73 averaged,
the 28-day validation sample of 1,536 histories, clipping to [0, 1.05], persistence, the fixed 5–11 m/s rule and the
turbine-specific 10–90% power-curve rule with the 5–11 m/s fallback.
These settings were chosen once as a capacity check. No other configuration is tried.

## Folds
The 26 annual external folds (Penmanshiel and Kelmarsh 2017–2024, Hill of Towie 2017–2026).

## Primary analysis
One-hour MAE differences, pooled over years per farm:
- fixed rule minus continuous larger GRU,
- power-curve rule minus continuous larger GRU.
Six tests (two rules, three farms), daily-loss test with Bartlett variance to lag six, Holm across the six.
Pointwise 95% intervals: 2,000 within-year circular seven-day block replicates (seed 945).

## Secondary (descriptive)
Continuous larger GRU minus the paper's GRU and minus persistence; power-curve rule minus the equal-count expectation
(farm-day matching); all six leads.

## Reading of the result (stated in advance)
- Conclusion holds: both rules have a higher one-hour MAE than the continuous larger GRU at all three farms.
- Conclusion changes at a farm: a rule has a lower one-hour MAE than the continuous larger GRU with Holm-adjusted p < 0.05.
- Otherwise: mixed, reported as such.
The result is reported to the author as computed, whichever case applies.
