# Text-Alpha Search: Corners A & B (RV and Rates) — Both Null

> After the late-fusion rebuild re-confirmed FOMC text is null for **equity** direction
> and magnitude (page 24), two economically-motivated channels remained un-tested: the
> **second moment** (realized volatility) and the **front of the rates curve**. Both were
> given a pre-registered, well-powered shot. Both are null. This page records them and
> reconciles the result with the published literature that reports text-sentiment gains.

## Why these two corners (and not more equity tests)

Directional bets on a public, instantly-priced FOMC statement are dead on arrival — the
efficient-market objection, confirmed repeatedly (pages 17, 18, 24). Two things survive that
objection and were therefore worth one disciplined test each:

1. **Volatility, not direction** (Corner A). Vol is forecastable (clustering) and carries a
   risk premium that is not arbitraged like a directional bet. Our one positive DL result is
   here — the QLIKE-DLq ensemble beats HAR on RV (page 22). And we serve a **certainty axis**
   (textual hedging). "The Fed sounded uncertain → wider realized vol" is a second-moment claim.
2. **Rates, not equities** (Corner B). The Fed mechanically controls the short rate and steers
   the 1Y–2Y through forward guidance; the text *is* the policy signal for the front of the
   curve. The drift study (page 23) found a weak, multiplicity-uncorrected 2Y lead.

Both were **pre-registered before any result was inspected** (hypothesis, leak-safe feature,
baseline, metric, multiplicity correction, and hit/null rule fixed in advance), in
`docs/research/corner-a-*.md` and `docs/research/corner-b-*.md`.

## Corner A — textual uncertainty → realized volatility: NULL

- **Design.** Add one leak-safe column, `u = P(uncertain) − P(certain)` (multi-axis certainty
  axis, as-of forward-filled), to the validated QLIKE-DLq RV ensemble. Paired walk-forward,
  300 epochs × 5 seeds × 5 folds, horizons 1/5/22, cells = {full, post-FOMC}, Bonferroni over 6.
- **Harness validated.** The baseline reproduced the beat-HAR edge at every horizon
  (h1 QLIKE 0.197 vs 0.223; h5 0.198 vs 0.219; h22 0.327 vs 0.360).
- **Increment: null.** ΔQLIKE ∈ [−0.009, +0.001] across all 6 cells; **0/6 hits**; every
  Bonferroni CI straddles zero; deltas mostly slightly negative.
- **Why.** Textual uncertainty is collinear with the high-vol regime HAR already reads through
  its own lags and realized measures (rs±, bv, rq, parkinson). Once the model knows realized
  vol is elevated, "the statement sounded uncertain" adds no *incremental* information.

## Corner B — FOMC stance → short-end yield reaction: NULL

- **Design.** Event study, n=150 statements / 110 OOS. Predict the 1-day and 5-day reaction of
  the 2Y and 1Y Treasury yield from a pre-meeting OLS baseline (yield momentum, level, realized
  yield vol) with vs without stance `s = P(hawk) − P(dove)` (std 0.58, full dovish↔hawkish
  swing). Walk-forward by event; Diebold–Mariano on squared-error diff; Bonferroni over 4 cells.
- **Increment: null.** Adding stance makes the forecast **worse** in all 4 cells (ΔMSE < 0);
  DM p ∈ [0.19, 0.68], wrong sign; directional accuracy ~50% (coin flip) with and without text.
  The OLS baseline itself loses to "predict zero" in 3/4 cells — short-end reactions are
  near-unforecastable, and stance adds nothing.
- **Power.** Strong feature variation + 110 OOS events → the null is informative, not weak.

## Bottom line

**FOMC text is null for forecasting across every channel we can economically motivate:**
equity direction, equity magnitude, volume (HAR dominates, page 25), realized volatility
(Corner A), and short-end rates (Corner B). Text remains genuinely valuable as **description**
(stance / certainty / forward-looking labels, semantic diff, XAI) — that is not killed by any
of this. Only **text-as-market-predictor** is null. The project's one forecasting edge is the
QLIKE-DLq RV ensemble (page 22), which uses no text.

## Reconciliation with the published literature

Several recent papers report FOMC/central-bank-sentiment gains with Diebold–Mariano
significance (Kim–Noh–Choi 2026 hybrid transformer; Sakdibhornssup 2025 FinBERT-LSTM vs ARIMAX;
an NLP CPI-nowcasting Ridge study 2025; Hilscher–Nabors–Raviv 2024 / Kostyra 2024 on yields).
Our null is **not** in conflict with them once five things are controlled — and the differences
are exactly what a pre-registered, strong-baseline design is built to expose:

1. **Baseline strength.** Our tests measure the *incremental* lift over a **strong** baseline
   (HAR + realized measures; the already-winning QLIKE ensemble; yield momentum; full market
   history). The cited papers beat **weak** baselines — Random Walk, AR(1), ARIMAX, "single
   data source / traditional time series." Against a weak baseline almost any informative
   feature helps, often because the text *proxies* market/macro state the weak baseline lacks.
   Our baselines already contain that state, so the text adds nothing on top.

2. **Target.** The cleanest published wins are on **macro nowcasting** (CPI surprises) and
   **bond yields vs RW** — not equity prices. We tested the yields claim directly (Corner B,
   our strongest-prior channel) with a strong design, and it was null; the published yield
   gains are small RMSFE improvements over RW that a regime/level proxy can produce.

3. **News ≠ FOMC text.** Two of the papers use **continuous news sentiment** (high-frequency,
   broad, always-updating), not 8-meetings/year FOMC statements. That is a richer, different
   signal. Our null is specifically about *FOMC* text. Continuous news sentiment on direction
   is a genuinely **untested cell** here — a different project, not a contradiction.

4. **Multiplicity + publication bias.** A single DM `p<0.05` on one chosen horizon/period/config
   is exactly the artifact our Bonferroni-corrected, multi-cell, pre-registered design filters.
   The late-fusion rebuild (page 24) produced one such "significant" cell (daily direction at
   `pca_k=12`, p=0.0075) that **vanished** at k=8 (p=0.57) and k=24 (p=0.40) — published alone,
   that one cell would read as "FinBERT beats baseline, DM p<0.01." We caught it as multiplicity.

5. **Leak discipline.** Walk-forward + embargo + train-only fitting of every transform. Many
   pipelines align sentiment to same-day returns or use encoders trained over the test period;
   subtle look-ahead inflates apparent skill.

**Net:** the literature's gains are largely against weak baselines, on different targets, often
with broader news data, and without multiplicity/pre-registration discipline. Where the
literature is strongest (yields), we tested it head-on and found null. The one honest residual
gap — *continuous news sentiment for equity direction* — is a different data programme, not a
refutation of the FOMC-text null established here.

## Corners C & D — the two follow-up shots (calibration, and the original FX target)

After A & B, two genuinely-untested angles remained; both were pre-registered and run.

**Corner C — does textual uncertainty predict *when* the RV forecast is unreliable (calibration)?**
A different, second-order question: not the vol level, but the magnitude of the forecast's own
error. Add `u = P(unc) − P(cert)` to a baseline predicting `|residual|` of the fixed QLIKE-DLq
forecast, paired walk-forward, DM, Bonferroni over 3 horizons, plus a conditional-coverage check.
**Result: a technical hit at h1 only** (DM p=0.003, ΔMSE +0.26%, constant band under-covers
slightly more on high-`u` days) — the project's *first* formally-passing pre-registered text
result. But it is **tiny and horizon-fragile**: h5 is flat with its coverage gap running backwards,
h22 is null, and the h1 effect is economically negligible. A 1-day calibration flicker, not an edge.

**Corner D — does FOMC text help dollar-index (FX) volatility?** Closes the project's *original*
(but never-tested) target. DXY daily `r²` RV proxy, n≈12.9k days, text (stance + certainty) added
to the QLIKE-DLq HAR ensemble. **Result: NULL** — text worsens the forecast at all three horizons
(Bonferroni CIs at/below zero). FX, the most Fed-sensitive asset, behaves exactly like SPX.

**Corner E — confirmatory replication of the C-h1 calibration flicker on DXY.** Because C-h1 was
the one cell that hit, it was treated as a *discovery* and tested — not tuned — on an independent
asset (DXY residuals, which C never saw), a single fixed pre-registered test. **It did not
replicate: the effect reverses sign** on both the error-magnitude MSE (+0.0004 on SPX → −0.0079
on DXY) and the conditional coverage (high-`u` under-covered on SPX → over-covered on DXY). A sign
reversal — not mere non-significance — confirms C-h1 was a sample-specific multiplicity artifact.

**Final tally.** Across direction, magnitude, volume, volatility (SPX & FX), and rates, FOMC text
is null for forecasting — level *and* calibration. The one cell that passed (Corner C h1) failed to
replicate out-of-sample (Corner E), so it was a noise artifact, not an exception. Text is
descriptive, not predictive; the QLIKE-DLq RV ensemble (no text) remains the project's one edge.

See also: [[19_Related_Work_Text_Market_Fusion]], [[24_LateFusion_Rebuild_Null_Confirmation]],
[[22_QLIKE_Beats_HAR_Production_Forecaster]], [[25_Volume_Head_and_Stance_Resolution]].
