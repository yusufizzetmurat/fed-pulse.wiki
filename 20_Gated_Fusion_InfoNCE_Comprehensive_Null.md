# Gated fusion + contrastive alignment: a comprehensive text-forecasting null

**Status: research finding, documented.** The strongest shot at making FOMC/Fed text forecast market behaviour — a full typed-communication corpus, gated text↔market fusion, contrastive representation alignment (InfoNCE / SupCon), four encoder families, five targets, three horizons, leakage-controlled and block-bootstrap-honest — and text adds **no genuine forecasting signal** to any target. The market/HAR baseline dominates everywhere. This both confirms and substantially generalises the earlier statement-text verdict (page 18): *FOMC text is for measurement, explanation, and retrieval — not for forecasting.*

## What changed from the earlier null

Page 18's verdict was scoped: statement text only, ~110–262 FOMC rows, plain ridge/concatenation. The natural objections were "wrong corpus / wrong loss / wrong architecture / wrong target / wrong encoder." This work closes each:

- **Corpus (18× larger):** 2,000 typed documents scraped from federalreserve.gov, 2006–2026 — 1,312 speeches, 276 testimony, 172 statements, 148 minutes, 92 press-conference transcripts. Contrastive learning needs many pairs; this is the regime where it is viable.
- **Architecture:** a **gated** fusion model — a learned scalar gate `fused = market + g·text`, *floored* so that on days with no fresh communication the gate is forced to zero and the model collapses to the pure market path. Text can never win by leaning on absent text; the only way it helps is by carrying real signal.
- **Loss:** InfoNCE alignment for regression targets, and **supervised contrastive (SupCon)** for the classification target — the label-aware objective that pulls same-regime statements together rather than pushing them apart (the false-negative fix vanilla InfoNCE needs at this corpus scale).
- **Targets (five):** forward realized-variance magnitude, 3-class vol-**regime** (macro-F1), abnormal **volume**, **jump**-variation share, and **downside** semivariance.
- **Encoders (four):** domain `finbert_fed_adjacent` (768-d) plus general `bge-large-en-v1.5`, `e5-large-v2`, `gte-large` (1024-d).

## Method — how text is isolated honestly

The forecast target is the dense intraday realized-measure series (5-minute SPY bars → daily measures; 5,385 days 2005–2026). Each trading day carries HAR-style backward lags of the target measure, a cross-market block (VIX implied variance, variance-risk premium, Treasury level/slope), **FOMC-calendar features** (trading-days since/until the last/next statement — scheduled and public, so the market baseline knows *when* statements occur and any text effect isolates *content*, not FOMC-day detection), and the embedding of the most-recent fresh communication with a presence mask.

The neural model residual-stacks on a per-fold HAR OLS (so its floor is HAR), trains with early stopping on a time-ordered validation split, walk-forward over 5 folds with a horizon-length embargo. **Text contribution is measured as `fused − market-only`**, where market-only is the *same trained model with the gate forced off* — a clean within-model counterfactual. Confidence intervals use a **moving-block bootstrap** (block = horizon) so overlapping multi-day windows do not inflate significance.

## Result 1 — realized-variance magnitude: text hurts short, null long, across four encoders

Text-vs-market block CI (the pure text contribution to out-of-sample R²):

| horizon | finbert_fed | bge-large | e5-large | gte-large |
| --- | --- | --- | --- | --- |
| 1-day  | [−0.020, −0.007] | [−0.026, −0.012] | [−0.021, −0.009] | [−0.023, −0.010] |
| 5-day  | [−0.006, +0.015] | [−0.030, +0.001] | [−0.032, −0.005] | [−0.019, +0.009] |
| 22-day | [+0.009, +0.050] | [−0.007, +0.047] | [−0.025, +0.037] | [+0.003, +0.053] |

Text **robustly hurts** next-day vol across all four encoders (HAR's realized-vol momentum already captures it; text adds noise). The 22-day flicker is **encoder-dependent and fails robustness** — barely positive on two encoders, straddling zero on the other two. A genuine signal would be encoder-invariant or strengthen with a better encoder; this one is present only with the domain FinBERT and vanishes with bge/e5 under honest CIs. Strong vol forecastability is real (mkt R² ≈ 0.75 at 1-day) — but it is the **market features (VIX/rates)**, not text. (CIs above are on the original market baseline; the calendar-fair baseline + multi-seed analysis below dissolves even the FinBERT 22-day flicker — the conservative direction.)

## Result 2 — vol regime classification: text hurts, and HAR-tercile wins

3-class forward-RV-tercile regime, macro-F1 (random floor 0.33, majority 0.18):

| horizon | majority | **HAR-tercile** | market-only | fused | text-vs-mkt (block) |
| --- | --- | --- | --- | --- | --- |
| 1-day  | 0.18 | **0.687** | 0.608 | 0.592 | [−0.022, −0.009] |
| 5-day  | 0.18 | **0.685** | 0.684 | 0.675 | [−0.018, +0.001] |
| 22-day | 0.18 | **0.654** | 0.620 | 0.582 | [−0.057, −0.016] |

The single best regime classifier is **HAR's continuous forecast, bucketed into terciles** — it beats both neural models. Text *hurts* the fusion model at every horizon (bge: negative at all three). Even on a coarse, text-favourable target with the correct SupCon loss, text adds nothing: the vol regime is a persistence call HAR already makes.

## Result 3 — volume, downside, jumps: the null holds (and a cautionary artifact)

**Abnormal volume** (the target with the strongest positive prior — attention/information-content should survive the "already priced" argument). It is *highly* forecastable (mkt R² ≈ 0.85–0.88) — from persistence and market state, **not text**: text-vs-mkt block CI is negative at 1-day ([−0.023, −0.012] finbert) and null at longer horizons, both encoders, **even with the FOMC-calendar-fair baseline**. The attention hypothesis did not survive a fair test.

**Downside semivariance** (mkt R² ≈ 0.55–0.70): text hurts at 1-day, null beyond. Null.

**Jump-variation share — a weak-baseline artifact, documented so it is not mistaken for a win.** The jump table *looks* like a 22-day text win (text-vs-mkt block CI finbert [+0.033, +0.080], bge [+0.021, +0.045]). It is not. The absolute numbers expose it: HAR R² on jumps ≈ 0 (jumps are unpredictable), market-only R² is **negative** (−0.05 to −0.10, worse than the mean), and the **fused jump R² is still negative** (−0.034 / −0.017). Text only makes a worse-than-mean model slightly less bad; absolute jump prediction stays below the naive mean. "Text beats market" is meaningless when both are below the mean — this is exactly why every comparison here is anchored to absolute R²-vs-mean, not relative to a failing model.

## Why text nulls — the mechanism

Three structural reasons, consistent across every target:

1. **The market has already read the statement** — prices move within seconds of release, so the realized measures *after* the text reflect the market's already-updated state, which VIX and recent realized vol capture. Text is redundant.
2. **The predictable part of future vol/volume is persistence (clustering),** which HAR/AR own from recent lags. Text does not improve a persistence estimate.
3. **The rest is future innovation** — unpredictable from any present information.

Text can only help in the thin slice of forward policy-path uncertainty not yet priced — and implied vol already prices most of that. The gate readout corroborates this: it settles at moderate values (statements/minutes highest, speeches lowest) but routing text *through* the model never improves out-of-sample accuracy.

## Relation to the literature and prior pages

Consistent with the event-based and intraday nulls (pages 17–18) and the dense-forecasting verdict. It is also adjacent to — but sharper than — the broader finding that machine learning struggles to beat classical econometric baselines in finance (Welch–Goyal style results for returns; HAR's durability for volatility). The contribution here is *controlled*: state-of-the-art encoders, multiple fusion variants, the correct contrastive objective, calendar-fair baselines, and honest CIs, run specifically to isolate FOMC-text **content** — conditions the general ML-vs-econometrics literature did not test. It does not contradict scalar-sentiment-in-HAR results (e.g. exogenous FOMC sentiment as an HAR regressor); the sharper claim is that the **deep embedding-fusion path adds nothing over HAR**, even where a scalar-sentiment path might.

## What text *is* for

The null is about forecasting, not about value. The same corpus and embeddings power the parts of the product that do not require beating HAR: stance/multi-axis reads of a statement, embedding-based retrieval of historical analogs with their realized outcomes, attention/attribution explanations, and honest "here is what the model can and cannot predict" context. Market data (HAR on intraday RV) drives the forecast; text drives measurement, explanation, and retrieval.

## Robustness

- **Encoder-invariant:** four encoders, two architecture families, 768- and 1024-dim.
- **Block-bootstrap CIs:** block = horizon, so overlapping windows do not inflate significance (it is precisely the block bootstrap that dissolves the 22-day magnitude flicker).
- **Calendar-fair baseline:** the market-only model knows the FOMC schedule, so the text comparison isolates content.
- **Floored gate + HAR residual-stacking:** the model cannot underperform the market path by construction (when it does in-sample, early stopping pulls it back).
- **Multi-seed (5 seeds, RV magnitude, calendar-fair baseline):** text-vs-market straddles zero or is negative at *every* horizon and *every* seed — no positive survives. With the calendar-fair baseline the FinBERT 22-day flicker disappears even at the original seed. The null is not a seed fluke.

| seed | 1-day | 5-day | 22-day |
| --- | --- | --- | --- |
| 11 | [−0.022, −0.011] | [−0.026, −0.003] | [−0.007, +0.017] |
| 22 | [−0.007, +0.002] | [−0.011, +0.010] | [−0.003, +0.024] |
| 33 | [−0.004, +0.007] | [−0.014, +0.003] | [−0.010, +0.005] |
| 44 | [−0.012, −0.002] | [−0.010, +0.005] | [−0.022, −0.000] |
| 55 | [−0.015, −0.003] | [−0.004, +0.016] | [−0.023, −0.003] |

- **Regime-stratified (RV magnitude, text-vs-market R² within market eras):** text hurts the 1-day forecast in *every* era (≈ −0.017 throughout); the lone positive (pre-2020 22-day, +0.027) is confined to that era and reverses afterward — not an averaging artifact, and not a regime-stable signal.

| era | n | 1-day | 5-day | 22-day |
| --- | --- | --- | --- | --- |
| pre-2020 | 2,877 | −0.017 | −0.002 | +0.027 |
| covid 2020 | 253 | −0.016 | −0.034 | −0.011 |
| 2021+ (hikes) | 1,335 | −0.017 | −0.033 | −0.036 |
