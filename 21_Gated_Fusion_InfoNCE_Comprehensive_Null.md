# Gated fusion + contrastive alignment: a comprehensive text-forecasting null

**Status: research finding, documented.** The strongest shot at making FOMC/Fed text forecast market behaviour — a full typed-communication corpus, gated text↔market fusion, contrastive representation alignment (InfoNCE / SupCon), four encoder families, six targets (realized-vol magnitude, vol regime, volume, downside semivariance, jumps, cross-asset correlation), three horizons, the genuine monetary-policy surprise controlled, leakage-controlled and block-bootstrap-honest — and text adds **no genuine forecasting signal** to any target. The market/HAR baseline dominates everywhere. This both confirms and substantially generalises the earlier statement-text verdict (page 18): *FOMC text is for measurement, explanation, and retrieval — not for forecasting.*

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

### Jump-variation share — a weak-baseline artifact (why relative-to-baseline comparisons are insufficient)

The jump table *looks* like a 22-day text win (text-vs-mkt block CI finbert [+0.033, +0.080], bge [+0.021, +0.045]). It is not. The absolute numbers expose it: HAR R² on jumps ≈ 0 (jumps are unpredictable), market-only R² is **negative** (−0.05 to −0.10, worse than the mean), and the **fused jump R² is still negative** (−0.034 / −0.017). Text only makes a worse-than-mean model slightly less bad; absolute jump prediction stays below the naive mean. "Text beats market" is meaningless when both are below the mean.

This is the methodological crux: a relative win against a broken baseline is not a finding. Every comparison here is therefore anchored to **absolute R²-vs-mean**, not relative to a failing model. The wider implication is that some apparent "text helps prediction" results in the literature may be exactly this artifact — a relative improvement over a baseline that is itself below the naive mean. Reporting the relative CI *and* the absolute R² together, as done throughout, is what distinguishes "running fast" from "winning a race against a slow runner." Had a false positive appeared on any other target, the same absolute-R² check would have caught it — which is part of why the nulls elsewhere are credible.

## Result 4 — robustness extensions: surprise-control and second moments

Two further controls close the most pointed objections.

**Genuine monetary-policy surprise (the "you never computed the surprise" objection).** The sharpest critique of a text null is that alpha lives in the *surprise* — text relative to priced-in expectations — which a text-only model cannot compute. We therefore built the genuine market-derived surprise (FRED: pre/post-announcement constant-maturity curve + target-band change → Swanson-PCA path factor + Cieslak–Vissing-Jorgensen fed-info factor; 132 meetings 2010–2026; Treasury-CMT proxying the futures curve per the standard design) and added it to the *market* baseline (leak-safe as-of join). Findings: the surprise does **not** improve the daily forward-vol forecast (it slightly hurts — its vol impact is immediate/intraday, already absorbed by the next day and diluted as a step-function carried between meetings), and **text adds nothing beyond market+surprise** — including on the FOMC-window slice (days-since-statement ≤ 3, where both text and the surprise are fresh: text-vs-market −0.01 to −0.02). The objection is empirically closed: the genuine surprise is in the model, and text is still null.

**Second moments — cross-asset realized correlation (a less-studied target).** Trailing-22-day SPX–Treasury (yield-change) and SPX–dollar realized correlation, forecast at h = 1/5/22 (trust h = 22; shorter horizons are persistence-dominated). Correlation is highly forecastable (HAR 0.66–0.97 — a *strong* baseline, not the jump situation), and against it text **hurts** (SPX–Treasury, h22 block CI [−0.054, −0.025]) or is **null** (SPX–dollar, h22 [−0.023, +0.008]). Because the absolute R² is high, the negative text contribution is real, not a weak-baseline artifact. The null extends to second moments.

| extension | target | trusted-horizon text-vs-market (block) | reading |
| --- | --- | --- | --- |
| surprise-control | RV, FOMC-window | −0.01 to −0.02 | text adds nothing beyond market+surprise |
| second moment | SPX–Treasury corr (h22) | [−0.054, −0.025] | text hurts |
| second moment | SPX–dollar corr (h22) | [−0.023, +0.008] | null |

## Result 5 — architecture invariance: the event-track's late-fusion LSTM on dense data

The gated-fusion model above is a point-feature MLP; the parallel event-track used a late-fusion sequence model. To rule out "the architecture was wrong," the event-track's structure was replicated on the dense data: a late-fusion **sequence-LSTM** over a 22-day window of market features, with a text projection fused at the origin and a **dual head** (RV regression + 3-class regime) — the same dual-head design whose only surviving residual on the event track was a small +0.024 macro-F1 on the classification surface.

On dense data, text is null-to-negative on *both* surfaces of this architecture: regression text-vs-market block CI [−0.079, −0.046] / [−0.070, −0.008] / [−0.240, −0.075] at h = 1/5/22, and the **dual classification surface** (h22 regime macro-F1: market-only 0.558, fused 0.430) gives text-vs-market [−0.164, −0.092]. **The event-track's +0.024 dual residual does not replicate** — here text *hurts* the dual head. (Caveat: this LSTM is a single untuned configuration whose market-only path underperforms HAR and the MLP+VIX baseline, so it is not evidence that LSTMs underperform HAR; the valid claim is the within-architecture text-isolation, which is clean.)

Combined with the gated-MLP results, the null is **architecture-invariant** (point-feature gated fusion and sequence late-fusion) and **data-invariant** (dense daily and event-sampled). Text does not help under any architecture, encoder, target, or data regime tested.

**Cross-track convergence (final).** The event-sampled track independently closed its last open thread: its small +0.024 dual-head residual, under a proper moving-block bootstrap (block = 10, n = 2,815), is **+0.007 [−0.016, +0.031] — straddles zero**; and its best transformer's apparent edge is **vol-baseline substitution, not text** (text-off + VIX-on 0.511 vs text-on + VIX-off 0.515, heavily overlapping CIs). The dense and event-sampled tracks — different sampling, different architectures, different encoders, independently implemented — now agree on the identical comprehensive null on both the regression and classification surfaces.

## Why text nulls — five mechanisms

Consistent across every target:

1. **Sub-second market efficiency.** Algorithmic systems parse the statement within milliseconds — using the same FinBERT-class tooling — so by the time end-of-day prices are observed, any text-extractable alpha is already in the price. The daily realized measures reflect the already-updated state.
2. **Redundancy with HAR.** Vol regimes are sticky and persistent; text content correlates with the regime, so it is largely redundant with what HAR already knows from recent realized vol. The predictable part of future vol *is* persistence, and HAR owns it.
3. **Surprise, not content.** Alpha lives in the *delta* of hawkishness versus priced-in expectations, not absolute hawkishness. The model reads the text but not the consensus the market has already discounted, so it cannot compute the surprise — and the surprise is the signal.
4. **Signal density.** A ~250-word statement carries perhaps ~30 information-bearing words; the encoder weights all 250, and ~240 historical statements is too few to learn which words matter. The informative signal is diluted below what the sample size can recover.
5. **Horizon mismatch.** Text-driven price action concentrates in the ~30-minute window after release; the 1/5/22-day forecasting horizons are far too long. By 22 days the text shock is fully absorbed into realized vol — which HAR already reads.

The gate readout corroborates this: it settles at moderate values (statements/minutes highest, speeches lowest) but routing text *through* the model never improves out-of-sample accuracy.

## Where FOMC-text alpha actually lives (and why it is out of scope here)

The null is specific to daily-horizon vol/volume forecasting. The literature locates text effects in places this setup does not target: the first ~60 minutes of intraday vol after release (text-shock literature), *surprise-conditional* models that subtract market-priced sentiment from text sentiment, cross-asset and second-moment effects (correlations, option skew), and long-horizon macro variables. The intraday-window reaction and the volume/attention channel were both tested here and on the intraday-pivot track — and both nulled — so the remaining live avenues are surprise-conditioning and second-moment/cross-asset targets, flagged as future work rather than claimed.

## Relation to the literature and prior pages

Consistent with the event-based and intraday nulls (pages 17–18) and the dense-forecasting verdict. It is adjacent to the broader finding that machine learning struggles to beat classical econometric baselines in finance (Welch–Goyal for returns; HAR's durability for volatility). The anticipated objection — "just another ML-doesn't-beat-econometrics result" — has a three-part answer:

1. **Specificity.** Welch–Goyal tested return predictors broadly; this tests text-augmented neural *late/gated fusion* specifically on FOMC vol / regime / volume / downside / jump, with contrastive alignment across four encoders. A different question on a different target with different methods.
2. **Modern infrastructure.** FinBERT, contrastive learning, and embedding-level fusion did not exist in 2008. Extending the negative result to current frontier methods is not redundant — it closes the "maybe the new tools change it" gap.
3. **Methodological contribution.** The jump weak-baseline diagnosis identifies a class of false positive (relative win over a sub-mean baseline) that may explain prior non-replicating "text helps" results.

Welch–Goyal is the intellectual ancestor, not a competitor. The result also does not contradict scalar-sentiment-in-HAR work (exogenous FOMC sentiment as an HAR regressor); the sharper claim is that the **deep embedding-fusion path adds nothing over HAR**, even where a scalar-sentiment path might.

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
