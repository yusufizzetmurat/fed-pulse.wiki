# Dense forecasting reframe & the FOMC-text verdict

**Status: research finding, documented.** Two results, established across many designs: (1) reframing the problem from event-sparse to **dense daily** makes volatility and volume **strongly forecastable**; (2) **FOMC statement text adds no incremental forecasting value** over market features, in any framing tried. The honest synthesis: *FOMC text is for measurement, explanation, and retrieval — not for forecasting market moves.*

## The diagnosis: event-sparse sampling was the cage

Every prior framing — 3-class vol regime, intraday reaction direction, intraday reaction magnitude — squeezed the problem into ~110–2,400 discrete FOMC **events** and could not learn from them (results at or near chance, wide CIs). The binding constraint was never the features; it was sampling a noisy target on too few points. The intraday pivot (page 17 / ADR 0045) confirmed it: even with clean data, 110 events pinned every target at chance.

## Result 1 — dense daily forecasting works

Forecast **every trading day** (not events) on the existing daily market history (`_market_cache`: GSPC 1975→2026, VIX, rates), with FOMC-ness as a feature rather than the sampling unit. Targets: realized vol at h = 1/3/5/10 days and 3-day abnormal volume (regression, log-vol). Baselines: HAR-RV (vol) and AR (volume). 9,096 walk-forward days (1990+), embargoed, seed 11.

| target | model R² (90% CI) | HAR/AR baseline R² |
| --- | --- | ---: |
| rv_1 | 0.133 [0.116, 0.150] | 0.136 |
| rv_3 | 0.433 [0.418, 0.447] | 0.395 |
| rv_5 | 0.487 [0.474, 0.500] | 0.481 |
| rv_10 | **0.559** [0.547, 0.570] | 0.527 |
| abnormal volume | 0.301 [0.280, 0.321] | 0.270 |

Residual-stacking on HAR/AR floors the model at the baseline and lifts it on 4/5 targets. Out-of-sample R² up to ~0.56 on vol, ~0.30 on volume — strong, tight, and a different universe from the event-based nulls. **Density healed the regression.**

## Result 2 — FOMC text carries no forecasting signal

Tested text's marginal value over the market baseline on FOMC-day rows (per-fold PCA of the FinBERT `finbert_fed_adjacent` embedding + a statement-delta scalar; ridge on the baseline residual; 262 FOMC-day test rows, 1990+).

- **Full text block:** Δ R² negative on every target (CIs clear 0) — the 16-dim block overfits.
- **Delta-only (cleanest):** Δ collapses to ≈0 on vol (CIs straddle 0); **volume −0.13 [−0.29, −0.02]** — even the single "surprise" scalar significantly hurts the most-favorable channel.
- **Text standalone (vs the mean):** text **cannot beat the mean** on FOMC-day vol/volume (R² ≤ ~0 everywhere; rv_5's +0.077 within noise). No standalone signal at all.

Combined with the event-based and intraday nulls, this is a robust, multiply-replicated finding: **FOMC text does not forecast realized volatility or volume better than market features** — including volume, where text *should* matter most (surprise → volume spike). The market-feature baseline already predicts the FOMC-day volume spike (R²=0.34); the text adds nothing about its size.

### Reconciliation with the event-based +0.04 macro-F1

The event track reported a small text lift on 3-class vol-*regime classification* (FinBERT encoder +0.04, but "within 1 SD at n=20, not statistically convincing," and "LLM features ≈ NLP, substitutable not additive"). That is not in tension with the null here: it is a coarse, within-noise *classification-boundary* nudge from text-stance that does **not** carry to forecasting the *magnitude* of vol/volume. Different task, different metric; the more powerful regression test finds no usable signal.

## Synthesis — what FOMC text is actually good for

Markets price the public statement efficiently, so text cannot *predict* the move better than the market. But text is the right tool for everything *around* the forecast:

1. **Measuring what was said** — text→stance (hawkish/dovish/neutral, certainty) is near-solved (~0.67 macro-F1). A reliable communication-measurement instrument.
2. **Explanation / attribution** — which phrases drive the stance call; what changed vs the last statement.
3. **Retrieval / similarity** — nearest past statements + their realised outcomes (embeddings excel; no prediction needed).
4. **Contemporaneous interpretation** — text moves markets *at release*, in response to the surprise (text − expectation); it explains the reaction, it does not forecast it.
5. **Communication-as-data** — hawkishness/uncertainty trajectories as descriptive economic indicators.

**Honest division of labour for the product:** the **forecast** comes from the market model (vol/volume, which works); the **text** powers the *understanding* layer (stance, attribution, similar-statement retrieval, what-changed). Each tool does what it is actually good at.

## Thesis statement

> FOMC communication is highly readable (text→stance is near-solved) and valuable for interpretation and retrieval, but carries no incremental power to forecast realised volatility or volume over market features — consistent with markets pricing the public statement efficiently. Reframed as a dense daily problem, volatility and volume are strongly forecastable from market microstructure.

Implementation, plans, and full result trail: `docs/superpowers/specs/2026-05-31-dense-forecasting-design.md` and the `dense-forecasting` branch.
