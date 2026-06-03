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

Residual-stacking on HAR/AR floors the model at the baseline and lifts it on 4/5 targets. Out-of-sample R² up to ~0.56 on vol, ~0.30 on volume — strong, tight, and a different universe from the event-based nulls. **Density resolved the regression.**

## Result 2 — FOMC text carries no forecasting signal

Tested text's marginal value over the market baseline on FOMC-day rows (per-fold PCA of the FinBERT `finbert_fed_adjacent` embedding + a statement-delta scalar; ridge on the baseline residual; 262 FOMC-day test rows, 1990+).

- **Full text block:** Δ R² negative on every target (CIs clear 0) — the 16-dim block overfits.
- **Delta-only (cleanest):** Δ collapses to ≈0 on vol (CIs straddle 0); **volume −0.13 [−0.29, −0.02]** — even the single "surprise" scalar significantly hurts the most-favorable channel.
- **Text standalone (vs the mean):** text **cannot beat the mean** on FOMC-day vol/volume (R² ≤ ~0 everywhere; rv_5's +0.077 within noise). No standalone signal at all.

Combined with the event-based and intraday nulls, this is a robust, multiply-replicated finding: **FOMC text does not forecast realized volatility or volume better than market features** — including volume, where text *should* matter most (surprise → volume spike). The market-feature baseline already predicts the FOMC-day volume spike (R²=0.34); the text adds nothing about its size.

### Reconciliation with the event-based +0.04 macro-F1

The event-based analysis reported a small text lift on 3-class vol-*regime classification* (FinBERT encoder +0.04, but "within 1 SD at n=20, not statistically convincing," and "LLM features ≈ NLP, substitutable not additive"). That is not in tension with the null here: it is a coarse, within-noise *classification-boundary* nudge from text-stance that does **not** carry to forecasting the *magnitude* of vol/volume. Different task, different metric; the more powerful regression test finds no usable signal.

## Robustness & validation

**The result is real, not leakage — proven by controls.** A correct pipeline should find vol predictable and returns *un*predictable; if returns leaked, so would vol.

| test | R² | reading |
| --- | ---: | --- |
| +control: vol (rv_5) via HAR | +0.480 | vol predictable — matches HAR literature |
| −control: next-1d return (momentum) | +0.003 | returns unpredictable — **no leakage** |
| −control: next-5d return | +0.004 | efficient markets, as expected |
| trap: next close *level* (random walk) | +1.000 | predicting price levels is a random-walk artifact, zero skill |

The ~0 return R² is decisive: a leaky pipeline would show returns predictable too. So the dense vol/volume R²≈0.5 is trustworthy. (Methodological caution for any future work: never report R² on price *levels* — 1.0 is the random walk, not skill; forecast returns/vol.)

**The text null is encoder-invariant.** Standalone R² (text vs the mean) on FOMC-day rows, three encoders:

| encoder | rv_1 | rv_3 | rv_5 | rv_10 | av |
| --- | ---: | ---: | ---: | ---: | ---: |
| finbert_fed_adjacent | −0.43 | −0.32 | +0.08 | −0.58 | −0.19 |
| finbert_fed_adjacent_xbank | −0.85 | −2.77 | −0.45 | −2.64 | −3.54 |
| ProsusAI/finbert | −3.77 | −0.37 | −1.61 | −2.25 | −0.99 |

No encoder, in any mode (full PCA-16 / delta-only / standalone), beats the mean on any target. The more domain-tuned `xbank` is *more* negative (its embeddings carry no vol/volume signal, so the ridge overfits noise harder) — the sign is the finding, the magnitude is overfit. It is the target, not the representation.

**The null spans every target.** Text adds no out-of-sample value for direction, magnitude, vol, volume, *or* signed returns (next-1d text R²=−0.30, next-5d=−0.84, FOMC-day standalone).

## Bootstrap CIs + Diebold-Mariano on the text-vs-HAR contribution

The dense-fomc-text result above is a delta of R² point estimates. A formal
uncertainty bound on the same arms — block-bootstrap CIs on the (text − HAR)
delta plus a Diebold-Mariano test on the per-day squared-error losses — makes
the null defensible against the "you only reported a point estimate" critique.
n=262 FOMC test days pooled across 5 walk-forward folds; 10,000 moving-block
bootstrap iterations with block length equal to the forecast horizon, blocks
sampled within fold so the resampling never synthesises a cross-fold seam;
DM is one-sided H1 *text loss < HAR loss* with a Newey-West HAC lag of `h−1`
and the Harvey-Leybourne-Newbold small-sample correction.

| horizon | R² HAR-only | R² HAR+text | Δ R² (text − HAR) | 95% CI on Δ (block) | 95% CI on Δ (iid) | DM p |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| rv_1 | +0.224 | +0.209 | −0.015 | [−0.071, +0.035] | [−0.072, +0.035] | 0.71 |
| rv_3 | +0.425 | +0.433 | +0.007 | [−0.004, +0.021] | [−0.007, +0.021] | 0.073 |
| rv_5 | +0.553 | +0.530 | −0.023 | [−0.072, +0.010] | [−0.072, +0.011] | 0.87 |

All three Δ CIs straddle zero under both resampling schemes and the DM test
is nowhere near significant in either direction. The block correction
tightens the rv_3 interval by about 10% (the right direction for a
within-block dependence correction) and is a no-op at rv_1 and rv_5. The
HAR-only baseline at rv_5 sits at 0.553 [+0.468, +0.622] — the **0.56
headline R² on the dense daily panel belongs to HAR**, not to the
text-augmented model.

### Documented power on the null

A null result is only meaningful if the test could have detected a
non-trivial effect at the same sample size. We back the null with a power
analysis. Standard error of Δ(R²) is derived two ways (the bootstrap
distribution above, and a Newey-West HAC SE with lag `h−1` and a Bartlett
kernel on the per-day loss differences); the two methods agree within 1%
across all three horizons. Minimum detectable effect (MDE) at 80% power and
α=0.05 one-sided uses MDE = (z_α + z_β) × SE = 2.487 × SE.

| horizon | SE on Δ(R²) | MDE @ 80% power |
| --- | ---: | ---: |
| rv_1 | 0.027 | 0.068 |
| rv_3 | 0.007 | 0.018 |
| rv_5 | 0.021 | 0.052 |

At n=262 the text-vs-HAR comparison is powered to detect a marginal R² of
**0.018** at the cleanest horizon (rv_3) and **0.052** at rv_5; the observed
deltas at every horizon sit well inside their respective null bands. We
report a null with documented power: marginal R² gains above ~0.05 at the
5-day horizon are ruled out at 80% power; smaller true effects are by
construction undetectable at this sample size, which itself is the binding
constraint set by ~8 FOMC meetings per year over the eval window.

## Synthesis — what FOMC text is actually good for

Markets price the public statement efficiently, so text cannot *predict* the move better than the market. But text is the right tool for everything *around* the forecast:

1. **Measuring what was said** — text→stance (hawkish/dovish/neutral, certainty) is near-solved (~0.67 macro-F1). A reliable communication-measurement instrument.
2. **Explanation / attribution** — which phrases drive the stance call; what changed vs the last statement.
3. **Retrieval / similarity** — nearest past statements + their realised outcomes (embeddings excel; no prediction needed).
4. **Contemporaneous interpretation** — text moves markets *at release*, in response to the surprise (text − expectation); it explains the reaction, it does not forecast it.
5. **Communication-as-data** — hawkishness/uncertainty trajectories as descriptive economic indicators.

**Honest division of labour for the product:** the **forecast** comes from the market model (vol/volume, which works); the **text** powers the *understanding* layer (stance, attribution, similar-statement retrieval, what-changed). Each tool does what it is actually good at.

## Reconciling the event-based lift with the dense null — a weak-vol-baseline artifact

The event-based vol-regime analysis (§6) reports FOMC text as its largest single lift (bge +0.057, finbert +0.043 dual macro-F1 over a market-only baseline of 0.377). That is **not** in conflict with the null here — the entire difference is **baseline strength**, shown by toggling the vol-feature group on identical dense data (lstm_attn, FOMC events, finbert):

| dense market baseline | market-only F1 | finbert +text Δ (regime cls) |
| --- | ---: | ---: |
| strong (VIX + HAR realized-vol lags) | 0.468 | −0.073 |
| weak (no VIX, no vol lags) | **0.273** | **+0.094 [+0.03, +0.16]** |

Strip the vol features → baseline collapses to 0.273 → finbert text lifts classification +0.094, reproducing the event-based result. Re-add VIX + HAR → it reverses to −0.07. Verified in the event-based pipeline: its 0.377 baseline is `FEATURE_SIZE=6` (one rolling-5d vol scalar), `use_vix_features=False`, no HAR input lags — exactly the weak-vol setup. The +0.057 measures **text-as-vol-proxy**, not text-as-incremental-information-over-vol. (A direct A/B with VIX+HAR in the event-based pipeline is pending; the two approaches independently agree.)

## Thesis statement

> **FOMC text adds marginal value only when the market baseline lacks volatility features; against a standard vol baseline (VIX / realized-vol persistence) its contribution vanishes.** FOMC communication is highly readable (text→stance is near-solved) and valuable for interpretation and retrieval, but carries no incremental forecasting power over a market baseline that includes standard vol features — consistent with markets pricing the public statement efficiently. Reframed as a dense daily problem, volatility and volume are strongly forecastable from market microstructure.

Implementation lives on the `dense-forecasting` branch.
