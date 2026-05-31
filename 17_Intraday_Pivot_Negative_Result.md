# Intraday-window reaction pivot — negative result

**Status: closed, documented negative result.** Across an adequately-powered design, FOMC statement text predicts neither the direction nor the magnitude of the intraday announcement-window reaction beyond a market-only baseline. This page records the hypothesis, method, and result so the question is settled rather than re-litigated.

## Hypothesis (Round 6 / Path 2)

The result-improvement programme plateaued at the signal-to-noise ceiling for the forward-10-day realised-volatility regime target (strict-forward Transformer re-baseline ≈ 0.43 macro-F1). The Cieslak–Schrimpf (2019), Lucca–Moench (2015), and Boguth–Grégoire–Martineau (2019) line argues that what FOMC text actually moves is the **intraday ~30-minute announcement window**, not 10-day-forward vol. Path 2 proposed replacing the target accordingly: predict the SPX reaction in the window around the 2:00pm ET statement release.

## Method

- **Data.** 1-minute SPY (SPX proxy) bars for the 13:30–15:00 ET slice of every FOMC **statement** day. Backfilled first from Polygon (Starter tier, 5-year history → 41 events, 2021–2026), then from Alpha Vantage (deep history → **110 events, 2013-01-30…2026-04-29** — the era of consistent 2:00pm releases, where the 14:00 boundary is valid). Full 91-bar windows, no gaps.
- **Targets, two windows.** Immediate 14:00→14:30 and delayed 14:30→15:00. Direction = sign(return) (2-class); magnitude = |return| (regression).
- **Features.** Pre-announcement market modality = the 13:30→14:00 bar sequence (log-return, cumulative return, volume z-score), with a hard leakage guard (no target-window bar enters the features). Text modality = mean-pooled `finbert_fed_adjacent` CLS embedding of the statement.
- **Model.** The existing `MultiModalForecasterModel` (gated-InfoNCE fusion), trained as a 2-class classifier (direction) and as a regressor (magnitude). Determinism seed 11.
- **Evaluation.** 4 expanding walk-forward folds; pooled out-of-fold directional accuracy (vs majority-class) and out-of-sample R² / RMSE / Spearman (vs a mean-magnitude baseline), each with a 90% bootstrap CI, against a **market-only** ablation (text zeroed).

## Result

**Direction (n=110):**

| window | full | market-only | majority | 90% CI |
| --- | ---: | ---: | ---: | --- |
| immediate | 0.545 | 0.500 | 0.500 | [0.455, 0.636] |
| delayed | 0.534 | 0.523 | 0.568 | [0.455, 0.625] |

**Magnitude (n=110):**

| window | full R² | market-only R² | full Spearman |
| --- | ---: | ---: | ---: |
| immediate | −0.062 ([−0.123, −0.014]) | +0.080 | −0.116 |
| delayed | −0.029 | −0.129 | −0.022 |

A cheap n=41 de-risk on the immediate direction window had looked promising (0.656), but it did not survive the scale-up: at n=110 the per-fold pattern reversed and accuracy collapsed to chance, confirming the earlier figure as small-sample overfitting.

## Reading

- **FOMC text does not predict the intraday reaction** in either direction or magnitude beyond a market-only baseline. On the immediate magnitude window, adding text actively *degrades* the forecast (market-only R²=+0.080 → full −0.062).
- **The one positive figure is not about text:** market-only immediate-magnitude R²=+0.080 (Spearman 0.256) reflects **volatility clustering** — pre-announcement price action weakly predicting reaction size, a known ARCH-type market effect independent of FOMC communication.
- **Likely cause is structural, not just "no signal."** The event design squeezes the problem into ~110 examples of a noisy target; FOMC statement text is also near-templated meeting-to-meeting, so whole-document mean-pooled embeddings carry little discriminative variance, and the reaction responds to the *surprise* (text minus expectation), which raw text level does not encode. These are limits of the construction, not proof that intraday text is uninformative.

## Decision

Closed as a documented negative result; not wired into serving. Genuinely-untested levers remain — statement *deltas* rather than levels, conditioning on a pre-announcement expectations anchor, options/VIX pre-announcement features, the InfoNCE-λ contrastive term, and the full multi-decade corpus — but none is on the critical path. The broader lesson (event-sparse sampling is the binding constraint) motivates the dense time-series reframing tracked separately. Implementation, per-step plans, and the full result trail live in `docs/adr/0045-intraday-pivot-direction-derisk.md` and `docs/superpowers/` on the `intraday-pivot` branch.
