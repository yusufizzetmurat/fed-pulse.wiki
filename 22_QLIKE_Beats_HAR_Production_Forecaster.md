# Beating HAR with the QLIKE loss — and a deployable vol forecaster

**Status: research finding, documented.** Companion to page 21 (the comprehensive text-forecasting null). The text↔market axis is exhaustively null; this page documents the *positive* result on the orthogonal **loss-function / method** axis: a **QLIKE-trained** deep model on the intraday realized measures **beats HAR on QLIKE** — the first beat-HAR in the project — together with its consolidation into a deployable, conformal-banded market-outlook forecaster. It also records the rate-volatility (Fed's-home-turf) text null.

## The lever is the loss — not the architecture, not the text

Three axes were separated:
- **Text** → null everywhere (page 21).
- **Architecture** → on QLIKE, a plain MLP, a leverage-effect σLSTM, and a sequence model all land in the same place; capacity is **not** the bottleneck (HAR, a linear model, is near its ceiling).
- **Loss** → training on **QLIKE** instead of MSE/Huber is what moves the needle.

QLIKE — `QLIKE(σ²_true, σ²_pred) = σ²_true/σ²_pred − log(σ²_true/σ²_pred) − 1` — is the econometric-standard volatility loss: it is **asymmetric**, penalizing *under-prediction* of a variance spike far more than over-prediction. HAR's log-OLS minimizes a symmetric error and systematically under-predicts spikes; a deep model trained directly on QLIKE calibrates to the asymmetric objective and wins on it.

## Result — QLIKE-trained DL beats HAR on QLIKE

Daily realized-variance forecast at h ∈ {1, 5, 22}, residual-stacked on HAR (HAR is the floor), walk-forward with embargo, **moving-block bootstrap** (block = horizon) on the QLIKE gain. The deep model is an MLP on the realized-measure feature set (RV, RS±, BV, RQ, skew, kurtosis, Parkinson, volume), trained with the QLIKE loss (`DLq`).

| horizon | QLIKE: HAR | QLIKE: DLq | DLq−HAR gain (block CI) | OOS-R² (HAR / DLq) |
| --- | --- | --- | --- | --- |
| 1-day  | 0.2229 | **0.1978** | [+0.018, +0.034] | 0.746 / 0.738 |
| 5-day  | 0.2194 | **0.2015** | [+0.013, +0.023] | 0.734 / 0.728 |
| 22-day | 0.3597 | **0.3273** | [+0.004, +0.067] | 0.604 / 0.590 |

**DLq beats HAR on QLIKE at every horizon, block-bootstrap-confirmed** (22-day is just-significant). The win is **metric-specific**: on symmetric R² the DLq *ties* HAR (it traded symmetric accuracy for the asymmetric loss it was trained on). For a risk-management vol forecast — where under-prediction is the costly error — this is a genuine, useful improvement; on plain accuracy, HAR remains unbeaten.

### Architecture invariance of the win
A QLIKE-trained leverage-effect LSTM (gated downside/upside realized-semivariance) beats HAR on QLIKE by the **same** margin as the MLP (h1 [+0.016, +0.026], h5 [+0.012, +0.028]), confirming the win is **loss-driven, not architecture-driven**. A causal TCN trained poorly in a single configuration (not a fair comparison; an exp-loss residual blow-up, bounded by a residual clamp but never converging well) — a training-config issue, not a finding.

### Loss-isolation control — 5-seed Huber-vs-QLIKE on the same DL

A direct isolation of the loss as the lever: the **same DL on the same features (HAR lags + RV / RS± / BV / RQ / skew / kurtosis / Parkinson / volume), no text**, trained twice — once on Huber, once on QLIKE — across the full official seed set {11, 29, 47, 71, 97}, 5-fold expanding walk-forward, embargo `h+1`, 300 epochs per fold per seed (CPU-only; ~70 s wall-clock for the whole batch). Artifact: `data/processed/intraday_rv_loss_ablation/seed_*/intraday_rv_bakeoff.json`.

**QLIKE (lower better, mean ± std across seeds):**

| horizon | HAR | DL-Huber | DL-QLIKE | DL-QLIKE vs HAR gain CI90 |
| --- | ---: | ---: | ---: | --- |
| h=1  | 0.2229 ± 0.0000 | 0.2200 ± 0.0025 | **0.1989 ± 0.0009** | [+0.017, +0.032] |
| h=5  | 0.2194 ± 0.0000 | 0.2223 ± 0.0033 | **0.1988 ± 0.0024** | [+0.013, +0.029] |
| h=22 | 0.3597 ± 0.0000 | 0.3837 ± 0.0160 | **0.3318 ± 0.0040** | [+0.003, +0.058] |

**R² (higher better, mean ± std):**

| horizon | HAR | DL-Huber | DL-QLIKE |
| --- | ---: | ---: | ---: |
| h=1  | 0.7464 ± 0.0000 | 0.7503 ± 0.0017 | 0.7355 ± 0.0014 |
| h=5  | 0.7338 ± 0.0000 | 0.7318 ± 0.0021 | 0.7282 ± 0.0011 |
| h=22 | 0.6044 ± 0.0000 | 0.5898 ± 0.0145 | 0.5863 ± 0.0030 |

Read: **DL-Huber ties HAR on QLIKE** (h=1 nearly identical, h=5 marginally worse, h=22 actively worse). Same DL with the loss switched to QLIKE **strictly beats HAR on QLIKE at every horizon with CI strictly above zero** under the block bootstrap. On symmetric R², DL-QLIKE trades a sliver of accuracy for the asymmetric objective it was trained on, exactly as predicted. With architecture, features, training data, walk-forward folds, embargo, and seeds all held constant, **the loss is the entire lever behind the beat-HAR result**. Text is not in the picture; this is the cleanest possible loss-vs-no-loss attribution.

## Rate volatility — text is null even on the Fed's home turf

The sharpest remaining prior for text was interest-rate volatility (the Fed directly controls the curve, so text-to-rate-vol should have the highest signal-to-noise). Targets: trailing-22-day realized vol of daily 2-year (FRED DGS2) and 10-year (TNX) yield changes, forecast forward at h ∈ {1, 5, 22}.

Rate vol is *extremely* forecastable (HAR R² 0.88–0.99 — more persistent than equity vol). Text-vs-market is null overall; the only positive flicker — the 2-year on FOMC-adjacent days (point +0.014/+0.024/+0.038) — **does not survive the moving-block bootstrap** (every CI straddles zero), and the 10-year *hurts* at 22 days. So text adds nothing even where it economically should most: the negative result is complete to the asset class the Fed most directly drives.

## Deployable forecaster

The win is packaged as a market-outlook model: a **5-seed ensemble** of the QLIKE-DLq (mean of log-RV predictions), full-train, with **walk-forward out-of-sample conformal bands** (each fold's interval calibrated from prior folds' OOS residuals — no training data sacrificed; the correct scheme for a small, non-stationary series). A saved artifact carries the per-seed weights, HAR coefficients, standardization stats, and conformal quantiles, so a serving layer can load it and emit a banded multi-horizon forecast.

| horizon | QLIKE: HAR / ensemble | gain (block CI) | 90% band empirical coverage |
| --- | --- | --- | --- |
| 1-day  | 0.2229 / **0.1973** | [+0.019, +0.033] | 85.5% |
| 5-day  | 0.2194 / **0.1973** | [+0.015, +0.030] | 87.6% |
| 22-day | 0.3597 / **0.3266** | [+0.005, +0.068] | 91.9% |

The ensemble's beat-HAR is seed-robust at every horizon. Bands are well-calibrated at 22 days; at 1- and 5-day they modestly **under-cover** (90% nominal → 85–88%), the expected conformal-under-non-stationarity effect (prior-fold residuals slightly under-estimate later-fold volatility-of-vol). The point forecast — the win — is unaffected; adaptive conformal (ACI) would tighten short-horizon coverage if needed.

**Methodological note (caught from results, not code).** A first build used standard split-conformal, carving a calibration tail out of each train fold; at the data-hungry 5- and 22-day horizons the lost 20% of training data *destroyed* the beat-HAR (22-day per-seed QLIKE 0.48 vs the full-train 0.327). Switching to full-train models with walk-forward OOS bands restored it. The lesson: on a small, persistent series, sacrificing training data for calibration can cost more than the bands are worth — calibrate from out-of-sample errors instead.

## Takeaway

A two-sided result. **FOMC/Fed text adds no forecasting signal** (page 21, exhaustive). **But the correct loss does:** training a deep model on QLIKE makes it beat HAR on intraday realized measures, robustly and deployably. The levers that matter for volatility forecasting here are the **loss function** and the **realized-measure features** — not text, not architecture, not model capacity.
