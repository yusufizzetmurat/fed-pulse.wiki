# Production Forecaster: What Works

## Summary

Two positive forecasting results ship in the product. Reframing the problem from event-sparse FOMC days to dense daily samples makes realized volatility and trading volume forecastable. Training a deep model on the QLIKE loss beats HAR on QLIKE, the first beat-HAR result in the project, and is packaged as a 5-seed conformal-banded multi-horizon ensemble serving SPX, NDX, and DJI. Text contributes nothing to any of this; see wiki page 16 for the full null panel across encoders, channels, and surprise mechanisms.

## Dense forecasting reframe

Every prior framing (3-class vol regime, intraday reaction direction, intraday reaction magnitude) squeezed the problem into ~110-2,400 discrete FOMC events. Results sat at or near chance with wide CIs. The binding constraint was sampling a noisy target on too few points, not the features. The intraday pivot (ADR 0045) confirmed it: even with clean data, 110 events pinned every target at chance.

The dense setup forecasts every trading day on the existing daily market history (`_market_cache`: GSPC 1975-2026, VIX, rates), with FOMC-ness as a feature rather than the sampling unit. Targets are realized vol at h = 1/3/5/10 days and 3-day abnormal volume (regression, log-vol). Baselines are HAR-RV (vol) and AR (volume). 9,096 walk-forward days (1990+), embargoed, seed 11.

| target | model R² (90% CI) | HAR/AR baseline R² |
| --- | --- | ---: |
| rv_1 | 0.133 [0.116, 0.150] | 0.136 |
| rv_3 | 0.433 [0.418, 0.447] | 0.395 |
| rv_5 | 0.487 [0.474, 0.500] | 0.481 |
| rv_10 | **0.559** [0.547, 0.570] | 0.527 |
| abnormal volume | 0.301 [0.280, 0.321] | 0.270 |

Residual-stacking on HAR/AR floors the model at the baseline and lifts it on 4/5 targets. Out-of-sample R² reaches ~0.56 on vol and ~0.30 on volume, with tight intervals, on a different universe from the event-based nulls. QLIKE on the dense panel improves roughly 10% over HAR once the loss-function lever is applied (next section).

### Leakage controls

A correct pipeline should find vol predictable and returns unpredictable. If returns leaked, so would vol.

| test | R² | reading |
| --- | ---: | --- |
| +control: vol (rv_5) via HAR | +0.480 | vol predictable, matches HAR literature |
| -control: next-1d return (momentum) | +0.003 | returns unpredictable, no leakage |
| -control: next-5d return | +0.004 | efficient markets, as expected |
| trap: next close *level* (random walk) | +1.000 | predicting price levels is a random-walk artifact, zero skill |

The ~0 return R² is decisive. A leaky pipeline would show returns predictable too, so the dense vol/volume R² ≈ 0.5 is trustworthy. Methodological caution for future work: never report R² on price levels; 1.0 is the random walk, not skill. Forecast returns/vol.

## QLIKE beats HAR

Three axes are separated:

- Text: null everywhere (wiki page 16).
- Architecture: on QLIKE, a plain MLP, a leverage-effect σLSTM, and a sequence model all land in the same place. Capacity is not the bottleneck. HAR, a linear model, is near its ceiling.
- Loss: training on QLIKE instead of MSE/Huber moves the needle.

QLIKE, `QLIKE(σ²_true, σ²_pred) = σ²_true/σ²_pred − log(σ²_true/σ²_pred) − 1`, is the econometric-standard volatility loss. It is asymmetric. Under-prediction of a variance spike is penalised far more than over-prediction. HAR's log-OLS minimises a symmetric error and systematically under-predicts spikes. A deep model trained directly on QLIKE calibrates to the asymmetric objective and wins on it.

Daily realised-variance forecast at h ∈ {1, 5, 22}, residual-stacked on HAR (HAR is the floor), walk-forward with embargo, moving-block bootstrap (block = horizon) on the QLIKE gain. The deep model is an MLP on the realised-measure feature set (RV, RS±, BV, RQ, skew, kurtosis, Parkinson, volume), trained with the QLIKE loss (`DLq`).

| horizon | QLIKE: HAR | QLIKE: DLq | DLq−HAR gain (block CI) | OOS-R² (HAR / DLq) |
| --- | --- | --- | --- | --- |
| 1-day  | 0.2229 | **0.1978** | [+0.018, +0.034] | 0.746 / 0.738 |
| 5-day  | 0.2194 | **0.2015** | [+0.013, +0.023] | 0.734 / 0.728 |
| 22-day | 0.3597 | **0.3273** | [+0.004, +0.067] | 0.604 / 0.590 |

DLq beats HAR on QLIKE at every horizon, block-bootstrap-confirmed (22-day is just-significant). The win is metric-specific. On symmetric R², DLq ties HAR, trading symmetric accuracy for the asymmetric loss it was trained on. For a risk-management vol forecast, where under-prediction is the costly error, this is a useful improvement. On plain accuracy, HAR remains unbeaten.

### Architecture invariance of the win

A QLIKE-trained leverage-effect LSTM (gated downside/upside realised-semivariance) beats HAR on QLIKE by the same margin as the MLP (h1 [+0.016, +0.026], h5 [+0.012, +0.028]), confirming the win is loss-driven, not architecture-driven. A causal TCN was trained poorly in a single configuration and is not a fair comparison: an exp-loss residual blow-up, bounded by a residual clamp but never converging. Training-config issue, not a finding.

### Loss-isolation control: 5-seed Huber-vs-QLIKE on the same DL

Direct isolation of the loss as the lever. Same DL on the same features (HAR lags + RV / RS± / BV / RQ / skew / kurtosis / Parkinson / volume), no text, trained twice, once on Huber and once on QLIKE, across the full official seed set {11, 29, 47, 71, 97}, 5-fold expanding walk-forward, embargo `h+1`, 300 epochs per fold per seed (CPU-only; ~70 s wall-clock for the whole batch). Artifact: `data/processed/intraday_rv_loss_ablation/seed_*/intraday_rv_bakeoff.json`.

QLIKE (lower better, mean ± std across seeds):

| horizon | HAR | DL-Huber | DL-QLIKE | DL-QLIKE vs HAR gain CI90 |
| --- | ---: | ---: | ---: | --- |
| h=1  | 0.2229 ± 0.0000 | 0.2200 ± 0.0025 | **0.1989 ± 0.0009** | [+0.017, +0.032] |
| h=5  | 0.2194 ± 0.0000 | 0.2223 ± 0.0033 | **0.1988 ± 0.0024** | [+0.013, +0.029] |
| h=22 | 0.3597 ± 0.0000 | 0.3837 ± 0.0160 | **0.3318 ± 0.0040** | [+0.003, +0.058] |

R² (higher better, mean ± std):

| horizon | HAR | DL-Huber | DL-QLIKE |
| --- | ---: | ---: | ---: |
| h=1  | 0.7464 ± 0.0000 | 0.7503 ± 0.0017 | 0.7355 ± 0.0014 |
| h=5  | 0.7338 ± 0.0000 | 0.7318 ± 0.0021 | 0.7282 ± 0.0011 |
| h=22 | 0.6044 ± 0.0000 | 0.5898 ± 0.0145 | 0.5863 ± 0.0030 |

DL-Huber ties HAR on QLIKE: h=1 nearly identical, h=5 marginally worse, h=22 actively worse. The same DL with the loss switched to QLIKE strictly beats HAR on QLIKE at every horizon with CI strictly above zero under the block bootstrap. On symmetric R², DL-QLIKE trades a sliver of accuracy for the asymmetric objective it was trained on, as predicted. With architecture, features, training data, walk-forward folds, embargo, and seeds all held constant, the loss is the entire lever behind the beat-HAR result. Text is not in the picture. This is the cleanest available loss-vs-no-loss attribution.

## Conformal-banded multi-horizon production forecaster

The win is packaged as a market-outlook model: a 5-seed ensemble of the QLIKE-DLq (mean of log-RV predictions), full-train, with walk-forward out-of-sample conformal bands. Each fold's interval is calibrated from prior folds' OOS residuals, so no training data is sacrificed. This is the correct scheme for a small, non-stationary series. A saved artifact carries the per-seed weights, HAR coefficients, standardisation stats, and conformal quantiles, so a serving layer can load it and emit a banded multi-horizon forecast. 5 seeds × 3 horizons = 15 `.pt` weights. Per-asset coverage for SPX, NDX, and DJI ships in PR #660.

| horizon | QLIKE: HAR / ensemble | gain (block CI) | 90% band empirical coverage |
| --- | --- | --- | --- |
| 1-day  | 0.2229 / **0.1973** | [+0.019, +0.033] | 85.5% |
| 5-day  | 0.2194 / **0.1973** | [+0.015, +0.030] | 87.6% |
| 22-day | 0.3597 / **0.3266** | [+0.005, +0.068] | 91.9% |

The ensemble's beat-HAR is seed-robust at every horizon. Bands are well-calibrated at 22 days. At 1- and 5-day they modestly under-cover (90% nominal → 85-88%), the expected conformal-under-non-stationarity effect: prior-fold residuals slightly under-estimate later-fold volatility-of-vol. The point forecast is unaffected. Adaptive conformal (ACI) would tighten short-horizon coverage if needed.

**Methodological note (caught from results, not code).** A first build used standard split-conformal, carving a calibration tail out of each train fold. At the data-hungry 5- and 22-day horizons the lost 20% of training data destroyed the beat-HAR (22-day per-seed QLIKE 0.48 vs the full-train 0.327). Switching to full-train models with walk-forward OOS bands restored it. The lesson: on a small, persistent series, sacrificing training data for calibration can cost more than the bands are worth. Calibrate from out-of-sample errors instead.

## Architecture sweep ceiling

The QLIKE-loss win is loss-driven. Three plausible improvements remained untested: joint multi-horizon training, a known-future FOMC-calendar input, and native quantile (pinball) prediction bands. A joint model (shared trunk to per-horizon heads emitting monotone quantiles {0.05, 0.5, 0.95}, trained with pinball + QLIKE-on-median, residual-stacked on HAR) tests all three at once against HAR and the per-horizon QLIKE-MLP.

| horizon | QLIKE: HAR / MLP / joint(+cal) / joint(no-cal) | joint vs MLP | joint vs HAR | 90% band coverage |
| --- | --- | --- | --- | --- |
| 1-day  | 0.224 / 0.194 / 0.196 / 0.199 | [−0.004, +0.000] | [+0.022, +0.034] | 64% |
| 5-day  | 0.221 / 0.195 / 0.199 / 0.200 | [−0.010, +0.001] | [+0.013, +0.030] | 66% |
| 22-day | 0.360 / 0.324 / 0.353 / 0.349 | [−0.064, +0.001] | [−0.018, +0.031] | 66% |

Three negatives drop out:

1. Joint multi-horizon does not beat the per-horizon QLIKE-MLP. It beats HAR at h1/h5 but is worse at h22 (0.353 vs the MLP's 0.324; vs-HAR straddles zero). The shared trunk trades the long horizon away. The simpler per-horizon model wins.
2. The known-future FOMC calendar adds nothing. The with/without-calendar ablation is within noise at every horizon. FOMC days are too sparse for the proximity feature to carry information.
3. Native pinball quantile bands under-cover badly. Roughly 65% empirical at 90% nominal, worse than the split-conformal bands (85-92%) used in the production forecaster. Conformal's distribution-free finite-sample coverage is the right banding here, not learned quantiles.

The per-horizon QLIKE-MLP ensemble plus conformal bands remains the production design. Architecture, multi-horizon coupling, known-future calendar, and quantile heads all fail to improve on it. Both ablations live on the unmerged `text-surprise-drift` branch as the record.

## Volume head

Unlike text, trading volume is predictive. Daily log-volume is highly persistent (lag-1 autocorrelation ~0.99) and clusters, so a simple autoregressive model forecasts it well. Two heads were built and evaluated walk-forward with moving-block bootstrap CIs.

| Head | Result |
| --- | --- |
| **Forward daily volume** (1d / 1w / 1mo) | HAR (Corsi log-volume lags) R² **0.981 / 0.989 / 0.992** |
| Forward daily — DL on the same | 0.972 / 0.980 / 0.981. Worse than HAR at every horizon (gain CI strictly negative) |
| **Event-window volume** (FOMC announcement reaction) | market-based R² **≈0.59** from pre-window features |

The DL head was given a fair shot: calendar-seasonality features (day-of-week, month/quarter-end), a larger network, more epochs, and a matched rich-*linear* comparator. It still lost. The only gain was a microscopic linear calendar bump at the 1-day horizon (+0.0007). HAR is the volume head: cheap, deterministic, near its ceiling. Same lesson as the realized-vol bake-off on a persistence-dominated series — a simple autoregressive model is at the ceiling, and added complexity (DL, or a non-autoregressive seasonality model like Prophet) does not help. Prophet would do worse here, contesting the small seasonal slice while ignoring the dominant lag signal. The head serves as an "expected volume" card alongside the volatility outlook, with conformal bands matching the QLIKE forecaster's serving format.

## Stance classifier resolution

The hawkish/dovish/neutral stance layer (the "what the Fed said" read the dashboard surfaces) had a serving defect.

1. **Wrong fallback model id.** The configured cloud-fallback id `gtfintechlab/fomc-roberta-any-exp` does not resolve on the Hub (the registry already documented this). Whenever the local fine-tuned checkpoint was absent (CI, fresh deploys), the encoder silently fell back to a generic news-sentiment model whose POSITIVE/NEGATIVE labels are not hawkish/dovish/neutral. Fixed: repoint to `gtfintechlab/FOMC-RoBERTa` (with its `LABEL_0/1/2` → dovish/hawkish/neutral mapping, verified empirically), plus a strict guard so a missing-access token fails loudly instead of degrading silently.
2. **Own model now serves everywhere.** The production stance model is the project's custom multi-axis classifier, published on the Hub. The serving resolver now pulls that checkpoint from the Hub when no local one exists, so the project's own model serves in every environment and FOMC-RoBERTa is never reached at runtime. It is now a documented baseline, not a dependency.

### Why a fair head-to-head is hard

A clean comparison ("project model vs FOMC-RoBERTa") is not possible on the existing labels: every labeled source is in the multi-axis model's training set, and the Trillion-Dollar-Words FOMC set is in FOMC-RoBERTa's. Any naive number is contaminated for one side. Headline accuracies (multi-axis ~0.90, FOMC-RoBERTa ~0.81) are both inflated by training-set memorization and collapse to ~0.55, roughly tied, on a mutually-clean cross-scheme held-out that neither trained on. A genuinely fair comparison requires fresh labels neither model has seen (a labeling effort, not a modelling one). A new fine-tune was therefore redundant and was not pursued. A fair-comparison harness is retained for a future clean evaluation. The methodological lesson — that argmax accuracy on training-overlapped data inflates both sides, and per-axis macro-F1 on a mutually-clean held-out is the only fair read — generalises to any classifier evaluated against a public baseline trained on overlapping corpora.

## What does NOT contribute

Text is null for forecasting across every channel tested: full-text PCA blocks, delta-only surprise scalars, standalone text-vs-mean, regime classification, magnitude regression, abnormal volume, downside semivariance, jumps, correlation, rate vol, and post-FOMC drift. The null is encoder-invariant (FinBERT fed-adjacent, fed-adjacent-xbank, ProsusAI), architecture-invariant, and surprise-controlled. The labeled stance layer powers the description side of the product (what the Fed communicated). The forecast layer ships from market-microstructure features and the QLIKE loss. Wiki page 16 has the full null panel with power analysis (MDE 0.018 at rv_3, n=262) and the rate-vol and surprise-drift extensions.
