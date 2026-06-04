# Architecture and Encoder Bake-offs

Reference: `dev`, harnesses `app.data.intraday_rv_arch` (extended), `scripts/build_forecasting_matrix.py`,
`scripts/build_stance_bakeoff.py`. Walk-forward, expanding window, official seeds `{11, 29, 47, 71, 97}`.

Two clean leaderboards on a single split each: every neural core on the same realised-volatility
regression task, and every stance encoder on the same held-out classification split. Both confirm
the project's standing result — a strong classical baseline is hard to beat, and the gains that do
exist are small and live on the correct loss, not on R².

## 1. Forecasting matrix (market-only, no text)

Every core forecasts forward realised variance, residual-stacked on HAR, QLIKE-trained, scored on the
identical set of test origins per fold (5-min realised-measure series, S&P 500, 5385 days, horizons
1 / 5 / 22 days, embargo `h+1`). Sequence cores reuse the project's own modules (DLinear, Informer,
the small Transformer, the causal TCN); the flat MLP mirrors the production DLq. Neural rows are mean
over five seeds with a 90% Student-t interval; HAR and GARCH(1,1) are deterministic. The abnormal-volume
target is MSE-trained on log-volume (QLIKE is a variance loss and is not reported there).

### Realised volatility — OOS-R² (higher better) and QLIKE (lower better)

| Core | R² h1 | R² h5 | R² h22 | QLIKE h1 | QLIKE h5 | QLIKE h22 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HAR (baseline) | **0.745** | **0.737** | **0.604** | 0.223 | 0.218 | 0.354 |
| GARCH(1,1) | 0.090 | 0.126 | −0.020 | 0.430 | 0.379 | 0.408 |
| MLP (flat, DLq-style) | 0.732 | 0.729 | 0.582 | **0.199** | 0.199 | 0.320 |
| LSTM | 0.730 | 0.722 | 0.550 | 0.203 | 0.201 | 0.335 |
| GRU | 0.732 | 0.725 | 0.565 | 0.201 | 0.202 | 0.335 |
| TCN | 0.729 | 0.721 | 0.578 | 0.204 | 0.202 | 0.325 |
| σLSTM (leverage) | 0.727 | 0.724 | 0.568 | 0.201 | **0.196** | **0.309** |
| Transformer | 0.729 | 0.716 | 0.563 | 0.203 | 0.202 | 0.331 |
| DLinear | 0.723 | 0.720 | 0.572 | 0.204 | 0.198 | 0.324 |
| Informer | 0.729 | 0.716 | 0.563 | 0.201 | 0.200 | 0.329 |

### Abnormal volume — OOS-R²

| Core | h1 | h5 | h22 |
| --- | ---: | ---: | ---: |
| HAR (baseline) | 0.833 | 0.872 | **0.845** |
| MLP | 0.834 | 0.872 | 0.845 |
| LSTM | 0.833 | 0.872 | 0.840 |
| GRU | 0.835 | 0.872 | 0.837 |
| TCN | 0.833 | 0.870 | 0.839 |
| σLSTM | 0.832 | 0.871 | 0.842 |
| Transformer | 0.835 | 0.870 | 0.830 |
| DLinear | 0.830 | 0.862 | 0.838 |
| Informer | 0.835 | 0.873 | 0.842 |

### Reading

- On **R²** no neural core meaningfully beats HAR: it leads on realised volatility, and on volume the
  cores only match it (every core within ~0.01, a few a hair above at h1/h5). Architecture choice
  barely moves the fit once a residual sits on the HAR floor.
- On **QLIKE** every neural core edges HAR (≈0.20 vs 0.223 at h1; 0.31–0.33 vs 0.354 at h22). The
  leverage σLSTM is the best at the longer horizons (0.196 at h5, 0.309 at h22); the flat MLP ties it
  at h1. The win is real but small and lives only on the variance-correct loss.
- **GARCH(1,1)** on daily returns is far behind a realised-measure HAR (R² 0.09 at h1) — the expected
  gap between a daily-return volatility proxy and 5-minute realised variance.

## 2. Stance encoder bake-off

Every model is scored on one held-out split — the Fed-stance set `gtfintechlab_federal_reserve_system`
+ `op_fed`, n = 1112, deduplicated by text hash against the TDW training pool (`hf_fomc_communication`,
n = 2408), so no row has training overlap. A pure cross-bank held-out is not used: the cross-bank
variant trains on cross-bank text, which would leak. Encoder rows fine-tune a 3-class head on TDW over
five seeds (mean ± 95% Student-t CI over seeds); native-stance and LLM rows are zero-shot (95% bootstrap
CI over the test set). Class counts: dovish 458, neutral 346, hawkish 308.

| Model | Macro-F1 | 95% CI | Acc | H / D / N F1 | Setup |
| --- | ---: | --- | ---: | --- | --- |
| **finbert-fed-adjacent-xbank (ours)** | **0.709** | [0.693, 0.724] | 0.708 | 0.72 / 0.71 / 0.70 | fine-tune on TDW |
| gtfintechlab/FOMC-RoBERTa | 0.578 | [0.549, 0.606] | 0.575 | 0.62 / 0.55 / 0.57 | zero-shot, **contamination ceiling** |
| Claude Haiku 4.5 | 0.560 | [0.528, 0.589] | 0.573 | 0.48 / 0.61 / 0.58 | zero-shot LLM, temp 0 |
| finbert-fed-adjacent-xbank-dapt (ours) | 0.542 | [0.533, 0.551] | 0.548 | 0.55 / 0.59 / 0.50 | fine-tune on TDW |
| ProsusAI/finbert | 0.542 | [0.521, 0.563] | 0.526 | 0.50 / 0.57 / 0.51 | fine-tune on TDW |
| finbert-fed-adjacent (ours) | 0.540 | [0.522, 0.558] | 0.548 | 0.55 / 0.56 / 0.53 | fine-tune on TDW |
| bge-large-en-v1.5 + linear head | 0.539 | [0.510, 0.568] | 0.541 | 0.54 / 0.58 / 0.49 | frozen embeddings + LogReg |
| bert-base-uncased | 0.521 | [0.492, 0.549] | 0.501 | 0.49 / 0.50 / 0.51 | fine-tune on TDW |
| MiniLM-L6-v2 + linear head | 0.496 | [0.466, 0.524] | 0.497 | 0.50 / 0.53 / 0.46 | frozen embeddings + LogReg |
| stratified-random | 0.322 | [0.313, 0.331] | — | — | sanity |
| ZiweiChen/FinBERT-FOMC | 0.295 | [0.269, 0.319] | 0.295 | 0.23 / 0.21 / 0.45 | zero-shot, sentiment head |
| majority-class | 0.158 | [0.148, 0.168] | 0.311 | 0.00 / 0.00 / 0.47 | sanity |

### Reading

- The **cross-bank fine-tuned encoder wins** at 0.709, clear of the field and above the FOMC-RoBERTa
  contamination ceiling (0.578) — the strongest evidence that cross-bank adaptation, not the base
  encoder, drives stance generalisation.
- **Claude Haiku 4.5** is the best clean zero-shot model (0.560), ahead of every off-the-shelf encoder.
- `ProsusAI/finbert`, a frozen `bge-large` probe, and the two other fine-tuned variants cluster around
  0.54 — a fine-tuned head on almost any reasonable encoder lands there.
- `ZiweiChen/FinBERT-FOMC` is a sentiment head (`Neutral / Positive / Negative`). Mapped under the
  standard convention (positive → dovish, negative → hawkish) it sits at chance: sentiment does not
  transfer to stance.

## 3. Text marginal over HAR (RV regression, FOMC-day eval)

FOMC-statement embeddings (PCA-16 + statement-delta) added on top of the HAR floor, ridge on the
residual, scored on FOMC days only. The Diebold-Mariano test uses squared-error loss differentials
with a Newey-West HAC correction (lag `h−1`).

| Target | HAR R² | +Text R² | ΔR² | 90% CI | DM stat | DM p |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| RV 1-day | 0.224 | −0.406 | −0.630 | [−0.99, −0.33] | −3.49 | 0.000 |
| RV 3-day | 0.425 | 0.188 | −0.237 | [−0.38, −0.11] | −2.22 | 0.027 |
| RV 5-day | 0.553 | 0.262 | −0.291 | [−0.45, −0.16] | −2.05 | 0.041 |
| RV 10-day | 0.581 | 0.407 | −0.174 | [−0.28, −0.09] | −2.16 | 0.031 |
| Abnormal volume | 0.336 | 0.217 | −0.119 | [−0.31, +0.01] | −1.29 | 0.198 |

Text significantly *degrades* the realised-volatility fit at every horizon (DM p < 0.05) and is
indistinguishable from the baseline on volume. This is the formal-significance companion to the
text-as-forecast null in §16.

## 4. Late-fusion gate

The deployable late-fusion model learns a per-day gate weighting text against the market path. Trained
on the same regime target, the gate stays near-closed on text-active days and opens only on rare ones.

| Horizon | Gate mean (active) | Gate p95 | Gate max |
| --- | ---: | ---: | ---: |
| h1 | 0.013 | 0.052 | 0.544 |
| h5 | 0.039 | 0.256 | 0.959 |
| h22 | 0.009 | 0.029 | 0.126 |

The mean reproduces the deployed model exactly; the max shows the gate is capable of opening but the
data rarely asks it to. Text contributes ≈1–4% of the fused signal on average.

## Method notes

- Identical folds, embargo, and seed set across every core / encoder in a table — the comparison is
  feature-for-feature and split-for-split.
- TFT is excluded from the forecasting matrix (ADR 0020): the in-repo head is a hostile evaluation of
  that architecture, not a fair one.
- The non-recurrent cores (MLP, DLinear, TCN) need a LayerNorm before the residual head to keep the
  exponential QLIKE loss from diverging on a minority of seeds — the same stabiliser the production MLP
  uses. With it, all seeds converge; median and IQR are stored alongside the mean and CI.
- The LLM row uses the Anthropic API (Claude Haiku 4.5) at temperature 0; the Gemini route was
  unavailable (exhausted quota) at run time.

Artefacts: `forecasting_matrix.json`, `stance_bakeoff_FINAL.json`, `dense_fomc_text_dm/result.json`,
`fed_comms_regime_fusion_gatemax/regime_bakeoff.json`.
