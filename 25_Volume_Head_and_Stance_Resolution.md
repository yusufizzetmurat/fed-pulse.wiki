# Volume head + stance-classifier resolution

**Status: research finding + serving fix, documented.** Two outcomes from the round that followed the late-fusion rebuild (page 24): a deployable **volume head** (an honest forecasting positive), and the **resolution of the stance classifier** (a serving bug, plus a methodological finding about evaluating it).

## Volume head — a forecastable positive (HAR, not DL)

Unlike text, trading volume is genuinely predictive: daily log-volume is highly persistent (lag-1 autocorrelation ~0.99) and clusters, so a simple autoregressive model forecasts it well. Two heads were built and evaluated walk-forward with moving-block bootstrap CIs:

| Head | Result |
| --- | --- |
| **Forward daily volume** (1d / 1w / 1mo) | HAR (Corsi log-volume lags) R² **0.981 / 0.989 / 0.992** |
| Forward daily — DL on the same | 0.972 / 0.980 / 0.981 — **worse than HAR at every horizon** (gain CI strictly negative) |
| **Event-window volume** (FOMC announcement reaction) | market-based R² **≈0.59** from pre-window features |

The DL head was given a fair shot — calendar-seasonality features (day-of-week, month/quarter-end), a larger network, more epochs, and a fair rich-*linear* comparator — and still lost; the only gain was a microscopic linear calendar bump at the 1-day horizon (+0.0007). **HAR is the volume head**: cheap, deterministic, near its ceiling. This is the same lesson as the realized-vol bake-off (page 22 era): on a persistence-dominated series a simple autoregressive model is at the ceiling, and added complexity — DL, or a non-autoregressive seasonality model like Prophet — does not help (Prophet would fare worse here, fighting for the small seasonal slice while ignoring the dominant lag signal). The head is deployable as an "expected volume" card alongside the volatility outlook.

## Stance classifier — a serving bug, not a quality problem

The hawkish/dovish/neutral stance layer (the "what the Fed said" read the dashboard surfaces) had a serving defect:

1. **Wrong fallback model id.** The configured cloud-fallback id `gtfintechlab/fomc-roberta-any-exp` does not resolve on the Hub (the registry already documented this). Whenever the local fine-tuned checkpoint was absent (CI, fresh deploys), the encoder silently fell back to a generic news-sentiment model whose POSITIVE/NEGATIVE labels are not hawkish/dovish/neutral. Fixed: repoint to the correct **`gtfintechlab/FOMC-RoBERTa`** (with its `LABEL_0/1/2` → dovish/hawkish/neutral mapping, verified empirically), plus a strict guard so a missing-access token fails loudly instead of degrading silently.
2. **Own model now serves everywhere.** The production stance model is the project's custom multi-axis classifier, published on the Hub. The serving resolver now pulls that checkpoint from the Hub when no local one exists, so our own model serves in every environment and **FOMC-RoBERTa is never reached at runtime** — it is now a documented baseline, not a dependency.

### Methodological finding — why a fair head-to-head is hard

A clean comparison ("our model vs FOMC-RoBERTa") is **not possible on the existing labels**: every labeled source is in the multi-axis model's training set, and the Trillion-Dollar-Words FOMC set is in FOMC-RoBERTa's. So any naive number is contaminated for one side — the headline accuracies (multi-axis ~0.90, FOMC-RoBERTa ~0.81) are both inflated by training-set memorization and **collapse to ~0.55, roughly tied, on a mutually-clean cross-scheme held-out** that neither trained on. A genuinely fair comparison requires *fresh labels neither model has seen* (a labeling effort, not a modelling one). A new fine-tune was therefore redundant and was not pursued; a fair-comparison harness is retained for a future clean evaluation.

## Takeaway

Labeled data powers the **stance / description layer** (what the Fed communicated), which now serves honestly in every environment; it was never the forecasting signal — text is null for forecasting (pages 21, 24). And **volume, like volatility, is forecastable by a simple HAR model** — the project's edges remain autoregressive (HAR/QLIKE on realized measures), not textual.
