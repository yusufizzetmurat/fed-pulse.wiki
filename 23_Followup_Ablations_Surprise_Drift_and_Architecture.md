# Follow-up ablations: text-surprise drift & forecaster architecture

**Status: research finding, documented.** Two final ablations, both negative, both *tightening* the existing verdicts rather than overturning them. They close the last open question on each axis: (1) the **text-surprise → post-FOMC drift** test shuts the final theoretically-live door for text (companion to page 21's comprehensive null); (2) a **multi-horizon / known-future-calendar / quantile-band** forecaster sweep confirms the QLIKE-loss result is the ceiling and the production design (page 22) is the right one. Code lives on the unmerged branch `text-surprise-drift`.

## 1. Text-surprise → post-FOMC drift (the last text mechanism)

The deepest reason text nulls for forecasting: alpha lives in text **relative to what the market already priced** (the surprise), and a text-only model can't compute that — by end-of-day the statement is priced. The one untested version: build the surprise explicitly and target the **drift** *after* the announcement (the post-FOMC under-reaction literature), not the immediate reaction.

**Method (leak-safe, event study over ~412 fixed-time FOMC texts).** Per statement-day t: the drift target is the forward SPX (and 2Y/10Y yield) log-change **close(t) → close(t+h)**, h ∈ {1,3,5,10} — which *excludes* the within-day reaction (the same-day move is a control feature, not the target). The "text-surprise" is the FinBERT embedding, per-fold PCA-reduced and **residualized on the market+MP-surprise baseline** (VIX, trailing vol/return, the MP-surprise factors, and the immediate same-day move) — i.e. the part of the statement's content the market's read didn't capture. Test its marginal value over the baseline (OOS-R², directional accuracy, moving-block bootstrap on the gain), walk-forward with embargo ≥ h.

**Result — null in equities; one multiplicity-weak rate lead.** Baseline R² is negative on the forward drift almost everywhere (the priced features don't beat the train mean out-of-sample — consistent with an efficient immediate reaction), and the text-surprise adds nothing for SPX: every gain is ≤ 0 or its CI straddles zero, and at h=1 it reliably *hurts* (overfit). The only positive is the **2-year-yield** drift — the most Fed-sensitive tenor — where `dgs2_drift_3` shows a gain of **+0.056 [+0.006, +0.113]** and directional accuracy 0.558 → 0.591. But this is **1 of 12 simultaneous tests, not multiplicity-corrected** (≈1 false positive expected at this count), so it is a **lead at best, not a finding**. Leak-safety was independently reviewed across six axes and the 2Y lead confirmed not leak-inflated.

**Verdict:** the surprise mechanism — the last theoretically-live path for text — adds no tradable signal in equities. The text null is now total, including the one channel the rest of the investigation kept pointing at.

## 2. Forecaster ablations — multi-horizon, known-future calendar, quantile bands

Given that the QLIKE-loss win (page 22) is loss-driven, three plausible improvements remained untested: joint **multi-horizon** training, a **known-future FOMC-calendar** input, and **native quantile** (pinball) prediction bands. A joint model — shared trunk → per-horizon heads emitting monotone quantiles {0.05, 0.5, 0.95}, trained with pinball + QLIKE-on-median, residual-stacked on HAR — tests all three at once against HAR and the per-horizon QLIKE-MLP.

| horizon | QLIKE: HAR / MLP / joint(+cal) / joint(no-cal) | joint vs MLP | joint vs HAR | 90% band coverage |
| --- | --- | --- | --- | --- |
| 1-day  | 0.224 / 0.194 / 0.196 / 0.199 | [−0.004, +0.000] | [+0.022, +0.034] | 64% |
| 5-day  | 0.221 / 0.195 / 0.199 / 0.200 | [−0.010, +0.001] | [+0.013, +0.030] | 66% |
| 22-day | 0.360 / 0.324 / 0.353 / 0.349 | [−0.064, +0.001] | [−0.018, +0.031] | 66% |

**Three clean negatives:**
1. **Joint multi-horizon does not beat the per-horizon QLIKE-MLP.** It beats HAR at h1/h5 but is *worse* at h22 (0.353 vs the MLP's 0.324; vs-HAR straddles zero) — the shared trunk trades the long horizon away. The simpler per-horizon model is better.
2. **The known-future FOMC calendar adds nothing** — the with/without-calendar ablation is within noise at every horizon (FOMC days are too sparse for the proximity feature to carry information).
3. **Native pinball quantile bands under-cover badly** — ~65% empirical at 90% nominal — meaningfully worse than the **split-conformal** bands (85–92%) used in the production forecaster. Conformal's distribution-free finite-sample coverage is the right banding here, not learned quantiles.

**Verdict:** the result *reaffirms the production design*. The per-horizon QLIKE-MLP ensemble + conformal bands (page 22; published artifact) remains the best deployable forecaster; architecture, multi-horizon coupling, the known-future calendar, and quantile heads all fail to improve it.

## Takeaway

The research program is comprehensively closed. **Text is null everywhere** — magnitude, regime, volume, downside, jumps, correlation, rate-vol, **and surprise/drift** — across encoders, architectures, data regimes, surprise-controlled and honest. The **one positive is the QLIKE loss** (a deep model on intraday realized measures beats HAR on QLIKE), and it is the **ceiling**: architecture, multi-horizon, known-future calendar, and quantile banding add nothing on top of the per-horizon QLIKE-MLP with conformal bands. Both ablations live on the unmerged `text-surprise-drift` branch as the record.
