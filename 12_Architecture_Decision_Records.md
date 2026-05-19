# Architecture Decision Records

Records follow the [MADR](https://adr.github.io/madr/) template. Status values are `accepted`, `superseded`, or `deprecated`; supersession is recorded on the new record under a **Superseded by** line. References from code or other wiki pages cite records as **ADR 0001**, **ADR 0006**, and so on.

| # | Title | Status | Date |
| --- | --- | --- | --- |
| 0001 | Walk-forward folds | accepted | 2026-03-15 |
| 0002 | Elapsed-time decay attention | accepted | 2026-04-05 |
| 0003 | Market-data snapshot vs live yfinance | accepted | 2026-05-12 |
| 0004 | Source-type schema | accepted | 2026-05-05 |
| 0005 | Multi-axis label schema | accepted | 2026-05-13 |
| 0006 | Abandon LLM-as-judge pseudo-labelling | accepted | 2026-05-13 |
| 0007 | Pivot from continuous regression to vol-regime classification | accepted | 2026-05-19 |
| 0008 | Cross-bank rows as auxiliary multi-task supervision | accepted | 2026-05-19 |

---

## ADR 0001 — Walk-forward folds

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-03-15

### Context

FOMC events are sparse (~8 per year) and the publishable claim is about *forecast* quality — what the model knows about future returns given only information available at decision time. K-fold cross-validation on a time-ordered dataset leaks future information into training and produces optimistic metrics. The benchmark policy needs a split protocol that mirrors how the model would be used in production: train on the past, evaluate on the future.

### Decision

Use expanding walk-forward folds with strict `train_end < val_start < test_start` ordering. Five folds total. The same fold manifest is used across every model in a comparison so RMSE differences are attributable to the model, not the split.

### Consequences

- Fold 2 and fold 4 are the only folds with labelled test rows in the current corpus; folds 1, 3, 5 cover periods where the labelled set is empty on the test surface. Closing the coverage gap is a Phase 2 / 6 deliverable.
- Reporting holdout for v1 architecture closure is `wf_fold_3`. v2 evaluation uses the same fold so the headline numbers compare cleanly.
- Block-bootstrap CIs on the test fold replace 5-seed mean ± SD wherever the thesis quotes a comparison; the seed standard deviation captures head-init noise, not generalisation noise.

---

## ADR 0002 — Elapsed-time decay attention

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-04-05

### Context

Each market row in the LSTM sequence has an `elapsed_time` value: days between the row's date and the most recent FOMC document. Information from FOMC text loses predictive value as elapsed time grows — forward guidance issued three weeks ago carries less weight on today's price than the same guidance issued yesterday. A naïve LSTM that consumes the sentiment scalar at every timestep treats far-from-FOMC and near-FOMC days equally.

### Decision

Apply `exp(-λ · |elapsed_time|)` decay to the text channel before the LSTM consumes it. `λ` is a learnable scalar parameterised through `softplus(raw_λ)` so it stays non-negative. The same machinery is later extended to `ChunkAttentionPooler` (Variant B) where the decay multiplies *values* before the softmax-weighted sum.

### Consequences

- Phase 4 ablations show Variant A (this decay) beats the no-decay baseline by ~8% on `wf_fold_3` combined RMSE.
- v2 architecture promotes the same decay primitive to operate over real chunk embeddings instead of a pooled scalar — the math is unchanged, the input dimensionality grows.
- λ-sensitivity sweep against the official seed set is a Phase 5 deliverable; `λ_init = 1.5` is the current default.
- Attention weights and λ values are surfaced to the dashboard for the XAI panel.

---

## ADR 0003 — Market-data snapshot vs live yfinance

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-12

### Context

`benchmark-policy.md` enforces version immutability: a published `run_id` is never reused and protocol changes require a version bump. The market-data column of the feature vector is part of that protocol. If the underlying close prices change between training and a re-evaluation (yfinance retro-adjusts splits and dividends, Yahoo can revise historical bars), the immutability claim is a fiction.

FRED is licence-clean and authoritative for macro series. yfinance is the only free option for full-history equity index closes — FRED's `SP500` and `DJIA` series are capped at a 10-year rolling window by S&P / DJ licensing and cannot cover a 2010-start benchmark.

### Decision

- `scripts/snapshot_market_data.py` pulls every benchmarked ticker once and writes a parquet under `data/raw/market/<symbol>.parquet`. A SHA-256 entry plus the source (`fred` or `yfinance`) lands in `data/raw/market/SOURCES.lock`.
- `services/market_data.py` dispatches on `FED_PULSE_MARKET_SOURCE`: `snapshot` reads the committed parquet, `live` (default) keeps yfinance for the dashboard.
- Routing per ticker: FRED for VIX, treasury yields, USD broad index, gold AM fix, WTI, fed funds, NASDAQ composite. yfinance for `^GSPC` and `^DJI`.

### Consequences

- Benchmark reproducibility binds to the committed parquet + SHA, not to a live API.
- Live `/analyze` calls still hit yfinance — the dashboard's freshness requirement is separate from the benchmark's reproducibility requirement.
- Regenerating a snapshot from a different point in time will produce a different SHA; either commit the new parquet (and document the cutover) or pin the existing one. Never silently update.

---

## ADR 0004 — Source-type schema

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-05

### Context

The labelled corpus started as FOMC statements + minutes only. Corpus expansion brings in Fed-adjacent material: chair and governor speeches, Congressional testimony, FOMC press conference transcripts, Beige Book entries, NY Fed Liberty Street Economics posts, regional research. These differ in release cadence, audience, and discourse style, so models trained on FOMC text alone may not transfer cleanly. The schema needs an explicit field naming the source so cross-source stratified analysis is possible.

### Decision

Every normalized row carries `source_type` from a closed vocabulary: `fomc_statement`, `fomc_minutes`, `fomc_press_conference`, `chair_speech`, `governor_speech`, `congressional_testimony`, `beige_book`, `regional_research`, `ny_fed_liberty_street`. The vocabulary is owned by `docs/data-and-training-contracts.md`. Adding a new source requires both a code change (an adapter under `backend/app/data/sources/`) and a vocabulary update; out-of-vocabulary values are rejected at the quality-validation stage.

### Consequences

- `backend/app/data/source_type_stratified_analysis.py` joins predictions to `source_type` and emits per-source-type macro-F1 / accuracy / per-class scores.
- The Phase 5 cross-source transfer matrix trains on `fomc_statement` + `fomc_minutes` and evaluates on the other source types to measure transferability — a key piece of the thesis's external-validity claim.
- Sample weights (ADR 0005, provenance routing) are computed per row independent of `source_type`, so source-type-stratified results remain comparable across provenance levels.

---

## ADR 0005 — Multi-axis label schema

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-13

### Context

Three-class stance (hawkish / dovish / neutral) collapses the economic signal in FOMC text into a single ordinal axis. Markets do not respond to "the message is hawkish" alone — they respond differently to a hawkish *forward-guidance* shock vs a hawkish *current-stance* shock (Gürkaynak-Sack-Swanson decomposition), to an uncertain hawkish message vs a confident one, and to text whose topic emphasis is inflation vs employment vs financial stability. A model with only stance has no way to express these.

### Decision

Labels carry four axes:

1. `stance` — `hawkish | dovish | neutral`. Primary axis, sourced from the Trillion Dollar Words hand-labels and downstream encoder fine-tunes.
2. `factor` — regression target in `[-1, 1]`. Loads on the Gürkaynak-Sack-Swanson decomposition: positive values weight forward-guidance shocks, negative values weight target-rate shocks.
3. `certainty` — regression target in `[0, 1]`. Derived from modal-verb density and hedge-word counts (Lucca-Trebbi style).
4. `topic` — multiclass over `inflation | employment | financial_stability | growth`. Derived from Hansen-McMahon topic shares.

Axes 2–4 are nullable per row. The TDW labelled set carries axis 1 only; rows ingested with GSS-aligned dates fill axis 2; the rest are filled by feature-derived heuristics or left null. Pandera validates the schema on parquet write.

### Consequences

- The forecaster's multi-task head has four prediction heads with weighted loss; axes with nulls contribute zero loss for those rows. Multi-task acts as auxiliary regularisation on a tiny labelled `n`.
- The Phase 6 reframing of the corpus expansion drops LLM-as-judge pseudo-labelling (ADR 0006) in favour of external corpora that carry axes 2 or 4 directly.
- Source-type-stratified analysis (ADR 0004) reports per-axis macro-F1 per `source_type`, not just stance.

---

## ADR 0006 — Abandon LLM-as-judge pseudo-labelling

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-13

### Context

Phase 4 stood up an LLM-as-judge pipeline that scored every row of the 9.7k unlabelled scraped FOMC corpus with Gemini 2.5 Flash, then proposed gating rules so the highest-confidence rows would be promoted to training pseudo-labels. The intent was the *Trillion Dollar Words*-style pipeline cited in the project's literature anchor.

Two pieces of evidence settled against this:

1. The 10-row precision audit returned Cohen's κ = 0.00 versus the human labels. The teacher's confidence had no usable signal at the document-truncation length the corpus enforces (256 tokens of FOMC minutes is boilerplate). The required ≥0.90 precision-gate was nowhere near satisfied.
2. The advising-faculty position is that LLM-as-judge is acceptable for *metric labelling* (auto-evaluator scoring a model output) but not for *training labels* on supervised tasks — the gradient signal becomes self-referential and bakes the judge's biases into the student.

### Decision

Abandon LLM-as-judge for training-label assignment. Repurpose the 9.7k unlabelled Fed-adjacent corpus as **continued-pretraining material** for FinBERT under a masked-LM objective (Araci-style domain adaptation). Produces a `FinBERT-FedAdjacent` checkpoint pinned by SHA in `backend/app/models/registry.yaml`. The checkpoint is then fine-tuned on **external high-quality labelled corpora** that we ingest through the `BaseSourceScraper` interface.

Pseudo-labels are not used as fine-tune targets anywhere in the v2 architecture.

### Consequences

- `app/data/llm_judge.py`, `app/data/pseudo_labeling.py`, and `app/data/llm_embedding_store.py` stay as code for the audit trail (so the κ = 0.00 finding is reproducible) but are removed from the v2 fine-tuning path.
- Issues #37 (LLM-as-judge augmentation) and #41 (precision-gate audit) are closed as won't-fix.
- The corpus expansion battery now sources from peer-reviewed replication packages (TDW, GSS factor decomposition, Aruoba-Drechsel, Cieslak-Schrimpf, Hansen-McMahon, Lucca-Trebbi) catalogued by `scripts/inventory_external_corpora.py`. Sample-weight provenance routing gives peer-reviewed rows weight 1.0 and scraped-only rows weight 0.0 (excluded from fine-tune loss).

### Why this is recorded

This decision reverses a previously approved design that consumed two PRs and ~2k lines. Recording it as an ADR makes the reasoning durable for thesis defence and prevents a future contributor from re-introducing pseudo-labels under the same justification.

### Post-decision confirmation (2026-05-14)

The May 13 decision rested on the truncation-collapsed teacher producing κ=0.00. After PR #120 landed a chunk-aggregated teacher and PR #129/#130 made the LLM-judge pass resilient enough to run end-to-end, a follow-up audit re-ran the pipeline against the 92-row scraped corpus. The headline metrics (10-row human gold, May 5 labels) are in §2.5.8 of `06_Deep_Learning_Roadmap.md`:

| Metric | Value |
| --- | --- |
| judge_accuracy | 0.60 |
| Cohen's κ (judge, human) | 0.344 |
| Judge precision (hawkish / dovish / neutral) | 0.43 / 1.00 / 0.00 |
| `policy_sweep.json` kept @ τ=0.75 | 91 confidence_only · 59 confidence_and_judge · 91 judge_only |

The chunk-aggregated teacher recovered useful per-doc signal (no longer collapsed on "hawkish" for every row), but the judge itself fails systematically on the dovish-with-hawkish-forward-guidance subset (the 2021 June/July/September minutes where the dot-plot pivot is forward guidance while operative policy remains accommodative). All three of those rows were called hawkish by Gemini against human-gold dovish. The judge's `neutral` precision is structurally zero — it produced no neutral predictions on the 10-row gold set.

κ=0.34 is "fair" on Landis-Koch; conventional ML-label threshold is ≥0.6 ("substantial"). The 91-row Wilson-95% CI would tighten the bound but cannot rescue the class-conditional failure pattern visible in the 10-row data. The decision stands.

The 91-row `audit_set.csv` and `policy_sweep.json` remain on disk under `data/artifacts/pseudo_label_audits/` as the audit-trail evidence. Code under `app/data/llm_judge.py` stays in-tree so the finding is reproducible.

---

## ADR 0007 — Pivot from continuous regression to vol-regime classification

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-19

### Context

The Phase 8 forecaster shipped a dual-output regression head over the close-and-volatility surface at trading-day resolution. After §1.9.6 single-fold and §1.9.6.1 alpha-ablation rows landed, the multi-fold rerun (25 random-search hyperparameter samples × 5 seeds × 4 expanding-window folds × 3 architectures × 2 rich-feature settings = 6 000 training runs) gave a decisive read: **adding the 35-dim rich-feature block made every architecture two to two-and-a-half times worse on combined RMSE** (tcn 0.334 → 0.836, tft 0.380 → 0.817, lstm 0.408 → 0.950).

The continuous daily target is the wrong place to measure the structured features. The 6-feature market input already saturates what the model can extract at that resolution; the 29 additional input axes are spent on noise. The 2026-05-19 data diagnostic (PR #193) had previously shown the same target was statistically indistinguishable from generic market noise (Welch t p=0.63 + KS p=0.11 on `volatility_shift`).

### Decision

Change the supervised target. Retire the continuous (close, vol) regression at trading-day resolution and replace it with a 3-class classifier over the **forward 10-trading-day realised volatility window** (`forward_realized_vol_10d`). The boundary cutoffs are fitted on each walk-forward fold's training slice via the 33/67 quantiles — the classes are roughly balanced per fold and look-ahead leakage is impossible because the cutoffs never see val or test rows.

The classes carry operational labels: **calm** (vol < q33), **normal** (q33 ≤ vol < q67), **high** (vol ≥ q67). The 10-day window matches the FOMC blackout interval (~10 trading days), so the regime label is operationally meaningful — it answers the question a trading desk would actually ask post-meeting.

The model surface degrades to two changes: the output head emits `n_classes` logits in classification mode instead of the (close, vol) two-output regression head, and the loss switches from `nn.SmoothL1Loss(beta=0.02)` to `nn.CrossEntropyLoss()`. Per-fold quantiles persist on the saved checkpoint via `ModelConfig.vol_regime_quantiles` so inference + eval apply the identical boundary the training fold did.

### Consequences

- Regression-mode call paths remain byte-identical (the determinism regression at `tests/regression/test_forecaster_determinism.py` is locked at ±1e-4 and the merge stayed green on it).
- Tier 2 (Market + Rich) on the classification target delivers a **+69% relative gain on macro-F1** over Tier 1 (Market-Only) — 0.269 ± 0.077 vs 0.159 ± 0.111 across 5 seeds × 4 folds. The same rich-feature block that was a 2× penalty on the regression target is now a 1.7× lift on the classification target. The feature engineering was never wrong; the regression target was the wrong place to measure it.
- Tier 3 (Market + Rich + NLP pooled embeddings) does not lift further. The 120-trial capacity sweep (`finbert_fed_adjacent` and `bge_large_en_v15` × adapter dims 32 / 64 / 128 × 5 seeds × 4 folds) confirms every Tier 3 cell sits inside Tier 2's standard deviation. The NLP redundancy claim is now backed by experimental evidence, not by a single hyperparameter setting.
- The `wf_fold_4` Tier 1 collapse (0 % accuracy across all 5 seeds) is **a regime-coverage artefact**, not a model defect. The held-out 2022 hike-cycle test partition contains zero "calm" class events. Risk R-14 in `09_Risk_Register.md` tracks the implication for the reported headline.

### Why this is recorded

The pivot reverses the Phase 8 architectural premise (one target, two regression heads) and rewrites the training-loop dispatch + the eval surface. Recording it as an ADR keeps the negative-transfer evidence and the structural-resilience finding citable in the report, and prevents future contributors from re-adding continuous (close, vol) regression on top of the daily target.

### References

- PR #197 (`feat/phase9-v2-regime-classification`) — implementation
- PR #202 (`feat/classification-breakdown-evaluator`) — per-class breakdown + AUC + confusion-matrix surface
- `06_Deep_Learning_Roadmap.md` §6.3 — multi-fold regression negative result + 3-tier classification leaderboard + Tier 3 capacity sweep
- `15_Data_Integrity_Report.md` — wf_fold_4 finding + per-fold cutoff stability audit

---

## ADR 0008 — Cross-bank rows as auxiliary multi-task supervision

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-19

### Context

The 2026-05-14 ingestion (Sprint 1C) added five gtfintechlab cross-bank corpora — ECB, BoJ, BoE, BoC, RBA — totalling roughly 15k labelled stance sentences. The supervised harness has carried them at `sample_weight=0.0` with `provenance=peer_reviewed_cross_bank` ever since, so they are visible to the registry and to the existing `cross_bank_transfer.py` zero-shot evaluation harness but excluded from training. The A1+A2+A3+A5+A6+B1 result-improvement programme on the FOMC-only supervised pool now sits at macro-F1 ≈ 0.43 with a substitutable NLP-and-LLM channel finding (B1 result, `06_Deep_Learning_Roadmap.md` §6.6). The 15k cross-bank rows are the largest unused signal source on-disk.

### Decision

Open the supervised harness to cross-bank rows as **auxiliary multi-task supervision**, not as direct training data on the FOMC vol-regime target. The encoder fine-tune step gains a `--cross-bank-supervision {off, on, multitask_alpha}` flag (off remains the default and reproduces today's byte-identical training-row count). `multitask_alpha` adds a per-row `task_id` (FOMC-vol-regime vs cross-bank-stance) and a learnable loss-weight α (default 0.3 on the auxiliary head) so FOMC supervision stays primary. The cross-bank-supervised encoder is then registered under a new alias (`finbert_fed_adjacent_xbank`) so the pooled embeddings cache it produces can be diff-tested against the FOMC-only encoder on the existing 5-tier surface and on two new tiers (`tier6_market_rich_nlp_xbank`, `tier7_market_rich_nlp_xbank_llm`).

### Consequences

- `data/schema/labels.yaml` provenance rules are unchanged; the cross-bank rows retain their `sample_weight=0.0` weight in the registry and remain excluded from the FOMC stance classifier and the zero-shot transfer evaluation. The auxiliary multi-task head is the only training-loss path that consumes them.
- The headline FOMC-only Tier 1-5 numbers stay reproducible byte-identical when `--cross-bank-supervision off` is set. Future re-runs of the A1-B1 chain do not need to re-baseline.
- The five gtfintechlab cross-bank corpora are now training-relevant in the v2 surface. The Sprint 3 cross-CB generalisation study expands from a pure zero-shot eval to a multi-task auxiliary-supervision experiment, satisfying the advisor mandate on cross-CB scope without abandoning the FOMC headline.
- If the pooled-CI macro-F1 on Tier 7 fails to clear ~0.45 after Phase A + Phase B + Phase C land (R-18 mitigation Stage 1), the next ADR records the Path-2 pivot to intraday-window reaction modelling.

### Why this is recorded

The cross-bank rows were originally tagged `sample_weight=0` to keep the supervised target strictly FOMC. Reversing that tag without an ADR would surface as silent training-data inclusion, which is the failure mode `docs/benchmark-policy.md` exists to prevent. Recording the auxiliary-multi-task framing makes the inclusion explicit and reviewable, and gives a future contributor the right mental model: cross-bank is not silently joined into the FOMC pool — it rides on a separate task head behind a CLI opt-in.

### References

- Issue #225 (umbrella) + #226 / #227 / #228 (Phase A / B / C children)
- `06_Deep_Learning_Roadmap.md` §6.6 — Phase A/B/C result-improvement programme (populated post-run)
- `09_Risk_Register.md` R-18 — SNR ceiling mitigation strategy
- `backend/app/data/normalize_labels.py:244` — `sample_weight_for(provenance)` is the inclusion gate the new flag toggles around
- `backend/app/evaluation/cross_bank_transfer.py` + `transfer_matrix.py` — zero-shot evaluation surface; unchanged by this ADR
