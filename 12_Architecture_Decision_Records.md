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
| 0009 | Macro-release event augmentation | accepted | 2026-05-23 |
| 0010 | Multi-task head replaces single classification head | accepted | 2026-05-24 |
| 0011 | Gated InfoNCE fusion keeps concat as canonical | accepted | 2026-05-24 |
| 0012 | Conformal prediction wrapper for the regime classifier | accepted | 2026-05-24 |
| 0013 | Multi-task auxiliary loss for the text classifier | accepted | 2026-05-24 |
| 0014 | Strict-forward 10-day realised-vol target | accepted | 2026-05-24 |
| 0015 | Regression-canonical training objective for the vol-regime head | accepted | 2026-05-26 |
| 0016 | Forecaster research/serving split + promotion contract | accepted | 2026-05-27 |

---

## ADR 0001 — Walk-forward folds

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-03-15

### Context

FOMC events are sparse (~8 per year) and the publishable claim is about forecast quality: what the model knows about future returns given only information available at decision time. K-fold cross-validation on a time-ordered dataset leaks future information into training and produces optimistic metrics. The split protocol needs to mirror production use. Train on the past, evaluate on the future.

### Decision

Use expanding walk-forward folds with strict `train_end < val_start < test_start` ordering. Five folds total. The same fold manifest applies across every model in a comparison so RMSE differences are attributable to the model, not the split.

### Consequences

- Fold 2 and fold 4 are the only folds with labelled test rows in the early corpus. Folds 1, 3, 5 cover periods where the labelled set is empty on the test surface. Coverage was closed once external-corpus ingestion landed.
- Reporting holdout for the v1 architecture closure is `wf_fold_3`. The v2 evaluation uses the same fold so headline numbers compare cleanly.
- Block-bootstrap CIs on the test fold replace 5-seed mean ± SD wherever a comparison is quoted. The seed standard deviation captures head-init noise, not generalisation noise.

---

## ADR 0002 — Elapsed-time decay attention

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-04-05

### Context

Each market row in the LSTM sequence carries an `elapsed_time` value: days between the row's date and the most recent FOMC document. Information from FOMC text loses predictive value as elapsed time grows. Forward guidance issued three weeks ago carries less weight on today's price than the same guidance issued yesterday. A naïve LSTM that consumes the sentiment scalar at every timestep treats far-from-FOMC and near-FOMC days equally.

### Decision

Apply `exp(-λ · |elapsed_time|)` decay to the text channel before the LSTM consumes it. `λ` is a learnable scalar parameterised through `softplus(raw_λ)` so it stays non-negative. The same machinery later extends to `ChunkAttentionPooler` (Variant B) where the decay multiplies *values* before the softmax-weighted sum.

### Consequences

- Ablations on the v1 surface show Variant A (this decay) beats the no-decay baseline by ~8% on `wf_fold_3` combined RMSE.
- The v2 architecture promotes the same decay primitive to operate over real chunk embeddings instead of a pooled scalar. The math is unchanged, the input dimensionality grows.
- A λ-sensitivity sweep against the official seed set landed alongside the v2 surface. `λ_init = 1.5` remains the default.
- Attention weights and λ values surface to the dashboard XAI panel.

---

## ADR 0003 — Market-data snapshot vs live yfinance

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-12

### Context

`benchmark-policy.md` enforces version immutability: a published `run_id` is never reused and protocol changes require a version bump. The market-data column of the feature vector is part of that protocol. If the underlying close prices change between training and a re-evaluation (yfinance retro-adjusts splits and dividends, Yahoo can revise historical bars), the immutability claim is fiction.

FRED is licence-clean and authoritative for macro series. yfinance is the only free option for full-history equity index closes; FRED's `SP500` and `DJIA` series are capped at a 10-year rolling window by S&P / DJ licensing and cannot cover a 2010-start benchmark.

### Decision

- `scripts/snapshot_market_data.py` pulls every benchmarked ticker once and writes a parquet under `data/raw/market/<symbol>.parquet`. A SHA-256 entry plus the source (`fred` or `yfinance`) lands in `data/raw/market/SOURCES.lock`.
- `services/market_data.py` dispatches on `FED_PULSE_MARKET_SOURCE`: `snapshot` reads the committed parquet, `live` (default) keeps yfinance for the dashboard.
- Routing per ticker: FRED for VIX, treasury yields, USD broad index, gold AM fix, WTI, fed funds, NASDAQ composite. yfinance for `^GSPC` and `^DJI`.

### Consequences

- Benchmark reproducibility binds to the committed parquet + SHA, not to a live API.
- Live `/analyze` calls still hit yfinance. The dashboard's freshness requirement is separate from the benchmark's reproducibility requirement.
- Regenerating a snapshot from a different point in time produces a different SHA. Either commit the new parquet and document the cutover, or pin the existing one. Never update silently.

---

## ADR 0004 — Source-type schema

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-05

### Context

The labelled corpus started as FOMC statements + minutes only. Corpus expansion brings in Fed-adjacent material: chair and governor speeches, Congressional testimony, FOMC press conference transcripts, Beige Book entries, NY Fed Liberty Street Economics posts, regional research. These differ in release cadence, audience, and discourse style, so models trained on FOMC text alone may not transfer cleanly. The schema needs an explicit field naming the source so cross-source stratified analysis is possible.

### Decision

Every normalized row carries `source_type` from a closed vocabulary: `fomc_statement`, `fomc_minutes`, `fomc_press_conference`, `chair_speech`, `governor_speech`, `congressional_testimony`, `beige_book`, `regional_research`, `ny_fed_liberty_street`. The vocabulary is owned by `docs/data-and-training-contracts.md`. Adding a new source requires both a code change (an adapter under `backend/app/data/sources/`) and a vocabulary update. Out-of-vocabulary values are rejected at the quality-validation stage.

### Consequences

- `backend/app/data/source_type_stratified_analysis.py` joins predictions to `source_type` and emits per-source-type macro-F1 / accuracy / per-class scores.
- The cross-source transfer matrix trains on `fomc_statement` + `fomc_minutes` and evaluates on the other source types to measure transferability, supporting the external-validity claim.
- Sample weights (ADR 0005, provenance routing) are computed per row independent of `source_type`, so source-type-stratified results remain comparable across provenance levels.

---

## ADR 0005 — Multi-axis label schema

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-13

### Context

Three-class stance (hawkish / dovish / neutral) collapses the economic signal in FOMC text into a single ordinal axis. Markets do not respond to "the message is hawkish" alone; they respond differently to a hawkish *forward-guidance* shock vs a hawkish *current-stance* shock (Gürkaynak-Sack-Swanson decomposition), to an uncertain hawkish message vs a confident one, and to text whose topic emphasis is inflation vs employment vs financial stability. A model with only stance has no way to express these.

### Decision

Labels carry four axes:

1. `stance` — `hawkish | dovish | neutral`. Primary axis, sourced from the Trillion Dollar Words hand-labels and downstream encoder fine-tunes.
2. `factor` — regression target in `[-1, 1]`. Loads on the Gürkaynak-Sack-Swanson decomposition: positive values weight forward-guidance shocks, negative values weight target-rate shocks.
3. `certainty` — regression target in `[0, 1]`. Derived from modal-verb density and hedge-word counts (Lucca-Trebbi style).
4. `topic` — multiclass over `inflation | employment | financial_stability | growth`. Derived from Hansen-McMahon topic shares.

Axes 2–4 are nullable per row. The TDW labelled set carries axis 1 only; rows ingested with GSS-aligned dates fill axis 2; the rest are filled by feature-derived heuristics or left null. Pandera validates the schema on parquet write.

### Consequences

- The forecaster's multi-task head has four prediction heads with weighted loss. Axes with nulls contribute zero loss for those rows. Multi-task acts as auxiliary regularisation on a tiny labelled `n`.
- The reframing of the corpus expansion drops LLM-as-judge pseudo-labelling (ADR 0006) in favour of external corpora that carry axes 2 or 4 directly.
- Source-type-stratified analysis (ADR 0004) reports per-axis macro-F1 per `source_type`, not just stance.

---

## ADR 0006 — Abandon LLM-as-judge pseudo-labelling

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-13

### Context

An earlier iteration stood up an LLM-as-judge pipeline that scored every row of the 9.7k unlabelled scraped FOMC corpus with Gemini 2.5 Flash, then proposed gating rules so the highest-confidence rows would be promoted to training pseudo-labels. The intent matched the *Trillion Dollar Words*-style pipeline cited in the project's literature anchor.

Two pieces of evidence settled against this:

1. The 10-row precision audit returned Cohen's κ = 0.00 versus the human labels. The teacher's confidence had no usable signal at the document-truncation length the corpus enforced (256 tokens of FOMC minutes is boilerplate). The required ≥0.90 precision gate was nowhere near satisfied.
2. The advising-faculty position is that LLM-as-judge is acceptable for *metric labelling* (auto-evaluator scoring a model output) but not for *training labels* on supervised tasks. The gradient signal becomes self-referential and bakes the judge's biases into the student.

### Decision

Abandon LLM-as-judge for training-label assignment. Repurpose the 9.7k unlabelled Fed-adjacent corpus as **continued-pretraining material** for FinBERT under a masked-LM objective (Araci-style domain adaptation), producing a `FinBERT-FedAdjacent` checkpoint pinned by SHA in `backend/app/models/registry.yaml`. The checkpoint is then fine-tuned on **external high-quality labelled corpora** ingested through the `BaseSourceScraper` interface.

Pseudo-labels are not used as fine-tune targets anywhere in the v2 architecture.

### Consequences

- `app/data/llm_judge.py`, `app/data/pseudo_labeling.py`, and `app/data/llm_embedding_store.py` stay as code for the audit trail (so the κ = 0.00 finding is reproducible) but are removed from the v2 fine-tuning path.
- Issues #37 (LLM-as-judge augmentation) and #41 (precision-gate audit) are closed as won't-fix.
- The corpus expansion battery sources from peer-reviewed replication packages (TDW, GSS factor decomposition, Aruoba-Drechsel, Cieslak-Schrimpf, Hansen-McMahon, Lucca-Trebbi) catalogued by `scripts/inventory_external_corpora.py`. Sample-weight provenance routing gives peer-reviewed rows weight 1.0 and scraped-only rows weight 0.0 (excluded from fine-tune loss).

### Why this is recorded

The decision reverses a previously approved design that consumed two PRs and ~2k lines. The ADR makes the reasoning durable and prevents a future contributor from re-introducing pseudo-labels under the same justification.

### Post-decision confirmation (2026-05-14)

The original κ=0.00 verdict rested on a truncation-collapsed teacher. After PR #120 landed a chunk-aggregated teacher and PR #129/#130 made the LLM-judge pass resilient enough to run end-to-end, a follow-up audit re-ran the pipeline against the 92-row scraped corpus. The headline metrics (10-row human gold, May 5 labels) are in §9 (Retired roads, LLM-as-judge bullet) of `06_Models_and_Methods.md`:

| Metric | Value |
| --- | --- |
| judge_accuracy | 0.60 |
| Cohen's κ (judge, human) | 0.344 |
| Judge precision (hawkish / dovish / neutral) | 0.43 / 1.00 / 0.00 |
| `policy_sweep.json` kept @ τ=0.75 | 91 confidence_only · 59 confidence_and_judge · 91 judge_only |

The chunk-aggregated teacher recovered useful per-doc signal (no longer collapsed on "hawkish" for every row), but the judge fails systematically on the dovish-with-hawkish-forward-guidance subset (the 2021 June/July/September minutes where the dot-plot pivot is forward guidance while operative policy remains accommodative). All three of those rows were called hawkish by Gemini against human-gold dovish. Judge `neutral` precision is structurally zero. The judge produced no neutral predictions on the 10-row gold set.

κ=0.34 is "fair" on Landis-Koch; the conventional ML-label threshold is ≥0.6 ("substantial"). A 91-row Wilson-95% CI would tighten the bound but cannot rescue the class-conditional failure pattern visible in the 10-row data. The decision stands.

The 91-row `audit_set.csv` and `policy_sweep.json` remain on disk under `data/artifacts/pseudo_label_audits/` as audit-trail evidence. Code under `app/data/llm_judge.py` stays in-tree so the finding is reproducible.

---

## ADR 0007 — Pivot from continuous regression to vol-regime classification

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-19

### Context

An earlier forecaster shipped a dual-output regression head over the close-and-volatility surface at trading-day resolution. After the v1 single-fold and alpha-ablation rows landed (now retired, see `06_Models_and_Methods.md` §9), the multi-fold rerun (25 random-search hyperparameter samples × 5 seeds × 4 expanding-window folds × 3 architectures × 2 rich-feature settings = 6 000 training runs) gave a decisive read: adding the 35-dim rich-feature block made every architecture two to two-and-a-half times worse on combined RMSE (tcn 0.334 → 0.836, tft 0.380 → 0.817, lstm 0.408 → 0.950).

The continuous daily target was the wrong place to measure the structured features. The 6-feature market input already saturates what the model can extract at that resolution; the 29 additional input axes are spent on noise. The 2026-05-19 data diagnostic (PR #193) had shown the same target was statistically indistinguishable from generic market noise (Welch t p=0.63 + KS p=0.11 on `volatility_shift`).

### Decision

Change the supervised target. Retire the continuous (close, vol) regression at trading-day resolution and replace it with a 3-class classifier over the **forward 10-trading-day realised volatility window** (`forward_realized_vol_10d`). Boundary cutoffs are fitted on each walk-forward fold's training slice via 33/67 quantiles. Classes are roughly balanced per fold and look-ahead leakage is impossible because the cutoffs never see val or test rows.

Classes carry operational labels: **calm** (vol < q33), **normal** (q33 ≤ vol < q67), **high** (vol ≥ q67). The 10-day window matches the FOMC blackout interval (~10 trading days), so the regime label is operationally meaningful and answers the question a trading desk would actually ask post-meeting.

Model surface degrades to two changes: the output head emits `n_classes` logits in classification mode instead of the (close, vol) two-output regression head, and the loss switches from `nn.SmoothL1Loss(beta=0.02)` to `nn.CrossEntropyLoss()`. Per-fold quantiles persist on the saved checkpoint via `ModelConfig.vol_regime_quantiles` so inference + eval apply the identical boundary the training fold did.

### Consequences

- Regression-mode call paths remain byte-identical (the determinism regression at `tests/regression/test_forecaster_determinism.py` is locked at ±1e-4 and the merge stayed green on it).
- Tier 2 (Market + Rich) on the classification target delivers a +69% relative gain on macro-F1 over Tier 1 (Market-Only): 0.269 ± 0.077 vs 0.159 ± 0.111 across 5 seeds × 4 folds. The same rich-feature block that was a 2× penalty on the regression target is a 1.7× lift on the classification target. The feature engineering was never wrong; the regression target was the wrong place to measure it.
- Tier 3 (Market + Rich + NLP pooled embeddings) does not lift further. The 120-trial capacity sweep (`finbert_fed_adjacent` and `bge_large_en_v15` × adapter dims 32 / 64 / 128 × 5 seeds × 4 folds) confirms every Tier 3 cell sits inside Tier 2's standard deviation. The NLP redundancy claim is backed by experimental evidence, not by a single hyperparameter setting.
- The `wf_fold_4` Tier 1 collapse (0% accuracy across all 5 seeds) is a regime-coverage artefact, not a model defect. The held-out 2022 hike-cycle test partition contains zero "calm" class events. Risk R-14 in `09_Risk_Register.md` tracks the implication for the reported headline.

### Why this is recorded

The pivot reverses the previous architectural premise (one target, two regression heads) and rewrites the training-loop dispatch + eval surface. The ADR keeps the negative-transfer evidence and the structural-resilience finding citable, and prevents future contributors from re-adding continuous (close, vol) regression on top of the daily target.

### References

- PR #197 (`feat/phase9-v2-regime-classification`) — implementation
- PR #202 (`feat/classification-breakdown-evaluator`) — per-class breakdown + AUC + confusion-matrix surface
- `06_Models_and_Methods.md` §2.2 (architecture sweep) + §9 (Retired roads) — multi-fold regression negative result + 3-tier classification leaderboard + Tier 3 capacity sweep
- `15_Data_Integrity_Report.md` — wf_fold_4 finding + per-fold cutoff stability audit

---

## ADR 0008 — Cross-bank rows as auxiliary multi-task supervision

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-19

### Context

The 2026-05-14 ingestion added five gtfintechlab cross-bank corpora (ECB, BoJ, BoE, BoC, RBA) totalling roughly 15k labelled stance sentences. The supervised harness has carried them at `sample_weight=0.0` with `provenance=peer_reviewed_cross_bank` ever since, so they are visible to the registry and to the existing `cross_bank_transfer.py` zero-shot evaluation harness but excluded from training. The A1+A2+A3+A5+A6+B1 result-improvement programme on the FOMC-only supervised pool sat at macro-F1 ≈ 0.43 with a substitutable NLP-and-LLM channel finding (B1 result, `06_Models_and_Methods.md` §9 Retired roads, LLM-as-features bullet). The 15k cross-bank rows were the largest unused signal source on-disk.

### Decision

Open the supervised harness to cross-bank rows as **auxiliary multi-task supervision**, not as direct training data on the FOMC vol-regime target. The encoder fine-tune step gains a `--cross-bank-supervision {off, on, multitask_alpha}` flag (off remains the default and reproduces the byte-identical training-row count). `multitask_alpha` adds a per-row `task_id` (FOMC-vol-regime vs cross-bank-stance) and a learnable loss-weight α (default 0.3 on the auxiliary head) so FOMC supervision stays primary. The cross-bank-supervised encoder is registered under a new alias (`finbert_fed_adjacent_xbank`) so the pooled embeddings cache it produces can be diff-tested against the FOMC-only encoder on the existing 5-tier surface and on two new tiers (`tier6_market_rich_nlp_xbank`, `tier7_market_rich_nlp_xbank_llm`).

### Consequences

- `data/schema/labels.yaml` provenance rules are unchanged. Cross-bank rows retain their `sample_weight=0.0` weight in the registry and remain excluded from the FOMC stance classifier and the zero-shot transfer evaluation. The auxiliary multi-task head is the only training-loss path that consumes them.
- FOMC-only Tier 1-5 numbers stay reproducible byte-identical when `--cross-bank-supervision off` is set. Future re-runs of the A1-B1 chain do not need to re-baseline.
- The five gtfintechlab cross-bank corpora are now training-relevant in the v2 surface. The cross-CB generalisation study expands from a pure zero-shot eval to a multi-task auxiliary-supervision experiment, satisfying the advisor mandate on cross-CB scope without abandoning the FOMC headline.
- If the pooled-CI macro-F1 on Tier 7 fails to clear ~0.45 after the result-improvement chain lands (R-18 mitigation Stage 1), the next ADR records the Path-2 pivot to intraday-window reaction modelling.

### Why this is recorded

Cross-bank rows were originally tagged `sample_weight=0` to keep the supervised target strictly FOMC. Reversing that tag without an ADR would surface as silent training-data inclusion, which is the failure mode `docs/benchmark-policy.md` exists to prevent. The auxiliary-multi-task framing makes the inclusion explicit and reviewable, and gives a future contributor the right mental model: cross-bank is not silently joined into the FOMC pool; it rides on a separate task head behind a CLI opt-in.

### References

- Issue #225 (umbrella) + #226 / #227 / #228 (children)
- `06_Models_and_Methods.md` §9 (Retired roads) — A/B/C result-improvement programme
- `09_Risk_Register.md` R-18 — SNR ceiling mitigation strategy
- `backend/app/data/normalize_labels.py:244` — `sample_weight_for(provenance)` is the inclusion gate the new flag toggles around
- `backend/app/evaluation/cross_bank_transfer.py` + `transfer_matrix.py` — zero-shot evaluation surface; unchanged by this ADR

---

## ADR 0009 — Macro-release event augmentation for the vol-regime classifier

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-23

### Context

The post-correction Path B programme tried three incremental levers on top of the embargo + math-fix baseline (0.4707 mean-logit ensemble). Chunk 1 (VIX3M + 10Y-3M slope features) lifted by +0.010. Chunk 2 (LoRA fine-tune of FinBERT-FedAdjacent on the best architecture) lifted by +0.003, a documented null result. The Chunk 3 hypothesis was that the binding constraint was *training-data volume*, not architectural capacity or encoder flexibility. The 3 856-supervised-event FOMC corpus is small even by financial-NLP standards; the model has limited examples on which to fit its macro-feature weights.

### Decision

Pull FRED release-calendar dates for CPI (release_id 10) and the BLS Employment Situation (release_id 50) since 1970-01-01 and emit them as supervised registry rows alongside the FOMC events. The new rows carry `mapped_label="neutral"` and a structured placeholder text ("Consumer Price Index release on YYYY-MM-DD."); their text_hash is not in the FinBERT embedding cache, so the loader's text channel emits a zero vector + `text_embedding_missing=1` on those bars. The cross-asset + linguistic + LLM-feature blocks carry the prediction. The augmented training package goes from 4 103 to 9 072 events.parquet rows.

### Why these two series

Both are heavily market-moving macro announcements with established release calendars going back decades. They share the same forward-vol-regime target as the FOMC events and announce at fixed pre-known times (BLS 8:30 ET), so leakage is impossible. `MACRO_AS_OF_TIME = "T13:00:00Z"` pins the announcement timestamp without intraday data dependency. PCE / GDP / Beige Book / Retail Sales remain candidates for a follow-up.

### Result

Documented in `06_Models_and_Methods.md` §1 (Result). The four-arch ensemble headline lifts from 0.4707 to 0.4876 (mean-logit); the apples-to-apples FOMC-only re-pool (n = 1 865 vs 1 240) confirms the lift survives the test-composition change (+0.010 to +0.036 per architecture, Transformer best at 0.5225). The intraday-pivot trigger fires at headline < 0.50. This result clears it on the canonical FOMC-only subset, so the intraday acquisition project is documented as future scope but not initiated.

### Alternatives considered

- **Variant B — synthetic placeholder text describing the event ("CPI release: headline X%, core Y%")**. Structured data dressed up as text is still a flat categorical signal. The embedding cache would have one vector per release type rather than per release date, washing out across rows. Variant A's empty-text + missing-flag is the cleaner version of the same idea, so Variant B was dropped.
- **Variant C — scrape real BLS press-release text per date**. Deferred. Best chance of additional lift if the text channel has unexploited signal on macro days, but the Variant A lift was already meaningful and Variant C is a multi-day data-acquisition project. Filed for future scope.
- **Skip Chunk 3 and trigger the intraday round directly**. Rejected. The supervised-pool-volume hypothesis was cheaper to test and cleared the 0.50 line. Intraday remains a real lever but should run against a real ceiling, not against an under-trained one.

### Trade-offs

- The placeholder text is structurally close to "data leakage of the event date" because the model sees a constant marker per release type. The text channel is dormant on these rows (zero vector via missing-flag), so the model cannot learn from the placeholder. If a future change removes the missing-flag gate the model would gain a trivial "is this a CPI day?" signal. The loader contract pins this risk to the cache-miss path.
- Pandera schema needed widening: `_ALLOWED_EVENT_KIND` gained `macro_release`, and the document-type / source-preference tables in `event_dataset_builder` gained the new source. These are additive changes; existing FOMC rows route through the same paths byte-identically.
- The training-package versioning policy bumps the dataset_version to `v3_macro_aug_2026_05_23` and the feature_version to `sentiment_market_core_v1.1`. Both the old `tp_v2_sprint1_2026_05_15` and the new `tp_v3_macro_aug_2026_05_23` packages remain on disk side by side; the manifest SHA sidecars are pinned independently.

### References

- Issue #239 (Path B umbrella follow-up)
- PR #267 (Chunk 1 — VIX term structure + yield-curve slope features)
- PR #269 (Chunk 2 — LoRA wiring fix, null result documented)
- PR #270 (Chunk 3 Variant A — macro-event augmentation)
- `scripts/build_macro_augmented_registry.py` — augmentation entry point
- `backend/app/data/event_dataset_builder.py` — `_EVENT_KIND_MAP`, `_SOURCE_PREFERENCE`, `MACRO_AS_OF_TIME`
- `backend/app/data/schemas.py` — `_ALLOWED_EVENT_KIND`
- `06_Models_and_Methods.md` §1 (Result) — canonical headline table
- `01_Progress_Snapshot.md` — 2026-05-23 status block

---

## ADR 0010 — Multi-task head replaces the single classification head

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-24

### Context

The `/analyze` response surfaces four multi-axis cards (stance, factor, certainty, topic) on the frontend, but only stance carried a real prediction prior to #78. The other three rendered placeholders because no model branch emitted them. The forecaster's classification head was a single `nn.Sequential` ending in a `Linear(head_hidden_size, n_classes)`, so adding three more output channels required either three parallel models or a single head with four output branches. Per-axis label coverage on the supervised corpus is uneven: stance ~100%, factor and certainty <5% (gtfintechlab cross-bank rows plus the gss_factor source only), topic ~0% upstream.

### Decision

Replace the single Sequential head with a `MultiTaskHead` module that shares a pre-classifier stem (LayerNorm + Linear + GELU + Dropout) and branches into four output projections: a 3-class stance classifier (the canonical headline target), a tanh-bounded scalar factor regressor in `[-1, 1]`, a 3-class certainty classifier, and a 4-class topic classifier. The training loss path stays on stance-only initially (the existing `CrossEntropyLoss` reads the stance branch via `forward()`); `MultiTaskLoss` with per-axis weighted + masked loss ships as staged infrastructure for the follow-up that wires the joint loss through the DataLoader.

### Shared stem rather than independent heads

Each axis has a small label budget. An independent stem per branch would over-parametrise the sparser axes and reduce per-row capacity for the headline stance branch. The shared stem mirrors the single-head pre-classifier exactly, so per-branch capacity is comparable to the baseline and the head shape change is one-for-one against `lstm.py:230-247`.

### Masked loss instead of imputed labels

Imputing a placeholder label (e.g., "neutral" on missing rows) would teach the optimiser to predict the placeholder mean. A masked loss contributes zero on axes whose label is absent for that row, so the gradient signal on the sparse branches comes only from real labels. Sparse axes will report low confidence on the inference path; the frontend renders absence rather than a fake value.

### Checkpoint compatibility break

The `state_dict` shape for classification-mode models is no longer compatible with pre-#78 checkpoints (single Sequential → MultiTaskHead with 4 branches). Cold-start `/analyze` retrains from scratch so no live consumer breaks. The pre-pivot Path B headline numbers (now superseded by `06_Models_and_Methods.md` §1) measured against the single-head architecture stay in place as historical record. A flag-gated dual mode was rejected because it would double the forward / save / load surface and rot into dead code (the flag would default to multi-task and never be turned off).

### Alternatives considered

- **Separate text-only multi-axis classifier** (FinBERT + multi-task head trained on gtfintechlab labels). Would give real predictions on every axis but ships as a fully separate model — much larger scope. Recorded as the natural follow-up.
- **Keep the legacy head; add the multi-axis block as None placeholders.** Rejected because the head shape change unblocks the joint-training follow-up without a second migration.
- **Train only stance + factor + certainty; drop topic entirely.** Rejected because the 4-class topic branch costs ~200 parameters and can be evaluated honestly once the joint training lands.

### Result

`/analyze.multi_axis` carries the new `MultiAxisBlock` schema. The stance card is populated from the existing sentiment classifier; factor / certainty / topic are explicitly `None` until the joint-training follow-up. Frontend renders `None` cards as absent (no placeholder values).

### References

- Issue #78 (Multi-task head + per-axis evaluation)
- `backend/app/models/multi_task_head.py` — new module
- `backend/app/models/lstm.py:230-260` — head dispatch
- `backend/app/training/loss.py` — `MultiTaskLoss`
- `backend/app/training/loaders.py:1040-1130, 2480-2560` — per-axis target extraction + tensor builder
- `backend/app/schemas.py` — `MultiAxisBlock`
- `06_Models_and_Methods.md` §4 (Multi-axis text classifier) — what landed / what is deferred

---

## ADR 0011 — Gated InfoNCE multi-modal forecaster keeps concat as canonical

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-24

### Context

Path B closed at Transformer FOMC-only macro-F1 = 0.5225 with the legacy concat fusion (broadcast the FinBERT-adapter output across the 20-step LSTM input, concatenate with the rich-feature block). Kong et al. 2025 (M2VN) showed that a Kong-style architecture — separate market and text projection heads into a shared latent, symmetric InfoNCE alignment loss, per-row sigmoid gate — produces a small lift on similar finance multi-modal tasks. Issue #235 tested whether the same recipe lifts the vol-regime headline.

### Decision

Ship `MultiModalForecasterModel` + `InfoNCELoss` + `GatedInfoNCEFusion` as opt-in infrastructure (gated on `--fusion-mode gated_infonce`). Default `concat` stays as the canonical fusion mode for the 0.5225 headline. The lambda sweep across two HP cells × three λ values produced no statistically meaningful lift over concat: best InfoNCE at the strong HP cell sat 0.002 below concat, the +0.014 lift at the weak HP cell did not replicate at the strong HP cell, and the optimal λ flipped direction between cells (a sign of optimisation noise, not signal).

### Why concat won

Three conditions for contrastive multi-modal learning to pay off (large batch + corpus, modalities with independent signal, independent encoders with geometric room to align) all fail in the current setting:

- B=64 over ~1 500 supervised rows per fold gives ~63 negatives per anchor; CLIP runs B=32 768 over 400 M pairs. The contrastive surface is flat at this scale.
- Tier 3 (market + rich + NLP) sits inside Tier 2's standard deviation in `06_Models_and_Methods.md` §2.2. The market features already encode the FOMC text's effect at close-of-day, so InfoNCE has no independent text signal to align.
- The market projection comes from the same recurrent core that processes the text-adapter output upstream; the two "modality" representations share structural priors before the projection step.

### Alternatives considered

- **Sweep more λ values + more seeds at the strong HP cell.** Rejected because the strong-HP comparison was already symmetric (same HP, 4 InfoNCE folds vs 20 concat trials) and the −0.002 Δ at λ=0.30 was already inside fold-level noise. Adding seeds would tighten the CI but the central estimate would not jump above concat without changing the underlying setting.
- **Cosine-anneal λ.** Rejected for the same reasons constant λ was preferred to begin with. With ~600 gradient steps per fold the model never enters a late-training regime where the alignment term turns harmful; constant λ remains the right default and the literature predicts annealing does not change the picture on small corpora.
- **Learned temperature τ.** Rejected: at B=64 a gradient-trained log-τ either collapses to zero (loss blows up) or drifts large (loss flatlines); CLIP needed B≥256 for the learned τ to be stable. Fixed τ=0.07 (the SimCLR / CLIP default) is the conservative choice.
- **MoCo-style FIFO queue for additional negatives.** Rejected because the queue draws from the same finite corpus; with ~1 500 unique rows the queue saturates almost immediately and provides no new negative diversity.

### Result

`--fusion-mode gated_infonce` ships as a documented opt-in path. `06_Models_and_Methods.md` §2.2 stays at Path B 0.5225 (concat) on the architecture sweep; §9 (Retired roads) carries the lambda-sweep rationale. The infrastructure (model class, loss module, fusion module, gate-summary diagnostic) is tested and is the right starting point for revisiting the Kong recipe under an intraday-reaction-target setting. The intraday pivot would change all three of the conditions above: modality independence appears under causal separation between pre-announcement market + announcement text + post-announcement reaction, the effective corpus grows by ~10× via multiple reaction windows per event, and the natural topology splits into an independent intraday market encoder + FinBERT text encoder.

### References

- Issue #235 (Gated InfoNCE multi-modal forecaster)
- PR #277 (implementation + 33 tests)
- PR #278 (fusion_mode plumbing through the sweep candidate builders + script default fix)
- `backend/app/models/multimodal_forecaster.py` — model class
- `backend/app/models/gated_infonce_fusion.py` — projection heads + gate
- `backend/app/training/info_nce_loss.py` — symmetric NT-Xent
- `backend/app/training/loop.py:_run_train_forward_and_align` — joint-loss training step
- `backend/app/evaluation/metrics.py` — `gate_summary`
- `scripts/run_infonce_lambda_sweep.sh` — lambda sweep runner
- `06_Models_and_Methods.md` §9 (Retired roads) — lambda-sweep table + intraday-pivot framing
- `data/artifacts/infonce_lambda_sweep/<pkg>/transformer/` — strong-HP run
- `data/artifacts/infonce_lambda_sweep/<pkg>/transformer_h128/` — weak-HP run (snapshotted)

---

## ADR 0012 — Conformal prediction wrapper for the regime classifier

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-24

### Context

Macro-F1 on the 3-class vol-regime classifier caps around 0.40–0.50 (the `06_Models_and_Methods.md` §2.2 / R-19 SNR ceiling). Point prediction is bounded, but a calibrated prediction set ("the next 10 days will land in {normal, high} with 80% coverage") is decision-support output the model can produce with formal coverage guarantees under exchangeable data. The regression head already had split-conformal bands from PR #70 (`backend/app/evaluation/conformal.py`); the classification head was still surfacing uncalibrated max-softmax confidence on `/analyze`. Issue #216 wants the classification analog with the same per-fold calibration discipline.

### Decision

Extend the existing `ConformalManifest` with a `softmax_quantile: float | None` field; add APS-style (Romano et al. 2020) classification helpers (`calibrate_classification_conformal`, `predict_conformal_set`, `empirical_classification_coverage`, `format_class_set_label`) to `conformal.py`; wire calibration into the training loop after the best-epoch val eval (uses the per-row softmax + targets `_evaluate_model` already collects since #195); persist the manifest as a sidecar `<checkpoint_stem>.conformal.json` (same convention the regression bands use); ship a new `RegimeClassificationCard` on `AnalyzeResponse` + a frontend card component that renders the predicted set as chips with a coverage badge.

### APS, not RAPS

APS includes every class whose `1 − softmax[j]` clears the calibrated threshold. RAPS adds a regularisation term that penalises set size, useful on large-class problems (CIFAR-100, ImageNet) where APS sets can balloon. On a 3-class target the maximum set size is 3 anyway and APS does not over-fragment; the regularisation cost in interpretability does not pay for itself. RAPS is filed as the natural #216 follow-up if a future class-conditional coverage gap shows up.

### Why per-fold manifests

Each checkpoint is trained on its own train partition and is the right thing to calibrate on its own val partition. A single cross-fold manifest would either pool val partitions from different walk-forward epochs (mixing data from different temporal regimes) or pick one fold's manifest as canonical (which fold?). The per-fold convention matches the regression-side recipe and keeps the calibration audit-traceable to the checkpoint that produced it.

### Why schema extension, not split

The existing `ConformalManifest` carries the regression head's residual quantiles. Adding `softmax_quantile` as an optional field means a future joint regression + classification checkpoint can carry both quantile families in one manifest. Pre-#216 manifests on disk load cleanly with `softmax_quantile=None`; regression-only manifests serialise without the key (the back-compat test pins this).

### Alternatives considered

- **Separate `ClassificationConformalManifest` class.** Rejected: doubles the I/O surface for no real win, and joint regression + classification checkpoints would need a tuple manifest anyway. Schema extension is the lighter touch.
- **Calibration as a standalone script (out-of-loop).** In-loop is simpler (one job writes both the checkpoint and the manifest atomically), and re-calibration without retraining is a small follow-up if ever needed. Keeping the manifest atomic with the checkpoint avoids the "I have a checkpoint but no manifest" deployment trap.
- **Uncalibrated max-softmax as the response confidence.** That is what shipped before; the issue body explicitly cites this as the gap to close. Max-softmax is overconfident on out-of-distribution rows and carries no formal coverage guarantee.
- **Surfacing set + confidence on the existing `sentiment` block.** Rejected: `sentiment` is the FOMC text sentiment classifier (NLP-side), not the vol-regime classifier. Mixing the two surfaces on one card is confusing.

### Result

`/analyze.regime_classification` carries the new `RegimeClassificationCard` when the active checkpoint is classification mode AND the sibling manifest has a `softmax_quantile`. Regression-only checkpoints leave the field at `None` and the legacy gaussian-z bands on the close/vol series stay the only confidence surface. The frontend renders the card as a set of chips + per-class softmax bar + coverage badge; per-fold coverage + set-size tables land in `06_Models_and_Methods.md` §2.2 / §10 (Metrics conventions) once the `tp_v3_macro_aug` arch sweep finishes tft.

### References

- Issue #216 (Conformal prediction wrapper for the regime classifier)
- PR #70 (split-conformal for the regression head — the precursor)
- `backend/app/evaluation/conformal.py` — schema + classification helpers
- `backend/app/training/loop.py:_maybe_write_classification_conformal_manifest` — calibration insertion site
- `backend/app/services/forecaster.py:build_regime_classification_card` — inference + set construction
- `backend/app/schemas.py` — `RegimeClassificationCard`
- `frontend/components/analyze/RegimeClassificationCard.tsx` — UI surface
- `06_Models_and_Methods.md` §10 (Metrics conventions) — what landed + per-fold rollout
- Romano, Y., Sesia, M., Candès, E. (2020). "Classification with Valid and Adaptive Coverage."

---

## ADR 0013 — Multi-task auxiliary loss for the text classifier

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-24

### Context

Path B closed the canonical vol-regime headline at macro-F1 = 0.5225 with stance as the only supervision signal on the text encoder. The gtfintechlab cross-bank corpus carries three more sentence-level axes per row (`factor`, `certainty`, `topic`) that were unused at training time. The `06_Models_and_Methods.md` §2.2 / R-19 SNR ceiling caps stance-only point prediction somewhere around 0.40–0.50; auxiliary supervision on related-but-distinct labels is one of the few moves that can lift the shared backbone without changing the primary target.

### Decision

Land a `MultiTaskLoss` module that takes four `(logits, targets, mask)` tuples and returns a weighted sum (`λ_stance · L_stance + λ_factor · L_factor + λ_certainty · L_certainty + λ_topic · L_topic`). Default lambdas are `(1.0, 0.3, 0.3, 0.3)`: stance keeps its full weight; auxiliary terms enter at 30% so they regularise rather than dominate. Per-axis class weights are fitted from the train partition's per-axis mask-aware inverse-frequency distribution (so a 92%-neutral stance axis and a 60%-balance factor axis are weighted independently, not by a single global weight). The text-only multi-axis classifier (`06_Models_and_Methods.md` §4) consumes this loss directly; the regime classifier's `train_model` consumes it once the model class grows the auxiliary heads (filed as the next step against #273).

### Why four axes and these four

The four axes (stance, factor, certainty, topic) are the only sentence-level labels with consistent annotation coverage across the gtfintechlab cross-bank rows (~100% on stance + factor + certainty, ~35% on topic). Two-axis (stance + factor) was rejected as too conservative. The certainty axis is the single largest miss on Path B's confusion matrix and is the clearest auxiliary-supervision win available. Eight-axis (adding forward-vs-backward-looking, intensity, scope, etc.) was rejected as label-noise. Cross-bank annotations get less reliable past the four primary axes and the marginal training signal on a 60%-agreement axis is likely net-negative.

### Why mask-weighted, not row-filtered

Filtering rows that lack a topic label from the topic-loss branch is mathematically equivalent to a 0-mask, but the in-memory bookkeeping for a row-filtering path is intricate enough to be a correctness liability (different axes have different row subsets; a single batch can have 4 different row counts feeding 4 different optimizer steps). The mask form keeps batch-level row alignment constant across all four heads and pushes the zero-contribution semantics into a single multiplication inside the loss module. Tests pin this: a batch where all topic masks are 0 produces exactly zero gradient on the topic head and non-zero gradient on the other heads.

### Why per-axis class weights, not one global class weight

Each axis has its own imbalance profile (stance ≈ 92% neutral on FOMC-only rows; factor ≈ 60% "balance-of-risks"; certainty ≈ 70% "plain"; topic distribution is the most balanced). A global class weight collapses these into one number that helps one axis and hurts another. The per-axis weights ship as torch tensors stashed inside the loss module, computed once at fold construction by `_fit_axis_class_weights_from_mask`.

### Alternatives considered

- **PCGrad / GradNorm for adaptive lambda balancing.** Rejected for the first iteration; the four lambdas are few enough that a small grid sweep at the next training pass is cheaper than the GradNorm bookkeeping. If the fixed-lambda result is below Path B's headline, GradNorm enters as the next variant.
- **Two-stage training (stance only, then joint).** Considered. Single-stage is simpler; Caruana (1997) and Liu et al. (2019, MT-DNN) report single-stage joint training matching or beating staged schedules on related tasks. If joint training underperforms stance-only it points at task incompatibility, not stage scheduling.
- **Uncertainty-weighted loss (Kendall, Gal, Cipolla 2018).** Rejected because the trainable noise scalars need consistent gradient signal across thousands of optimisation steps to stabilise; at ~600 steps per fold the scalars do not have time to converge. Fixed lambdas are the conservative choice at this corpus size.
- **Skip the topic axis (35% coverage).** Considered. The masking handles low-coverage axes correctly (contributes informative gradient on the 35% of rows that have a label, zero on the rest), and the 0.3 lambda keeps the contribution from overwhelming. Dropping the axis is reversible if the joint-train run shows topic supervision hurts.

### Result

`backend/app/models/multi_task_loss.py` ships as the canonical auxiliary-loss surface. The text-only multi-axis classifier (`06_Models_and_Methods.md` §4) trains against it with the default lambdas. The regime classifier consumes it next once the auxiliary heads are wired on the model class, against the same Path B baseline cell + LLM-features-off variant, so the joint-vs-stance-only comparison is apples-to-apples on architecture, hyperparameters, fold protocol, and corpus.

### References

- Issue #273 (Wire MultiTaskLoss through the training loop)
- PR #280 (multi-task foundation + per-bank classifier eval)
- `backend/app/models/multi_task_loss.py` — loss module
- `backend/app/training/loop.py:_build_partition_multi_task_tensors` — fold-side target + mask builder
- `backend/app/training/loop.py:_fit_axis_class_weights_from_mask` — per-axis inverse-frequency weights
- `06_Models_and_Methods.md` §4.2 (Loss + training) — what landed + axis-choice rationale
- Caruana, R. (1997). "Multitask Learning."
- Liu, X., He, P., Chen, W., Gao, J. (2019). "Multi-Task Deep Neural Networks for Natural Language Understanding."

---

## ADR 0014 — Strict-forward 10-day realised-vol target

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-24

### Context

A target-math audit on 2026-05-24 found that `_forward_realized_vol` (the canonical V2 classification target, #195) was computing log returns over the slice `close[t-1 .. t+window-1]` rather than the strict-forward slice `close[t .. t+window]`. Mechanically, this folded `log(close[t]/close[t-1])` (the announcement-day close-to-close move) into the target as the first of its 10 returns. `close[t]` is also a model **input feature** (`FeatureVector.market_close` at the as-of bar), so the target's first return was mechanically derivable from the input feature set. The leak is small (the target is the std across 10 returns, so day-`t`'s contribution is one of ten terms), but the contract is impure. Path B's canonical 0.5225 headline (`06_Models_and_Methods.md` §1, superseded), the §2.2 baselines table, and every "post-correction" number on classification mode were produced under this convention. The sibling helper `_volatility_shift` had the same off-by-one on its post-window; that helper builds the regression-mode event-day target via `_append_event_day_target`, so the leak path differs but the convention drift is the same.

### Decision

Replace both post-event slices with the strict-forward window `close[t .. t+window]` so the returns produced are `log(close[t+1]/close[t])` through `log(close[t+window]/close[t+window-1])`, RV_{t+1:t+window} in textbook notation. `close[t]` participates only as the denominator of the first return, never as a numerator. The boundary guard tightens from `on_or_after + window > len(series)` to `on_or_after + window >= len(series)` so the strict-forward slice always has `window + 1` valid closes. The pre-window in `_volatility_shift` was already strict-pre (`close[t-window-1 .. t-1]`); no change required there.

### Why fix it now, before more training

The forecaster's claim is "the model forecasts forward vol regime from FOMC text + market history." If the target window includes a return that overlaps with an input feature, a reviewer can challenge any lift above GARCH as the model recovering its own input. The strict-forward target removes that challenge. The methodology cost of *not* fixing this is higher than the cost of one canonical re-run; the issue surfaces under standard code review and there is no defensible reason to ship results under the deprecated convention once the gap is known.

### Why not exclude `close[t]` from the feature set instead

Equivalent in correctness, more disruptive in practice. `market_close` at the as-of bar is the natural anchor for every market-side feature (close-relative volume, close-relative return-since-event, etc.) and for the rich-feature scaling step; removing it propagates through more than a dozen feature transforms and the rich-feature scaler fit. The target side is the single point of repair.

### Why this is a feature/protocol change, not a code refactor

Per `docs/benchmark-policy.md`, target-definition changes require a `training_package_id` bump and re-emission of `events.parquet`. The new package gets the suffix `…_fwd_strict_v1.0`. The deprecated package stays on disk to reproduce the historical 0.5225 number on demand; new training runs all point at the strict-forward package.

### Alternatives considered

- **Event-study CAR convention (day-`t` close-to-close is part of the reaction window, intentionally).** Defensible in pure event-study framings, where the input side ends at `close[t-1]` and the target measures the announcement's impact. Fed-pulse is built as a forecaster, not an event study; the input side carries `close[t]` and downstream features derived from it. Under that input convention, the event-study target convention is the wrong fit.
- **Surface the day-`t` return as a derived input feature and add it to the model.** Considered. The model would then have explicit access to the announcement-day return as a feature; the target window would still need to be strict-forward to avoid the same leakage on the *other* return now in the feature set (the `close[t-1]`-relative return). Adds feature-set complexity without changing the target-side fix.
- **Annotate the deprecated convention in the docstring + keep it.** Rejected. The audit motivation was not documentation drift; it was a structural overlap that a reviewer can point at as look-ahead. Annotation does not address the structural concern.

### Result

`backend/app/data/event_dataset_builder.py:_forward_realized_vol` + `_volatility_shift` use the strict-forward window. Five new tests in `tests/unit/test_forward_realized_vol_strict_forward.py` pin the convention so a future refactor cannot regress silently. A new training package (`tp_v3_macro_aug_2026_05_24_fwd_strict_v1.0`) ships from the corrected pipeline; the Transformer best-HP cell and the `06_Models_and_Methods.md` §2.2 per-tier baselines re-run against it. Path B's 0.5225 stays on the wiki under `06_Models_and_Methods.md` §1 with an explicit "deprecated target convention" caveat as historical record; the new canonical headline lands once the Transformer re-run finishes.

### References

- `backend/app/data/event_dataset_builder.py:_forward_realized_vol` — strict-forward target builder
- `backend/app/data/event_dataset_builder.py:_volatility_shift` — strict-forward post-window
- `tests/unit/test_forward_realized_vol_strict_forward.py` — convention regression tests
- `06_Models_and_Methods.md` §1 (Result — target convention correction note)
- `docs/benchmark-policy.md` — version-bump policy on target-definition changes

---

## ADR 0015 — Regression-canonical training objective for the vol-regime head

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-26

### Context

Bundle A.2 surfaced a structural ceiling on 3-class macro-F1: the per-fold tertile edges sit in the densest region of a continuous forward-vol distribution, so small estimation noise around those edges flips classes on a dense subset of rows and caps macro-F1 mechanically regardless of model capacity. PR #304 retrofitted a regression head onto the existing classification surface as a dual-head training run; the regression-side numbers held up while classification metrics stayed flat against the prior Path B baseline (`06_Models_and_Methods.md` §1). Issue #322 makes the promotion explicit and locks the canonical objective.

### Decision

Promote the regression head on `log(forward_realized_vol_10d)` to the canonical training objective. The 3-class calm/normal/high label becomes a UI-side bucketing of the regression output against the per-fold tertile cutoffs persisted on the checkpoint, not a separate trained head. New runs train regression only; the classification path stays in-tree for back-compat reproduction of historical numbers but is no longer the headline objective.

### Consequences

The prior Path B row (`0.4538 macro-F1` headline under the deprecated convention, `06_Models_and_Methods.md` §1) is annotated **deprecated-as-canonical** and replaced as the headline by a new entry reporting RMSE on `log(forward_realized_vol_10d)`, R², and directional accuracy on the UI-derived bucket. R-18 (SNR ceiling on forward 10-day vol) reframes: the previously reported macro-F1 ceiling was target-construction, not signal, so the same input surface lifts cleanly under the regression objective. Follow-on issues #326 (class-conditional conformal coverage on the regression bands) and #338 (UI surface alignment with the regression-canonical headline) carry the downstream wiring.

### References

- Issue #322 (Promote regression head to canonical objective)
- PR #304 (Dual-head retrofit — regression infrastructure)
- `docs/adr/0015-regression-canonical-objective.md` — in-repo ADR
- `06_Models_and_Methods.md` §1 (Result) + §2.2 (architecture sweep) — deprecated-as-canonical annotation + regression headline
- `09_Risk_Register.md` R-18 — reframed mitigation

---

## ADR 0016 — Forecaster research/serving split + promotion contract

**Status:** accepted &nbsp;·&nbsp; **Date:** 2026-05-27

### Context

The pre-#336 `ForecasterModel` class was 712 lines and carried every research knob (eight architectures, three text variants, two output modes, three head modes, multi-task + log-RV + rates heads, LoRA, InfoNCE, credibility, class-weight knobs) alongside the production `/analyze` inference path. The class duplicated ~60 lines of input-prep verbatim across `forward()` and `forward_multi_task()`, and every research-side change had to preserve the serving back-compat surface because both consumers shared one class.

### Decision

Split the class into three modules. `ForecasterBase` owns the shared backbone (recurrent core, pooler, credibility / pooled-text adapters, sequence pooling) and the new `prepare_recurrent_input` helper that the duplicated input-prep collapses to. `ForecasterResearchModel` subclasses the base, carries every research knob, and threads both forward methods through the helper. `ForecasterServingModel` subclasses the base with a frozen ctor surface and a regression-canonical default per ADR 0015; it still supports `output_mode='classification'` so the regime classification card and the market-reaction panel keep working off `forward_multi_task`. The state_dict layout is identical across the two classes for shared modules, which makes the promotion path metadata-only. A new `scripts/promote_checkpoint.py` utility (and its `promote_research_checkpoint_to_serving` API) copies the state_dict into a serving-shape payload and bumps `model_version` with a `+serving` suffix; the in-process `_set_singleton_after_train` does the equivalent in memory after a fresh training run.

### Consequences

Research-side changes no longer have to preserve the serving back-compat surface. `services/forecaster.py` imports only the serving class and rebuilds a serving instance when stashing trained weights into the singleton. The pre-#322 v1 byte-identity regression test is replaced by `tests/regression/test_forecaster_canonical_determinism.py`, which pins (a) loss reproducibility at seed=11 on the post-#322 canonical config, (b) research-vs-serving forward parity at identical seed, and (c) determinism on the classification regime-card path. The `backend/app/models/lstm.py` module survives as a back-compat shim re-exporting `ForecasterModel` as the research class; the shim's removal is scheduled in a follow-up issue once in-repo importers have migrated.

### References

- Issue #336 (ForecasterModel research/serving split)
- `docs/adr/0016-forecaster-research-serving-split.md` — in-repo ADR
- `backend/app/models/forecaster_base.py` / `research_model.py` / `serving_model.py` — split modules
- `scripts/promote_checkpoint.py` — promotion utility
- `tests/regression/test_forecaster_canonical_determinism.py` — replacement determinism guard
- ADR 0015 — regression-canonical objective the serving class defaults to
