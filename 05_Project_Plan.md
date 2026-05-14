# Project Plan: Fed Pulse

Anchor date: 2026-06-05 (final submission, extended from 2026-05-17 on 2026-05-05). Progress report: 2026-04-19. Today when this document is current: 2026-05-05. All dates are UTC.

This plan replaces three older files (`SWE599 PLAN.md`, `Internal Plan.md`, `Revised Internal PLan.md`). It keeps the research framing from the revised plan and discards the week-1-to-8 granularity that has already lapsed.

---

## 1. Project question and success criteria

**Primary question.** Does fusing FOMC-text sentiment with market history through a small sequence model produce better short-horizon forecasts than a market-only baseline, and when is runtime adaptation worth its compute cost?

**Sub-questions.**

1. Under identical expanding walk-forward folds, does adaptation (`quick_train`, `real_train`) outperform static inference (`fast`)?
2. What is the runtime cost of each adaptation mode (p50/p95, wall-clock)?
3. How does performance vary across market regimes (pre-2020 calm, 2020 COVID shock, 2022 hiking cycle)?
4. How does the text signal survive elapsed-time decay, and does a decay-aware attention layer beat using elapsed time as a plain feature?

**Done criteria.** The project is "done" when all six items below hold. Anything else is optional polish.

- The NLP row has fine-tuned small encoders on fold-specific train splits alongside the zero-shot rows, plus an LLM zero-shot baseline (rerun with a 30B+-class instruct model) and an embedding-model comparator. The fine-tune battery covers 5–6 encoders, including `gtfintechlab/FOMC-RoBERTa` (access granted 2026-05-05) and `distilbert-base-uncased`.
- Two text-side forecaster variants have been trained and compared to the pure-LSTM baseline on the reporting holdout: Variant A (time-decay on scalar sentiment) and the multi-document text variants Variant B (FinBERT chunk-attention pooler) and Variant C (LLM embeddings via the same Gemini API used as the pseudo-labelling judge).
- Forecaster alternatives beyond LSTM (GRU, TCN, small Transformer) have been evaluated on the same holdout.
- The training corpus has been expanded past FOMC statements and minutes via (a) pseudo-labelling of the scraped text with an LLM-as-judge double-annotation audit, and (b) ingestion of Fed-adjacent sources (chair and governor speeches, Congressional testimony, press-conference transcripts, regional-bank research, Beige Book).
- A source-type stratified analysis on the expanded fine-tune batch confirms (or refutes) generalisation of the FOMC-pretrained encoder to Fed-adjacent text.
- Optional second lever: continue-pretraining on Financial PhraseBank and similar labelled financial sentiment corpora, mirroring the Araci FinBERT recipe.
- The project document and submission artefacts are ready by 2026-06-05.

## 2. Phase roadmap

Dates are anchor points, not hard walls. Exit criteria are checked before the next phase begins.

### Phase 0: Frame the project (closed, 2026-03-15)
Goal: lock the research question and evaluation protocol before writing code.
Exit: `fed-pulse/docs/project-guide.md` and `benchmark-policy.md` committed.
Status: complete.

### Phase 1: Data contract and pipeline stabilisation (closed, 2026-03-26)
Goal: move from ad-hoc Kaggle CSVs to a versioned pipeline.
Deliverables: `source_ingestion`, `label_normalization`, `quality_validation`, `training_package_builder`, `baseline_spec_generator`. All five committed.
Exit: `pipeline_data_prep.py` runs end-to-end on the three approved sources and writes a valid training package.
Status: complete (pipeline code); last 1% (running against committed data artefacts) tracked in Phase 3.

### Phase 2: Baseline LSTM without adaptation (closed, 2026-03-26)
Goal: a working `fast` mode with a checkpoint, feature-vector construction, and confidence bands.
Deliverables: `ForecasterModel`, `FeatureVector`, `bootstrap_checkpoint`, `forecast_quantitative_series`, `/analyze`, dashboard.
Exit: `fast` mode returns a forecast end-to-end for all ten UI symbols.
Status: complete.

### Phase 3: Baseline NLP evaluation (closed, 2026-05-04 with the Phase-4 fine-tune batch)
Goal: produce metrics for the three zero-shot encoders (`bert-base-uncased`, `ProsusAI/finbert`, `ZiweiChen/FinBERT-FOMC`) × five official seeds, plus sanity baselines (majority, random) on the labelled test surface.
Status: complete. Zero-shot runs are aggregated and the harness is seeded (NFR-15) with sanity rows (FR-32). Headline result: zero-shot encoders do not clear the random-class floor on this corpus.

### Phase 4: Attention, decay, and NLP expansion (closed, 2026-05-04)
Goal: two parallel workstreams.
1. Add an attention layer over chunk-level text embeddings with `exp(-λ · Δt)` decay as a variant to the LSTM (FR-23, FR-24, FR-31).
2. Extend the Phase-3 NLP row with fine-tuning on all encoders and seeds (FR-30), an LLM zero-shot baseline (FR-26), and an embedding-model comparator (FR-35).
Design: `06_Deep_Learning_Roadmap.md`.
Exit: attention variant's metrics committed alongside the pure-LSTM baseline on at least one reporting fold; fine-tune full batch aggregates published.
Status: complete. Variant A wins by 32% combined-RMSE; Variant B is data-starved at 2.1k tuples (Phase 6 unblock). Fine-tune full batch published with FinBERT-FOMC at macro-F1 0.6192 ± 0.0192. LLM zero-shot Qwen-3B at 0.229 (conservative lower-bound, rerun moves to Phase 5). MiniLM frozen-embedding head at 0.543.

### Phase 5: Model expansion and robustness
Goal: widen the forecaster family and confirm the system's findings survive perturbations.
Deliverables: forecaster alternatives to LSTM (GRU, Temporal Convolutional Network, small Transformer, FR-36) on the reporting holdout; Variant C — LLM embeddings as forecaster text feature alongside the existing Variants A and B (`06 §1.7`); regime-stratified evaluation (pre-2020 calm / 2020 shock / 2022 hikes); calibration report on 80% bands with empirical coverage curve and `|coverage - 0.8|` per horizon step; sensitivity sweep on the decay coefficient `λ` over `{1/90, 1/60, 1/30, 1/14, 1/7}` plus a learnable-`λ` run; forecaster holdout evaluation across the three runtime modes × the official seed set (FR-33); stronger LLM zero-shot baseline rerun replacing the Phase-4 Qwen-3B lower-bound.
Exit: calibration table, regime-stratified table, forecaster-alternative rows, Variant C result, and the new LLM zero-shot row in the project methodology chapter.

### Phase 6: Corpus expansion
Goal: grow the training data beyond what the Trillion Dollar Words corpus provides.
Deliverables:
1. `source_type` schema across the data pipeline, prerequisite for the broader Fed-adjacent corpus. Design: `06 §2`.
2. Pseudo-labelling of the unlabelled scraped FOMC text with a calibrated teacher and a 100-row precision audit. Design: `06 §2`.
3. LLM-as-judge augmentation of pseudo-labelling: independent second-annotator pass with an architecturally distinct LLM (Gemini 2.5 Pro on the free tier), three gating policies (confidence-only, teacher–judge conjunction, judge-only), Cohen's κ inter-annotator agreement on the audit set, and per-class precision reporting for both teacher and judge. Design: `06 §2.5`.
4. Ingestion of Fed-adjacent public text (chair and governor speeches, Congressional testimony, press-conference transcripts, regional-bank research, Beige Book) through the existing pipeline with per-source adapters, tagged by `source_type`.
5. Encoder fine-tune battery extended to 5–6 encoders, including `gtfintechlab/FOMC-RoBERTa` (access now granted) and `distilbert-base-uncased`, retrained on the expanded corpus.
6. Variant B chunk-attention re-run on the expanded corpus to test whether the data-starvation observed at 2.1k tuples in Phase 4 disappears at 5–7k.
7. Source-type stratified analysis on the fine-tune batch results to test whether FinBERT-FOMC generalises from minutes/statements to speeches and testimony.
8. LangSmith as the evaluation observability layer for all LLM-based work in Phase 5/6 (judge inference, zero-shot baseline rerun, embedding-API calls). Design: `06 §2.6`.
9. Optional: a second round of domain-adaptive continued pretraining on Financial PhraseBank and other labelled financial sentiment corpora, following the Araci FinBERT recipe. This is the methods-level lever, not a new corpus for evaluation.
Exit: enlarged training package published, pseudo-rows excluded from the reporting holdout, Fed-adjacent rows available for optional regime filtering, source-type stratified table in the methodology chapter.

### Phase 7: Finalization
Goal: project wrap-up and submission artefacts.
Deliverables: final project PDF, poster, demo checklist, source bundle, Turnitin check.
Exit: submission package assembled and uploaded by 2026-06-05.

## 3. Hard deadlines

| Date | Item |
|---|---|
| 2026-04-19 23:59 | Progress report submission. Assembled from `01_Progress_Snapshot.md`, SRS `[Implemented]` rows, Phase 0–3 summary. Submitted. |
| 2026-05-03 | Attention prototype complete and under evaluation. Met (Phase 4 closed 2026-05-04). |
| 2026-05-22 | Phase 6 corpus expansion closed: audit passed, expanded training package published, encoder battery retrained. |
| 2026-05-29 | Phase 5 evaluation closed: regime-stratified table, calibration plot, holdout, forecaster alternatives, Variant C. |
| 2026-06-02 | Project draft submitted for review (extended from 2026-05-13). |
| 2026-06-05 23:59 | Final project submission. |

## 4. Timeline (Gantt)

```mermaid
gantt
    title Fed Pulse Phase Timeline
    dateFormat  YYYY-MM-DD
    section Completed
    Phase 0 Frame                     :done,    p0, 2026-03-08, 2026-03-15
    Phase 1 Data Pipeline             :done,    p1, 2026-03-15, 2026-03-26
    Phase 2 Baseline LSTM             :done,    p2, 2026-03-20, 2026-03-26
    Phase 3 NLP Evaluation            :done,    p3, 2026-04-10, 2026-04-26
    Progress Report                   :milestone, pr, 2026-04-19, 0d
    Phase 4 Attention + NLP expansion :done,    p4, 2026-04-22, 2026-05-04
    section Active (extended scope, anchor 2026-06-05)
    Phase 6 Corpus expansion          :active,  p6, 2026-05-05, 2026-05-22
    Phase 5 Model expansion + robust  :active,  p5, 2026-05-12, 2026-05-29
    Phase 7 Finalization              :         p7, 2026-05-26, 2026-06-05
    Review Buffer                     :         buf,2026-06-02, 2026-06-05
    Final Submission                  :milestone, fin, 2026-06-05, 0d
```

## 5. Scope discipline

A running list of things that will **not** be built for the project unless Phases 0–5 close on time:

- Multi-asset portfolio forecasting across two or more tickers in the same request.
- Authentication, multi-user access, saved runs per user.
- Hosted deployment; the submission is a local Docker demo.
- A from-scratch transformer text encoder.
- Structured event logging / metrics server.

Moving any of these into scope requires an updated exit criterion in the relevant phase.

## 5.1 Status update (2026-05-14)

Two PR batches landed on `dev` since the 2026-05-05 entry (#67–#71 on 2026-05-13 and #106–#110 on 2026-05-14). Net effect on the phase roadmap above:

- **Phase 6 frontend track is foundation-complete.** Items 6.1, 6.2, 6.3, 6.4, 6.5 (keyword-salience baseline; Integrated-Gradients deferred), 6.7, 6.9, 6.10 (filters; compare page still pending), 6.12, 6.13 (watchlist landed; performance tracker deferred), 6.15 are live on `dev`. Items still to ship: 6.6 (counterfactual click-to-strike), 6.8 frontend label switch (backend already ships conformal bands), 6.10 compare page, 6.11 PDF/CSV export, 6.14 Lighthouse/a11y pass.
- **Phase 5 prerequisites are in place.** The embedding adapter (4.1), conformal bands (4.9), block-bootstrap CIs (5.6), and credibility-features module (4.4 partial) all landed. What is still pending for Phase 5 closure: the GPU runs themselves — forecaster-alternatives production benchmark, Variant C 6-cell × 200-epoch ablation, regime-stratified eval slicer over the wf_fold_3 holdout, stronger LLM zero-shot rerun with Gemini 2.5 Pro, λ sensitivity sweep, calibration plot from `evaluation.calibration.coverage_curve`.
- **Phase 6 corpus expansion is unchanged.** The 92-row scraped pool ships unlabeled (`label_origin="pseudo"` with empty `label`) in `data/raw/phase2/source_registry.jsonl`. The audit gate failed at teacher precision 0.30; three structural fixes are documented in §2.5.8 of `06_Deep_Learning_Roadmap.md` but none are implemented. The labelled corpus stays at 2,421 rows (Trillion Dollar Words / `hf_fomc_communication`) plus 9,696 unlabelled rows from `kaggle_fed_statements_minutes` + scraped Fed text, for a 12,117-row primary training package (`tp_ds_hf_kaggle_scraped_2026-05-04_v1.0_fv_sentiment_market_core_v1.0_epv1_v1.0`).
- **Phase 7 SE hardening is partially complete.** structlog (7.7), Pydantic strict on `AnalyzeRequest` + frozen everywhere (7.8 partial), error middleware + audit log (7.13), RNG state in checkpoint (7.4 slice), lifespan classifier warmup (7.11 partial), and a first CI hygiene pass (7.14 partial) all landed. Still deferred: forecaster decomposition (7.1), phase-named module deletion (7.2), mypy strict on services (7.3), per-fold scaler + 2 pm ET cutoff (7.4 remainder), content-addressable training packages (7.5), multi-stage Dockerfile with pinned digests (7.6), Pandera at stage boundaries (7.9), Schemathesis + perf regression (7.10), arq worker for `real_train` (7.12), REPO_TOUR + flamegraph (7.15).

Deadlines unchanged: Phase 6 2026-05-22, Phase 5 2026-05-29, project draft 2026-06-02, final submission 2026-06-05.

## 6. Open questions for the review checkpoint

- Confirm which reporting holdout slice is the official one for the project (last fold of the expanding walk-forward, or a fixed calendar cutoff?).
- Confirm expectations for the poster format (A0 portrait vs. landscape).
- Confirm whether the LLM zero-shot benchmark is a mandatory project element or genuinely optional.
