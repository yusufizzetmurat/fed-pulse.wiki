# Project Plan: Fed Pulse

Anchor date: 2026-05-17 (final submission). Progress report: 2026-04-19. Today when this document is current: 2026-04-18. All dates are UTC.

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

- The NLP row has fine-tuned small encoders on fold-specific train splits alongside the zero-shot rows, plus an LLM zero-shot baseline and an embedding-model comparator.
- An attention variant with elapsed-time decay has been trained and compared to the pure-LSTM baseline on the reporting holdout.
- Forecaster alternatives beyond LSTM have been evaluated on the same holdout.
- The training corpus has been expanded past FOMC statements and minutes via pseudo-labelling of the scraped text and ingestion of Fed-adjacent sources (speeches, testimony, press-conference transcripts, regional-bank research).
- Optional second lever: continue-pretraining on Financial PhraseBank and similar labelled financial sentiment corpora, mirroring the Araci FinBERT recipe.
- The project document and submission artefacts are ready by 2026-05-17.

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

### Phase 3: Baseline NLP evaluation (partial)
Goal: produce metrics for the three zero-shot encoders (`bert-base-uncased`, `ProsusAI/finbert`, `ZiweiChen/FinBERT-FOMC`) × five official seeds, plus sanity baselines (majority, random) on the labelled test surface.
Status: batch runs complete and aggregated. Harness is seeded (NFR-15) and includes the sanity rows (FR-32). A single-seed single-fold fine-tune pilot (`phase3_finetune_pilot.py`) is also committed and produces a clear win over zero-shot and sanity. Remaining work (extending fine-tuning to all encoders and seeds, plus LLM and embedding comparators) moves to Phase 4.

### Phase 4: Attention, decay, and NLP expansion
Goal: two parallel workstreams.
1. Add an attention layer over chunk-level text embeddings with `exp(-λ · Δt)` decay as a variant to the LSTM (FR-23, FR-24, FR-31).
2. Extend the Phase-3 NLP row with fine-tuning on all encoders and seeds (FR-30), an LLM zero-shot baseline (FR-26), and an embedding-model comparator (FR-35).
Design: `06_Deep_Learning_Roadmap.md`.
Exit: attention variant's metrics committed alongside the pure-LSTM baseline on at least one reporting fold; fine-tune full batch aggregates published.

### Phase 5: Model expansion and robustness
Goal: widen the forecaster family and confirm the system's findings survive perturbations.
Deliverables: forecaster alternatives to LSTM (GRU, Temporal Convolutional Network, small Transformer, FR-36) on the reporting holdout; regime-stratified evaluation (pre-2020 calm / 2020 shock / 2022 hikes); calibration report on 80% bands; sensitivity sweep on the decay coefficient `λ`; forecaster holdout evaluation (FR-33).
Exit: calibration table, regime-stratified table, and forecaster-alternative rows in the project methodology chapter.

### Phase 6: Corpus expansion
Goal: grow the training data beyond what the Trillion Dollar Words corpus provides.
Deliverables:
1. Pseudo-labelling of the unlabelled scraped FOMC text with a calibrated teacher and a 100-row precision audit. Design: `06 §2`.
2. Ingestion of Fed-adjacent public text (chair and governor speeches, Congressional testimony, press-conference transcripts, regional-bank research, Beige Book) through the existing pipeline with per-source adapters, tagged by `source_type`.
3. Optional: a second round of domain-adaptive continued pretraining on Financial PhraseBank and other labelled financial sentiment corpora, following the Araci FinBERT recipe. This is the methods-level lever, not a new corpus for evaluation.
Exit: enlarged training package published, pseudo-rows excluded from the reporting holdout, Fed-adjacent rows available for optional regime filtering.

### Phase 7: Finalization
Goal: project wrap-up and submission artefacts.
Deliverables: final project PDF, poster, demo checklist, source bundle, Turnitin check.
Exit: submission package assembled and uploaded by 2026-05-17.

## 3. Hard deadlines

| Date | Item |
|---|---|
| 2026-04-19 23:59 | Progress report submission. Assembled from `01_Progress_Snapshot.md`, SRS `[Implemented]` rows, Phase 0–3 summary. |
| 2026-05-03 | Attention prototype complete and under evaluation. |
| 2026-05-13 | Project draft submitted for review. |
| 2026-05-17 23:59 | Final project submission. |

## 4. Timeline (Gantt)

```mermaid
gantt
    title Fed Pulse Phase Timeline
    dateFormat  YYYY-MM-DD
    section Completed
    Phase 0 Frame                     :done,    p0, 2026-03-08, 2026-03-15
    Phase 1 Data Pipeline             :done,    p1, 2026-03-15, 2026-03-26
    Phase 2 Baseline LSTM             :done,    p2, 2026-03-20, 2026-03-26
    section Partial
    Phase 3 NLP Evaluation            :active,  p3, 2026-04-10, 2026-04-26
    Progress Report Draft             :milestone, pr, 2026-04-19, 0d
    section Planned
    Phase 4 Attention + NLP expansion :         p4, 2026-04-22, 2026-05-03
    Phase 5 Model expansion + robust  :         p5, 2026-05-03, 2026-05-08
    Phase 6 Corpus expansion          :         p6, 2026-05-04, 2026-05-11
    Phase 7 Finalization              :         p7, 2026-05-11, 2026-05-15
    Review Buffer                     :         buf,2026-05-15, 2026-05-17
    Final Submission                  :milestone, fin, 2026-05-17, 0d
```

## 5. Scope discipline

A running list of things that will **not** be built for the project unless Phases 0–5 close on time:

- Multi-asset portfolio forecasting across two or more tickers in the same request.
- Authentication, multi-user access, saved runs per user.
- Hosted deployment; the submission is a local Docker demo.
- A from-scratch transformer text encoder.
- Structured event logging / metrics server.

Moving any of these into scope requires an updated exit criterion in the relevant phase.

## 6. Open questions for the review checkpoint

- Confirm which reporting holdout slice is the official one for the project (last fold of the expanding walk-forward, or a fixed calendar cutoff?).
- Confirm expectations for the poster format (A0 portrait vs. landscape).
- Confirm whether the LLM zero-shot benchmark is a mandatory project element or genuinely optional.
