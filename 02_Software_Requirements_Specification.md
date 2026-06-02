# Software Requirements Specification: Fed Pulse

Document version 1.0. Structure follows IEEE Std 29148-2018 (which folds in the earlier IEEE 830-1998 outline). Reference code commit: `fed-pulse` @ `840b886` on `main`, 2026-04-18.

> **Status as of 2026-05-20 — supersession notes.** Substantial scope shifts have landed since the reference commit. The FR / NFR list below is still the requirements baseline, but the following items have changed materially. The §6.3 / §6.6 write-up in `06_Deep_Learning_Roadmap.md` is the authoritative description of the live system.
>
> - **Target swap (ADR-0007).** The forecasting target moved from continuous (close, vol) regression at trading-day resolution to a 3-class vol-regime classifier over `forward_realized_vol_10d`. Per-fold quantile cutoffs fitted on the train slice; persisted on the checkpoint.
> - **Rich-feature block.** The original 6-feature per-bar input expanded to 77 dimensions across credibility, linguistic, MP-surprise, multi-axis stance, realised-vol horizons, cross-asset close levels, and LLM-extracted categorical features. Per-family ablation flags zero individual slices.
> - **Architecture surface.** Eight architectures wired: `lstm`, `lstm_attn`, `gru`, `tcn`, `transformer`, `dlinear`, `informer`, `tft`. Multi-architecture ensemble (mean-logit / mean-softmax / plurality-vote) is the post-Phase-A headline at pooled macro-F1 = 0.4701 [0.428, 0.508].
> - **Encoder ladder.** Pooled prior-4 text embeddings consume one of `finbert`, `finbert_fomc`, `finbert_fed_adjacent`, `finbert_fed_adjacent_xbank` (Phase C, ADR-0008), `bge_large_en_v15`, `nomic_embed_text_v15`, `voyage_finance_2`.
> - **LLM-as-features (B1).** A 10-feature literature-anchored catalogue extracted via a frontier instruction-following LLM at temperature 0 with the event date redacted; one-hot block + missing flag on every event row.
> - **Evaluation contract.** Pooled-fold macro-F1 with `block_bootstrap_ci(block_size=20, n_resamples=1000)` is the headline reporting surface; classification breakdown (confusion matrix + per-class P/R/F1 + one-vs-rest ROC/PR AUC) rides on every classification-mode run.
> - **Determinism + safety.** Anti-leakage property tests, byte-identity regression at ±1e-4 on LSTM regression, classification-mode early-stop on macro-F1 (not CE loss), `cudnn.benchmark=False` for reproducibility. Trade-off: ~20-30% wall-clock cost per `torch.use_deterministic_algorithms(True)`.

---

## 1. Introduction

### 1.1 Purpose

This document specifies the software requirements of Fed Pulse, a research system that ingests Federal Open Market Committee (FOMC) text, scores its monetary-policy tone, fuses that score with market time-series, and produces short-horizon forecasts of price and volatility for a selectable asset. It is written for the MSc project committee and any future maintainer.

### 1.2 Scope

Fed Pulse is a web-based research tool. A researcher submits an FOMC statement or minutes passage, a document date, a target market symbol, a forecast horizon (1, 3, 5, or 10 trading days), and a runtime mode. The system returns a hawkish/dovish/neutral sentiment label with confidence, a close-price and volatility forecast with 80% confidence bands, a realized-overlay error report when the document date is historical, and a model-diagnostics panel. The system is not a trading tool; it does not place orders, manage portfolios, or provide investment advice.

In scope: FOMC sentiment extraction, market data ingestion, feature construction, LSTM-based forecasting, runtime adaptation, benchmark harness, dashboard UI, reproducibility metadata.

Out of scope: real-time streaming inference, authenticated multi-user access, macroeconomic theory as a primary research contribution, automated trading.

### 1.3 Definitions, Acronyms, Abbreviations

| Term | Definition |
|---|---|
| FOMC | Federal Open Market Committee. |
| Hawkish / dovish / neutral | The canonical three-class monetary-policy tone set used across the pipeline (`fed-pulse/docs/data-and-training-contracts.md`). |
| Sentiment score | Numerical confidence of the predicted tone class, in `[0, 1]`. |
| Runtime mode | One of `fast`, `quick_train`, `real_train`. Controls whether the forecaster adapts before inference and how. |
| Feature vector | The six-element per-day vector defined in `FeatureVector.as_list` (`backend/app/services/forecaster.py:185-193`). |
| Elapsed time | Difference in calendar days between a market observation and the reference document date, normalised by 30. |
| Training package | Versioned bundle of registry, splits, fold manifest, and metadata produced by `training_package_builder`. |
| Run id | Immutable identifier of a single training or evaluation run; `run_YYYYMMDD_<protocol>_<model_version>_s<seed>`. |
| Walk-forward split | Expanding time-ordered split with `train_end < val_start < test_start`. |
| Macro-F1 | Unweighted mean of per-class F1. |

### 1.4 References

- `fed-pulse/docs/architecture-overview.md`, `benchmark-policy.md`, `data-and-training-contracts.md`, `project-guide.md`.
- Shah et al., *Trillion Dollar Words*, ACL 2023.
- Araci, *FinBERT*, 2019.
- Vaswani et al., *Attention is All You Need*, NeurIPS 2017.
- IEEE Std 29148-2018, *Systems and Software Engineering: Life Cycle Processes: Requirements Engineering*.

### 1.5 Document Overview

Section 2 describes the product in overall terms. Section 3 gives the specific requirements, grouped into external interfaces, functional (numbered `FR-*`), non-functional (numbered `NFR-*`), and system features. Section 4 lists how each requirement will be verified. Appendices hold a glossary extension and a traceability matrix mapping every `FR` to the source file and test that covers it.

Status tags: `[Implemented]` means present in the code at the reference commit; `[Planned]` means on the roadmap before 2026-06-05; `[Stretch]` means desirable but cut from the project scope if the calendar slips.

---

## 2. Overall Description

### 2.1 Product Perspective

Fed Pulse is a self-contained research system. It consumes public data (Federal Reserve website, Yahoo Finance, Hugging Face, Kaggle) and produces analyses for a single researcher on a workstation. No external systems depend on it.

```mermaid
flowchart LR
    user([Researcher])
    ui[Next.js Dashboard]
    api[FastAPI Service]
    sentiment[Sentiment Service]
    forecaster[Forecaster Service]
    market[Market Data Service]
    scraper[FOMC Scraper]
    data[(Local /data volume)]
    fed[(federalreserve.gov)]
    yahoo[(Yahoo Finance)]
    hf[(Hugging Face Hub)]
    kaggle[(Kaggle)]

    user --> ui --> api
    api --> sentiment
    api --> forecaster
    api --> market
    scraper --> fed
    scraper --> data
    market --> yahoo
    sentiment --> hf
    forecaster --> data
    api --> data
    data -. dataset & model artefacts .-> api
    kaggle --> data
```

### 2.2 Product Functions

Summarised; full list under §3.2.

- Score FOMC text into hawkish / dovish / neutral with a confidence.
- Fetch a market history window and a rolling volatility series for a chosen symbol and date.
- Build a six-feature vector per trading day that blends sentiment, market state, and elapsed time.
- Produce a multi-step close and volatility forecast with 80% confidence bands.
- Adapt the forecaster on request (in-request quick adaptation or async long-history training).
- Display results, realized-overlay errors, and model diagnostics in a single-page dashboard.
- Ingest, normalise, quality-check, and package multi-source FOMC corpora into versioned training packages.
- Evaluate multiple NLP models under an expanding walk-forward protocol with seed averaging.

### 2.3 User Classes and Characteristics

| User class | Description | Technical skill |
|---|---|---|
| Researcher | Primary user. Runs experiments, adapts the model, interprets output. | Python, ML, time-series stats. |
| Reviewer | Reviews output during meetings; rarely operates the tool directly. | Reads charts and metric tables. |
| Demo viewer | Committee members or poster-session visitors. | No technical prerequisite; reads the dashboard only. |

### 2.4 Operating Environment

- Target host: single-workstation developer machine. Validated on macOS with Docker Desktop and on Linux with NVIDIA drivers.
- Runtime: Docker Compose orchestrates the backend (FastAPI + PyTorch + Transformers) and frontend (Next.js 14 on Node.js 20). GPU profile uses `nvidia` reservations.
- Reference hardware: NVIDIA RTX 4080 (16 GB). CPU-only runs are supported for smoke tests.
- Browser: latest Chrome or Firefox. No IE/legacy support.

### 2.5 Design and Implementation Constraints

- **Single-GPU budget.** Training from-scratch transformers is not feasible on the target hardware; the project fine-tunes pre-trained checkpoints only.
- **Public data only.** No paid data providers, no PII, no crawling of authenticated sources.
- **Reproducibility.** Every published run id stores `dataset_version`, `feature_version`, `model_version`, `training_package_id`, `evaluation_protocol`, seed. Published run ids are immutable (`fed-pulse/docs/benchmark-policy.md`).
- **Language.** Code and documentation in English. Docstrings in English. Commit messages in English.
- **Frameworks.** FastAPI, PyTorch, Transformers, yfinance, Next.js, Recharts. No migration away from these within the project timeline.

### 2.6 User Documentation

Provided via `fed-pulse/README.md`, the `docs/` folder inside `fed-pulse/`, and this SWE599 documentation package. No separate end-user manual is required. The target user is the researcher.

### 2.7 Assumptions and Dependencies

- Yahoo Finance remains reachable without authentication.
- Hugging Face Hub hosts the FOMC-RoBERTa checkpoint and the `gtfintechlab/fomc_communication` dataset.
- Kaggle hosts the `drlexus/fed-statements-and-minutes` dataset and honours the license terms used here.
- FOMC page structure under `federalreserve.gov/monetarypolicy/fomccalendars.htm` is stable for the life of the project.
- Python 3.11+ and Node 20+ on the host.

---

## 3. Specific Requirements

### 3.1 External Interface Requirements

#### 3.1.1 User Interface

- `IF-UI-1` Dashboard at `http://localhost:3000` renders a single-page form and result layout. `[Implemented]`
- `IF-UI-2` Form controls: FOMC text (textarea, required), document date (ISO-date picker, required), symbol (dropdown of 10 tickers), runtime mode (`fast`/`quick_train`/`real_train`), horizon (`1d`/`3d`/`5d`/`10d`), realized-overlay toggle. `[Implemented]`
- `IF-UI-3` Result layout: sentiment card, prediction cards (close, volatility, spread vs. current market), error-metric badge grid, model-diagnostics panel, dual line/area charts for close and volatility with history + forecast + realized series, market-context summary. `[Implemented]`
- `IF-UI-4` Async jobs (`real_train`) show status transitions `queued → running → succeeded | failed` with poll interval ≤ 5 s. `[Implemented]`
- `IF-UI-5` Attention-weight heatmap overlay for the input text. `[Implemented]` (`frontend/pages/index.js`, conditional render of `model.chunk_attention.weights` with per-chunk decay coefficient overlay)
- `IF-UI-6` Side-by-side model comparison panel. `[Planned]`

#### 3.1.2 Hardware Interface

- `IF-HW-1` Optional NVIDIA GPU via Docker `nvidia` runtime. CPU-only fallback supported. `[Implemented]`

#### 3.1.3 Software Interface

- `IF-SW-1` REST API at `http://localhost:8000`. Endpoints: `GET /health`, `GET /documents`, `POST /analyze`, `GET /train-jobs/{job_id}`. `[Implemented]` (`backend/app/main.py:43-246`)
- `IF-SW-2` `POST /analyze` request schema (`AnalyzeRequest`): `text` (str, non-empty), `date` (ISO date), `symbol` (str, default `^GSPC`), `horizon` (str, default `3d`), `forecast_mode` (str, default `fast`), `include_realized` (bool, default `false`). `[Implemented]` (`backend/app/schemas.py:4-13`)
- `IF-SW-3` `POST /analyze` response schema: `AnalyzeResponse` when mode is `fast` or `quick_train`; `TrainJobAcceptedResponse` when mode is `real_train`. `[Implemented]` (`backend/app/schemas.py:74-85`)
- `IF-SW-4` `GET /train-jobs/{job_id}` returns `TrainJobStatusResponse` with embedded `result: AnalyzeResponse | null`. `[Implemented]`
- `IF-SW-5` CORS allows `http://localhost:3000` and `http://127.0.0.1:3000`. `[Implemented]`

#### 3.1.4 Communication Interface

- `IF-COM-1` HTTPS to external data providers (`federalreserve.gov`, `query1.finance.yahoo.com`, `huggingface.co`). HTTP for local client ↔ API. `[Implemented]`

### 3.2 Functional Requirements

Each requirement has: **ID**, **description**, **trigger**, **input**, **output**, **priority**, **status**, **source** (code path or roadmap reference).

---

**FR-01. Scrape FOMC statements and minutes.** Priority: must. Status: `[Implemented]`.
Trigger: operator runs `python -m app.services.scraper` or equivalent.
Input: `federalreserve.gov/monetarypolicy/fomccalendars.htm` and archive pages.
Output: `/data/fomc_statements.json|.csv` and `/data/fomc_minutes.json|.csv` with per-record `{date, meeting_type, title, url, source_page, document_type, text, scraped_at_utc}`.
Source: `backend/app/services/scraper.py:15-242`.

**FR-02. Classify FOMC text into hawkish/dovish/neutral.** Priority: must. Status: `[Implemented]`.
Trigger: `POST /analyze` or Phase-3 evaluation.
Input: plain-text FOMC passage (≥ 1 character).
Output: `{label: str, score: float ∈ [0,1], raw: list[{label, score}]}` averaged over 480-token chunks with 400 stride.
Source: `backend/app/services/sentiment.py:10-130`.

**FR-03. Fallback model chain on sentiment-pipeline load failure.** Priority: must. Status: `[Implemented]`.
Primary checkpoint: `ZiweiChen/FinBERT-FOMC` (FinBERT fine-tuned on FOMC minutes with Sentiment Focus relabelling). Fallback chain attempts additional FOMC-tuned checkpoints (gated `gtfintechlab/FOMC-RoBERTa` if HF_TOKEN is set) and finally `distilbert-base-uncased-finetuned-sst-2-english`.
Source: `backend/app/services/sentiment.py:29-60`.

**FR-04. Fetch market snapshot with holiday fallback.** Priority: must. Status: `[Implemented]`.
Trigger: `POST /analyze`.
Input: `(symbol, target_date)`.
Output: `{symbol, requested_date, date_used, lookback_days, close, volatility_5d}`. If the requested date is a non-trading day the service walks back up to 7 calendar days.
Source: `backend/app/services/market_data.py:48-90`.

**FR-05. Fetch market history window aligned to a date.** Priority: must. Status: `[Implemented]`.
Output: ordered list of `{date, close, volatility_5d}` ending on or before `target_date`.
Source: `backend/app/services/market_data.py:93-144`.

**FR-06. Fetch realized forward series for overlay.** Priority: should. Status: `[Implemented]`.
Trigger: `include_realized=true` with a historical `target_date`.
Output: forward list of `{date, close, volatility_5d}` up to `horizon_steps`.
Source: `backend/app/services/market_data.py:147-178`.

**FR-07. Build six-feature per-day vectors.** Priority: must. Status: `[Implemented]`.
Features: `[sentiment_score, market_close / 10000, market_volatility, close_change_pct (clipped [-1,1]), volatility_change (clipped [-1,1]), elapsed_time / 30]`.
Source: `backend/app/services/forecaster.py:145-193, 385-429`.

**FR-08. Produce multi-step LSTM forecast with confidence bands.** Priority: must. Status: `[Implemented]`.
Trigger: `POST /analyze` in `fast` or `quick_train` mode, or within a completed `real_train` job.
Output: per-step `{forecast_close, forecast_volatility}` plus lower/upper bands at 80% (z = 1.2816). Widths scale by `√step_index`.
Source: `backend/app/services/forecaster.py:104-142, 950-1054`.

**FR-09. Bootstrap forecaster checkpoint on cold start of `fast` mode.** Priority: must. Status: `[Implemented]`.
Trigger: `POST /analyze` in `fast` mode when `backend/models/forecaster_best.pt` is absent.
Behaviour: pull 252-day history, run 60-epoch bootstrap training with early stopping patience 8, save checkpoint.
Source: `backend/app/main.py:211-231`.

**FR-10. Quick-train adaptation inside a request.** Priority: must. Status: `[Implemented]`.
Behaviour: 18-epoch bounded adaptation on a deep-copy of the base model, 32 batch, 5e-4 LR, 0.25 validation split, patience 4. Does not persist the checkpoint.
Source: `backend/app/services/forecaster.py:950-974`.

**FR-11. Real-train async job.** Priority: must. Status: `[Implemented]`.
Behaviour: 252-day history, 120 epochs, 64 batch, 3e-4 LR, patience 12. Runs on a daemon thread with UUID job id. Persists the checkpoint. Clients poll `GET /train-jobs/{job_id}`.
Source: `backend/app/main.py:144-246`.

**FR-12. Train-job lifecycle reporting.** Priority: must. Status: `[Implemented]`.
Job states: `queued → running → succeeded | failed`. Each state includes `created_at`, `started_at`, `finished_at` (when set), symbol, date, history length. On success, `result` holds the full `AnalyzeResponse`; on failure, `error` holds the exception message.
Source: `backend/app/main.py:144-246`.

**FR-13. Return model diagnostics with every forecast.** Priority: should. Status: `[Implemented]`.
Fields: checkpoint path, loaded flag, runtime mode, hidden size, num layers, dropout, head hidden size, close scale, sequence length, best loss, combined RMSE, adaptation epochs and loss when present.
Source: `backend/app/services/forecaster.py:260-301, 909-947`.

**FR-14. Surface realized-vs-forecast error metrics in the UI.** Priority: should. Status: `[Implemented]`.
Metrics: MAPE and RMSE for close and volatility, computed on aligned timestamps. Tone band classification low/medium/high by threshold.
Source: `frontend/pages/index.js:44-180`.

**FR-15. Ingest from three approved sources.** Priority: must. Status: `[Implemented]` (pipeline); `[Partial]` (data artefacts not committed).
Sources: `hf_fomc_communication`, `kaggle_fed_statements_minutes`, `scraped_fed`.
Source: `backend/app/data/source_ingestion.py`, `pipeline_data_prep.py:71-115`.

**FR-16. Normalise labels to canonical set.** Priority: must. Status: `[Implemented]`.
Target set: `{hawkish, dovish, neutral}`. Unmappable labels excluded and logged.
Source: `backend/app/data/label_normalization.py`.

**FR-17. Enforce quality and leakage checks.** Priority: must. Status: `[Implemented]`.
Checks: `text_hash` exact dedup; near-duplicate threshold default 0.97; chronological-only splits; reject rows with empty text or missing `event_date`.
Source: `backend/app/data/quality_validation.py`, `quality_checks.py`, contract in `fed-pulse/docs/data-and-training-contracts.md`.

**FR-18. Export versioned training packages.** Priority: must. Status: `[Implemented]`.
Artefacts per package: `registry_normalized.parquet`, `splits_train_val_test.parquet`, `fold_manifest_expanding_walk_forward.json`, `dataset_metadata.json`, `quality_reports/`.
Source: `backend/app/data/training_package_builder.py`.

**FR-19. Generate baseline run specifications.** Priority: should. Status: `[Implemented]`.
Output: one `pre-run-configuration.md` per `(model, seed)` pair under `artifacts/experiments/`.
Source: `backend/app/data/baseline_spec_generator.py` and the 15 existing pre-run files.

**FR-20. Evaluate NLP baselines on the official protocol.** Priority: must. Status: `[Implemented]`.
Models: `bert-base-uncased`, `ProsusAI/finbert`, `ZiweiChen/FinBERT-FOMC`. Seeds: `{11, 29, 47, 71, 97}`. Metrics: macro-F1, weighted-F1, accuracy, per-class P/R/F1, RMSE/MAPE proxy on label indices, p50/p95 latency. Harness seeds PyTorch, NumPy, and Python `random` before every model load.
Source: `backend/app/data/phase3_training_execution.py`.

**FR-21. List known FOMC documents.** Priority: should. Status: `[Implemented]`.
Trigger: `GET /documents`.
Output: `{count, documents: [{title, date, document_type}]}` sorted descending by date.
Source: `backend/app/main.py:48-81`.

**FR-22. Health endpoint.** Priority: must. Status: `[Implemented]`.
Output: `{"status": "ok"}`.
Source: `backend/app/main.py:43-45`.

**FR-23. Apply elapsed-time exponential decay to text-derived representation.** Priority: must. Status: `[Implemented]`.
Trigger: feature-vector construction during inference and training.
Behaviour: scale the `sentiment_score` component (Variant A) or the chunk-attention values (Variant B) by `α(Δt) = exp(-λ · Δt)` where `λ` is a learnable scalar via `softplus(raw_lambda)`. Variant A: `backend/app/services/forecaster.py::TimeDecayAttention`. Variant B decay applied inside the chunk-attention pooler (FR-24). Default `λ` init bumped to 1.5 for Variant A and `1/30` for Variant B so each operates in a sensitive gradient regime.

**FR-24. Attention layer over chunk-level text representations.** Priority: must. Status: `[Implemented]`.
Trigger: forecaster forward pass when `use_chunk_attention=True`.
Behaviour: scaled-dot-product attention with a learnable query token over chunk embeddings (one per 480-token window from past FOMC documents within the lookback window), values multiplicatively damped by `exp(-λ·|Δt|)` with optional padding mask. Pooled output projected (zero-init) to `chunk_projection_dim` and concatenated to LSTM input. Attention weights and decay coefficients surface via API under `IF-UI-5`. `backend/app/services/forecaster.py::ChunkAttentionPooler`, `backend/app/data/chunk_embedding_store.py`, `backend/app/data/chunk_embedding_retrieval.py`.

**FR-25. Pseudo-label scraped FOMC text using a calibrated teacher.** Priority: should. Status: `[Planned]`.
Trigger: offline pipeline extension.
Behaviour: score scraped unlabelled passages with the best teacher model; keep only predictions with score ≥ configurable threshold; write as additional labelled rows with `label_origin = "pseudo"`; exclude from the final reporting holdout (per benchmark policy). Design in `06 §2`.

**FR-26. LLM zero-shot sentiment baseline.** Priority: should. Status: `[Implemented]`.
Trigger: standalone harness on the same `registry_normalized.jsonl` and fold manifest.
Behaviour: load a local instruct LLM (default `Qwen/Qwen2.5-3B-Instruct`), apply chat template with deterministic three-class prompt at temperature 0, parse first match of `{hawkish|dovish|neutral}` from the generated text, and emit aggregator-compatible `metrics.json`. `backend/app/data/llm_zero_shot_execution.py`.

**FR-27. Multi-model comparison report.** Priority: should. Status: `[Planned]`.
Trigger: after the Phase-3 batch completes.
Behaviour: aggregate per-run `metrics.json` into a single report with mean ± std across seeds and a winner-selection rule (macro-F1 → worst-class F1 → p95 latency).
Source: policy in `fed-pulse/docs/benchmark-policy.md §NLP Baseline Selection`.

**FR-28. Phillips-curve auxiliary targets.** Priority: could. Status: `[Stretch]`.
Behaviour: auxiliary heads predicting CPI and unemployment from the shared encoder. Evaluated only if Phases 0–7 are on track.

**FR-29. On-demand model registry persistence.** Priority: could. Status: `[Stretch]`.
Behaviour: promote `model_registry` and `experiment_runs` tables from `07_Data_Schema.md` into an actual database.

**FR-30. Per-fold fine-tuning of the NLP baselines.** Priority: must. Status: `[Implemented]`.
Trigger: Phase-4 batch execution.
Behaviour: `backend/app/data/phase3_finetune_batch.py` extends the pilot to fine-tune `bert-base-uncased`, `ProsusAI/finbert`, and `ZiweiChen/FinBERT-FOMC` on fold-2 train split (~2,116 rows) at all five official seeds `{11, 29, 47, 71, 97}`, three epochs, learning rate `2e-5`. Aggregates mean ± std macro-F1 per encoder. Zero-shot rows from FR-20 remain available for comparison.

**FR-31. Chunk-level transformer hidden states feeding the forecaster.** Priority: should. Status: `[Implemented]`.
Behaviour: chunk-level CLS embeddings precomputed for every FOMC document via `backend/app/data/chunk_embedding_store.py` (writes parquet keyed by `doc_id, event_date, chunk_index, chunk_preview, embedding`). At forecaster forward time, `ChunkAttentionPooler` (FR-24) pools embeddings retrieved within the lookback window into a single context vector, projected and concatenated to the per-step LSTM input alongside the existing 6-dim feature vector.

**FR-32. Majority-class and random-class sanity baselines.** Priority: must. Status: `[Implemented]`.
Behaviour: the Phase-3 harness emits a majority-class row (always predicts the most frequent class in the training registry) and a random-class row (uniform over `{hawkish, dovish, neutral}`, seeded) alongside the model rows. Reader can see what the classifiers are beating.
Source: `backend/app/data/phase3_training_execution.py` (`SANITY_MODELS` dict, `_sanity_predict`, `_majority_label`).

**FR-33. Forecaster evaluation on the reporting holdout.** Priority: must. Status: `[Planned]`.
Metrics: close RMSE, volatility RMSE, directional accuracy, empirical 80%-band coverage. Seed-averaged over `{11, 29, 47, 71, 97}`. Target deliverable for Phase 5.

**FR-34. HF token authentication in the NLP harness.** Priority: should. Status: `[Implemented]`.
Behaviour: both the Phase-3 evaluation runner and the fine-tune pilot read `HF_TOKEN` (or `HUGGINGFACE_HUB_TOKEN`) from the environment and pass it to `AutoTokenizer`, `AutoModelForSequenceClassification`, and `pipeline()`. Unlocks gated checkpoints when access is granted; silences the unauthenticated-request warning.
Source: `backend/app/data/phase3_training_execution.py`, `backend/app/data/phase3_finetune_pilot.py`.

**FR-35. Embedding-model comparator on the NLP row.** Priority: should. Status: `[Implemented]`.
Behaviour: `backend/app/data/embedding_comparator.py` encodes train + test rows with `sentence-transformers/all-MiniLM-L6-v2` (mean-pooled, L2-normalised), trains a small linear-softmax head (20 epochs, lr 5e-3) on the fold-2 train split, and emits aggregator-compatible classification metrics on the same 167-row test slice as the fine-tune batch.

**FR-36. Forecaster-model alternatives beyond LSTM.** Priority: should. Status: `[Planned]`.
Behaviour: evaluate GRU, Temporal Convolutional Network, and a small Transformer against the LSTM baseline on the reporting holdout under identical folds and seeds. Target for Phase 5.

### 3.3 Non-Functional Requirements

**NFR-01. Fast-mode request latency (p95).** Target: < 4 s end-to-end on GPU profile with a warm checkpoint. `[Implemented]` (target met in current MVP; to be confirmed by NFR-VER-01.)

**NFR-02. Quick-train request latency (p95).** Target: < 20 s on GPU. `[Implemented]`.

**NFR-03. Real-train job wall-clock ceiling.** Target: < 10 min on GPU, < 30 min on CPU. `[Implemented]`.

**NFR-04. Sentiment inference throughput.** Target: ≥ 16 texts per second on GPU profile using the Phase-3 runner batch size. `[Implemented]` (seen in Phase-3 harness logs).

**NFR-05. Reliability under data gaps.** System degrades gracefully when `yfinance` returns empty: 7-calendar-day lookback; error surfaced through a structured HTTP 500 with message, never a silent bad forecast. `[Implemented]`.

**NFR-06. Usability.** A demo viewer can go from cold start to a rendered forecast in under two minutes following the README. `[Implemented]`.

**NFR-07. Maintainability.** All runtime-configurable numbers (epochs, patience, learning rates, confidence level, feature vector scaling) live as named constants at the top of `forecaster.py`. `[Implemented]` (`backend/app/services/forecaster.py:18-31`).

**NFR-08. Portability.** Same Docker Compose file runs on macOS (CPU) and Linux (GPU). `[Implemented]`.

**NFR-09. Reproducibility.** Every published run stores the five version IDs defined in `benchmark-policy.md §Versioning`. `[Implemented]` in policy; `[Planned]` to be verified by the final batch.

**NFR-10. Data integrity.** Quality pipeline enforces dedup, near-dup (≥ 0.97), chronological splits, train-only scaler fit. `[Implemented]`.

**NFR-11. Security / privacy.** No user accounts, no credentials. No PII ingested. All data sources are public. `[Implemented]`.

**NFR-12. Observability.** Phase-3 runs write `metrics.json` per run and a top-level `summary.json`. Data-prep writes a timestamped log file per run. Runtime API logs go through uvicorn. `[Implemented]`.

**NFR-13. Licence compliance.** `hf_fomc_communication` marked research-only; citation enforced in the contract. `[Implemented]` in contract; `[Planned]` to be enforced in the training-package builder output.

**NFR-14. Calibration of forecast bands.** 80% bands should cover realized values within ±5 percentage points of nominal on the reporting holdout. `[Planned]`. Verification requires the final batch and is tracked in `08 §3`.

**NFR-15. Deterministic seed control.** The Phase-3 evaluation harness and the fine-tune pilot set `torch.manual_seed`, `torch.cuda.manual_seed_all`, `numpy.random.seed`, Python `random.seed`, and `PYTHONHASHSEED` before any model load. Per-seed runs are reproducible. `[Implemented]`.
Source: `_set_all_seeds` helper in both harness modules.

### 3.4 System Features (grouped view)

- **Analyse-and-forecast.** FR-02, FR-04, FR-05, FR-07, FR-08, FR-10, FR-13.
- **Real-train async.** FR-11, FR-12, IF-UI-4.
- **Overlay and error review.** FR-06, FR-14.
- **Data pipeline and benchmarking.** FR-01, FR-15, FR-16, FR-17, FR-18, FR-19, FR-20, FR-27, FR-32, FR-34.
- **Explainability and extensibility.** FR-23, FR-24, FR-31, IF-UI-5.
- **Model expansion.** FR-30, FR-33, FR-35, FR-36.
- **Corpus expansion.** FR-25 (pseudo-labelling), FR-26 (LLM zero-shot baseline on the same surface), plus Fed-adjacent source ingestion and the optional Financial-PhraseBank-style domain pretraining tracked under `06 §2`.
- **Research extensions.** FR-28, FR-29.

---

## 4. Verification

Per-requirement verification plan. Detailed protocol in `08_Test_and_Verification_Plan.md`.

| Requirement | Method | Evidence |
|---|---|---|
| FR-01 | Manual run of the scraper against a fixed snapshot; count of statements and minutes matches public calendar. | Scraper log. |
| FR-02 | Unit test with canned hawkish and dovish fixtures; chunk-aggregation path covered. | `tests/unit/test_main_api.py` (mocked). `[Planned]` add fixture for long text. |
| FR-03 | Fault-injection unit test where the primary model raises; verify fallback loads. | `[Planned]`. |
| FR-04, FR-05 | `tests/unit/test_market_data.py` covers happy path. | Present. |
| FR-06 | `tests/unit/test_main_api.py` with `include_realized=true`. | Present. |
| FR-07 | `tests/unit/test_forecaster.py::test_build_feature_vectors_derives_change_signals`. | Present. |
| FR-08 | `tests/unit/test_forecaster.py::test_forecast_quantitative_series_*` (`[Planned]` if missing explicit path). | Partial. |
| FR-09, FR-10, FR-11, FR-12 | `tests/unit/test_main_api.py` covers the three modes with mocks. Live smoke on GPU for `real_train` timing. | Present + manual. |
| FR-13 | Schema check against `ModelDiagnosticsResponse`. | `tests/e2e/test_api_e2e.py`. |
| FR-14 | Manual UI demo with a historical date. | Checklist in `08 §5`. |
| FR-15 through FR-20 | `tests/unit/test_prepare_training_data.py` + full batch run producing `metrics.json`. | Partial. Batch run pending. |
| FR-21, FR-22 | Smoke HTTP tests. | `tests/e2e/test_api_e2e.py`. |
| FR-23, FR-24 | Design doc + prototype PR; ablation vs. pure LSTM baseline on the reporting holdout. | `[Planned]`. |
| FR-25 | Audit 100 pseudo-labelled rows against a teacher-held manual label; precision ≥ 0.90. | `[Planned]`. |
| FR-26, FR-27 | Output `metrics.json` structurally identical to Phase-3 runner; report regenerable. | `[Planned]`. |
| FR-30 | Fine-tune pilot already runs for one encoder/fold/seed; Phase 4 extends to all. | `phase3_finetune_pilot.py` artefacts under `data/artifacts/phase3/pilot_finetune_*`. |
| FR-32 | Unit check that `majority` and `random_class` rows appear in a Phase-3 batch output. | `[Planned]` unit test; present in recent batch artefacts. |
| FR-33 | Holdout evaluator emits the four metrics against the reporting fold. | `[Planned]`. |
| FR-34 | Set `HF_TOKEN` and run the Phase-3 harness with a gated checkpoint. | Manual smoke. |
| FR-35, FR-36 | Output `metrics.json` structurally identical to Phase-3 runner; compared on identical folds and seeds. | `[Planned]`. |
| NFR-01 … NFR-04 | Timed runs under the Phase-3 runner; p50/p95 already captured per run. | `phase3_training_execution.py`. |
| NFR-15 | Rerun the same seed twice; artefact hashes match. | Smoke; seeds written into every `metrics.json`. |
| NFR-05 | Network-off smoke test; expect HTTP 500 with clear message. | `[Planned]`. |
| NFR-06 | External reviewer runs `make dev-cpu` and the UI within two minutes. | Demo checklist. |
| NFR-09 | Inspect any published run_id directory for the required metadata files. | Manual review. |
| NFR-10 | Quality-check step's own log assertions. | `quality_validation.py`. |
| NFR-14 | Coverage reports from the reporting holdout. | `[Planned]`. |

---

## 5. Appendices

### Appendix A. Glossary extension

- **Close scale.** The fixed divisor (10 000) applied to `market_close` before feeding it to the LSTM. Chosen to keep feature magnitudes below 1 for all in-scope tickers except `BTC-USD`, which remains within a stable ratio. `DEFAULT_CLOSE_SCALE` in `forecaster.py:22`.
- **Combined RMSE.** The scalar `sqrt((∑(Δclose² + Δvol²))/(2n))` reported by `_evaluate_model`. Used as the single training optimiser target (via SmoothL1) and as a tie-breaker in model selection.
- **Adaptive lookback.** Market history fetch extends the request window by `max(lookback_days, history_length * 2.2 + 20)` days to survive holidays and early-month gaps. `market_data.py:132-144`.

### Appendix B. Traceability matrix (FR ↔ source ↔ test)

| FR | Source file | Test (present or planned) |
|---|---|---|
| FR-01 | `backend/app/services/scraper.py` | `[Planned]` scraper-page snapshot test |
| FR-02 | `backend/app/services/sentiment.py` | `tests/unit/test_main_api.py` (mocked) |
| FR-03 | `backend/app/services/sentiment.py:29-60` | `[Planned]` fault-injection test |
| FR-04 | `backend/app/services/market_data.py:48-90` | `tests/unit/test_market_data.py` |
| FR-05 | `backend/app/services/market_data.py:93-144` | `tests/unit/test_market_data.py` |
| FR-06 | `backend/app/services/market_data.py:147-178` | `tests/unit/test_main_api.py` |
| FR-07 | `backend/app/services/forecaster.py:145-193, 385-429` | `tests/unit/test_forecaster.py` |
| FR-08 | `backend/app/services/forecaster.py:950-1054` | `tests/unit/test_forecaster.py` + `[Planned]` calibration test |
| FR-09 | `backend/app/main.py:211-231` | `tests/unit/test_main_api.py` |
| FR-10 | `backend/app/services/forecaster.py:950-974` | `tests/unit/test_main_api.py` |
| FR-11 | `backend/app/main.py:144-209` | `tests/unit/test_main_api.py` + manual |
| FR-12 | `backend/app/main.py:144-246` | `tests/unit/test_main_api.py` |
| FR-13 | `backend/app/services/forecaster.py:260-301` | `tests/e2e/test_api_e2e.py` |
| FR-14 | `frontend/pages/index.js:44-180` | Manual demo |
| FR-15 | `backend/app/data/source_ingestion.py` | `tests/unit/test_prepare_training_data.py` |
| FR-16 | `backend/app/data/label_normalization.py` | `tests/unit/test_prepare_training_data.py` |
| FR-17 | `backend/app/data/quality_validation.py` | `tests/unit/test_prepare_training_data.py` |
| FR-18 | `backend/app/data/training_package_builder.py` | `tests/unit/test_prepare_training_data.py` |
| FR-19 | `backend/app/data/baseline_spec_generator.py` | `[Planned]` |
| FR-20 | `backend/app/data/phase3_training_execution.py` | Live batch run under `make train-batch` |
| FR-21 | `backend/app/main.py:48-81` | `tests/e2e/test_api_e2e.py` |
| FR-22 | `backend/app/main.py:43-45` | `tests/e2e/test_api_e2e.py` |
| FR-23, FR-24 | `06_Deep_Learning_Roadmap.md §1` | Ablation test `[Planned]` |
| FR-25 | `06 §2` | Manual label audit `[Planned]` |
| FR-26 | `06 §3` | Runner parity test `[Planned]` |
| FR-27 | `fed-pulse/docs/benchmark-policy.md` | Report regen `[Planned]` |
| FR-28, FR-29 | `[Stretch]` | `[Stretch]` |
| FR-30 | `backend/app/data/phase3_finetune_pilot.py` | Pilot `metrics.json` + Phase-4 full batch |
| FR-31 | `06 §1` and `07_Data_Schema.md` | `[Planned]` |
| FR-32 | `backend/app/data/phase3_training_execution.py` (`SANITY_MODELS`) | Batch `summary.json` includes sanity rows |
| FR-33 | `08_Test_and_Verification_Plan.md §3.3` | `[Planned]` |
| FR-34 | `backend/app/data/phase3_training_execution.py` (`_hf_token`) + `phase3_finetune_pilot.py` | `.env.example` + manual smoke |
| FR-35, FR-36 | `06_Deep_Learning_Roadmap.md` (expanded in Phase 4/5) | `[Planned]` |
