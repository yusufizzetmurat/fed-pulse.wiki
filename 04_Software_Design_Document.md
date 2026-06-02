# Software Design Document: Fed Pulse

Design-level document. Pairs with `03_System_Architecture.md` (diagrams) and `02_Software_Requirements_Specification.md` (the "what"). Reference commit: `fed-pulse` @ `840b886` on `main`, 2026-04-18.

> **Status as of 2026-05-19 — supersession notes.** The original design below targets a continuous (close, vol) regression head. Substantial work has landed since the reference commit; the sections that follow remain the design rationale for the modules they name, but several design decisions have been *superseded* or *extended*. Read the bullets here first.
>
> - **Target swap.** PR #197 + ADR-0007 retired continuous (close, vol) regression at trading-day resolution and replaced it with a 3-class vol-regime classifier over `forward_realized_vol_10d`. Per-fold quantile cutoffs are fitted on the train slice and persisted on the checkpoint. Head dispatch lives on `ModelConfig.output_mode`; regression is the legacy default, classification is the v2 surface. Live write-up: `06_Deep_Learning_Roadmap.md` §6.3.
> - **Rich-feature block.** The 6-feature per-bar input expanded to 77 dimensions across credibility (4), linguistic (15), MP-surprise (4), multi-axis stance (6), realised-vol horizons (2), cross-asset (4), and LLM-features (35 one-hot + 1 missing flag). Per-family ablation flags zero individual slices without changing model input shape. See `RICH_*_SLICE` constants in `backend/app/models/config.py`.
> - **Architectures.** `forecaster.py` was decomposed across `backend/app/models/{lstm,attention,tcn,transformer,dlinear,informer,tft}.py` (Phase 7.1). The factory at `backend/app/models/factory.py` builds any of `{lstm, lstm_attn, gru, tcn, transformer, dlinear, informer, tft}` from a single `ModelConfig`. `lstm_attn` is the post-Phase-A headline at pooled macro-F1 = 0.428.
> - **Text-embedding adapter.** A `768 → text_adapter_dim` adapter replaces the original `768 → 8` projection (PR #69). Six encoder aliases supply pooled prior-4 text embeddings; cross-bank auxiliary-supervised variant `finbert_fed_adjacent_xbank` added by Phase C (PR #231, ADR-0008).
> - **Evaluation surface.** `EvaluationMetrics` gained `classification_breakdown` (confusion matrix + per-class precision/recall/F1 + one-vs-rest ROC/PR AUCs) and now records row-level `predictions` / `targets` / `class_scores` on the test partition. New aggregators: `regime_pooled_aggregator.py` (pooled-fold macro-F1 with block-bootstrap CI), `ensemble_aggregator.py` (mean-logit / mean-softmax / plurality-vote across architectures).
> - **LR schedule + sequence length.** `ModelConfig.lr_schedule` selects `plateau` (legacy, byte-identity regression locked) or `cosine_warmup` (`OneCycleLR`). `ModelConfig.sequence_length` is plumbed through the CLI for a future events.parquet rebuild past 20 prior bars.
> - **Determinism contract.** `tests/regression/test_forecaster_determinism.py` locks LSTM at ±1e-4 under `enable_deterministic_mode(seed)`. `cudnn.benchmark = False`, `use_deterministic_algorithms(True)`. Costs ~20-30% wall-clock for byte-identity reproducibility.
> - **Walk-forward folds.** Five expanding walk-forward folds with strict `train_end < val_start < test_start` ordering. Folds 1-4 have labelled test rows; fold 5 inherits the post-2022 labelled-corpus gap (R-14).

---

## 1. Introduction

Fed Pulse turns FOMC text into short-horizon forecasts of price and volatility. This document describes how each module works and why, and is the reference a new engineer reads after the SRS. Every section points at a code location and records the design choice behind the code, not just the code itself.

## 2. Architectural design

### 2.1 Overview

Three-tier layout: a single-page Next.js frontend, a FastAPI backend composed of thin services, and an offline data pipeline that produces versioned training packages. The backend and the pipeline share the `forecaster.py` module for feature-vector construction, but the online API never invokes the pipeline.

### 2.2 Key design choices and their rationale

- **LSTM over Transformer for the time-series head.** The labelled corpus is small (thousands of rows, not millions). An LSTM with a six-feature input, 64 hidden units and two layers trains quickly and overfits predictably on an RTX 4080. Transformers are kept as a `[Stretch]` comparison.
- **Single `fast` runtime mode (post-#265).** Earlier drafts of the project carried three modes (`fast`, `quick_train`, `real_train`) as experimental arms for runtime adaptation; PR #265 retired the async `/train-jobs` queue and moved encoder fine-tuning offline. `forecast_mode` survives only as a defaulted arg and a history-DB column for backwards compatibility. Cold start does a one-shot bootstrap guarded by an in-process lock plus a cross-process file lock; subsequent requests serve from the checkpoint.
- **Elapsed time as a feature, not a gate.** The MVP treats days since the document as an ordinary numeric input. Folding it into an exponential-decay coefficient on the text representation is a planned enhancement; see `06_Deep_Learning_Roadmap.md §1`.
- **Separate offline pipeline.** Online reproducibility does not depend on ingestion being fast. The pipeline writes immutable training packages; the online service consumes a checkpoint and a small dataset cache.
- **Single data volume.** Both the backend and the frontend mount `./data` → `/data`. The frontend uses it to read document metadata for listing; the backend uses it to read training packages and scraped text.

### 2.3 Module boundaries

| Module | Knows about | Does not know about |
|---|---|---|
| `main.py` | Pydantic schemas, services | PyTorch internals, yfinance details |
| `services/sentiment.py` | Transformers pipeline | FastAPI, market data |
| `services/forecaster.py` | PyTorch, feature vectors | FastAPI, sentiment models |
| `services/market_data.py` | yfinance | FastAPI, PyTorch |
| `services/scraper.py` | Requests, BeautifulSoup, filesystem | Transformers, PyTorch |
| `data/*` | Filesystem, Transformers (for Phase-3 evaluation), datasets | FastAPI |

## 3. Services design

### 3.1 Sentiment service

**Responsibility.** Turn arbitrary-length FOMC text into a single `{label, score, raw}` triple.

**Model selection.** Primary checkpoint is `ZiweiChen/FinBERT-FOMC` (pinned since the Phase-3 rerun; FinBERT fine-tuned on FOMC minutes with Sentiment Focus relabelling). Fallback order defined in `_get_classifier`: primary → optional gated `gtfintechlab/FOMC-RoBERTa` when `HF_TOKEN` is set → `cardiffnlp/twitter-roberta-base-sentiment-latest` → `distilbert-base-uncased-finetuned-sst-2-english`, each attempted on GPU then CPU. First successful pipeline is cached under a lock. Source: `backend/app/services/sentiment.py:29-60`.

**Chunking.** The classifier's tokenizer segments input into token ids without special tokens. If the input fits inside a 480-token window, a single chunk is emitted. Otherwise the text is windowed at 480 tokens with 400 stride (80-token overlap), each chunk decoded back to text and trimmed. Source: `sentiment.py:83-103`.

**Aggregation.** Each chunk receives a three-way (or two-way, for the fallback) score distribution. Distributions are summed by label, divided by the chunk count, and the argmax is returned as the prediction. Raw per-label means are returned alongside for UI display. Source: `sentiment.py:106-130`.

**Summing distributions, not voting on chunk argmaxes.** Averaging preserves calibration when a long passage contains one strongly hawkish paragraph among several neutral ones. Voting would over-weight the strongest chunk. Confidence interpretation downstream depends on the averaged value.

### 3.2 Forecaster service

**Responsibility.** Hold the `ForecasterModel`, the feature-vector construction, the training loop, and the multi-step inference. Source: `backend/app/services/forecaster.py`.

**Model (`ForecasterModel`).** Two-layer LSTM, `input_size=6`, `hidden_size=64`, `dropout=0.15`, `batch_first=True`. Head: `LayerNorm(64) → Linear(64→32) → GELU → Dropout(0.15) → Linear(32→2)`. Output channel 0 is close-change (unconstrained), channel 1 is volatility (softplus, kept non-negative). Defined at `forecaster.py:104-142`.

**Feature vector (`FeatureVector`).** Six components, produced by `as_list`:

1. `sentiment_score`: raw score from the sentiment service.
2. `market_close / DEFAULT_CLOSE_SCALE`: close divided by 10 000, keeping S&P and most tickers under 1.
3. `market_volatility`: 5-day rolling standard deviation of returns.
4. `close_change_pct`: day-over-day close change, clipped to `[-1, 1]`.
5. `volatility_change`: day-over-day volatility delta, clipped to `[-1, 1]`.
6. `elapsed_time / 30.0`: calendar days between the market row and the reference document date, normalised by 30.

Defined at `forecaster.py:145-193`. Built for a record list by `build_feature_vectors` at `forecaster.py:385-429`.

**Sequence construction.** Inference uses a sliding window of length 5 (`SEQUENCE_LENGTH`). If fewer than 5 rows exist, the first row is duplicated as padding until 5 rows exist. `build_last5_sequence` at `forecaster.py:432-441`.

**Training loop.** `train_model` builds windows from all available sequence groups (offline training data + in-request history), splits chronologically at 80/20 by default, uses `AdamW(lr=learning_rate, weight_decay=1e-4)` with `ReduceLROnPlateau(patience=3, factor=0.5)` and `SmoothL1Loss(beta=0.02)`. Early stopping on validation loss with configurable patience. Best weights are restored before saving the checkpoint. Source: `forecaster.py:675-820`.

**Runtime-mode adaptations.**

| Mode | Entry point | Epochs | Batch | LR | Patience | Persists? |
|---|---|---|---|---|---|---|
| `fast` cold start | `bootstrap_checkpoint` from `main.py` (seed=11 since #paper-critical) | 60 | 64 | 4e-4 | 8 | yes |
| `fast` warm | none (pure inference) | - | - | - | - | - |

`quick_train` and `real_train` were retired in PR #265; the asynchronous `/train-jobs` queue and its polling endpoint were removed along with them. `forecast_mode` survives as a defaulted arg and a history-DB column for back-compat only.

**Multi-step inference.** `forecast_quantitative_series` (`forecaster.py:950-1054`) predicts next-point close/volatility from the last 5-row window, then rolls the window forward by synthesising a new `FeatureVector` with the predicted close/volatility and the original sentiment score; repeats for `horizon_steps` (1, 3, 5, or 10). The sentiment score stays constant across the forecast window because the trigger is a single document with no follow-up signal. Planned refinement under FR-23 applies elapsed-decay to each synthesised step.

**Confidence bands.** 80% bands with `z = 1.2816`. Close band width is `max(pred_close, 1.0) * sample_std(returns) * z * √step_index`. Volatility band width is `max(sample_std(vol_changes), latest_vol * 0.08, 0.00015) * z * √step_index`. Source: `forecaster.py:869-906`. The minimum floor prevents degenerate zero-width bands when the history window is unusually flat.

**Checkpoint contract.** `.pt` file with `{model_state_dict, best_loss, metrics, model_config, training_summary, input_size, sequence_length, close_scale}`. Reloading preserves the `model_config` so that historical checkpoints trained with different `hidden_size` can still be consumed. Source: `forecaster.py:316-345`.

#### 3.2.1 Attention + elapsed-time decay (FR-23, FR-24, FR-31, Phase 4)

The forecaster carries two attention primitives, each toggled independently via constructor flags on `ForecasterModel`. Both primitives share the same shape — multiplicative `exp(-λ·|Δt|)` decay where `λ = softplus(raw_lambda)` is a learnable scalar — but operate on different inputs and timescales.

**Variant A — `TimeDecayAttention` (`forecaster.py::TimeDecayAttention`).** Sits at the head of `ForecasterModel.forward`. Reads `elapsed_time` from feature index 5 of the LSTM input (already normalised by `/30` upstream), multiplies the sentiment column (feature index 0) by `exp(-λ·|elapsed|)`, and leaves all other columns unchanged. Toggled by `use_time_decay` (default `True`). λ initialised at `DEFAULT_INITIAL_DECAY_RATE = 1.5` so that, given the normalised input range `[0, ~0.5]`, decay sits in `[0.5, 1.0]` — a regime where `dL/dλ` is non-negligible. Earlier `λ = 0.1` init left λ effectively non-trainable (ablation v1 showed Δλ ≈ 1e-4 over 40 epochs); the rescaled init lifted that to ~0.13 over 200 epochs and Variant A now beats baseline by 32% combined-RMSE.

**Variant B — `ChunkAttentionPooler` (`forecaster.py::ChunkAttentionPooler`).** A standalone `nn.Module` that performs scaled-dot-product attention over chunk embeddings retrieved from the chunk embedding store within the lookback window. Forward signature `(embeddings: [N, D] | [B, N, D], elapsed_days: [N] | [B, N], mask: [N] | [B, N] | None) → (pooled, weights, decay_coeffs)`. A learnable query token attends over the chunk-level keys; values are multiplicatively damped by `exp(-λ_chunk·|elapsed_days|)` *before* the weighted sum. The padding mask sets attention scores at masked positions to `-∞` and zeros their decay; fully-masked rows are NaN-guarded with `nan_to_num`.

Pooled output (dim 768 = FOMC-RoBERTa hidden size) is passed through `chunk_projection: nn.Linear(768, chunk_projection_dim, bias=True)` and broadcast across the 5-step LSTM input via `unsqueeze(1).expand(-1, seq_len, -1)`, then concatenated to the 6-dim feature vector along the last axis. The LSTM's `input_size` becomes `6 + chunk_projection_dim` (default 8). Toggled by `use_chunk_attention` (default `False`).

**Zero-init projection.** `chunk_projection.weight` and `bias` are zero-initialised, so Variant B starts as a no-op equivalent to baseline. The projection only departs from zero if the LSTM gradient through the chunk dimensions reduces loss; this avoids drowning the 6 base features in 8 dimensions of random-init noise on a small training set. The trade-off is a slow warm-up phase: on step 1 `dL/d(pooled) = projection^T · dL/d(z) = 0` so the pooler's `λ_chunk` and projections receive no gradient. The Phase-4 ablation showed this warm-up is too slow at 2,116 training tuples × 200 epochs; Phase 6 corpus expansion is the cleanest unblock.

**Forward signature.** `ForecasterModel.forward(x, chunks=None, elapsed_days=None, chunk_mask=None) -> (close, volatility)`. When `use_chunk_attention=True`, `chunks` and `elapsed_days` are required. `attention_diagnostics(...)` exposes the same `(weights, decay_coeffs)` tuple without running the rest of the LSTM, used by `get_model_artifact_metadata` to populate the `chunk_attention` field of the API response.

**Persistence layer.** `data/chunk_embedding_store.py` precomputes per-document CLS embeddings once per training package and writes a parquet keyed by `(doc_id, event_date, chunk_index, chunk_preview, embedding)`. `data/chunk_embedding_retrieval.py::build_lookback_tensors(store, anchor_date, lookback_days, max_chunks)` returns `(embeddings, elapsed_days, mask)` tensors padded to `max_chunks`, with chunks ordered by event_date and the most recent kept under the cap.

### 3.3 Market data service

**Responsibility.** Single source of truth for OHLC and rolling volatility. Source: `backend/app/services/market_data.py`.

**yfinance client.** `yfinance.Ticker(symbol).history(start, end, auto_adjust=True)`, robust to `MultiIndex` columns (`_close_series_from_frame:9-16`).

**Holiday fallback.** Any date-resolution request pulls `start = target - (lookback_days + extra_days)` and `end = target + 1`. The latest trading day at or before the target is selected. If the nearest trading day is more than `lookback_days` before target, a `RuntimeError` is raised. `fetch_market_snapshot:48-90`. This gives a predictable failure mode rather than silently skipping days.

**Rolling volatility.** `close.pct_change().rolling(5).std()`. Shared across `fetch_market_snapshot`, `fetch_market_sequence`, and `fetch_realized_forward` so the history window and the forward realised window are consistent.

**Adaptive lookback for long history.** `fetch_market_history` extends the window by `history_length * 2.2 + 20` days when the caller requests more than the default 45-day cushion, so a 252-day history survives holidays without re-querying. `market_data.py:132-144`.

**Forward trading dates.** `fetch_forward_trading_dates` returns the first `steps` post-target trading dates so forecast timestamps align with real calendar days, not synthetic `+1`, `+2` labels.

### 3.4 Scraper service

**Responsibility.** Discover FOMC statements and minutes and persist them as structured records. Source: `backend/app/services/scraper.py`.

**Discovery.** Walks the main `fomccalendars.htm` plus every linked `fomchistorical<year>.htm` archive page. Deduplicates URLs. `_calendar_pages:112-119`.

**Parsing.** Per document, uses BeautifulSoup selectors tuned for the Federal Reserve page layout. Title falls back to a canonical format `FOMC <type> <date>` if the on-page title is generic. Date is read from common selectors (`p.article__time`, `time`, `h5`, …) and inferred from the URL (`fomcminutesYYYYMMDD.htm`) as a fallback. Source: `scraper.py:47-109`.

**Output.** Two pairs of artefacts per run: `fomc_statements.json/.csv` and `fomc_minutes.json/.csv`. CSV is produced from the same payload for tooling that cannot consume JSON. Fields: `{date, meeting_type, title, url, source_page, document_type, text, scraped_at_utc}`.

**Stateless, idempotent.** Each call overwrites both artefacts. Versioning is done at the training-package layer, not at scraper output, so that re-running the scraper for a minor CSS update does not require a new package id.

### 3.5 Data pipeline

**Orchestrator.** `pipeline_data_prep.py` chains five steps:

1. `source_ingestion`. Reads `hf_fomc_communication`, `kaggle_fed_statements_minutes`, and the scraper's output into `raw/phase2/source_registry.jsonl`. `[Implemented]`.
2. `label_normalization`. Canonicalises labels into `{hawkish, dovish, neutral}` into `interim/phase2/registry_labeled.jsonl`. `[Implemented]`.
3. `quality_validation`. Text-hash dedup, near-duplicate filter (default 0.97), license scope propagation into `interim/phase2/registry_quality_passed.jsonl`. `[Implemented]`.
4. `training_package_builder`. Emits `registry_normalized.parquet`, `splits_train_val_test.parquet`, `fold_manifest_expanding_walk_forward.json`, `dataset_metadata.json`, `quality_reports/` under `processed/<training_package_id>/`. `[Implemented]`.
5. `baseline_spec_generator`. One `pre-run-configuration.md` per `(model, seed)` under `artifacts/experiments/`. `[Implemented]`.

Each step is a subprocess; the orchestrator persists a timestamped log under `artifacts/data_prep/`. Source: `pipeline_data_prep.py:63-165`.

**Phase-3 evaluation runner.** Separate entry point. `phase3_training_execution.py`:

- Loads `registry_normalized.jsonl` and `fold_manifest_expanding_walk_forward.json` from the training package.
- Builds fallback folds if the manifest is absent (`_fallback_folds`).
- For each (model, seed), loads the first successful pipeline from the model's candidate list, batches texts at 16 per call with `truncation=True, max_length=512`, records per-item latency.
- Computes macro-F1, weighted-F1, accuracy, per-class P/R/F1, RMSE/MAPE proxy on label indices `{hawkish=1, neutral=0, dovish=-1}`, p50/p95 latency.
- Writes per-run `metrics.json` under `artifacts/phase3/execution_<timestamp>/run_<id>/` and a top-level `summary.json`. Source: `phase3_training_execution.py:244-388`.

## 4. API design

### 4.1 `GET /health`

Returns `{"status": "ok"}`. No auth. Used for liveness probes. Source: `main.py:43-45`.

### 4.2 `GET /documents`

Returns a sorted list of statements and minutes read from `/data/fomc_statements.json` and `/data/fomc_minutes.json`. Empty response when the files are missing. Source: `main.py:48-81`.

### 4.3 `POST /analyze`

Request body (`AnalyzeRequest`):

```json
{
  "text": "Recent indicators suggest economic activity ...",
  "date": "2026-03-20",
  "symbol": "^GSPC",
  "horizon": "3d",
  "forecast_mode": "fast",
  "include_realized": false
}
```

Field rules (`schemas.py:4-13`):

- `text` non-empty.
- `date` strict `YYYY-MM-DD`.
- `symbol` default `^GSPC`. Any yfinance symbol is accepted; the frontend exposes 10 options.
- `horizon` ∈ `{"1d", "3d", "5d", "10d"}`; anything else coerces to `3d` silently at the forecaster.
- `forecast_mode` ∈ `{"fast", "quick_train", "real_train"}`; invalid values raise HTTP 422.
- `include_realized` returns a realized overlay when the date is historical.

Response when mode is `fast` or `quick_train` (`AnalyzeResponse`, `schemas.py:74-79`):

```json
{
  "sentiment": {"label": "HAWKISH", "score": 0.74, "raw": [{"label": "HAWKISH", "score": 0.74}, ...]},
  "prediction": {"close": 5123.45, "volatility": 0.0091, "horizon": "3d"},
  "market": {"symbol": "^GSPC", "requested_date": "2026-03-20", "date_used": "2026-03-20",
             "lookback_days": 7, "close": 5102.11, "volatility_5d": 0.0087},
  "model": {"checkpoint_path": "/app/backend/models/forecaster_best.pt",
            "checkpoint_exists": true, "checkpoint_loaded": true,
            "runtime_mode": "fast", "hidden_size": 64, "num_layers": 2,
            "dropout": 0.15, "head_hidden_size": 32, "close_scale": 10000.0,
            "sequence_length": 5, "best_loss": 0.00043, "combined_rmse": 0.0189,
            "adaptation_epochs_completed": null, "adaptation_best_epoch": null,
            "adaptation_loss": null, "adaptation_combined_rmse": null},
  "series": {"timestamps": ["2026-02-18", ..., "2026-03-20"],
             "history_close": [...], "history_volatility": [...],
             "forecast_timestamps": ["2026-03-21", "2026-03-24", "2026-03-25"],
             "forecast_close": [...], "forecast_close_lower": [...], "forecast_close_upper": [...],
             "forecast_volatility": [...], "forecast_volatility_lower": [...], "forecast_volatility_upper": [...],
             "forecast_confidence_level": 0.8,
             "realized_timestamps": null, "realized_close": null, "realized_volatility": null,
             "volatility_scale": {"suggested_ymin": 0.006, "suggested_ymax": 0.014}}
}
```

Response when mode is `real_train` (`TrainJobAcceptedResponse`):

```json
{"status": "queued", "job_id": "8f2e...-...", "message": "Real Train started with 252-day history. Poll /train-jobs/{job_id} for progress."}
```

Errors: HTTP 422 on schema or mode violation; HTTP 500 with `Analyze pipeline failed: <reason>` on unexpected failures.

### 4.4 `GET /train-jobs/{job_id}`

Response (`TrainJobStatusResponse`, `schemas.py:88-95`):

```json
{
  "job_id": "8f2e...-...",
  "status": "running",
  "error": null,
  "started_at": "2026-04-18T20:10:02.193871+00:00",
  "finished_at": null,
  "result": null
}
```

On `status: "succeeded"` the `result` field holds the full `AnalyzeResponse`. On `status: "failed"` the `error` field holds the exception message. HTTP 404 when the job id is unknown.

## 5. Frontend design

### 5.1 Layout

Single route: `/`. React functional component in `frontend/pages/index.js`. Axios for HTTP. Recharts for the dual line/area charts.

Visible sections from top to bottom:

- Input form (collapsible): text, date, symbol dropdown, mode radio, horizon radio, realized-overlay checkbox, submit button.
- Sentiment result card: label tag (Hawkish / Dovish / neutral), confidence percentage, raw-score breakdown.
- Prediction cards: predicted close, predicted volatility, spread vs. current spot.
- Error-metric badge grid (only when `include_realized=true` and the date is historical): close MAPE, close RMSE, volatility MAPE, volatility RMSE, each tinted by the `getErrorTone` rule (MAPE ≤ 2% low, ≤ 5% medium, else high).
- Model diagnostics panel: runtime mode, checkpoint path, hidden size, num layers, close scale, best loss, adaptation metrics if present.
- Dual ComposedChart. Close price and volatility. With history line, forecast line, 80% band area, realized overlay when available, and a reference line at the document date.
- Market context table: requested date, date used, lookback days, close, volatility_5d.

### 5.2 Data flow

- On submit: `axios.post(`${apiBaseUrl}/analyze`, payload)` where `apiBaseUrl` rewrites `backend` to `localhost` when running in a browser (`frontend/pages/index.js:114-120`).
- `fast` and `quick_train` responses render immediately.
- `real_train` responses trigger the polling loop: `axios.get(`${apiBaseUrl}/train-jobs/${job_id}`)` every 2 s with a 60-minute ceiling. The UI shows `queued → running → succeeded | failed` transitions.

### 5.3 Design choices

- **One page, no routing.** The project demo needs one URL. A navigation layer would add maintenance cost without value.
- **Recharts over custom D3.** Recharts covers every chart needed (line, area, reference line) with reasonable defaults; the research window is short.
- **Client-side polling, not WebSocket.** The async job model emits at most one completion event per request; polling is simpler and does not require a second protocol.
- **Timestamp normalisation.** The `normalizeTimestamp` helper strips any `+N` suffix so forecast and realized series align on a shared x-axis even when the forecast fallback uses synthetic labels.

## 6. Cross-cutting concerns

- **Logging.** Uvicorn logs for the API; Python `print` statements for the Phase-3 runner (captured by `make` output); per-step log file written by `pipeline_data_prep.py`. No structured logger yet. A `[Stretch]` item.
- **Error handling.** Value errors become HTTP 422; all other exceptions become HTTP 500 with the exception string. The real-train daemon thread stores the exception string on the job state instead of propagating it.
- **Model versioning.** Runtime: the `.pt` file name is stable; in-flight versioning uses the `model_config` embedded in the payload. Offline: `mv_<family>_<variant>_v<major>.<minor>.<patch>` naming in `MODEL_SPECS` (`phase3_training_execution.py:24-41`).
- **Config via environment.** `NEXT_PUBLIC_API_URL` for the frontend. Backend reads no environment variables today. A `[Stretch]` item for secrets once a hosted LLM is added.
- **Concurrency.** `_train_jobs_lock` guards the job dictionary. Classifier and model instances are guarded by their own `threading.Lock` for lazy load. The API is single-process; multi-worker deployment is not supported.

## 7. Planned extensions. Where they plug in

### 7.1 Attention layer with elapsed-time exponential decay (FR-23, FR-24)

- Insertion point: a new `services/text_encoder.py` that exposes `encode(text, document_date, target_dates) -> list[TextRepresentation]`. Each `TextRepresentation` is an embedding scaled by `α(Δt) = exp(-λ · Δt)` with `λ` either a fixed hyperparameter or a learnable scalar initialised at `1/30`.
- `forecaster.py` change: new `FeatureVector.text_embedding: list[float] | None` field; when non-null the LSTM input gains those dimensions. Gate by a `use_attention` flag so the pure-LSTM control stays available for ablation.
- UI: surface attention weights per chunk in `series.attention_weights` and render a heatmap in the dashboard.
- Ablation: run both branches on the reporting holdout and compare combined RMSE and directional accuracy.

### 7.2 Pseudo-labelling (FR-25)

- New module `backend/app/data/pseudo_labeling.py` reads scraped text from `raw/`, scores it with the current best teacher (decided by FR-27's winner rule), keeps rows with `score ≥ threshold` (default 0.85) and writes them into `raw/phase2/source_registry.jsonl` with `label_origin="pseudo"` and a `teacher_model_id` field.
- Contract: pseudo rows are excluded from the final reporting holdout (already required by `benchmark-policy.md`). Enforcement belongs in `training_package_builder`.

### 7.3 LLM zero-shot runner (FR-26)

- New module `backend/app/data/llm_zero_shot_execution.py` with the same CLI shape as `phase3_training_execution.py`. Reads the same registry and fold manifest. Calls a hosted LLM with a fixed prompt template (committed in `prompts/llm_zero_shot_hawkish_dovish.txt`) and parses the response into the canonical label set.
- Emits `metrics.json` structurally identical to the Phase-3 output so the downstream aggregator (FR-27) does not need a special case.
- The prompt template is treated as a `model_version` and bumps on any change.

### 7.4 Multi-model comparison report (FR-27)

- New module `backend/app/data/benchmark_report.py` walks `artifacts/phase3/` and `artifacts/llm_zero_shot/` (or wherever the LLM runner writes), groups by `model_version`, aggregates across seeds (mean ± std), and writes a single `report.md` + `report.json` under `artifacts/reports/`.
- Selection rule implemented verbatim from `benchmark-policy.md §NLP Baseline Selection`.

## 8. Open design questions

- Where does the elapsed decay apply. To the sentiment scalar, the full sentence embedding, or the attention values? The prototype will run both single-scalar and full-vector (closer to the proposal's original phrasing) and pick the one that wins on the reporting holdout.
- Should `real_train` also persist the training summary under `artifacts/experiments/`? Currently only the checkpoint is written; the summary lives only inside the job state. Persisting it would let the project cite real-train runs by id.
- Should the frontend support multi-symbol forecasts in one request? Out of scope for the project; tracked as `[Stretch]`.
