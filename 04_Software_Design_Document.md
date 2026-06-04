# Software Design Document: Fed Pulse

Design-level document. Pairs with `03_System_Architecture.md` (diagrams) and `02_Software_Requirements_Specification.md` (the "what"). This page is the reference an engineer reads after the SRS to understand how each module is shaped and why the design is what it is.

## 1. Introduction

Fed Pulse turns FOMC text into short-horizon forecasts of the U.S. equity-volatility regime and the realised-vol surface. The page is organised around module boundaries, then API contracts, then runtime behaviour. Every section points at a code location so a reader can ground the prose in the file under it.

## 2. Architectural design

### 2.1 Overview

Three tiers. A Next.js 14 frontend served on `:3000`. A FastAPI backend on `:8000` composed of thin services around a PyTorch checkpoint and a sentence-transformer encoder. An offline data pipeline that produces versioned training packages. The pipeline and the backend share feature-construction code (`backend/app/forecasting/`, `backend/app/features/`), but the online API never invokes pipeline entrypoints at request time.

### 2.2 Key design choices and their rationale

- **3-class vol-regime classifier as the headline target.** PR #197 + ADR-0007 retired the continuous (close, vol) regression head and replaced it with a 3-class classifier over `forward_realized_vol_10d`. Quantile cutoffs are fitted on each fold's train slice and persisted on the checkpoint so the per-fold serving payload reproduces training-time bin edges exactly. Head dispatch lives on `ModelConfig.output_mode`; regression remains importable for checkpoint back-compat but classification is the production surface.
- **Eight architectures behind one factory.** `backend/app/models/factory.py::build_forecaster` dispatches on `ModelConfig.architecture` over `{lstm, lstm_attn, gru, tcn, transformer, dlinear, informer, tft}` plus an Arm-B `flat_mlp` baseline. TFT is importable for checkpoint back-compat but excluded from the canonical sweep set per ADR-0020 (`CANONICAL_SWEEP_ARCHITECTURES`).
- **77-dim feature vector, ablation-flag-gated families.** The 6-feature MVP input expanded to 77 dimensions across credibility (4), MP-surprise (4), multi-axis stance (6), `axis_stance` scalar, realised-vol horizons, cross-asset close levels, linguistic features, and LLM-extracted categorical features. Per-family flags zero individual slices without changing model input shape so ablations stay byte-comparable. Slice constants are exported as `RICH_*_SLICE` from `backend/app/models/config.py`.
- **Inference-only online path.** A single `fast` runtime mode survives in the API. PR #265 retired the asynchronous `/train-jobs` queue along with the `quick_train` and `real_train` modes; encoder fine-tuning and forecaster sweeps moved offline behind the `make train-*` targets. Cold start of a missing checkpoint does a one-shot bootstrap guarded by an in-process lock plus a cross-process file lock; subsequent requests serve from the on-disk checkpoint.
- **Per-fold replay-mode pinned checkpoints.** When the request carries `as_of_date`, the pipeline runs as if today were that date: only the walk-forward fold whose `train_end` precedes the anchor is used for the forecaster and trajectory, and historical-analog retrieval is filtered to `event_date <= as_of_date`. The pinned per-fold checkpoint is loaded from the manifest in `backend/app/services/manifests/` so replay does not contaminate live mode.
- **Separate offline pipeline.** Online reproducibility does not depend on ingestion being fast. The pipeline writes immutable training packages with `dataset_version`, `feature_version`, `model_version`, `run_id`, `training_package_id`; the online service consumes a checkpoint plus a small dataset cache.
- **Shared `./data` mount.** Both backend and frontend mount `./data` → `/data`. The frontend reads document metadata for listing; the backend reads training packages, scraped text, and per-fold manifests.

### 2.3 Module boundaries

| Module | Knows about | Does not know about |
|---|---|---|
| `app/main.py` | Pydantic schemas, services | PyTorch internals, yfinance details |
| `services/sentiment.py` | Transformers pipeline | FastAPI, market data |
| `services/forecaster.py`, `forecaster_text_embedding.py` | PyTorch, feature vectors, replay anchor | FastAPI, sentiment models |
| `services/market_data.py` | yfinance, FRED client | FastAPI, PyTorch |
| `services/scraper*.py` | Requests, BeautifulSoup, filesystem | Transformers, PyTorch |
| `services/multi_axis_classifier.py` | Sentence-transformer encoder | yfinance, history DB |
| `services/credibility_loader.py`, `mp_surprise_service.py` | Pre-computed parquet artefacts | Transformers |
| `services/decision_forecast.py`, `rv_forecaster.py`, `har_tercile.py` | Checkpoints, conformal bands, ensemble logic | Scrapers, frontend |
| `services/replay.py` | Per-fold manifests, walk-forward folds | yfinance, sentiment pipeline |
| `services/xai_attribution.py` | Sentence/token attribution kernels | FastAPI |
| `app/forecasting/`, `app/features/`, `app/eval/`, `app/evaluation/` | Feature construction, metric kernels | FastAPI, frontend |

## 3. Services design

### 3.1 Sentiment service

**Responsibility.** Turn arbitrary-length FOMC text into a single `{label, score, raw}` triple, plus an optional energy-based out-of-distribution score.

**Model selection.** Primary checkpoint is `ZiweiChen/FinBERT-FOMC` (FinBERT fine-tuned on FOMC minutes with Sentiment Focus relabelling). Fallback order in `_get_classifier`: primary → optional gated `gtfintechlab/FOMC-RoBERTa` when `HF_TOKEN` is set → `cardiffnlp/twitter-roberta-base-sentiment-latest` → `distilbert-base-uncased-finetuned-sst-2-english`. Each is attempted on GPU then CPU. The first successful pipeline is cached under a `threading.Lock`. Source: `backend/app/services/sentiment.py`.

**Chunking.** The classifier's tokenizer segments input into token ids without special tokens. Inputs that fit a 480-token window go in as one chunk; longer inputs are windowed at 480 tokens with stride 400 (80-token overlap), each chunk decoded back to text and trimmed.

**Aggregation.** Each chunk yields a three-way (or two-way, for a fallback) score distribution. Distributions are summed by label, divided by chunk count, and the argmax is returned as the prediction. Averaging preserves calibration when one strongly hawkish paragraph appears among neutral ones; argmax voting would over-weight the strongest chunk.

**OOD score.** When a calibration manifest sits alongside the active checkpoint at `forecaster_best.ood.json`, the service computes `ood_energy = -T * logsumexp(logits / T)` averaged across chunks per the manifest's aggregation rule. `is_in_distribution` is `True` when `ood_energy <= ood_threshold`. The Liu et al. (2020) energy score is reported on the response so the frontend can render a degradation banner when the document falls outside the training distribution.

### 3.2 Forecaster service

**Responsibility.** Build feature vectors, dispatch to the architecture-specific module via the factory, run multi-step inference, and emit conformal bands. Source: `backend/app/services/forecaster.py` and `backend/app/services/forecaster_text_embedding.py`.

**Architectures.** Eight registered in `app.models.config.FORECASTER_ARCHITECTURES`: `lstm`, `lstm_attn`, `gru`, `tcn`, `transformer`, `dlinear`, `informer`, `tft`, plus the Arm-B `flat_mlp` head that strips the sequence wrap and feeds a flat `[pooled_market_window || pooled_text_adapter || rich]` MLP. All architectures share the input contract `(batch, seq_len, 77)` and an output contract that depends on `ModelConfig.output_mode` (regression vs. 3-class classification). `lstm_attn` is the post-Phase-A architecture-sweep headline; vol-regime classification carries 0.428 pooled macro-F1 on the canonical fold set as of 2026-06-04.

**Feature vector.** 77 dimensions across nine families, constructed by `backend/app/features/` and exposed through `RICH_*_SLICE` index constants in `backend/app/models/config.py`. Per-family ablation flags zero a slice in place rather than changing input shape, so the same checkpoint can be evaluated with and without a family without re-training. Sequence length is plumbed through `ModelConfig.sequence_length`; the default window is 20 prior bars on the events.parquet rebuild.

**Heads.** The classification head emits 3-class softmax over the vol-regime bins. The dual-head regression sibling (#304) emits a continuous `log_rv_point` with a 90% conformal interval when the active checkpoint mounts that head. The multi-axis classifier (`services/multi_axis_classifier.py`) emits a 6-axis stance distribution on a separate text-only path. Rates-reaction heads (#292) emit 2y / 5y / terminal bps points with conformal intervals and an optional directional bucket / APS prediction set when `--rates-classification-heads` was on at training time.

**Per-fold replay.** `services/replay.py` resolves an `as_of_date` to a walk-forward fold whose `train_end` precedes the anchor, loads the pinned checkpoint from `backend/app/services/manifests/`, and substitutes it for the live checkpoint on the request. The walk-forward set is five expanding folds with strict `train_end < val_start < test_start` ordering; folds 1-4 carry labelled test rows, fold 5 inherits the post-2022 labelled-corpus gap.

**Conformal bands.** RV forecasts come from a QLIKE-DLq ensemble in `services/rv_forecaster.py`; multi-asset support landed in PR #660. The per-horizon (1, 5, 22 trading days) interval is calibrated against the validation slice of the active fold. The HAR-tercile baseline in `services/har_tercile.py` runs alongside as a no-text reference and is currently ahead of the text+market fusion at every horizon; both surfaces are kept so the comparison is visible in the response.

**Determinism contract.** `tests/regression/test_forecaster_determinism.py` locks LSTM at ±1e-4 under `enable_deterministic_mode(seed)`. `cudnn.benchmark = False`, `torch.use_deterministic_algorithms(True)`. The contract costs ~20-30% wall-clock for byte-identity reproducibility on a fixed seed.

**Checkpoint contract.** `.pt` file at `backend/models/forecaster_best.pt` with `{model_state_dict, best_loss, metrics, model_config, training_summary, input_size, sequence_length, close_scale, output_mode, fold_id, bin_edges}`. Reloading preserves the embedded `model_config` so checkpoints trained with a different `hidden_size`, head, or fold can still be consumed.

### 3.3 Market data service

**Responsibility.** Single source of truth for OHLC, rolling volatility, and FRED rate series. Source: `backend/app/services/market_data.py` and `services/fred_client.py`.

**yfinance client.** `yfinance.Ticker(symbol).history(start, end, auto_adjust=True)`, with `MultiIndex` column flattening at `_close_series_from_frame`.

**Holiday fallback.** Any date-resolution request pulls `start = target - (lookback_days + extra_days)` and `end = target + 1`. The latest trading day at or before the target is selected. If the nearest trading day is more than `lookback_days` before target, a `RuntimeError` is raised so the caller fails fast.

**Rolling volatility.** `close.pct_change().rolling(5).std()`. Shared across `fetch_market_snapshot`, `fetch_market_sequence`, and `fetch_realized_forward` so the history window and the forward realised window are consistent.

**Adaptive lookback.** `fetch_market_history` extends the window by `history_length * 2.2 + 20` days when the caller requests more than the default 45-day cushion, so a 252-day request survives holidays without a second query.

**Forward trading dates.** `fetch_forward_trading_dates` returns the first `steps` post-target trading dates so forecast timestamps align with calendar days rather than synthetic `+1`, `+2` labels.

**Eager-pull drift fix.** PR #661 patched a drift in which a stale market snapshot leaked into the trajectory service when the request anchor crossed a trading-day boundary; the eager-pull path now reuses the same snapshot for both forecaster and trajectory.

**`market_implied_gap`.** PR #662 added a feature reading the spread between the policy-action-implied target range and the front-month fed-funds-futures consensus pulled by `services/futures_consensus.py`.

### 3.4 Scraper services

**Responsibility.** Discover and persist primary-source text from the Federal Reserve and adjacent central banks.

**Coverage.** `scraper.py` (statements, minutes) plus dedicated modules for beige book, press conferences, regional research, speeches, and testimonies. Each module owns its source-specific selector quirks but emits the same `{date, meeting_type, title, url, source_page, document_type, text, scraped_at_utc}` record shape.

**Discovery.** `_calendar_pages` walks the main `fomccalendars.htm` plus every linked `fomchistorical<year>.htm` archive page and deduplicates URLs.

**Output.** Two artefacts per source: a JSON archive and a CSV mirror. Versioning happens at the training-package layer, not at scraper output, so re-running a scraper to absorb a minor CSS update does not require a new package id.

### 3.5 Decision, RV, and HAR-tercile services

`services/decision_forecast.py` exposes the next-FOMC decision card backed by the multi-task head: target-range probability bands plus the policy-action extractor (`services/policy_action_extractor.py`) running mechanical regex+keyword passes on the live statement text when one is present in the request.

`services/rv_forecaster.py` exposes the QLIKE-DLq multi-horizon RV ensemble, returning a banded point forecast at 1, 5, and 22 trading days alongside the last 60 days of realised history. `services/rv_backtest.py` and `services/har_tercile_backtest.py` carry the offline back-test surface that the `/research/backtest` endpoint dispatches to.

`services/har_tercile.py` exposes the HAR-tercile classification baseline (no text) used as a reference floor for the regime classifier.

### 3.6 Cross-bank, analogs, and XAI services

`services/cross_bank_snapshot.py` builds the cross-bank stance panel for the Cross-Bank page using the auxiliary-supervised `finbert_fed_adjacent_xbank` encoder (PR #231, ADR-0008). PR #663 added an inline stance bar so the panel renders without a full reload.

`services/analogs.py` retrieves nearest historical events for a query by stance-embedding cosine similarity, filtered to `event_date < as_of_date` when replay mode is active.

`services/xai_attribution.py` produces per-sentence and per-token attributions when `include_xai=true` is set on the request; the frontend's XAI panel reads `xai.sentences` and `xai.tokens` from the response.

`services/trajectory.py` produces the realised-vol trajectory shown on the workspace and on the analogs comparison card.

### 3.7 Data pipeline

**Capability-first entrypoints.** `app.data.pipeline_data_prep --all-sources` orchestrates the five steps below; each is also runnable on its own.

1. `source_ingestion`. Reads `hf_fomc_communication`, `kaggle_fed_statements_minutes`, and scraper outputs into `raw/source_registry.jsonl`. Every row carries `record_id`, `source`, `source_record_id`, `document_type`, `event_date`, `text`, `label_origin`, `license_scope`, `citation_ref`, `ingested_at_utc`, `text_hash`. Rows missing `event_date` or `text` are rejected; missing source IDs trigger a deterministic fallback.
2. `label_normalization`. Canonicalises labels into `{hawkish, dovish, neutral}`. Unmappable labels are excluded and logged.
3. `quality_validation`. Text-hash dedup, near-duplicate filter at threshold 0.97, license-scope propagation.
4. `training_package_builder`. Emits `registry_normalized.parquet`, `splits_train_val_test.parquet`, `fold_manifest_expanding_walk_forward.json`, `dataset_metadata.json`, `quality_reports/` under `processed/<training_package_id>/`.
5. `baseline_spec_generator`. One `pre-run-configuration.md` per `(model, seed)` under `artifacts/experiments/`.

Each step is a subprocess; the orchestrator writes a timestamped log under `artifacts/data_prep/`.

**Batch runners.** `nlp_baseline_batch` runs the NLP baseline batch (BERT, FinBERT, FOMC-RoBERTa) across the official seed set `{11, 29, 47, 71, 97}`. `finetune_pilot` and `finetune_batch` run the fine-tune pilot and full seed-set batch. `attention_ablation` runs the Variant A/B/C attention-decay ablation grid. All publish to `artifacts/experiments/<run_id>/` under the `run_<date>_<eval_protocol>_<model_version>_<seed>` naming pattern.

## 4. API design

The FastAPI surface carries 34 routes today. The sections below cover the contracts that the frontend consumes; the rest are documented in `/docs` (OpenAPI).

### 4.1 Health and listings

- `GET /health` → `{"status": "ok"}`. No auth. Liveness probe.
- `GET /symbols` → `SymbolListResponse`. Ticker dropdown source.
- `GET /settings/checkpoints` → `SettingsCheckpointsResponse`. Active checkpoint family + per-fold pinned manifest summary for the Settings page.
- `GET /documents`, `GET /documents/by-date` → statements + minutes index read from `/data/fomc_statements.json` and `/data/fomc_minutes.json`.
- `POST /documents/parse` → `DocumentParseResponse`. Server-side text extraction from a user-uploaded PDF / DOCX / TXT.

### 4.2 `POST /analyze`

Request body (`AnalyzeRequest`):

```json
{
  "text": "Recent indicators suggest economic activity ...",
  "date": "2026-03-20",
  "symbol": "^GSPC",
  "horizon": "3d",
  "include_realized": false,
  "include_xai": false,
  "mask_sentence_indices": [],
  "as_of_date": null
}
```

Field rules (`schemas.AnalyzeRequest`):

- `text` non-empty.
- `date` strict `YYYY-MM-DD`.
- `symbol` default `^GSPC`. Any yfinance symbol is accepted; the frontend exposes the curated list from `/symbols`.
- `horizon` is a label string (`1d`, `3d`, `5d`, `10d`). Unknown values coerce to `3d` at the forecaster boundary.
- `include_realized` adds a realised-overlay block when `date` is historical.
- `include_xai` triggers `services/xai_attribution.py` and populates the `xai` block.
- `mask_sentence_indices` is the counterfactual contract: 0-based sentence indices to drop before running the pipeline; sentences are split using the same tokenizer that produces `xai.sentences`.
- `as_of_date` is the replay-mode anchor. When set, the request runs as if today were that date and historical-analog retrieval is filtered to `event_date <= as_of_date`.

Response (`AnalyzeResponse`) groups the payload into independently-loadable blocks so the frontend can render incrementally:

- `sentiment` — label, raw scores, optional OOD energy.
- `prediction` — close, volatility, horizon.
- `market` — requested vs. used date, lookback, close, 5d volatility.
- `model` — diagnostics including `runtime_mode`, checkpoint path, `hidden_size`, `num_layers`, `close_scale`, `best_loss`, `encoder_key`, optional `chunk_attention` diagnostics.
- `series` — history + forecast timestamps, point series, 80% band lower/upper, optional realised overlay.
- `replay` + `realised_outcome` — populated only when `as_of_date` is set. Live mode responses stay byte-identical to the legacy shape.
- `xai`, `credibility`, `multi_axis`, `regime_classification`, `regime_regression`, `rates_reaction`, `policy_action` — optional analytic blocks; each is `None` when the active checkpoint does not mount the corresponding head.
- `regime_classification_status` — structured degradation surface mutually exclusive with `regime_classification`. Either the card lands, or this field carries the structured failure reason.

Errors: HTTP 422 on schema violation; HTTP 500 with `Analyze pipeline failed: <reason>` on unexpected failures.

### 4.3 History

- `GET /history` → `HistoryList` of stance, sentiment, predicted-close, predicted-volatility, and regime summary per persisted run.
- `GET /history/recent-stance-scores` → `StanceContextResponse`. Trailing `P(hawkish) - P(dovish)` mean+std for the rolling z-score tile.
- `GET /history/{run_id}` → `HistoryDetail` (full payload).
- `DELETE /history/{run_id}` → 204. Hard delete.
- `GET /history/{run_id}/realized`, `GET /history-realized` → realised-overlay batch.
- `GET /history/{run_id}/event-study` → per-event abnormal-return panel.

### 4.4 Forecast surfaces

- `GET /forecasts/next-fomc` → `NextFomcForecastResponse`. Decision card for the next FOMC meeting.
- `GET /forecast/realized-vol` → `RealizedVolForecastResponse`. Multi-horizon QLIKE-DLq forecast plus the last 60d realised history.
- `GET /forecast/regime/baselines` → `HarTercileBaselineResponse`. HAR-tercile baseline per horizon.

### 4.5 Analyze siblings

- `POST /analyze/market` → `MarketReactionPanel`. Rates-reaction cards, post-decision drift.
- `POST /analyze/analogs` → `AnalogsResponse`. Nearest historical events by stance similarity.
- `POST /analyze/trajectory` → `TrajectoryResponse`. Realised-vol trajectory for the workspace.

### 4.6 Cross-bank, calendar, research

- `GET /cross-bank/snapshot` → `CrossBankSnapshotResponse`. Eight central-bank stance bars.
- `GET /fomc/calendar` → `FomcCalendarResponse`. FOMC + adjacent-bank calendar feed.
- `GET /research/artifacts`, `GET /research/registry`, `POST /research/backtest` → research panel surfaces (`/research` Labs page).
- `GET /evaluation/coverage` → fold-level coverage gauge.

## 5. Frontend design

### 5.1 Pages

Eight first-class pages under `frontend/pages/`. Each is a Next.js page component with its own data-fetching layer and shadcn/ui primitives shared from `frontend/components/`.

- `index.tsx` — Workspace. Text upload, document picker, multi-axis cards, XAI panel, conformal-banded forecast chart.
- `decisions.tsx` — Next-FOMC decision card, target-range probability bands, mechanical `policy_action` extraction.
- `cross-bank.tsx` — Stance panel across eight central banks with an inline stance bar.
- `history/` — Persisted runs with rolling stance z-score and event-study overlays.
- `calendar.tsx` — FOMC + adjacent-bank calendar with replay-mode anchors.
- `performance.tsx` — Fold-level coverage and metric dashboard.
- `research.tsx` — Labs surface: artefact browser, registry, backtest runner.
- `settings.tsx` — Active checkpoint family, per-fold pinned manifest, OOD threshold.

### 5.2 Data flow

- Axios POSTs to `NEXT_PUBLIC_API_URL` (defaults to `http://localhost:8000`). The browser rewrite swaps `backend` for `localhost` so the same compose network names work inside and outside the container.
- The workspace renders each `AnalyzeResponse` block independently; missing blocks degrade gracefully to a hidden card rather than a layout shift.
- Replay-mode payloads carry the `replay` + `realised_outcome` blocks; the workspace's replay banner and reveal card are mounted only when those blocks are non-null.

### 5.3 Design choices

- **shadcn/ui + Tailwind.** Primitives are local under `frontend/components/`, not imported from a remote package, so per-page styling overrides do not bleed into other surfaces.
- **Per-block rendering.** Long-tail analytic blocks (XAI, multi-axis, rates) are independently mounted so a degraded inference does not block the chart.
- **Client-side replay.** The replay anchor is a URL query param on the workspace; the page reads it back so a shared link reproduces the same fold.
- **Timestamp normalisation.** A shared `normalizeTimestamp` helper strips any `+N` suffix so forecast and realised series align on a shared x-axis even when the forecast fallback uses synthetic labels.

## 6. Cross-cutting concerns

- **Structured logging.** `backend/app/logging.py` wires `structlog` with `bind_contextvars` for a per-request `run_id` and JSON output by default. `configure_logging` is idempotent so test fixtures can call it repeatedly.
- **Error handling.** `ValueError` → HTTP 422; everything else → HTTP 500 with the exception string. The classification card degrades to `regime_classification_status` rather than failing the whole request when the head cannot infer.
- **Model versioning.** Runtime: the `.pt` file name is stable; in-flight versioning uses the `model_config` embedded in the payload. Offline: `mv_<family>_<variant>_v<major>.<minor>.<patch>` naming in `MODEL_SPECS`. Per-fold pinned checkpoints live under `backend/app/services/manifests/` keyed by fold id.
- **Config via environment.** `NEXT_PUBLIC_API_URL` for the frontend. Backend reads `LOG_LEVEL`, `HF_TOKEN`, `FRED_API_KEY`, and per-service feature flags via `app/config.py::settings` (pydantic-settings). Secrets sit in `.env`; `.env.example` is checked in.
- **Concurrency.** Classifier and model instances are guarded by `threading.Lock` for lazy load. The API is single-process; multi-worker deployment is not supported because the bootstrap-train file lock relies on the same process group.
- **Tests.** ~1102 passing tests across unit, property, contract, and regression suites. Determinism, schema-contract, and per-fold replay coverage gates run on every PR.
- **Deployment.** Live at `https://fedpulse.yusufizzetmurat.com/`. Docker Compose stack with a CPU and a CUDA 12.1 GPU profile; both share the same `./data` mount.
