# Data Schema

Target schema for Fed Pulse as a research platform and its current-state gap. Replaces the older `Veri şeması.md`. Every table carries one of three status flags:

- **[In use now]**: the project writes or reads this shape today.
- **[Partial]**: the shape is defined in code or contract but not fully exercised.
- **[Target]**: the table is specified for reproducibility and may or may not be backed by a real database for the project.

> **Status as of 2026-05-20 — supersession notes.** The eight-table outline below remains the target schema, but the live training-package shape on `dev` carries additional columns and per-fold artefacts that this document does not yet describe. Authoritative shapes:
>
> - `events.parquet` — per FOMC event row. Carries the 20-bar `prior_bars_json` window, the per-event rich-feature block (credibility 4-vec, MP-surprise 4-vec, multi-axis stance 6-vec, axis_stance), and the `forward_realized_vol_10d` + `direction_t1d` target columns. The rates-complex extension (#291) adds three strict-forward 5-day yield-change targets in raw basis points (`yield_2y_change_5d`, `yield_5y_change_5d`, `terminal_rate_change_5d`) and twelve strict-backward pre-meeting expectation columns (`pre_meeting_yield_{1y,2y,5y,10y}`, `pre_meeting_slope_{10y_2y,10y_3m}`, `pre_meeting_trailing_2y_yield_change_5d_bps`, `pre_meeting_implied_{next_move_bps,hike_prob,cut_prob,pause_prob}`, `pre_meeting_days_since_last_rate_change`). Every rates column is nullable so events.parquet builds without the FRED panel still validate.
> - `data/external/fred/rates_panel.parquet` (#291) — daily rows per business day with DGS1/2/5/10, T10Y2Y, T10Y3M, DFEDTARU, DFEDTARL. Strict-backward indexed by publication date; consumed by the event_dataset_builder to populate the rates-complex columns above. Build via `make build-rates-panel`.
> - `splits_train_val_test.parquet` — per-event split tag (`train` / `val` / `test` / `excluded_from_training`).
> - `fold_manifest_expanding_walk_forward.json` — `wf_fold_{1..4}` with explicit `train_end`, `val_start`, `val_end`, `test_start`, `test_end` boundaries. Optional per-fold `rates_quantile_edges` block (#317) maps each mounted rates head (`2y` / `5y` / `terminal`) to its train-fitted tertile cutoffs (`{lower, upper, n_train_rows}`); populated by the rates-heads sweep runner after each trial, left `null` at data-prep time. The inference path reads this dict back to label a live event with the same bucket cutoffs the model trained against.
> - `linguistic_features.parquet` — 15-dim per-text-hash slice (8 LDA topic shares + 6 hand-crafted densities + pivot_distance).
> - `mp_surprises.parquet` — `mp_surprise_level`, `mp_surprise_path_factor`, `fed_info_factor`, `mp_is_intermeeting` per `event_date`.
> - `data/raw/embeddings/<alias>_<rev>.parquet` — encoder-keyed pooled chunk embeddings; six aliases pinned (`finbert`, `finbert_fomc`, `finbert_fed_adjacent`, `finbert_fed_adjacent_xbank`, `bge_large_en_v15`, `nomic_embed_text_v15`, `voyage_finance_2`).
> - `data/raw/llm_features/<model>_<catalog_version>/<package_id>.parquet` — B1 LLM-extracted categorical features keyed on `(text_hash, model_id, catalog_version)`.
> - `data/raw/cross_asset/*.parquet` — daily VIX, USD index, 10Y yield, gold close levels.
> - `data/external/alphavantage/spx_intraday_fomc_days.parquet` (planned, issue #159) — ±30-min FOMC-day SPX backfill.
> - `data/artifacts/retrieval/<run_name>/` (#294) — historical-analog retrieval bundle. Holds `checkpoint/` (sentence-transformer save directory layered on the `finbert_fed_adjacent_xbank_dapt` MLM substrate), `index.parquet` (one row per past FOMC statement with `event_date`, `text_hash`, `axis_stance`, `subsequent_vol_regime`, `excerpt` — `subsequent_vol_regime` is a coarse `calm` / `normal` / `high` bucket pinned to the `VOL_REGIME_BUCKET_EDGES` constant in `app.retrieval.index`; the raw `forward_realized_vol_10d` target is deliberately NOT persisted so downstream consumers cannot leak the supervised label back into a model), `embeddings.npy` (float32 `(N, d)` matrix, row order matches the parquet), `manifest.json` (encoder alias + revision + source training-package id + row count + build timestamp + `train_end` walk-forward boundary), and `training_args.json` (full run provenance). Default `<run_name>` is `finbert_fed_adjacent_xbank_dapt_retrieval` so the runtime singleton at `app.services.analogs` resolves the bundle without configuration. Produced by `python -m app.retrieval.train` (use `--train-end YYYY-MM-DD` or `--fold-id wf_fold_<n>` to enforce the walk-forward cut at training time); consumed by `/analyze/analogs`, which accepts an optional `as_of_date` to apply the same strict-backward filter at query time.
> - `backend/models/forecaster_best.conformal.json` (#292 extension) — per-checkpoint conformal sidecar. Pre-#292 fields (`alpha`, `nominal_coverage`, `residual_quantile_close`, `residual_quantile_volatility`, `calibration_n`, `softmax_quantile`) round-trip unchanged. #292 adds two optional maps keyed on the rates-head short name (`2y` / `5y` / `terminal`): `rates_residual_quantiles` carries the (1 − alpha) absolute-residual quantile in **raw bps** the inference path applies symmetrically as `[y_hat − q, y_hat + q]`, and `rates_softmax_quantiles` carries the per-head APS threshold for the auxiliary 3-class classifier (easing / neutral / tightening). Both fields are omitted on legacy manifests; the loader treats missing keys as "no calibrated band available" and the API response surfaces `lower_bps` / `upper_bps` as `null` for the affected head. Per-fold bps standardiser (`{"mean": float, "std": float}` per head) lives on the checkpoint payload's `training_summary.rates_scalers` block so the inference path can invert the standardised regression output before rendering the bps point prediction.
> - `data/artifacts/trajectory/<run_name>/` (#296) — hawkish/dovish trajectory bundle. Holds `model.pt` (torch state dict + `TrajectoryConfig` for either the LSTM baseline or the Transformer arm — both share the same input contract: per-meeting encoder embedding from `finbert_fed_adjacent_xbank_dapt` concatenated with the #291 pre-meeting market block `[bias, pre_meeting_trailing_2y_yield_change_5d_bps, vix_close_z]` where the bias slot doubles as the "VIX present" indicator — `1.0` when `vix_close` is a finite reading, `0.0` when missing, so a sub-mean VIX is not collapsed into the no-data bin), `embedding_index.parquet` (one row per FOMC statement with `event_date`, `text_hash`, `axis_stance`, `embedding_2d_x`, `embedding_2d_y`, `pre_meeting_trailing_2y_yield_change_5d_bps`, `vix_close` — the persisted slice is FILTERED to `event_date < train_end` so the runtime path never projects from a meeting the model has not trained on, and the market columns carry the same numbers the trainer consumed so inference does not silently fall back to a no-signal block; the 2D coords are a PCA projection of the encoder embeddings fit on TRAIN-SLICE embeddings only, with the principal axes persisted as `pca_mean` / `pca_components` in the sibling npz for reproducibility), `embedding_index.npz` (float32 `(N, d)` raw embedding matrix plus per-feature `feature_mean` / `feature_std` standardisation stats fit on the TRAIN slice only — calibration and post-`train_end` holdout never contribute to the statistics — plus the `pca_mean` / `pca_components` train-fit axes), `manifest.json` (architecture + encoder alias + revision + `train_end` walk-forward boundary + `fold_id` + `history_length` + row count + stance class labels + build timestamp + full config dump + `model_parameter_count` so LSTM vs Transformer comparisons can be audited for capacity parity + `calibration_convention` = `tail_of_train_slice`), optional `metrics.json` (per-fold per-architecture macro-F1 + directional-accuracy with bootstrap CIs against a modal-class baseline, plus the `holdout_slice` tag indicating whether the numbers come from the canonical `post_train_end_to_test_end` slice or the `tail_of_train_fallback` used when no fold manifest is supplied), and optional `conformal.json` (APS softmax quantile fitted on the calibration slice — the temporal tail of the train slice, sized via `calibration_share`). Default `<run_name>` is `trajectory_lstm` or `trajectory_transformer`. Produced by `python -m app.trajectory.train --architecture {lstm,transformer}` with the same `--train-end` / `--fold-id` walk-forward knobs as the retrieval encoder (the fold's `test_end` bounds the walk-forward holdout when available); consumed by `/analyze/trajectory`, which mounts the bundle through `app.services.trajectory` (loads via `torch.load(weights_only=True)` so the env-overridable bundle path cannot be used as a pickle-execution vector) and applies a strict-backward `event_date < as_of_date` cut at query time so the panel never surfaces the meeting being projected itself; the response carries an optional `warning` field when `as_of_date` lies beyond `train_end` so the caller can flag the extrapolation.
> - `SOURCES.lock` files in each cache directory recording `sha256`, `retrieved_at_utc`, `corpus_rev`, `encoder_revision` per cached parquet.
>
> Provenance is recorded per row via the `provenance` column (`peer_reviewed`, `peer_reviewed_cross_bank`, `kaggle`, `scraped_fed`) and a paired `sample_weight` field; the cross-bank rows ride at `sample_weight=0.0` for FOMC-only supervised loss and are toggled in via `--cross-bank-supervision on` (ADR-0008).

Reference commit: `fed-pulse` @ `840b886`.

---

## 1. ER overview

```mermaid
erDiagram
    RAW_DOCUMENTS ||--o{ NLP_INFERENCE : "scored by"
    RAW_DOCUMENTS ||--o{ EVENT_ALIGNED_FEATURES : "anchors"
    MARKET_TIMESERIES ||--o{ EVENT_ALIGNED_FEATURES : "joined to"
    EVENT_ALIGNED_FEATURES ||--|{ FORECAST_TARGETS : "has targets for"
    TRAINING_PACKAGES ||--o{ EXPERIMENT_RUNS : "referenced by"
    MODEL_REGISTRY ||--o{ EXPERIMENT_RUNS : "used by"
    MODEL_REGISTRY ||--o{ ONLINE_PREDICTIONS : "served from"
    EXPERIMENT_RUNS ||--o{ ONLINE_PREDICTIONS : "influences"
    TRAINING_PACKAGES ||--|| DATASET_METADATA : "describes"

    RAW_DOCUMENTS {
        string doc_id PK
        string source
        string document_type
        string source_type
        text   text
        date   published_date
        date   meeting_date
        string raw_hash
        string license_scope
        string citation_ref
        datetime ingested_at_utc
    }
    NLP_INFERENCE {
        string inference_id PK
        string doc_id FK
        string model_name
        string model_version
        string label
        float  score
        json   class_probs
        string inference_mode
        datetime created_at_utc
    }
    MARKET_TIMESERIES {
        string symbol PK
        date   date PK
        float  open
        float  high
        float  low
        float  close
        float  volume
        float  return_1d
        float  volatility_5d
        string data_source
        datetime ingested_at_utc
    }
    EVENT_ALIGNED_FEATURES {
        string feature_row_id PK
        string doc_id FK
        string symbol
        date   event_date
        date   trading_date_used
        float  sentiment_score
        float  close_t
        float  volatility_t
        float  close_change_pct
        float  volatility_change
        float  elapsed_days
        string feature_version
        string dataset_split_tag
    }
    FORECAST_TARGETS {
        string target_id PK
        string feature_row_id FK
        string horizon
        float  target_close
        float  target_volatility
        float  target_cpi
        float  target_unemployment
    }
    TRAINING_PACKAGES {
        string training_package_id PK
        string dataset_version
        string feature_version
        string evaluation_protocol
        datetime generated_at_utc
    }
    MODEL_REGISTRY {
        string model_id PK
        string architecture
        string runtime_mode
        json   hyperparams
        string checkpoint_path
        string trained_on_dataset_version
    }
    EXPERIMENT_RUNS {
        string run_id PK
        string model_id FK
        string training_package_id FK
        string dataset_version
        string split_protocol
        int    seed
        json   metrics
        json   latency_stats
        datetime started_at_utc
    }
    ONLINE_PREDICTIONS {
        string request_id PK
        datetime timestamp_utc
        string symbol
        string horizon
        string model_id FK
        json   prediction_payload
        int    latency_ms
        string status
    }
    DATASET_METADATA {
        string training_package_id PK
        int    row_count
        json   label_distribution
        json   per_source_counts
        json   quality_report_refs
    }
```

---

## 2. Tables

### 2.1 `raw_documents`  **[Partial]**

Canonical FOMC passages (statements, minutes, press conferences transcripts). Current storage: `data/fomc_statements.json` and `data/fomc_minutes.json` from the scraper; `raw/phase2/source_registry.jsonl` after ingestion.

| Column | Type | Notes |
|---|---|---|
| `doc_id` | string | Primary key. Deterministic hash of `(source, source_record_id, text_hash)`. |
| `source` | string | One of `hf_fomc_communication`, `kaggle_fed_statements_minutes`, `scraped_fed`, `pseudo_scraped_fed`. |
| `document_type` | string | `Statement` / `Minutes` / `Speech`. |
| `text` | text | Cleaned Unicode; whitespace-normalised. |
| `published_date` | date | Publish date on the website. |
| `meeting_date` | date | Actual meeting date when distinct. |
| `raw_hash` | string | Hash of normalised text for dedup. |
| `license_scope` | string | `public` / `research_only` / `kaggle_tos`. |
| `citation_ref` | string | BibTeX key from `10_References_and_Citations.md`. |
| `ingested_at_utc` | datetime | Pipeline timestamp. |

Constraints: `(source, source_record_id)` unique. Empty `text` or missing `published_date` rejected at ingest.

### 2.2 `nlp_inference`  **[Partial]**

One row per (document × model × mode) scoring event. Today the Phase-3 runner writes per-run `metrics.json` files; it does not persist per-row inference rows. The online API returns but does not store its inference output. Promoting this to a file-based log is marked post-project stretch.

| Column | Type | Notes |
|---|---|---|
| `inference_id` | string | PK. UUID. |
| `doc_id` | string | FK → `raw_documents`. |
| `model_name` | string | e.g. `fomc-roberta`. |
| `model_version` | string | e.g. `mv_fomc_roberta_fast_v1.0.0`. |
| `label` | string | `hawkish` / `dovish` / `neutral`. |
| `score` | float | Confidence of predicted label. |
| `class_probs` | json | Full distribution. |
| `inference_mode` | string | `batch_eval` / `online`. |
| `created_at_utc` | datetime | |

### 2.3 `market_timeseries`  **[In use now]**

Live source is yfinance; there is no persistent table today, but the contract below captures what `market_data.py` returns.

| Column | Type | Notes |
|---|---|---|
| `symbol` | string | PK part 1. |
| `date` | date | PK part 2; trading day only. |
| `open` / `high` / `low` / `close` / `volume` | float / int | Adjusted. |
| `return_1d` | float | `pct_change()` of close. |
| `volatility_5d` | float | Rolling 5-day standard deviation of `return_1d`. |
| `data_source` | string | `yfinance`. |
| `ingested_at_utc` | datetime | |

Constraint: volatility requires `≥ 5` prior trading days; earlier rows store `null`.

### 2.4 `event_aligned_features`  **[Partial]**

The feature vector the forecaster consumes. Exists in memory as `FeatureVector`; not persisted. Would be persisted when the MODEL REGISTRY and EXPERIMENT RUNS tables are promoted to a database.

| Column | Type | Notes |
|---|---|---|
| `feature_row_id` | string | PK. Deterministic hash of `(doc_id, symbol, event_date)`. |
| `doc_id` | string | FK. |
| `symbol` | string | |
| `event_date` | date | Document date. |
| `trading_date_used` | date | Nearest trading day at or before `event_date`. |
| `sentiment_score` | float | |
| `close_t` | float | Raw close, pre-scaling. |
| `volatility_t` | float | |
| `close_change_pct` | float | Clipped `[-1, 1]`. |
| `volatility_change` | float | Clipped `[-1, 1]`. |
| `elapsed_days` | int | Zero when `trading_date_used = event_date`. |
| `feature_version` | string | `fv_sentiment_market_core_v1.0` today. |
| `dataset_split_tag` | string | `train` / `val` / `test` / `pseudo`. |

### 2.5 `forecast_targets`  **[Partial]**

Ground-truth labels for the forecaster at each horizon. Currently built on-the-fly during training window construction; persisted only inside checkpoints via `metrics`. `target_cpi` and `target_unemployment` are present to host the Phase-7 Phillips-curve heads; they stay `null` for the core project.

### 2.6 `training_packages`  **[In use now]**

Filesystem layout, not a database. Each package directory under `data/processed/<training_package_id>/` holds:

- `registry_normalized.parquet` and `registry_normalized.jsonl`.
- `splits_train_val_test.parquet`.
- `fold_manifest_expanding_walk_forward.json`.
- `dataset_metadata.json`.
- `quality_reports/`.

Naming pattern: `tp_<dataset_version>_<feature_version>_epv<n>_v<major>.<minor>` (see `_auto_training_package_id` in `pipeline_data_prep.py:38-40`).

### 2.7 `dataset_metadata`  **[Partial]**

Inside each training package as `dataset_metadata.json`. Required fields per `fed-pulse/docs/data-and-training-contracts.md`: `dataset_version`, `feature_version`, `evaluation_protocol`, `generated_at_utc`. Recommended fields: `row_count`, `label_distribution`, `per_source_counts`, quality-report references.

### 2.8 `model_registry`  **[Target]**

Model catalogue. Today lives in `MODEL_SPECS` inside `phase3_training_execution.py` for the NLP side and in `ModelConfig` inside `forecaster.py` for the LSTM side. Promoting to a table is post-project stretch (FR-29).

### 2.9 `experiment_runs`  **[Partial]**

Per-run record. Today materialised as `metrics.json` under `artifacts/phase3/execution_<timestamp>/run_<run_id>/` plus the per-run `pre-run-configuration.md` under `artifacts/experiments/`. Sufficient for the project; not yet in a relational store.

### 2.10 `online_predictions`  **[Target]**

Per-request log. Not implemented. A minimum MVP of this table would log `{request_id, timestamp_utc, symbol, horizon, model_id, latency_ms, status}` without payloads, so that the dashboard can show recent activity without exploding disk usage.

---

## 3. Filesystem layout of `fed-pulse/`

```
fed-pulse/
├── backend/
│   ├── app/
│   │   ├── data/                 # offline pipeline
│   │   ├── services/             # online services
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── models/               # (runtime-only, gitignored)
│   │       └── forecaster_best.pt
│   └── tests/                    # mirrored under /tests at repo root
├── data/
│   ├── raw/
│   │   ├── phase2/
│   │   │   └── source_registry.jsonl
│   │   ├── fomc_statements.json  # scraper output
│   │   └── fomc_minutes.json
│   ├── interim/
│   │   └── phase2/
│   │       ├── registry_labeled.jsonl
│   │       └── registry_quality_passed.jsonl
│   ├── processed/
│   │   └── <training_package_id>/
│   │       ├── registry_normalized.parquet
│   │       ├── registry_normalized.jsonl
│   │       ├── splits_train_val_test.parquet
│   │       ├── fold_manifest_expanding_walk_forward.json
│   │       ├── dataset_metadata.json
│   │       └── quality_reports/
│   └── artifacts/
│       └── phase3/
│           └── execution_<utc>/
│               ├── summary.json
│               └── run_<run_id>/
│                   └── metrics.json
├── artifacts/
│   ├── experiments/
│   │   └── run_<run_id>/
│   │       └── pre-run-configuration.md
│   ├── phase2/                   # legacy staging
│   └── data_prep/                # orchestrator logs
├── frontend/
│   └── pages/index.js
├── docs/                         # in-repo policy docs
├── tests/
├── Makefile
├── docker-compose.yml
└── README.md
```

## 3a. Hugging Face Hub mirror (issue #302)

The deployability lane mirrors every artefact the inference container needs onto the `yusufizzetmurat` namespace on HF Hub. Local paths under `data/processed/` and `/data/artifacts/` stay primary for the dev stack; the HF URIs below are the fallback path the production droplet pulls via `huggingface_hub.snapshot_download` and `hf_hub_download`. Pinned commit shas live in `backend/app/models/registry.yaml` under the `artefacts:` block.

| Artefact | HF URI | Type | License | Boot strategy |
|---|---|---|---|---|
| Canonical cross-bank DAPT encoder | `hf://yusufizzetmurat/finbert-fed-adjacent-xbank-dapt` | model | CC-BY-4.0 | eager |
| FinBERT-FOMC encoder | `hf://yusufizzetmurat/finbert-fomc` | model | CC-BY-4.0 | lazy |
| FinBERT-FedAdjacent encoder | `hf://yusufizzetmurat/finbert-fed-adjacent` | model | CC-BY-4.0 | lazy |
| FinBERT-FedAdjacent-xbank encoder | `hf://yusufizzetmurat/finbert-fed-adjacent-xbank` | model | CC-BY-4.0 | lazy |
| Canonical multi-head forecaster | `hf://yusufizzetmurat/fed-pulse-forecaster` | model | MIT | eager |
| Multi-target rates heads | `hf://yusufizzetmurat/fed-pulse-rates-heads` | model | MIT | eager |
| Retrieval bundle (index + embeddings) | `hf://yusufizzetmurat/fed-pulse-retrieval` | model | MIT | eager |
| Trajectory bundle (LSTM + manifest) | `hf://yusufizzetmurat/fed-pulse-trajectory` | model | MIT | eager |
| Canonical training package | `hf://datasets/yusufizzetmurat/fed-pulse-training-package` | dataset | MIT | lazy (pulled by `make reproduce-all`) |
| Per-encoder embedding caches | `hf://datasets/yusufizzetmurat/fed-pulse-embedding-caches` | dataset | MIT | lazy (per-file `hf_hub_download` on first use) |

The push procedure (one-time, operator-side) is documented in `scripts/push_artefacts_to_hub.py`. The resolver layer is `app.models.registry.{parse_hf_uri, resolve_hf_uri, resolve_repo}` plus `app.data.embedding_cache.ensure_local`.

## 4. Versioning rules

From `fed-pulse/docs/benchmark-policy.md`, extended with examples:

- **`dataset_version`.** Bumps when source records change or re-ingestion happens. Example: `ds_hf_kaggle_scraped_2026-03-24_v1.0`.
- **`feature_version`.** Bumps when the feature vector definition changes. Current: `fv_sentiment_market_core_v1.0`. Adding the text-embedding field will bump to `v2.0`.
- **`model_version`.** Bumps on architecture or checkpoint change. Examples: `mv_bert_base_uncased_fast_v1.0.0`, `mv_fomc_roberta_fast_v1.0.0`. The attention variant will introduce `mv_lstm_attn_decay_v1.0.0`.
- **`evaluation_protocol`.** Bumps on protocol change. Current: `evaluation_protocol_v1`.
- **`training_package_id`.** Composite: `tp_<dataset_version>_<feature_version>_ep<n>_v<major>.<minor>`.
- **`run_id`.** Composite: `run_<YYYYMMDD>_ep<n>_<model_version>_s<seed>`. Immutable once published.

## 5. Migration notes. What actually needs to exist before submission

Bare minimum for a rigorous project:

1. One committed `training_package_id` directory with all five required artefacts.
2. One committed `artifacts/phase3/execution_<utc>/` with 15 `metrics.json` files + `summary.json`.
3. One committed `artifacts/reports/<report_id>/` with the aggregated table.
4. Attention-variant `metrics.json` committed alongside the baselines.

Nice-to-have but not required for submission:

- Persistent `nlp_inference` and `online_predictions` logs.
- A real database for `experiment_runs`.
- A `model_registry` UI.
