# Test and Verification Plan

Traces every requirement in `02_Software_Requirements_Specification.md` to a test and defines how the quantitative claims in the project are backed by evidence. Reference branch: `fed-pulse` @ `dev` as of 2026-06-04.

The headline evaluation surface is a 3-class vol-regime classifier on `forward_realized_vol_10d`, with per-fold quantile cutoffs fitted on the train slice. The metric is macro-F1 across 5 official seeds × 4 walk-forward folds, pooled with a block-bootstrap CI (`block_size=20`, `n_resamples=1000`, 95% coverage). The aggregator lives at `backend/app/evaluation/regime_pooled_aggregator.py`; the bootstrap kernel at `backend/app/evaluation/bootstrap.py::block_bootstrap_ci`.

The forecasting deliverable is an ensemble QLIKE-DLq realised-volatility forecast across multiple assets, with a HAR-tercile classifier as the baseline that text+market fusion has so far failed to beat at every horizon. See `21_QLIKE_Beats_HAR_Production_Forecaster.md` for the verdict.

## 1. Current test inventory

The suite at the `dev` tip is **~1102 passing tests** under `tests/` plus a Vitest suite under `frontend/tests/`. Backend tests group as:

| Group | Location | What it asserts |
|---|---|---|
| Unit — services | `tests/unit/test_market_data.py`, `test_sentiment_service_retired.py`, `test_mp_surprise_service.py`, `test_credibility_inference_wired.py`, `test_multi_axis_classifier_service.py`, `test_llm_feature_extractor.py`, `test_fomc_calendar.py`, `test_fred_client.py`, `test_gemini_client.py`, `test_langsmith_client.py` | Per-service contracts: yfinance fallback, MP-surprise pull, credibility inference, multi-axis stance classifier, LLM feature extractor, FOMC calendar, FRED and Gemini clients. |
| Unit — forecaster | `test_forecaster.py`, `test_forecaster_factory.py`, `test_forecaster_credibility_features.py`, `test_forecaster_shuffled_control.py`, `test_lstm_models.py`, `test_lstm_attn_and_dlinear.py`, `test_informer.py`, `test_tft.py`, `test_tft_excluded_from_canonical_sweep.py`, `test_multimodal_forecaster.py`, `test_rv_forecaster.py`, `test_volume_forecaster.py`, `test_trajectory_model.py` | 8 architectures registered in `app.models.factory` (`lstm`, `lstm_attn`, `gru`, `tcn`, `transformer`, `dlinear`, `informer`, `tft`) plus the `flat_mlp` text-path comparator. TFT is registered for back-compat but excluded from the canonical sweep per ADR 0020. |
| Unit — features | `test_feature_vector_as_rich_list.py`, `test_credibility_features.py`, `test_mp_surprise.py`, `test_macro_regime_features.py`, `test_macro_state.py`, `test_pre_meeting_features.py`, `test_press_conf_features.py`, `test_intraday_features.py`, `test_vix_term_structure.py`, `test_linguistic_features.py`, `test_lm_features.py`, `test_loughran_mcdonald_loader.py`, `test_sep_features.py`, `test_statement_delta.py`, `test_per_asset_vol_columns.py` | 77-dim input vector composition: credibility 4-vec, MP-surprise 4-vec, multi-axis stance 6-vec, axis_stance, realised-vol horizons, cross-asset close levels, linguistic features, LLM-extracted categorical features. |
| Unit — training | `test_train_forecaster.py`, `test_train_text_multi_axis_classifier.py`, `test_training_loop_helpers.py`, `test_training_loaders_io_paths.py`, `test_training_package_loader.py`, `test_calibrate_regime_classifier.py`, `test_finetune_pilot.py`, `test_finetune_batch.py`, `test_continued_pretraining.py`, `test_encoder_lora.py` | Trainer entrypoints, package loaders, calibration, fine-tune pilots, encoder LoRA wiring. |
| Unit — evaluation | `test_regime_pooled_aggregator.py`, `test_regime_aggregator.py`, `test_bootstrap.py`, `test_ensemble_aggregator.py`, `test_bakeoff_aggregator.py`, `test_paired_comparisons.py`, `test_transfer_matrix.py`, `test_walk_forward_metrics.py`, `test_classification_breakdown.py`, `test_conformal.py`, `test_conformal_classification.py`, `test_calibration.py`, `test_calibration_temperature.py`, `test_har_tercile.py`, `test_har_tercile_backtest.py`, `test_garch_baseline.py`, `test_rv_backtest.py` | Block-bootstrap CI kernel, pooled aggregators, paired comparisons, HAR-tercile and GARCH baselines, conformal coverage. |
| Unit — API | `test_main_api.py`, `test_analyze_response_multi_axis_block.py`, `test_analyze_persists_history.py`, `test_research_endpoints.py`, `test_history_endpoints.py`, `test_settings_endpoint.py`, `test_forecasts_endpoint.py`, `test_trajectory_endpoint.py`, `test_rates_heads_endpoint.py`, `test_analogs_endpoint.py`, `test_error_middleware.py` | `/analyze` modes, multi-axis response block, history, research (Labs), rates heads, trajectory, analogs endpoints. |
| Unit — data | `test_prepare_training_data.py`, `test_build_training_package.py`, `test_event_dataset_builder.py`, `test_quality_checks.py`, `test_label_schemas.py`, `test_external_corpora_ingestion.py`, `test_dense_fomc_text.py`, `test_chunk_embedding_retrieval.py`, `test_embedding_cache.py`, `test_polygon_spx.py`, `test_alphavantage_spx.py`, plus the `test_scraper_*.py` family | Source ingestion, label normalisation, quality checks, package build, event-dataset builder, embedding cache + retrieval, market-data adapters, scrapers. |
| Property | `tests/properties/test_no_leakage.py`, `test_forward_parity.py`, `test_kwarg_superset.py`, `test_vol_regime_quantile_properties.py` | Hypothesis-based: no `forward_realized_vol_10d` / `direction_t1d` leakage into `as_rich_list`; prior-bar dates strictly before event date; cross-asset features bar-date-aligned; per-fold quantile cutoffs monotone and partition-preserving. |
| Regression | `tests/regression/test_forecaster_determinism.py`, `test_forecaster_canonical_determinism.py`, `test_forecaster_batched_parity.py`, `test_forecaster_sweep_back_compat.py`, `test_feature_provenance_as_of.py`, `test_reproducibility_reference.py`, `test_sealed_holdout_audit.py`, `test_text_path_ab_artefact_parity.py` | Bit-identical LSTM regression output at seed 11 within ±1e-4 across trainer refactors; canonical-determinism guard against silent numerical drift; batched-vs-sequential parity; reproducibility reference cell for `make reproduce-all` numerical-contract guard. |
| Contract | `tests/contract/test_openapi_snapshot.py`, `test_analyze_contract.py`, `test_schemathesis.py`, `test_perf_regression.py` | OpenAPI snapshot diff at `tests/snapshots/openapi.json`; `/analyze` response contract; Schemathesis fuzz against the live OpenAPI schema (every response must parse against the declared schema or be a clean 4xx); p50 latency regression locked to `tests/snapshots/perf_baseline.json` at a 20% budget. |
| Integration | `tests/integration/test_analyze_regression_canonical.py`, `test_analyze_regime_card_text_embedding_wired.py`, `test_retrieval_recall_at_k.py` | End-to-end `/analyze` pinned against the canonical regression cell; regime-card text-embedding wiring; retrieval recall@k. |
| E2E | `tests/e2e/test_api_e2e.py` | API surface smoke: `/health`, `/documents`, `/analyze`, `/train-jobs/{id}`, history, calendar, research. |

Frontend (`frontend/tests/`) runs under Vitest + React Testing Library and covers:

- Component-level tests for every analyse-page panel (multi-axis cards, credibility panel, XAI panel, semantic diff, market-reaction panel, RV/HAR accuracy panels, futures-consensus panel, historical-analog panel, sentence-strike, trajectory, event-study, monetary-policy-surprise chip, second-opinion regime, expected-volume, volatility-outlook, policy-action card).
- Library tests under `lib/` for analyse helpers, formatters, export (CSV / PDF / compare / run), watchlist, errors, performance helpers.
- Page-level tests for index/workspace, decisions, history, history-detail, performance, research (Labs), settings, calendar, compare, documents text viewer, error pages.
- Playwright specs under `frontend/tests/e2e/` for the workspace, command palette, compare flow, calendar, and sentence-strike interactions.

Coverage gate on the backend is `--cov-fail-under=65`. Coverage on the typed core (`app.config`, `app.determinism`, `app.schemas`, `app.data.sources`, `app.data.label_schemas`, `app.training`, `app.models`, `app.services`, `app.evaluation`, `app.eval`) is enforced separately by `mypy --strict`.

## 2. Headline evaluation surface

### 2.1 Vol-regime classification

The headline target is `forward_realized_vol_10d` discretised into 3 classes (`low / mid / high`) by per-fold quantile cutoffs fitted on the train slice. Per-fold cutoffs avoid the leakage that absolute thresholds introduced earlier (`tests/unit/test_absolute_regime_cutoffs.py` records the post-mortem). The headline metric is macro-F1, pooled across 5 official seeds × 4 walk-forward folds with `block_bootstrap_ci(block_size=20, n_resamples=1000, coverage=0.95)`.

`EvaluationMetrics.classification_breakdown` rides every classification-mode run with a confusion matrix, per-class precision/recall/F1, and one-vs-rest ROC/PR AUCs. The breakdown round-trips through checkpoint save/load (`tests/unit/test_classification_breakdown.py`, `test_checkpoint_rng_state.py`).

### 2.2 RV forecast

The production RV forecaster is a QLIKE-DLq ensemble across multiple assets, evaluated against a HAR-tercile baseline. HAR-tercile beats text+market fusion at every horizon under the current feature stack; the production-forecaster verdict is recorded in `21_QLIKE_Beats_HAR_Production_Forecaster.md`. The QLIKE-DLq pipeline and the HAR-tercile backtest each carry unit + regression tests (`test_rv_forecaster.py`, `test_har_tercile.py`, `test_har_tercile_backtest.py`, `test_rv_backtest.py`).

### 2.3 Feature-family ablation

The 7-tier feature-family table (`06_Models_and_Methods.md §6.3 + §6.6`) zeroes one feature family per tier and reports the pooled-CI macro-F1 column. Coverage tests:

- `tests/unit/test_run_family_zeroout_smoke.py` — every tier's zero-out path runs end-to-end.
- `tests/unit/test_derived_features_ablation.py`, `test_derived_features_toggle.py` — derived-text-feature toggle is honoured by the loader and the model.
- `tests/unit/test_class_weight_ablation.py` — class-weight ablation crosses the toggle correctly.
- `tests/unit/test_time_decay_ablation.py` — elapsed-time exponential decay variants A and B (FR-23).

### 2.4 Determinism + anti-leakage

`tests/regression/test_forecaster_determinism.py` locks bit-identical LSTM regression output at seed 11 within ±1e-4 across the trainer refactors. `tests/regression/test_forecaster_canonical_determinism.py` extends the lock to the canonical-sweep architectures. `tests/regression/test_forecaster_batched_parity.py` asserts that batched and sequential paths produce numerically identical outputs.

`tests/properties/test_no_leakage.py` uses Hypothesis to generate walk-forward folds and assert: `train_end < val_start < test_start`, no `forward_realized_vol_10d` or `direction_t1d` leakage into the rich-feature list, every prior-bar date strictly before the event date, cross-asset features bar-date-aligned. `test_forward_parity.py` and `test_vol_regime_quantile_properties.py` check forward-target parity and the monotonicity of per-fold quantile cutoffs.

### 2.5 OpenAPI snapshot diff

`tests/contract/test_openapi_snapshot.py` loads the live `app.openapi()` schema and diffs it against `tests/snapshots/openapi.json`. Any endpoint shape change without a regenerated snapshot fails the suite. Regenerate via `python -m tests.contract.regen_openapi_snapshot`. A volatile-field strip (`info.version`) keeps the diff stable across build numbers.

Adjacent contract guards: `test_analyze_contract.py` pins the `/analyze` response block shape; `test_schemathesis.py` fuzzes every endpoint in the live OpenAPI schema and rejects any 5xx that is not a documented client-side fault; `test_perf_regression.py` locks the p50 latency of warm-cache fast-mode `/analyze` to `tests/snapshots/perf_baseline.json` at a 20% budget.

### 2.6 Replay-mode pinned checkpoints + conformal bands

Per-fold replay-mode checkpoints are pinned alongside conformal bands; the replay path is covered by `tests/unit/test_replay_mode.py` and `test_loop_persists_conformal_manifest.py`. Conformal coverage on the reporting holdout sits within ±5 percentage points of nominal (`test_conformal.py`, `test_conformal_classification.py`, `test_conformal_multi_head.py`, `test_conformal_class_conditional.py`).

## 3. How CI gates

`/.github/workflows/ci.yml` runs on every PR and on push to `dev` and `main`. The pipeline:

| Job | Command | Purpose |
|---|---|---|
| `lint` | `ruff check backend` + `ruff format --check backend` | 10-family rule set (`E`, `F`, `W`, `I`, `B`, `C4`, `UP`, `C901`, `PLR0913`, `TID252`, `INP001`); format check. |
| `typecheck` | `mypy --strict --ignore-missing-imports --follow-imports=silent` on `app/config.py`, `app/determinism.py`, `app/schemas.py`, `app/data/sources`, `app/data/label_schemas.py`, `app/training`, `app/models`, `app/services`, `app/evaluation`, `app/eval` | Strict mypy on the typed core. |
| `pytest` | `pytest tests/unit tests/properties tests/contract tests/regression -q --maxfail=5 --cov=app --cov-report=term --cov-fail-under=65` | Unit + property + contract + regression with a 65% line-coverage floor on `app/`. |
| `frontend` | `npm ci`, `npm run type-check`, `npm test` (Vitest), `npm run build` | TypeScript type-check, Vitest, Next.js build. |
| `vuln-python` | `pip-audit --strict` on the backend lockfile | Dependency CVE scan. Specific advisories are pinned with `--ignore-vuln` and documented in the workflow. |
| `vuln-npm` | `npm audit --audit-level=critical --omit=dev` | Frontend dependency CVE scan. |

`/.github/workflows/reproduce-smoke.yml` runs on merge to `dev`. It is a 1-seed × 1-fold smoke variant of the canonical dual-head training and asserts the resulting macro-F1 stays within ±0.005 of the pinned reference at `tests/regression/reproducibility_reference.json` (cell `summary.dual.regime_f1_macro.mean`). Anchored on training package `tp_v3_macro_aug_2026_05_25_fwd_strict_sentiment_market_core_v1.1_epv1_v1.0`. CPU-only, 30-minute timeout, fails closed when `HF_TOKEN` is unavailable.

## 4. Evaluation protocol

### 4.1 Splits

Expanding walk-forward, with `train_end < val_start < test_start` and identical folds across model comparisons. Fold manifest: `fold_manifest_expanding_walk_forward.json` inside the training package. Property tests enforce chronological ordering on synthetic folds.

### 4.2 Seeds

Official set `{11, 29, 47, 71, 97}`. Report mean and standard deviation across all five. No seed substitution without a version bump per `docs/benchmark-policy.md`.

### 4.3 Metrics

- **Classification (headline).** Pooled macro-F1 across seeds × folds, with `block_bootstrap_ci(block_size=20, n_resamples=1000, coverage=0.95)`. Weighted-F1, accuracy, per-class precision / recall / F1, confusion matrix, one-vs-rest ROC/PR AUCs as breakdowns.
- **RV forecasting.** QLIKE, MSE, MAE, MAPE on log-RV. Coverage of conformal bands.
- **Direction.** Directional accuracy, hit-rate on sign of `forward_logreturn_5d`.
- **Runtime.** p50, p95 latency per `/analyze` call; adaptation wall-clock for quick-train and real-train; peak memory on the GPU profile.

### 4.4 Regime windows

Stratified facets in the reporting holdout, for models trained up to but not including each window's first date.

| Regime | Start | End | Notes |
|---|---|---|---|
| Calm market | 2015-07-01 | 2019-12-31 | Post-crisis recovery, low volatility. |
| COVID shock | 2020-02-15 | 2020-07-31 | Liquidity breakdown and emergency action. |
| Taper / hike cycle | 2022-01-01 | 2023-07-31 | Tightening cycle. |

If the reporting holdout does not contain a given window, the row is marked `n/a` in the results table.

### 4.5 Baselines

- **Majority-class sanity.** Always predicts the most frequent class in the training registry.
- **Random-class sanity.** Uniform over `{low, mid, high}` with the official seed set.
- **Zero-shot public encoders.** `bert-base-uncased`, `ProsusAI/finbert`, `ZiweiChen/FinBERT-FOMC` (FR-20).
- **Fine-tune pilots.** Same encoders fine-tuned on per-fold train splits (FR-30).
- **Embedding-model comparator.** MiniLM-L6 mean-pooled + linear-softmax head (FR-35).
- **LLM zero-shot.** Deterministic 3-class prompt at temperature 0 (FR-26).
- **Market-only forecaster.** LSTM with text features zeroed.
- **HAR-tercile classifier.** The current best baseline for vol-regime; text+market fusion has not beaten it.
- **Architecture sweep.** GRU, TCN, small Transformer, DLinear, Informer, LSTM-attn against the canonical LSTM (FR-36). TFT is excluded per ADR 0020.

## 5. Fault-injection tests

| Scenario | How to simulate | Expected behaviour |
|---|---|---|
| Primary sentiment model load failure | Monkey-patch `transformers.pipeline` to raise on the primary model id. | Fallback model loads; result still returned; `model.name` in response points to the fallback. |
| yfinance returns empty frame | Monkey-patch `_download_close_series_in_window` to return an empty DataFrame. | HTTP 500 with message matching `^No market data found for `. |
| Non-trading-day request within lookback | Use a weekend `target_date`. | Snapshot returns `date_used = Friday`, no error. |
| Non-trading-day request outside lookback | Force a lookback of 2 days on a Monday after a long holiday. | HTTP 500 with message matching `^Nearest trading day is \d+ days before`. |
| Real-train exception | Monkey-patch `bootstrap_checkpoint` to raise. | Job state reaches `failed`, `error` message captured, no HTTP 500 to the accepting call. |
| Invalid `forecast_mode` | POST with `"forecast_mode": "unknown"`. | HTTP 422 with `forecast_mode must be 'fast', 'quick_train', or 'real_train'`. |
| Schemathesis fuzz | Hypothesis-generated payloads against every endpoint in the live OpenAPI schema. | Each response parses against the declared schema, or returns a 4xx client error. A 5xx fails the suite unless documented for that endpoint. |

## 6. Manual UI smoke checklist

Run against the deployed instance at `https://fedpulse.yusufizzetmurat.com/` or a local `make dev-cpu` stack. The frontend ships 8 pages:

1. **Workspace** (`/`). Load with default text, today's date, `^GSPC`, `fast`, `3d`, realized overlay off. Verify multi-axis stance cards, XAI panel, regime headline, semantic-diff panel, market-reaction panel render.
2. **Decisions** (`/decisions`). Verify decision feed and inline stance bars.
3. **Cross-bank** (`/cross-bank`). Verify per-bank inline stance bar lights up for the cross-bank multi-axis flag.
4. **History** (`/history`). Verify persisted analyse runs render with multi-axis blocks and XAI attribution intact.
5. **Calendar** (`/calendar`). Verify FOMC calendar pulls upcoming + historical meetings.
6. **Performance** (`/performance`). Verify HAR-accuracy panel, RV-accuracy panel, conformal-band coverage chart.
7. **Research / Labs** (`/research`). Verify research-registry rows and the terminal tab.
8. **Settings** (`/settings`). Verify asset-selector list and design-system tokens.

Realized overlay, mode switch (`fast → quick_train → real_train`), symbol switch (`^GSPC → EURUSD=X → BTC-USD`), and horizon switch (`1d → 3d → 5d → 10d`) are exercised by the workspace Playwright spec under `frontend/tests/e2e/workspace.spec.ts`.

## 7. Traceability to the SRS

Every functional requirement in `02_Software_Requirements_Specification.md §3.2` maps to a test or a tracked gap. Status verdicts (`[Shipped]` / `[Not shipped]`) reflect the `dev` tip:

| FR | Test surface | Verdict |
|---|---|---|
| FR-01 FOMC scrape | `tests/unit/test_scraper_*.py` family | [Shipped] |
| FR-02 hawkish/dovish/neutral classifier | `test_multi_axis_classifier_service.py`, `test_text_multi_axis_classifier.py` | [Shipped] |
| FR-03 sentiment fallback chain | `test_main_api.py` fallback paths | [Shipped] |
| FR-04 market snapshot + holiday fallback | `test_market_snapshot.py`, `test_market_data.py` | [Shipped] |
| FR-05 market history window | `test_market_data.py` | [Shipped] |
| FR-06 realized forward series | `test_market_data.py`, `test_market_reaction_response_block.py` | [Shipped] |
| FR-07 per-day feature vectors | `test_feature_vector_as_rich_list.py` | [Shipped] |
| FR-08 multi-step LSTM forecast + bands | `test_forecaster.py`, `test_conformal.py` | [Shipped] |
| FR-09 cold-start bootstrap | `test_boot_eager_pull.py`, `test_cold_start_file_lock.py` | [Shipped] |
| FR-10 quick-train adaptation | `test_main_api.py::quick_train` | [Shipped] |
| FR-11 real-train async job | `test_main_api.py::real_train`, `test_eager_pull.py` | [Shipped] |
| FR-12 train-job lifecycle | `test_main_api.py::train_jobs` | [Shipped] |
| FR-13 model diagnostics | `test_main_api.py`, `test_inference_observability.py` | [Shipped] |
| FR-14 realized-vs-forecast error metrics | `frontend/tests/components/analyze/RvAccuracyPanel.test.tsx`, `HarAccuracyPanel.test.tsx` | [Shipped] |
| FR-15 three-source ingest | `test_ingest_sources.py`, `test_external_corpora_ingestion.py` | [Shipped] |
| FR-16 label normalisation | `test_normalize_labels_tdw_mapping.py`, `test_label_schemas.py` | [Shipped] |
| FR-17 quality + leakage checks | `test_quality_checks.py`, `tests/properties/test_no_leakage.py` | [Shipped] |
| FR-18 versioned training packages | `test_build_training_package.py`, `test_training_package_loader.py` | [Shipped] |
| FR-19 baseline run specs | `test_run_manifest.py` | [Shipped] |
| FR-20 NLP baselines on the official protocol | `test_fed_comms_encoders.py`, `test_fed_comms_train.py` | [Shipped] |
| FR-21 documents listing | `test_main_api.py::documents` | [Shipped] |
| FR-22 health endpoint | `tests/e2e/test_api_e2e.py::health` | [Shipped] |
| FR-23 elapsed-time decay variants | `test_time_decay_ablation.py` | [Shipped] |
| FR-24 chunk-attention pooler | `test_chunk_embedding_retrieval.py`, `test_text_encoder.py` | [Shipped] |
| FR-25 pseudo-labelled scraped text | `test_pseudo_labeling.py` | [Not shipped] (pivoted to real embeddings; see 2026-05-12 pivot note) |
| FR-26 LLM zero-shot baseline | `test_llm_zero_shot.py` | [Shipped] |
| FR-27 multi-model comparison report | `test_bakeoff_aggregator.py`, `test_paired_comparisons.py` | [Shipped] |
| FR-28 Phillips-curve auxiliary targets | — | [Not shipped] (Stretch) |
| FR-29 on-demand model registry persistence | `test_model_registry.py`, `test_hf_registry_resolver.py` | [Shipped] |
| FR-30 per-fold fine-tuning | `test_finetune_pilot.py`, `test_finetune_batch.py` | [Shipped] |
| FR-31 chunk-level transformer hidden states | `test_chunk_embedding_retrieval.py`, `test_embedding_cache.py` | [Shipped] |
| FR-32 sanity baselines | `test_per_fold_baselines.py`, `test_run_per_fold_class_baselines.py` | [Shipped] |
| FR-33 forecaster reporting-holdout evaluation | `test_sealed_holdout_audit.py`, `test_reporting_variants.py` | [Shipped] |
| FR-34 HF token authentication | `test_hf_registry_resolver.py` | [Shipped] |
| FR-35 embedding-model comparator | `test_embedding_comparator.py` | [Shipped] |
| FR-36 forecaster alternatives | `test_lstm_attn_and_dlinear.py`, `test_informer.py`, `test_tft.py`, `test_forecaster_factory.py` | [Shipped] |

NFR coverage: NFR-01..NFR-03 latency budgets are gated by `tests/contract/test_perf_regression.py`. NFR-10 data integrity is enforced by the leakage property tests. NFR-12 observability by `test_logging_json.py`, `test_audit_log.py`, `test_inference_observability.py`. NFR-14 calibration by the conformal test family. NFR-15 deterministic seed control by the regression-determinism tests.

## 8. Unresolved testing gaps

- Latency budget tests assert p50 only; p95 is recorded in `perf_baseline.json` for diagnostics but not gated, because CI-runner tail variance is too noisy without per-runner calibration.
- No adversarial-text test (e.g. inserting misleading quotations into source documents). Tracked as a stretch robustness check.
- Browser-driven UI tests cover the workspace, command palette, calendar, compare, and sentence-strike flows; the remaining pages rely on Vitest component tests rather than full Playwright traces.
