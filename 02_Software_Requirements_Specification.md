# Software Requirements Specification: Fed Pulse

Document version 2.0. Structure follows IEEE Std 29148-2018, which folds in the earlier IEEE 830-1998 outline. Reference code commit: `fed-pulse` @ `3872a6b` on `main`, 2026-06-04.

Status tags: `[Implemented]` is satisfied by code at the reference commit. `[Planned]` is on the active backlog. `[Out of scope]` was dropped after evaluation and is recorded here for the audit trail.

---

## 1. Introduction

### 1.1 Purpose

Specifies software requirements for Fed Pulse, a research system that ingests Federal Open Market Committee (FOMC) text, derives multi-axis stance with credibility, monetary-policy surprise, and market-state features, and produces a forward-vol regime classification with a realised-volatility forecast. Audience: the MSc project committee and future maintainers.

### 1.2 Scope

Fed Pulse is a web-based research tool. A researcher submits an FOMC statement, minutes passage, speech, or press-conference transcript along with a document date, target asset, and runtime mode. The system returns a six-axis stance label set (hawkish/dovish plus five secondary axes), credibility diagnostics, an MP-surprise decomposition, a forward 10-day realised-volatility regime classification with calibrated probabilities, a point realised-volatility forecast with conformal bands, and an XAI panel attributing the prediction to source features.

In scope: FOMC and Fed-adjacent text ingestion, stance and credibility extraction, market data ingestion, rich feature construction, multi-architecture forecaster bake-off, replay-mode pinned-checkpoint inference, conformal bands, dashboard UI with eight pages, reproducibility metadata, evaluation harness with block-bootstrap CIs.

Out of scope: real-time streaming inference, authenticated multi-user access, automated trading, macroeconomic theory as a primary contribution.

### 1.3 Definitions, Acronyms, Abbreviations

| Term | Definition |
|---|---|
| FOMC | Federal Open Market Committee. |
| Multi-axis stance | Six labels per event (overall hawkish/dovish/neutral, plus rate-path, balance-sheet, inflation-tone, growth-tone, financial-conditions axes). |
| Credibility 4-vec | Per-event credibility features: market_implied_gap, dot-plot dispersion, communication-consistency score, prior-meeting forecast error. |
| MP-surprise 4-vec | Monetary-policy surprise decomposition (path, target, term-premium, asymmetry) from intraday futures. |
| Vol-regime | Three-class label `{calm, normal, high}` on `forward_realized_vol_10d`. |
| Replay mode | Inference path that loads the per-fold checkpoint matching the event date so historical predictions reproduce the original test-time output. |
| Conformal bands | Split-conformal prediction bands fitted on each calibration fold and served alongside the realised-vol point forecast. |
| Run id | Immutable identifier of a single training or evaluation run; `run_YYYYMMDD_<protocol>_<model_version>_s<seed>`. |
| Walk-forward split | Expanding time-ordered split with `train_end < val_start < test_start`. |
| Macro-F1 | Unweighted mean of per-class F1. |
| Block-bootstrap CI | 95% interval via `block_bootstrap_ci(block_size=20, n_resamples=1000)` on pooled out-of-fold predictions. |
| QLIKE-DLq | Quasi-likelihood loss with diagonal log-quantile residual head used for the realised-vol point forecast. |
| HAR-tercile | Persistence baseline that buckets the HAR realised-vol prediction into the three vol-regime classes. |

### 1.4 References

- `fed-pulse/docs/architecture-overview.md`, `benchmark-policy.md`, `data-and-training-contracts.md`, `project-guide.md`.
- Shah et al., *Trillion Dollar Words*, ACL 2023.
- Araci, *FinBERT*, 2019.
- Vaswani et al., *Attention is All You Need*, NeurIPS 2017.
- Corsi, *A Simple Approximate Long-Memory Model of Realized Volatility*, JFE 2009.
- IEEE Std 29148-2018, *Systems and Software Engineering: Life Cycle Processes: Requirements Engineering*.

### 1.5 Document Overview

Section 2 covers the product in overall terms. Section 3 lists functional (`FR-*`) and non-functional (`NFR-*`) requirements with status tags. Section 4 lists verification methods. Appendices hold a glossary extension and a traceability matrix mapping every `FR` to a source file and a test.

---

## 2. Overall Description

### 2.1 Product Perspective

Fed Pulse is self-contained. It consumes public data from the Federal Reserve website, Yahoo Finance, FRED, Hugging Face Hub, and Kaggle, and produces analyses for a single researcher via a web dashboard. Live deployment runs at `https://fedpulse.yusufizzetmurat.com/`. No external systems depend on it.

```mermaid
flowchart LR
    user([Researcher])
    ui[Next.js Dashboard]
    api[FastAPI Service]
    stance[Stance + Multi-Axis Service]
    cred[Credibility Service]
    mp[MP-Surprise Service]
    forecaster[Forecaster Service]
    rv[QLIKE-DLq RV Service]
    har[HAR-tercile Baseline]
    market[Market Data Service]
    scraper[FOMC + Fed-adjacent Scrapers]
    data[(Local /data volume)]
    fed[(federalreserve.gov)]
    yahoo[(Yahoo Finance)]
    fred[(FRED)]
    hf[(Hugging Face Hub)]

    user --> ui --> api
    api --> stance
    api --> cred
    api --> mp
    api --> forecaster
    api --> rv
    api --> har
    api --> market
    scraper --> fed
    scraper --> data
    market --> yahoo
    market --> fred
    stance --> hf
    forecaster --> data
    rv --> data
    api --> data
```

### 2.2 Product Functions

Full list in §3.2.

- Score FOMC and Fed-adjacent text on six stance axes with calibrated probabilities.
- Compute the credibility 4-vec, MP-surprise 4-vec, and linguistic feature block per event.
- Fetch market history and realised-volatility series for a selectable asset.
- Build the 87-dim per-event rich feature vector that fuses text-derived and market-derived signals.
- Classify forward 10-day realised volatility into a three-class regime with calibrated probabilities and a confusion-matrix diagnostic.
- Produce a realised-vol point forecast under QLIKE-DLq with split-conformal bands.
- Serve a HAR-tercile baseline that beats the text+market fusion at every horizon on the canonical reporting holdout.
- Replay any historical event under the per-fold checkpoint that was active at that date.
- Display results, error overlays, and per-feature attribution on a dashboard with eight pages.
- Ingest, normalise, deduplicate, and version multi-source FOMC corpora into walk-forward training packages.

### 2.3 User Classes and Characteristics

| User class | Description | Technical skill |
|---|---|---|
| Researcher | Primary user. Runs experiments, inspects diagnostics, interprets the XAI panel. | Python, ML, time-series stats. |
| Reviewer | Reviews output during meetings; rarely operates the tool directly. | Reads charts and metric tables. |
| Demo viewer | Committee members or external visitors. | No technical prerequisite. |

### 2.4 Operating Environment

- Target host: single-workstation developer machine for training; container deployment for serving.
- Runtime: Docker Compose orchestrates the backend (FastAPI + PyTorch + Transformers) and frontend (Next.js on Node.js 20). GPU profile uses `nvidia` reservations.
- Reference training hardware: NVIDIA RTX 4080 (16 GB) and rented A100 sweeps on Hugging Face Jobs. CPU-only inference is supported for smoke tests.
- Browser: latest Chrome or Firefox.

### 2.5 Design and Implementation Constraints

- **Single-GPU budget.** From-scratch transformer pre-training is not feasible on the target hardware. Fine-tuning pre-trained checkpoints is the only allowed text pathway.
- **Public data only.** No paid data providers, no PII, no crawling of authenticated sources.
- **Reproducibility.** Every published run id stores `dataset_version`, `feature_version`, `model_version`, `training_package_id`, `evaluation_protocol`, and seed. Published run ids are immutable (`fed-pulse/docs/benchmark-policy.md`).
- **Determinism.** `torch.use_deterministic_algorithms(True)` and `cudnn.benchmark=False` cost ~20-30% wall-clock per training step.
- **Frameworks.** FastAPI, PyTorch, Transformers, yfinance, Next.js, Recharts. No framework migration within the project timeline.

### 2.6 User Documentation

Provided via `fed-pulse/README.md`, the `docs/` folder inside `fed-pulse/`, and this wiki. No separate end-user manual is required.

### 2.7 Assumptions and Dependencies

- Yahoo Finance and FRED remain reachable without authentication.
- Hugging Face Hub hosts the encoder checkpoints, the multi-axis labels dataset, and the per-fold trained forecaster artefacts.
- FOMC page structure under `federalreserve.gov/monetarypolicy/fomccalendars.htm` is stable for the life of the project.
- Python 3.11+ and Node 20+ on the host.

---

## 3. Specific Requirements

### 3.1 External Interface Requirements

#### 3.1.1 User Interface

- `IF-UI-1` Dashboard renders eight pages: workspace (`/`), decisions, cross-bank, history, calendar, performance, research (Labs), settings. `[Implemented]`
- `IF-UI-2` Workspace form: FOMC text (textarea or document picker), document date (ISO-date picker), asset selector (16 tickers including `^GSPC`, `^NDX`, `^DJI`, the cross-bank flagship indices, FX and commodities), forecast horizon (`1d`/`3d`/`5d`/`10d`), replay-mode toggle with as-of date picker, realised-overlay toggle. Runtime mode is `fast` (single forward pass on the warm checkpoint); `quick_train`/`real_train` were retired in PR #268. `[Implemented]`
- `IF-UI-3` Result layout: multi-axis stance card (six axes), credibility card with `market_implied_gap`, MP-surprise card, vol-regime card with three-class probabilities, RV point-forecast card with conformal bands, HAR-tercile baseline card, XAI attribution panel, history overlay charts. `[Implemented]`
- `IF-UI-4` Replay-mode toast surfaces a structured 422 reason (`fold_manifest_missing`, `no_fold_before_as_of`, etc.) when the per-fold artefact is not on the host. The path serves either a real prediction with a `replay` block carrying `fold_id` + `train_end` + `forecaster_checkpoint_rewound`, or a friendly toast. `[Implemented]`
- `IF-UI-5` Cross-bank page with an inline stance mix bar across central banks. Percentages snap to sum to 100. `[Implemented]` (PR #663)
- `IF-UI-6` FOMC calendar page with replay-mode entry points for historical events. `[Implemented]`
- `IF-UI-7` Performance page surfacing pooled-fold metrics with block-bootstrap CI bars per architecture. `[Implemented]`
- `IF-UI-8` Friendly replay-mode toast and asset-gate stubs on the workspace. `[Implemented]` (PR #659)

#### 3.1.2 Hardware Interface

- `IF-HW-1` Optional NVIDIA GPU via Docker `nvidia` runtime. CPU-only fallback supported. `[Implemented]`

#### 3.1.3 Software Interface

- `IF-SW-1` REST API exposes `GET /health`, `GET /documents`, `POST /analyze`, `GET /forecast/rv-backtest`, `GET /forecast/realized-vol`, `GET /forecast/regime/baselines`, `GET /forecast/abnormal-volume`, `GET /forecast/har-tercile-backtest`, plus cross-bank, calendar, credibility, history, retrieval, and analogs endpoints. `[Implemented]` (`backend/app/main.py`)
- `IF-SW-2` `POST /analyze` request: `text`, `date`, `symbol` (default `^GSPC`, also accepts `^NDX`, `^DJI`), `horizon` (default `3d`), `forecast_mode` (default `fast`), `include_realized` (default `false`). `[Implemented]`
- `IF-SW-3` `POST /analyze` response: stance block, credibility block, MP-surprise block, vol-regime block, RV point + conformal-band block, model-diagnostics block. `[Implemented]`
- `IF-SW-4` `GET /forecast/rv-backtest` returns per-symbol historical RV bands for `^GSPC`, `^NDX`, `^DJI`. `[Implemented]` (PR #660)
- `IF-SW-5` OpenAPI snapshot under `docs/openapi/` is regenerated on every endpoint signature change and tracked in CI. `[Implemented]`
- `IF-SW-6` CORS allows the configured frontend origins. `[Implemented]`

#### 3.1.4 Communication Interface

- `IF-COM-1` HTTPS to external data providers (`federalreserve.gov`, Yahoo Finance, FRED, Hugging Face Hub). HTTP for local client ↔ API. HTTPS for the deployed frontend. `[Implemented]`

### 3.2 Functional Requirements

Each requirement has: **ID**, **description**, **priority**, **status**, and **source** (code path).

---

**FR-01. Scrape FOMC statements and minutes.** Priority: must. Status: `[Implemented]`. Scrapes `federalreserve.gov/monetarypolicy/fomccalendars.htm` and archive pages, writing per-record `{date, meeting_type, title, url, source_page, document_type, text, scraped_at_utc}` to `/data/fomc_*.json|.csv`.
Source: `backend/app/services/scraper.py`.

**FR-02. Scrape Fed-adjacent corpora.** Priority: must. Status: `[Implemented]`. Companion scrapers for speeches, press conferences, testimonies, Beige Book, and regional research feed the multi-source ingestion pipeline.
Source: `backend/app/services/scraper_speeches.py`, `scraper_press_conferences.py`, `scraper_testimonies.py`, `scraper_beige_book.py`, `scraper_regional_research.py`.

**FR-03. Classify FOMC text on the overall hawkish/dovish/neutral axis.** Priority: must. Status: `[Implemented]`. Sliding-window encoder pass with 480-token chunks and 400 stride; pooled to a per-document label plus calibrated probability vector.
Source: `backend/app/services/text_encoder.py`, `backend/app/services/forecaster_text_embedding.py`.

**FR-04. Classify FOMC text on the five secondary stance axes.** Priority: must. Status: `[Implemented]`. The multi-axis classifier emits per-axis labels for rate-path, balance-sheet, inflation-tone, growth-tone, and financial-conditions axes alongside the overall axis from FR-03.
Source: `backend/app/services/multi_axis_classifier.py`, `backend/app/models/text_multi_axis_classifier.py`.

**FR-05. Fallback encoder chain on primary-checkpoint load failure.** Priority: must. Status: `[Implemented]`. Primary FOMC-tuned FinBERT; fallbacks include `finbert_fed_adjacent`, `finbert_fed_adjacent_xbank` (cross-bank DAPT), `bge-large-en-v1.5`, `nomic-embed-text-v1.5`, and a final SST-2 DistilBERT.
Source: `backend/app/services/text_encoder.py` (`_FALLBACK_CHAIN`).

**FR-06. Compute the credibility 4-vec per event.** Priority: must. Status: `[Implemented]`. Components: `market_implied_gap` (intraday futures vs. SEP), dot-plot dispersion, communication-consistency score, prior-meeting forecast error. Scaled to `[-1, 1]` before fusion.
Source: `backend/app/features/credibility.py`, `backend/app/services/credibility_loader.py`. PR #662 surfaces `market_implied_gap` on the credibility card when SEP + DGS5 caches are present.

**FR-07. Compute the MP-surprise 4-vec.** Priority: must. Status: `[Implemented]`. Path, target, term-premium, asymmetry components extracted from intraday futures around the event window.
Source: `backend/app/services/mp_surprise_service.py`, `backend/app/services/policy_action_extractor.py`.

**FR-08. Compute the linguistic feature block.** Priority: must. Status: `[Implemented]`. Token-, sentence-, and document-level features including uncertainty, modality, sentiment density, and length normalisations.
Source: `backend/app/features/linguistic.py`.

**FR-09. Fetch market snapshot with holiday fallback.** Priority: must. Status: `[Implemented]`. Returns `{symbol, requested_date, date_used, lookback_days, close, volatility_5d}` walking back up to 7 calendar days for non-trading dates.
Source: `backend/app/services/market_data.py`.

**FR-10. Fetch realised forward series for overlay.** Priority: should. Status: `[Implemented]`. Triggered when `include_realized=true` with a historical `target_date`; returns the forward `{date, close, volatility_5d}` series up to `horizon_steps`.
Source: `backend/app/services/market_data.py`.

**FR-11. Build the 87-dim rich feature vector.** Priority: must. Status: `[Implemented]`. Per-event vector composed of the credibility 4-vec, MP-surprise 4-vec, multi-axis stance 6-vec, axis_stance scalar, realised-vol horizons, cross-asset close levels, linguistic features, and the LLM-extracted categorical feature block with explicit missing-value flags.
Source: `backend/app/models/config.py` (`RICH_*_DIM` constants), `backend/app/training/loaders.py`.

**FR-12. Eight forecaster architectures registered behind one factory.** Priority: must. Status: `[Implemented]`. Supported: `lstm`, `lstm_attn`, `gru`, `tcn`, `transformer`, `dlinear`, `informer`, `tft`. `tft` is checkpoint-loadable but excluded from canonical sweeps via `DeprecationWarning`.
Source: `backend/app/models/factory.py`, `backend/app/models/{lstm,tcn,transformer,dlinear,informer,tft}.py`.

**FR-13. Classify forward 10-day realised vol into a three-class regime.** Priority: must. Status: `[Implemented]`. Headline target `forward_realized_vol_10d` bucketed into `{calm, normal, high}` under per-fold quantile cutoffs (q33, q67) fitted on the train slice. Cutoffs persist on the checkpoint. `absolute` mode supported as an alternative.
Source: `backend/app/services/regime_bucketing.py`, `backend/app/models/config.py` (`VOL_REGIME_LABEL_MODES`).

**FR-14. Realised-volatility point forecast under QLIKE-DLq.** Priority: must. Status: `[Implemented]`. Diagonal log-quantile residual head trained under quasi-likelihood loss; serves `^GSPC`, `^NDX`, `^DJI` with per-asset checkpoints.
Source: `backend/app/services/rv_forecaster.py`, `backend/app/services/rv_backtest.py`. PR #660 wires multi-asset coverage.

**FR-15. Conformal bands on the realised-vol point forecast.** Priority: must. Status: `[Implemented]`. Split-conformal prediction bands fitted on each calibration fold and returned alongside the point forecast.
Source: `backend/app/services/rv_forecaster.py` (conformal residual cache).

**FR-16. HAR-tercile persistence baseline.** Priority: must. Status: `[Implemented]`. HAR coefficients persist on the QLIKE-DLq production artifact. Soft regime probabilities derive from a normal centered on the HAR log-RV point estimate. Beats the text+market fusion at every horizon on the canonical reporting holdout.
Source: `backend/app/services/har_tercile.py`, `backend/app/services/har_tercile_backtest.py`.

**FR-17. Multi-architecture ensemble.** Priority: should. Status: `[Implemented]`. Mean-logit, mean-softmax, and plurality-vote ensembles over the eight architectures with macro-F1 selection on the validation fold.
Source: `backend/app/training/loop.py`, `backend/app/eval/`.

**FR-18. Replay-mode pinned-fold checkpoints.** Priority: must. Status: `[Implemented]`. For any historical event date, inference loads the per-fold checkpoint active at that date so the served prediction matches the original test-time output. Eager-pull overwrites stale checkpoints rather than preserving drift.
Source: `backend/app/services/replay.py`, `backend/app/training/checkpoint.py`. PR #657 wires the workspace to replay; PR #661 fixes the drift-preservation bug.

**FR-19. Fast-mode inference.** Priority: must. Status: `[Implemented]`. Single forward pass on a warm checkpoint; no in-request adaptation.
Source: `backend/app/services/forecaster.py`, `backend/app/main.py`.

**FR-20. Replay-mode pinned-checkpoint inference.** Priority: should. Status: `[Implemented]`. The workspace supports re-running `/analyze` as of a past date with the walk-forward fold whose `train_end` precedes that date; the forecaster swaps in the per-fold checkpoint and the analog retrieval filters to `event_date <= as_of_date`. PR #657 wired the path; PR #666 routed manifest resolution through `DATA_DIR` so the production container at `/data` resolves correctly.
Source: `backend/app/services/replay.py`, `backend/app/main.py`.

**FR-21. Retired — quick-train in-request adaptation.** Status: `[Retired in PR #268]`. The 18-epoch bounded adaptation path was removed; the only runtime mode that ships now is `fast`.

**FR-22. Retired — async real-train job + train-job lifecycle.** Status: `[Retired in PR #268]`. The 252-day adaptation thread and the `/train-jobs/{job_id}` polling endpoint were removed alongside `quick_train`. The arq worker that backed the queue was also removed.

**FR-23. Return model diagnostics with every forecast.** Priority: should. Status: `[Implemented]`. Diagnostics include checkpoint path, loaded flag, runtime mode, hidden size, num layers, dropout, sequence length, best loss, training metrics, and adaptation telemetry when present.
Source: `backend/app/services/forecaster.py`.

**FR-24. Realised-vs-forecast error overlay in the UI.** Priority: should. Status: `[Implemented]`. MAPE and RMSE for close and volatility, computed on aligned timestamps; tone-band classification by configured thresholds.
Source: `frontend/pages/index.tsx`.

**FR-25. XAI attribution panel.** Priority: must. Status: `[Implemented]`. Per-feature attribution surfaced on the workspace alongside the multi-axis card. Attributions come from the trained forecaster's input gradients on the rich feature block.
Source: `backend/app/services/research_artifacts.py`, `frontend/pages/index.tsx` (XAI section).

**FR-26. Ingest from approved sources.** Priority: must. Status: `[Implemented]`. Source set: `hf_fomc_communication`, `kaggle_fed_statements_minutes`, `scraped_fed`, `gtfintechlab/federal_reserve_system` (3k multi-axis + 30 cross-bank), `samchain/BIS_speeches_97_23_MLM`, `alea-institute/kl3m_federalreserve_gov`.
Source: `backend/app/data/source_ingestion.py`, `backend/app/data/pipeline_data_prep.py`.

**FR-27. Normalise labels to the canonical multi-axis schema.** Priority: must. Status: `[Implemented]`. Canonical set per axis. Unmappable labels excluded and logged.
Source: `backend/app/data/label_normalization.py`.

**FR-28. Enforce quality and leakage checks.** Priority: must. Status: `[Implemented]`. Exact-hash dedup, near-duplicate threshold (default 0.97), chronological-only splits, rejection of empty-text or missing-`event_date` rows. Anti-leakage property tests guard the feature builder.
Source: `backend/app/data/quality_validation.py`, `backend/app/data/quality_checks.py`.

**FR-29. Export versioned training packages.** Priority: must. Status: `[Implemented]`. Per-package artefacts: `registry_normalized.parquet`, `splits_train_val_test.parquet`, `fold_manifest_expanding_walk_forward.json`, `dataset_metadata.json`, `quality_reports/`.
Source: `backend/app/data/training_package_builder.py`.

**FR-30. Per-fold fine-tuning of the encoder bake-off.** Priority: must. Status: `[Implemented]`. Encoder ladder: `finbert`, `finbert_fomc`, `finbert_fed_adjacent`, `finbert_fed_adjacent_xbank`, `bge_large_en_v15`, `nomic_embed_text_v15`, `voyage_finance_2`. Fine-tuned per fold under the official walk-forward protocol with seeds `{11, 29, 47, 71, 97}`.
Source: `backend/app/data/phase3_finetune_batch.py`, `backend/app/data/embedding_comparator.py`.

**FR-31. LLM zero-shot baseline on the canonical surface.** Priority: should. Status: `[Implemented]`. Local instruct LLM with deterministic three-class prompt at temperature 0, parsed to `{hawkish|dovish|neutral}` and emitted in the aggregator-compatible `metrics.json` schema.
Source: `backend/app/data/llm_zero_shot_execution.py`.

**FR-32. LLM-as-features categorical block.** Priority: should. Status: `[Implemented]`. Ten literature-anchored categorical features extracted via a frontier instruction-following LLM at temperature 0 with the event date redacted. One-hot block plus missing flag on every event row.
Source: `backend/app/data/llm_feature_extraction.py` (B1 block), feature dims `RICH_LLM_FEATURE_DIM = 35`, `RICH_LLM_FEATURE_MISSING_DIM = 1`.

**FR-33. Majority-class and random-class sanity baselines.** Priority: must. Status: `[Implemented]`. Both sanity rows appear in every Phase-3 batch output alongside the model rows.
Source: `backend/app/data/phase3_training_execution.py` (`SANITY_MODELS`).

**FR-34. Block-bootstrap CI on pooled out-of-fold metrics.** Priority: must. Status: `[Implemented]`. `block_bootstrap_ci(block_size=20, n_resamples=1000)` on pooled macro-F1. Confusion-matrix and per-class P/R/F1 reporting attached to every classification run.
Source: `backend/app/eval/`, `backend/app/evaluation/`.

**FR-35. HF token authentication in the NLP harness.** Priority: should. Status: `[Implemented]`. Both the evaluation runner and the fine-tune batch read `HF_TOKEN` (or `HUGGINGFACE_HUB_TOKEN`) from the environment and pass it to the encoder loaders.
Source: `backend/app/data/phase3_training_execution.py`, `backend/app/data/phase3_finetune_batch.py`.

**FR-36. Determinism harness.** Priority: must. Status: `[Implemented]`. `torch.manual_seed`, `torch.cuda.manual_seed_all`, `numpy.random.seed`, Python `random.seed`, and `PYTHONHASHSEED` set before any model load. `torch.use_deterministic_algorithms(True)` and `cudnn.benchmark=False` enforced. Byte-identity regression at ±1e-4 holds on the LSTM regression path.
Source: `backend/app/determinism.py`, `tests/regression/test_forecaster_determinism.py`.

**FR-37. Anti-leakage property tests.** Priority: must. Status: `[Implemented]`. Property-based tests assert chronological ordering of every feature, train-only scaler fit, and absence of look-ahead in the rich-feature builder.
Source: `tests/property/`, `tests/contract/`.

**FR-38. List known FOMC documents.** Priority: should. Status: `[Implemented]`. `GET /documents` returns `{count, documents: [{title, date, document_type}]}` sorted descending by date.
Source: `backend/app/main.py`.

**FR-39. Health endpoint.** Priority: must. Status: `[Implemented]`. `GET /health` returns `{"status": "ok"}`.
Source: `backend/app/main.py`.

**FR-40. Cross-bank stance mix surface.** Priority: should. Status: `[Implemented]`. Cross-bank page renders an inline stance-mix bar across the 30-row cross-bank slice from `gtfintechlab/federal_reserve_system`. Percentages snap to sum to 100 with an aria-label.
Source: `frontend/pages/cross-bank.tsx`, `backend/app/services/cross_bank_snapshot.py`. PR #663 lands the inline bar. PR #0512493 snaps percentages.

**FR-41. FOMC calendar with replay-mode deep-links.** Priority: should. Status: `[Implemented]`. Calendar page surfaces upcoming and historical FOMC events. Historical entries open the workspace in replay mode pinned to the matching fold.
Source: `frontend/pages/calendar.tsx`, `backend/app/services/fomc_calendar.py`.

**FR-42. Eager-pull checkpoint sync on boot.** Priority: must. Status: `[Implemented]`. Backend boot pulls the latest per-symbol checkpoint set from HF and overwrites any local drift. Atomic rename guards partial writes.
Source: `backend/app/boot/`. PR #661 fixes the previous drift-preservation behaviour.

**FR-43. Pseudo-labelling of scraped FOMC text.** Priority: was should. Status: `[Out of scope]`. Pseudo-labelling was killed in the 2026-05-12 pivot in favour of real multi-axis labels.

**FR-44. Phillips-curve auxiliary targets.** Priority: could. Status: `[Out of scope]`. Auxiliary heads predicting CPI and unemployment were dropped after the headline regime classification became the canonical target.

**FR-45. On-demand model registry persistence.** Priority: could. Status: `[Planned]`. The `model_registry` and `experiment_runs` schemas exist on paper. Promotion to a managed database is on the backlog.

**FR-46. Side-by-side model comparison panel.** Priority: should. Status: `[Implemented]`. The `compare` page renders pooled-fold metrics across architectures and encoders.

**FR-47. Out-of-distribution detection on the sentiment classifier.** Priority: should. Status: `[Implemented]`. The `/analyze` sentiment block carries `ood_energy`, `ood_threshold`, and `is_in_distribution` so callers can tell when the input text lies outside the FOMC distribution the classifier was trained on. The shipped detector is Mahalanobis distance in the encoder's CLS embedding space (Lee, Lee, Lee, Shin, NeurIPS 2018). It picks `min_c (z(x) − μ_c)ᵀ Σ⁻¹ (z(x) − μ_c)` against per-class centroids fit on the training corpus, with a tied shrunk covariance, gated at the 95th percentile of training-set distances. The energy-based detector from Liu et al. NeurIPS 2020 ships as a fallback but does not separate FOMC from non-FOMC text on the FinBERT-FOMC head and is not the active path when both manifests are on disk.
Source: `backend/app/evaluation/ood_mahalanobis.py`, `backend/app/evaluation/ood.py`, `backend/app/services/text_encoder.py::classify_text`. Calibration via `scripts/calibrate_ood_mahalanobis.py`; manifest at `data/artifacts/phase3/pilot_finetune_20260505T142652Z/hf_checkpoints/forecaster_best.ood_mahalanobis.json`. Reference calibration uses a 5,000-row slice of the training corpus, threshold = 1,542.2 in the local run.
Source: `frontend/pages/compare.tsx`, `tests/frontend/compare.test.tsx`.

### 3.3 Non-Functional Requirements

**NFR-01. Fast-mode request latency (p95).** Target: < 4 s end-to-end on the GPU profile with a warm checkpoint. `[Implemented]`.

**NFR-02. Quick-train request latency (p95).** Target: < 20 s on GPU. `[Implemented]`.

**NFR-03. Real-train job wall-clock ceiling.** Target: < 10 min on GPU, < 30 min on CPU. `[Implemented]`.

**NFR-04. Sentiment inference throughput.** Target: ≥ 16 texts per second on the GPU profile at Phase-3 runner batch size. `[Implemented]`.

**NFR-05. Reliability under data gaps.** The system degrades gracefully when upstream market or text sources return empty. 7-calendar-day lookback for market data; structured HTTP 500 with a clear message rather than a silent bad forecast. `[Implemented]`.

**NFR-06. Usability.** A demo viewer can go from cold start to a rendered forecast in under two minutes following the README. `[Implemented]`.

**NFR-07. Maintainability.** All runtime-configurable numbers (epochs, patience, learning rates, confidence levels, feature dims) live as named constants in `backend/app/models/config.py` or `backend/app/services/forecaster.py`. `[Implemented]`.

**NFR-08. Portability.** Same Docker Compose file runs on macOS (CPU) and Linux (GPU); the live deployment uses the same image as local development. `[Implemented]`.

**NFR-09. Reproducibility.** Every published run stores the five version IDs defined in `benchmark-policy.md §Versioning`. Published run ids are immutable. `[Implemented]`.

**NFR-10. Data integrity.** Quality pipeline enforces dedup, near-dup (≥ 0.97), chronological splits, train-only scaler fit. `[Implemented]`.

**NFR-11. Security / privacy.** No user accounts, no credentials, no PII ingested. All data sources are public. `[Implemented]`.

**NFR-12. Observability.** Phase-3 runs write `metrics.json` per run and a top-level `summary.json`. Data-prep writes a timestamped log file per run. Runtime API logs go through uvicorn. An audit log captures inference inputs and outputs.
Source: `backend/app/audit.py`, `backend/app/logging.py`. `[Implemented]`.

**NFR-13. Licence compliance.** `hf_fomc_communication` marked research-only; citation enforced in the contract. Cross-bank corpora carry their upstream licence tags. `[Implemented]`.

**NFR-14. Calibration of conformal bands.** Empirical coverage of the conformal bands matches nominal within ±5 percentage points on the reporting holdout. `[Implemented]`.

**NFR-15. Deterministic seed control.** Per-seed runs are byte-reproducible at ±1e-4 on the LSTM regression path. The regression test pins this contract. `[Implemented]`.

**NFR-16. Test suite size and shape.** ~3061 passing tests across unit, property, contract, and regression buckets. `[Implemented]`.

**NFR-17. Deploy-wait deadline on boot.** Backend boot waits for the HF checkpoint pull within a bounded deadline before serving; missed deadlines are logged and surface a degraded-mode banner. `[Implemented]` (PR #652 / #658).

### 3.4 System Features (grouped view)

- **Analyse-and-forecast.** FR-03, FR-04, FR-06, FR-07, FR-08, FR-09, FR-11, FR-13, FR-14, FR-15, FR-16, FR-19, FR-23, FR-25.
- **Replay and historical reproducibility.** FR-18, FR-21, FR-22, FR-42, IF-UI-6.
- **Cross-bank and multi-source surfaces.** FR-02, FR-26, FR-40.
- **Overlay and error review.** FR-10, FR-24.
- **Data pipeline and benchmarking.** FR-01, FR-26, FR-27, FR-28, FR-29, FR-30, FR-31, FR-32, FR-33, FR-34, FR-35.
- **Architecture bake-off.** FR-12, FR-17, FR-46.
- **Determinism, leakage, and audit.** FR-36, FR-37, NFR-09, NFR-15.

---

## 4. Verification

Detailed protocol in `08_Test_and_Verification_Plan.md`.

| Requirement | Method | Evidence |
|---|---|---|
| FR-01, FR-02 | Snapshot run of each scraper against a fixed page capture; record count compared against the public calendar. | Scraper logs + parquet diff. |
| FR-03, FR-04, FR-05 | Unit tests on text encoder, multi-axis classifier, fallback chain. | `tests/unit/test_text_encoder*.py`, `tests/unit/test_multi_axis*.py`. |
| FR-06, FR-07, FR-08 | Per-feature unit tests; property tests assert no look-ahead. | `tests/unit/test_credibility*.py`, `tests/unit/test_mp_surprise*.py`, `tests/unit/test_linguistic*.py`, `tests/property/`. |
| FR-09, FR-10 | Unit tests with mocked yfinance and FRED responses. | `tests/unit/test_market_data*.py`. |
| FR-11 | Dimensionality and slice property tests on the rich feature builder. | `tests/contract/test_rich_feature_contract*.py`. |
| FR-12 | Factory smoke test instantiates every registered architecture and runs one forward pass. | `tests/unit/test_factory*.py`. |
| FR-13, FR-14, FR-15, FR-16 | Backtest engine produces per-fold confusion matrices, RV residuals, conformal coverage, and HAR-baseline metrics. | `tests/unit/test_backtest_engine.py`, `tests/unit/test_calibrate_regime_classifier.py`. |
| FR-17 | Ensemble combiner unit tests; pooled-fold metrics regression. | `tests/unit/test_bakeoff_aggregator.py`. |
| FR-18, FR-42 | Replay-mode integration tests with per-fold checkpoint loading; eager-pull overwrite test. | `tests/unit/test_boot_eager_pull.py`, `tests/integration/test_replay*.py`. |
| FR-19, FR-20, FR-21, FR-22 | API tests cover the three modes with mocks; live smoke for `real_train` timing. | `tests/unit/test_main_api*.py`. |
| FR-23 | Schema check against the diagnostics response. | `tests/e2e/test_api_e2e.py`. |
| FR-24, FR-25 | Snapshot test on the UI render plus manual demo with a historical date. | `tests/frontend/`, `08 §5`. |
| FR-26 through FR-29 | Pipeline integration test produces a complete training package against a fixed snapshot. | `tests/integration/test_build_training_package.py`. |
| FR-30 | Encoder bake-off batch run; aggregator emits per-encoder mean ± std macro-F1 with block-bootstrap CI. | `phase3_finetune_batch.py` artefacts. |
| FR-31, FR-32 | Output `metrics.json` structurally identical to the Phase-3 runner; LLM-feature missingness flag verified. | `tests/unit/test_llm_*`. |
| FR-33, FR-34 | Sanity rows present in every batch `summary.json`; block-bootstrap CI exercised by the aggregator test. | `tests/unit/test_bakeoff_aggregator.py`. |
| FR-35 | Manual smoke with `HF_TOKEN` set against a gated checkpoint. | Manual. |
| FR-36, FR-37, NFR-15 | Determinism regression at ±1e-4; property-test suite asserts no leakage. | `tests/regression/test_forecaster_determinism.py`, `tests/property/`. |
| FR-38, FR-39 | Smoke HTTP tests. | `tests/e2e/test_api_e2e.py`. |
| FR-40, FR-41, FR-46 | Frontend snapshot and component tests. | `tests/frontend/cross-bank.test.tsx`, `compare.test.tsx`, `calendar.test.tsx`. |
| FR-45 | Schema review; promotion to a database is on backlog. | `[Planned]`. |
| NFR-01 … NFR-04 | Timed runs under the live backend; p50/p95 captured per request. | API access logs. |
| NFR-05 | Network-off smoke test; expect HTTP 500 with clear message. | Manual + chaos test. |
| NFR-06 | External reviewer runs `make dev-cpu` and reaches a rendered forecast inside two minutes. | Demo checklist. |
| NFR-07, NFR-08, NFR-13 | Config-grep audit; cross-platform compose run. | `tests/contract/test_config_constants.py`. |
| NFR-09 | Inspect a published run id directory for the five required metadata files. | Manual review. |
| NFR-10 | Quality-check step's own log assertions. | `quality_validation.py`. |
| NFR-11 | Repository sweep for credential strings; CI secret-scan. | CI. |
| NFR-12 | Audit-log smoke test asserts every `/analyze` call writes a record. | `tests/unit/test_audit_log.py`. |
| NFR-14 | Conformal-coverage report on the reporting holdout. | `tests/unit/test_calibration.py`. |
| NFR-16 | `pytest -q` collects ≥ 1100 items. | CI green badge. |
| NFR-17 | Boot-deadline test asserts a degraded banner on missed pull. | `tests/unit/test_boot_eager_pull.py`. |

---

## 5. Appendices

### Appendix A. Glossary extension

- **Close scale.** A fixed divisor (10 000) applied to `market_close` before feeding it to recurrent architectures. Keeps feature magnitudes below 1 for all in-scope tickers.
- **Combined RMSE.** Scalar `sqrt((∑(Δclose² + Δvol²))/(2n))` reported by the legacy regression head. Retained as a regression-mode diagnostic. The canonical target is the vol-regime classification head.
- **Adaptive lookback.** Market history fetch extends the request window by `max(lookback_days, history_length * 2.2 + 20)` calendar days to survive holidays and early-month gaps.
- **Eager-pull overwrite.** Boot-time checkpoint sync overwrites drift rather than preserving a stale local copy.
- **Aria-label snap.** Cross-bank stance-mix percentages are post-processed to sum to exactly 100 for screen-reader correctness.

### Appendix B. Traceability matrix (FR ↔ source ↔ test)

| FR | Source file | Test |
|---|---|---|
| FR-01 | `backend/app/services/scraper.py` | Scraper-snapshot test |
| FR-02 | `backend/app/services/scraper_speeches.py` (+ adjacent) | Scraper-snapshot suite |
| FR-03 | `backend/app/services/text_encoder.py` | `tests/unit/test_text_encoder*.py` |
| FR-04 | `backend/app/services/multi_axis_classifier.py` | `tests/unit/test_multi_axis*.py` |
| FR-05 | `backend/app/services/text_encoder.py` (`_FALLBACK_CHAIN`) | Fault-injection test |
| FR-06 | `backend/app/features/credibility.py` | `tests/unit/test_credibility*.py` |
| FR-07 | `backend/app/services/mp_surprise_service.py` | `tests/unit/test_mp_surprise*.py` |
| FR-08 | `backend/app/features/linguistic.py` | `tests/unit/test_linguistic*.py` |
| FR-09 | `backend/app/services/market_data.py` | `tests/unit/test_market_data*.py` |
| FR-10 | `backend/app/services/market_data.py` | `tests/unit/test_main_api*.py` |
| FR-11 | `backend/app/models/config.py`, `backend/app/training/loaders.py` | `tests/contract/test_rich_feature_contract*.py` |
| FR-12 | `backend/app/models/factory.py` | `tests/unit/test_factory*.py` |
| FR-13 | `backend/app/services/regime_bucketing.py` | `tests/unit/test_absolute_regime_cutoffs.py`, `test_bucket_realized_regime.py` |
| FR-14 | `backend/app/services/rv_forecaster.py` | `tests/unit/test_rv_backtest.py` |
| FR-15 | `backend/app/services/rv_forecaster.py` | `tests/unit/test_calibration.py` |
| FR-16 | `backend/app/services/har_tercile.py` | `tests/unit/test_har_tercile*.py` |
| FR-17 | `backend/app/training/loop.py`, `backend/app/eval/` | `tests/unit/test_bakeoff_aggregator.py` |
| FR-18 | `backend/app/services/replay.py`, `backend/app/training/checkpoint.py` | Replay integration tests |
| FR-19 | `backend/app/services/forecaster.py` | `tests/unit/test_main_api*.py` |
| FR-20 | `backend/app/services/forecaster.py` | `tests/unit/test_main_api*.py` |
| FR-21 | `backend/app/main.py` | `tests/unit/test_main_api*.py` + manual |
| FR-22 | `backend/app/main.py` | `tests/unit/test_main_api*.py` |
| FR-23 | `backend/app/services/forecaster.py` | `tests/e2e/test_api_e2e.py` |
| FR-24 | `frontend/pages/index.tsx` | Frontend snapshot tests |
| FR-25 | `backend/app/services/research_artifacts.py` | Frontend snapshot + manual |
| FR-26 | `backend/app/data/source_ingestion.py` | `tests/unit/test_prepare_training_data.py` |
| FR-27 | `backend/app/data/label_normalization.py` | `tests/unit/test_prepare_training_data.py` |
| FR-28 | `backend/app/data/quality_validation.py`, `quality_checks.py` | `tests/unit/test_prepare_training_data.py`, `tests/property/` |
| FR-29 | `backend/app/data/training_package_builder.py` | `tests/integration/test_build_training_package.py` |
| FR-30 | `backend/app/data/phase3_finetune_batch.py`, `embedding_comparator.py` | Batch `metrics.json` |
| FR-31 | `backend/app/data/llm_zero_shot_execution.py` | Runner parity test |
| FR-32 | `backend/app/data/llm_feature_extraction.py` | Feature-block contract test |
| FR-33 | `backend/app/data/phase3_training_execution.py` (`SANITY_MODELS`) | Batch `summary.json` |
| FR-34 | `backend/app/eval/`, `backend/app/evaluation/` | `tests/unit/test_bakeoff_aggregator.py` |
| FR-35 | `backend/app/data/phase3_training_execution.py` (`_hf_token`) | Manual smoke |
| FR-36 | `backend/app/determinism.py` | `tests/regression/test_forecaster_determinism.py` |
| FR-37 | `backend/app/training/loaders.py`, builders | `tests/property/`, `tests/contract/` |
| FR-38 | `backend/app/main.py` | `tests/e2e/test_api_e2e.py` |
| FR-39 | `backend/app/main.py` | `tests/e2e/test_api_e2e.py` |
| FR-40 | `frontend/pages/cross-bank.tsx`, `backend/app/services/cross_bank_snapshot.py` | `tests/frontend/cross-bank.test.tsx` |
| FR-41 | `frontend/pages/calendar.tsx`, `backend/app/services/fomc_calendar.py` | `tests/frontend/calendar.test.tsx` |
| FR-42 | `backend/app/boot/` | `tests/unit/test_boot_eager_pull.py` |
| FR-43, FR-44 | `[Out of scope]` | n/a |
| FR-45 | `07_Data_Schema.md` | `[Planned]` |
| FR-46 | `frontend/pages/compare.tsx` | `tests/frontend/compare.test.tsx` |
