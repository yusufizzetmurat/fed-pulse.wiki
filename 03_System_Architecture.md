# System Architecture: Fed Pulse

Diagrams-first view. Paired with `04_Software_Design_Document.md`, which carries the design rationale in prose.

Reference commit: `fed-pulse` @ `b1c7996` on `dev`, 2026-05-14 (post v2-foundation merges #67–#71 and #106–#110: embedding adapter, conformal bands, structlog + run_id middleware, history persistence + FOMC calendar, document ingestion, credibility feature module, keyword-salience XAI, lifespan classifier warmup + threadpool, CI hygiene scaffolding). The C4 diagrams below still describe the live deployment; §10 lists the new components introduced in this window.

---

## 1. Context diagram (C4 level 1)

```mermaid
flowchart LR
    classDef person fill:#f4f0ff,stroke:#6b47c9,color:#222
    classDef system fill:#e5f0ff,stroke:#2563eb,color:#111
    classDef external fill:#f1f5f9,stroke:#64748b,color:#222

    researcher([Researcher]):::person
    reviewer([Reviewer]):::person
    demo([Demo viewer]):::person

    fedpulse[Fed Pulse]:::system

    fed[(federalreserve.gov)]:::external
    yahoo[(Yahoo Finance)]:::external
    hf[(Hugging Face Hub)]:::external
    kaggle[(Kaggle Datasets)]:::external

    researcher --> fedpulse
    reviewer --> fedpulse
    demo --> fedpulse

    fedpulse -->|scrape FOMC statements + minutes| fed
    fedpulse -->|download market history| yahoo
    fedpulse -->|download models + datasets| hf
    fedpulse -->|download labelled corpora| kaggle
```

## 2. Container diagram (C4 level 2)

```mermaid
flowchart LR
    subgraph Dev Machine
        direction LR
        fe[Next.js Dashboard<br/>port 3000]
        be[FastAPI Backend<br/>port 8000<br/>PyTorch + Transformers]
        begpu[FastAPI Backend GPU Profile<br/>NVIDIA reservation]
        vol[(Data Volume<br/>./data → /data)]
        models[(Model Checkpoints<br/>backend/models)]
    end

    browser([Browser])
    ext[(External Data Sources)]

    browser --> fe
    fe --> be
    fe -. gpu profile .- begpu
    be --> vol
    begpu --> vol
    be --> models
    begpu --> models
    be --> ext
    begpu --> ext
```

Containers:

- `swe599-frontend`. Next.js 14 on Node 20, serves the SPA, proxies `/analyze` via axios.
- `swe599-backend`. FastAPI + uvicorn with hot reload, Python 3.11+, CPU only.
- `swe599-backend-gpu`. Same image, GPU profile. Selected by `docker compose --profile gpu up`.
- Shared volumes: `./data` mounted as `/data` in both backend variants and the frontend (for `/documents` static reads).
- Checkpoints live in `backend/models/`, not `./data`, so they survive `docker compose down -v` while dataset volumes do not.

## 3. Component diagram (backend internals)

```mermaid
flowchart TB
    subgraph API
        main[main.py<br/>FastAPI router]
        schemas[schemas.py<br/>Pydantic models]
    end

    subgraph Services
        enc[services/text_encoder.py<br/>chunked embeddings + scores + sentiment]
        fcst[services/forecaster.py<br/>LSTM + TimeDecayAttention + ChunkAttentionPooler]
        mkt[services/market_data.py<br/>yfinance client]
        scr[services/scraper_*.py<br/>statements, minutes, speeches, testimonies,<br/>press_conferences, beige_book, regional_research]
    end

    subgraph Data Pipeline
        ingest[data/source_ingestion.py]
        normalize[data/label_normalization.py]
        quality[data/quality_validation.py<br/>quality_checks.py]
        pkg[data/training_package_builder.py]
        specs[data/baseline_spec_generator.py]
        phase3[data/phase3_training_execution.py<br/>zero-shot harness]
        ftbatch[data/phase3_finetune_batch.py<br/>3 enc x 5 seeds]
        llmzs[data/llm_zero_shot_execution.py<br/>FR-26]
        embcmp[data/embedding_comparator.py<br/>FR-35]
        chunkstore[data/chunk_embedding_store.py<br/>chunk parquet]
        chunkretr[data/chunk_embedding_retrieval.py<br/>lookback windowing]
        ablation[data/phase4_attention_ablation.py<br/>4-way ablation]
        prep[data/pipeline_data_prep.py<br/>orchestrator]
    end

    train[train_forecaster.py<br/>hyperparameter sweep CLI]

    main --> schemas
    main --> sent
    main --> fcst
    main --> mkt
    fcst --> mkt
    scr --> ingest
    prep --> ingest --> normalize --> quality --> pkg --> specs
    phase3 --> pkg
    train --> fcst
```

Boundaries in plain English:

- `main.py` is the only file that orchestrates across services. Services know nothing about FastAPI.
- `forecaster.py` is the only file that owns PyTorch. It exposes thin functions (`build_feature_vectors`, `forecast_quantitative_series`, `bootstrap_checkpoint`, `train_model`) to the rest of the code.
- `data/*` is a self-contained offline pipeline with its own CLI entry points; the online API does not import it.
- The forecaster module itself is split into two classes (ADR 0016). `ForecasterResearchModel` (`backend/app/models/research_model.py`) is the training entrypoint and carries every research knob. `ForecasterServingModel` (`backend/app/models/serving_model.py`) is the frozen inference surface that `services/forecaster.py` imports; it defaults to the regression-canonical head (ADR 0015) but still supports the classification surface so the regime card + market-reaction panel keep working off `forward_multi_task`. Both classes subclass `ForecasterBase` (`backend/app/models/forecaster_base.py`), which owns the shared backbone and the `prepare_recurrent_input` helper. Promotion from a research checkpoint to a serving artefact is metadata-only and runs through `scripts/promote_checkpoint.py`.

## 4. Runtime-mode state diagram

`/analyze` always runs against the cached checkpoint. The runtime-adaptation modes (`quick_train`, `real_train`) and the `/train-jobs` polling surface were retired in #265 once the encoder fine-tune surface moved off the live request path. A fresh host with no checkpoint on disk gets a one-shot cold-start bootstrap before the first inference; every later request hits the warm cache directly.

```mermaid
stateDiagram-v2
    [*] --> Receive
    Receive --> ValidateRequest
    ValidateRequest --> Reject : invalid payload
    Reject --> [*] : HTTP 422

    ValidateRequest --> CheckpointExists?
    CheckpointExists? --> Inference : yes
    CheckpointExists? --> Bootstrap : no
    Bootstrap --> Inference

    Inference --> BuildResponse
    BuildResponse --> [*] : HTTP 200 AnalyzeResponse
```

## 5. Data-flow diagram: online analyse

```mermaid
flowchart LR
    req[POST /analyze payload]
    sen[Sentiment Service]
    mkt[Market Data Service]
    feat[Feature Vector Builder]
    fcst[Forecaster]
    overlay[Realized Overlay]
    diag[Model Diagnostics]
    resp[AnalyzeResponse]

    req --> sen --> aggScore[sentiment score + label]
    req --> mkt --> hist[30d history: close + volatility_5d]
    req --> mkt --> fwd[forward trading dates]

    aggScore --> feat
    hist --> feat --> seq[sequence of FeatureVectors]
    seq --> fcst --> preds[close + volatility per step]
    fcst --> bands[80% confidence bands]

    req -- include_realized=true --> mkt --> overlay
    preds --> resp
    bands --> resp
    aggScore --> resp
    hist --> resp
    overlay --> resp
    fcst --> diag --> resp
```

## 6. Data-flow diagram: offline pipeline

```mermaid
flowchart LR
    hf[(Hugging Face corpus)]
    kg[(Kaggle corpus)]
    scraped[(Scraped FOMC text)]
    ingest[source_ingestion] --> registry[(raw/phase2/source_registry.jsonl)]
    hf --> ingest
    kg --> ingest
    scraped --> ingest
    registry --> normalize[label_normalization] --> labeled[(interim/registry_labeled.jsonl)]
    labeled --> quality[quality_validation] --> passed[(interim/registry_quality_passed.jsonl)]
    passed --> builder[training_package_builder] --> pkg[(processed/<training_package_id>/)]
    pkg --> specs[baseline_spec_generator] --> preruns[(artifacts/experiments/run_*/pre-run-configuration.md)]
    pkg --> phase3[phase3_training_execution]
    phase3 --> metrics[(artifacts/phase3/execution_*/run_*/metrics.json)]
```

## 7. Sequence: `POST /analyze` (cold-start path)

When the local checkpoint is missing — the first request on a fresh host — `/analyze` runs a one-shot 252-day bootstrap before the actual inference. Every later request skips the bootstrap branch and hits the cached checkpoint directly. The runtime-adaptation queue and the `/train-jobs` polling surface that lived here before #265 are retired; encoder fine-tuning now runs offline through the dedicated training scripts.

```mermaid
sequenceDiagram
    participant UI as Dashboard
    participant API as FastAPI
    participant S as Sentiment
    participant M as Market Data
    participant F as Forecaster

    UI->>API: POST /analyze {text, date, symbol, horizon}
    API->>API: validate request
    alt no checkpoint on disk
        API->>S: analyze_text(payload.text)
        S-->>API: {label, score, raw}
        API->>M: fetch_market_history(252d)
        M-->>API: 252 {date, close, volatility_5d}
        API->>F: build_feature_vectors(..., document_date)
        F-->>API: list[FeatureVector]
        API->>F: bootstrap_checkpoint(epochs=60, ...)
        F-->>API: TrainingResult (checkpoint saved)
    end

    API->>S: analyze_text (cached on warm run)
    API->>M: fetch_market_history(30d) + forward_dates
    API->>F: forecast_quantitative_series
    F-->>API: {prediction, series, model}
    alt include_realized true and historical date
        API->>M: fetch_realized_forward
        M-->>API: realized list
    end
    API-->>UI: 200 AnalyzeResponse
```

## 8. Deployment

```mermaid
flowchart TB
    host[Dev Workstation]
    compose[docker-compose.yml]
    net[Docker bridge network]

    host --> compose
    compose --> be[backend container]
    compose --> begpu[backend-gpu container<br/>profile=gpu]
    compose --> fe[frontend container]
    be <--> net
    begpu <--> net
    fe <--> net
    fe --- dataVol[(./data volume)]
    be --- dataVol
    begpu --- dataVol
```

Notes:

- `backend` and `backend-gpu` share the same Dockerfile; they differ only in the `gpu` profile and the `deploy.resources.reservations.devices` block.
- Only one of the two backend variants is started at a time. `make dev-cpu` brings up `backend`; `make dev-gpu` brings up `backend-gpu`.
- The `down` target always uses the `gpu` profile so it catches both variants.

### Production droplet (issue #302)

```mermaid
flowchart LR
    user([Browser])
    subgraph droplet[DigitalOcean droplet 8GB/4vCPU]
        caddy[Caddy 2<br/>:80 :443<br/>auto Let's Encrypt]
        be2[FastAPI backend<br/>uvicorn x 2<br/>:8000]
        fe2[Next.js standalone<br/>:3000]
        data[/etc/fed-pulse/data]
        envfile[/etc/fed-pulse/.env]
    end
    hf[(Hugging Face Hub<br/>yusufizzetmurat/*)]
    fred[(FRED API)]

    user -->|https| caddy
    caddy -->|/api/* strip| be2
    caddy -->|/| fe2
    be2 --- data
    be2 --- envfile
    be2 -->|snapshot_download hot path + lazy fetch| hf
    be2 --> fred
```

- `compose.prod.yml` defines `backend`, `frontend`, `caddy`. The first two share the `fed-pulse:prod` image built from `Dockerfile.prod`.
- `Dockerfile.prod` is a three-stage build: Python builder + Next.js standalone builder + slim runtime supervised by s6-overlay.
- HF Hub is the artefact store for every model checkpoint (encoders, forecaster, rates heads, retrieval bundle, trajectory bundle) plus the canonical training package and per-encoder embedding caches. Eager pulls happen in `deploy/entrypoint.sh` before uvicorn starts; lazy pulls happen on first use through `app.data.embedding_cache.ensure_local` and `app.models.registry.resolve_hf_uri`.
- Deploy automation lives in `.github/workflows/deploy.yml` (trigger: push to `main`). `dev` remains the integration branch; `.github/workflows/promote.yml` fast-forwards `main` to a chosen `dev` sha on demand.
- The full runbook lives in `fed-pulse/docs/deploy.md`.

## 9. Phase-4 extensions (now landed) and remaining planned hooks

### Now landed (2026-05-04)

- **Variant A — `TimeDecayAttention` (FR-23).** Sits at the head of `ForecasterModel.forward`, scales the sentiment column of the LSTM input by `exp(-λ·|elapsed|)` where `λ = softplus(raw_lambda)` is learnable. Default init bumped from 0.1 to 1.5 so the gradient through `λ` is in a sensitive regime given the `elapsed/30` input scaling.
- **Variant B — `ChunkAttentionPooler` (FR-24, FR-31).** New `nn.Module` in `services/forecaster.py`. Scaled-dot-product attention with a learnable query token over chunk embeddings retrieved from `chunk_embedding_store.parquet` within a 252-day lookback; values multiplicatively damped by `exp(-λ·|Δt|)` with optional padding mask. Output projected (zero-init) to `chunk_projection_dim` and concatenated to the per-step LSTM input. λ_chunk init `1/30` (half-life ~21 days). Toggled by `ForecasterModel(use_chunk_attention=True)`.
- **Chunk embedding store + retrieval.** `data/chunk_embedding_store.py` writes per-document CLS embeddings to parquet; `data/chunk_embedding_retrieval.py` returns padded `(embeddings, elapsed_days, mask)` tensors keyed on an anchor date and lookback.
- **Attention diagnostics on `AnalyzeResponse` (IF-UI-5).** `ChunkAttentionDiagnostics` Pydantic model with `weights`, `decay_coeffs`, `chunk_previews`, `lambda_value`. Surfaced as `model.chunk_attention` and `model.decay_rate`. Frontend renders a horizontal BarChart (Recharts) when populated.
- **Phase-4 deliverable runners.** `data/phase3_finetune_batch.py` (FR-30 full batch), `data/llm_zero_shot_execution.py` (FR-26), `data/embedding_comparator.py` (FR-35), `data/phase4_attention_ablation.py` (4-way A×B grid).

### Remaining planned hooks (Phase 5/6)

- **Pseudo-labelling (FR-25).** Sits upstream of `source_ingestion` in §6. Consumes `raw/` scraped text, writes a new source `pseudo_scraped_fed` into `raw/phase2/source_registry.jsonl` with `label_origin="pseudo"`. Phase 6 #31.
- **Forecaster alternatives (FR-36).** GRU, TCN, small Transformer plug into the same `ForecasterModel` swap point. Phase 5 #26.
- **Regime-stratified evaluation.** Wraps the existing ablation runner with calendar-window slicing of the val set. Phase 5 #27.
- **Stronger LLM baseline.** Either swap `Qwen/Qwen2.5-3B-Instruct` for a 30B+-class model or add a few-shot prompt path to `llm_zero_shot_execution.py`. Phase 5.

## 10. v2 foundation components (2026-05-14)

Two merge batches (#67–#71 and #106–#110) added the following components. The container diagram in §2 still holds; the additions are inside `swe599-backend` (and the frontend container for the UI pieces).

### Backend modules added

- `backend/app/models/embedding_adapter.py` — `768→128` projection + LayerNorm + GELU. Replaces the `768→8` zero-init bottleneck in the chunk pooler. Selected via `ModelConfig.text_channel="embeddings"`. (#69)
- `backend/app/training/config_loader.py` — YAML loader for `configs/ablation_no_text.yaml` and `configs/ablation_calendar_only.yaml`. Wired into `phase3_training_execution` via `--ablation-config`. (#69)
- `backend/app/evaluation/conformal.py` — split-conformal calibration with the Lei–Wasserman finite-sample correction. Manifest persisted at `forecaster_best.conformal.json` next to the checkpoint. (#70)
- `backend/app/evaluation/bootstrap.py` — `block_bootstrap_ci()` (6-month blocks, 1000 resamples). (#70)
- `backend/app/evaluation/xai.py` — keyword-salience attribution over hawkish/dovish weight dictionaries. (#110)
- `backend/app/features/credibility.py` — `CredibilityVector` dataclass + drift / realized-vs-stated / market-implied-gap / months-since-reversal helpers. (#109)
- `backend/app/services/document_parser.py` — paste / PDF / DOCX / URL ingestion behind `POST /documents/parse`. (#108)
- `backend/app/services/fomc_calendar.py` — hardcoded FOMC schedule 2023–2026 behind `GET /fomc/calendar`. (#68)
- `backend/app/db.py` — SQLAlchemy 2.0 + SQLite at `data/db/fed_pulse.db`; `AnalysisRun` + `AnalysisResult` models. (#68)
- `backend/app/audit.py` — JSONL append-only `data/artifacts/audit.log`. Hooks on checkpoint write + training-job finalization + benchmark publish. (#71)
- `backend/app/logging.py` — structlog JSON config; `bind_run_id()` context manager. (#71)
- `backend/app/middleware/errors.py` — `RunIdMiddleware` + typed error mapping (RequestValidationError → 422, ValueError → 422, bare Exception → 500). (#71)

### New API endpoints

| Method | Path | Purpose | Bundle |
| --- | --- | --- | --- |
| `POST` | `/documents/parse` | Paste / PDF / DOCX / URL → normalised text | #108 |
| `GET` | `/history` | Paged, optionally filtered list of persisted analyses | #68 |
| `GET` | `/history/{id}` | Single persisted analysis with full payload | #68 |
| `DELETE` | `/history/{id}` | Delete a persisted analysis | #68 |
| `GET` | `/fomc/calendar` | Past 6 months + next 12 months of FOMC meetings | #68 |
| `GET` | `/train-jobs/{job_id}` | (was already live; now structlog-tagged) | #71 |
| `POST` | `/analyze/analogs` | Top-k historical FOMC statements matched against the input text — returns event date, cosine similarity, stored stance label, and post-event 10-day realised volatility per analog. Backed by a sentence-transformer fine-tune of `finbert_fed_adjacent_xbank_dapt` plus an on-disk embedding index built from `events.parquet`. | #294 |
| `POST` | `/analyze/trajectory` | Hawkish/dovish trajectory projection as of a given date. Returns the last `history_length` FOMC meetings as 2D-projected semantic markers plus a next-meeting stance distribution and APS-calibrated confidence band. Backed by a sequence-of-meetings model (LSTM baseline vs. Transformer arm — selection is per-bundle) consuming the cross-bank DAPT encoder's per-meeting embeddings concatenated with #291 pre-meeting market features. Bundle layout under `data/artifacts/trajectory/<run_name>/` (model checkpoint + embedding index + manifest + optional conformal sidecar); runtime singleton at `app.services.trajectory` mounts the bundle on first hit. | #296 |
| `POST` | `/analyze/market` | Market-reaction panel for one document. Returns one `RatesReactionCard` per active rates head (`2y` / `5y` / `terminal`) carrying the bps point prediction, symmetric conformal band, directional bucket (easing / neutral / tightening) with the per-bucket softmax probabilities, plus a `VolRegimeReactionCard` mirroring the existing regime classification + dual-head log(RV) regression surface. Reuses the trained shared encoder via the forecaster singleton; the per-head bps standardiser and conformal residual quantiles are loaded from the checkpoint payload + sibling `.conformal.json` sidecar. Empty response when the active checkpoint mounts neither rates heads nor a classifier. | #292 / #293 |

### Frontend components added

- `frontend/pages/history.tsx`, `frontend/pages/calendar.tsx`, `frontend/pages/legacy.jsx` (the retired v1 dashboard kept for A/B during defense rehearsals). (#67, #68)
- `frontend/components/analyze/MultiAxisCards.tsx`, `XaiPanel.tsx`, `CredibilityPanel.tsx`, `WatchlistChips.tsx`, `DocumentIngestionTabs.tsx`. (#67, #68, #108)
- `frontend/components/analyze/PreviewPanels.tsx` — lazy-loaded fixture preview so the fixture module never bundles into the default analyze chunk. (#67)
- `frontend/lib/watchlist.ts` — localStorage CRUD for the asset watchlist. (#68)
- shadcn primitives added: `dialog`, `tooltip`, `progress`, `tabs`. (#67)

### Lifespan + middleware additions

- `app.main:lifespan` calls `configure_logging()` → `get_engine()` → `warmup_classifier()` on startup. (#71, #107)
- `/analyze` is now `async def`; cold-start bootstrap, response building, and history-record write run on a `run_in_threadpool` so the event loop is never blocked by the synchronous forecaster. (#107)
- `RunIdMiddleware` binds a fresh `run_id` to the structlog `ContextVar` on every request; the same id is woven into the error-middleware payload and the audit log. (#71)

### CI surface additions (#106)

- `vuln-python` job: `pip-audit --strict --ignore-vuln GHSA-q34m-jh98-gwm2` over third-party deps extracted from `pyproject.toml` (the local package is unpublished, so a strict full audit would otherwise fail).
- `vuln-npm` job: `npm audit --audit-level=critical --omit=dev`. Known Next 14.2.x DoS-class advisories are documented in `docs/security-acceptance.md` with the Next 16 migration as mitigation owner.
- `.github/dependabot.yml` with grouped pip / npm / GitHub-Actions ecosystems.
- `.gitlint` enforcing Conventional Commits via the pre-commit `commit-msg` stage.
- `cliff.toml` + `CHANGELOG.md` (seeded; populated by `make changelog`).
