# System Architecture: Fed Pulse

Diagrams-first view. Paired with `04_Software_Design_Document.md`, which carries the design rationale in prose.

Reference commit: `fed-pulse` @ `840b886` on `main`, 2026-04-18.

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
        sent[services/sentiment.py<br/>FOMC-RoBERTa classifier]
        fcst[services/forecaster.py<br/>LSTM + feature vectors]
        mkt[services/market_data.py<br/>yfinance client]
        scr[services/scraper.py<br/>FOMC page parser]
    end

    subgraph Data Pipeline
        ingest[data/source_ingestion.py]
        normalize[data/label_normalization.py]
        quality[data/quality_validation.py<br/>quality_checks.py]
        pkg[data/training_package_builder.py]
        specs[data/baseline_spec_generator.py]
        phase3[data/phase3_training_execution.py]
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

## 4. Runtime-mode state diagram

```mermaid
stateDiagram-v2
    [*] --> Receive
    Receive --> ValidateRequest
    ValidateRequest --> Fast : forecast_mode = fast
    ValidateRequest --> QuickTrain : forecast_mode = quick_train
    ValidateRequest --> RealTrainAsync : forecast_mode = real_train
    ValidateRequest --> Reject : invalid mode
    Reject --> [*] : HTTP 422

    state Fast {
        [*] --> CheckpointExists?
        CheckpointExists? --> Inference : yes
        CheckpointExists? --> Bootstrap : no
        Bootstrap --> Inference
    }

    state QuickTrain {
        [*] --> Adapt18Epochs
        Adapt18Epochs --> Inference
    }

    Fast --> BuildResponse
    QuickTrain --> BuildResponse
    BuildResponse --> [*] : HTTP 200 AnalyzeResponse

    state RealTrainAsync {
        [*] --> Queued
        Queued --> Running : daemon thread starts
        Running --> Succeeded : checkpoint saved
        Running --> Failed : exception captured
    }

    RealTrainAsync --> JobAccepted
    JobAccepted --> [*] : HTTP 200 TrainJobAcceptedResponse

    Poll --> RealTrainAsync : GET /train-jobs/{id}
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

## 7. Sequence: `POST /analyze` in `real_train` mode

```mermaid
sequenceDiagram
    participant UI as Dashboard
    participant API as FastAPI
    participant S as Sentiment
    participant M as Market Data
    participant F as Forecaster
    participant T as Train Thread

    UI->>API: POST /analyze {forecast_mode: real_train, ...}
    API->>API: validate request
    API->>API: create job_id, state=queued
    API-->>UI: 200 TrainJobAccepted {job_id}
    API->>T: start daemon thread

    T->>S: analyze_text(payload.text)
    S-->>T: {label, score, raw}
    T->>M: fetch_market_history(252d)
    M-->>T: 252 {date, close, volatility_5d}
    T->>F: build_feature_vectors(..., document_date)
    F-->>T: list[FeatureVector]
    T->>F: bootstrap_checkpoint(epochs=120, ...)
    F-->>T: TrainingResult (checkpoint saved)
    T->>S: analyze_text (warm response)
    T->>M: fetch_market_snapshot + history(30d) + forward_dates
    T->>F: forecast_quantitative_series(mode=real_train)
    F-->>T: {prediction, series, model}
    alt include_realized true and historical date
        T->>M: fetch_realized_forward
        M-->>T: realized list
    end
    T->>API: set job state=succeeded, result=AnalyzeResponse

    loop UI polling
        UI->>API: GET /train-jobs/{job_id}
        API-->>UI: TrainJobStatusResponse
    end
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

## 9. Planned extensions on the same diagrams

The locations where `[Planned]` features will plug in:

- **Attention + elapsed decay (FR-23, FR-24).** Sits between Sentiment Service and Feature Vector Builder in §5. The attention module consumes the per-chunk embeddings produced by the sentiment service and emits a single pooled text representation already scaled by `exp(-λ · Δt)`. The LSTM input feature `sentiment_score` is either augmented with or replaced by this representation.
- **Pseudo-labelling (FR-25).** Sits upstream of `source_ingestion` in §6. Consumes `raw/` scraped text, writes a new source `pseudo_scraped_fed` into `raw/phase2/source_registry.jsonl` with `label_origin="pseudo"`.
- **LLM zero-shot runner (FR-26).** A sibling of `phase3_training_execution.py` called `llm_zero_shot_execution.py`. Emits the same `metrics.json` schema so the aggregator in FR-27 treats it as just another model key.
- **Attention-weight UI (IF-UI-5).** A new panel in the dashboard consuming a new field `series.attention_weights: [{chunk_text, weight}]` added to `AnalyzeResponse`.
