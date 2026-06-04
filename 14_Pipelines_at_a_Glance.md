# Pipelines at a Glance

Quick-reference diagrams for the live system on `dev` HEAD (commit `5ff6582`, 2026-05-14). One page so a reviewer or new contributor can grasp the layout in under five minutes. Each section links to deeper material.

Diagrams here are simpler than the versions in `03_System_Architecture.md` and `11_ML_Lifecycle.md`. Those pages describe the scoped design. This one describes what is running.

---

## 1. Online inference pipeline: what happens when a user clicks **Analyze**

```mermaid
flowchart LR
    classDef ui fill:#fff7ed,stroke:#c2410c,color:#111
    classDef api fill:#eff6ff,stroke:#2563eb,color:#111
    classDef svc fill:#f0fdf4,stroke:#16a34a,color:#111
    classDef eval fill:#fdf4ff,stroke:#a21caf,color:#111
    classDef store fill:#f1f5f9,stroke:#475569,color:#111

    UI[Next.js dashboard<br/>analyze.tsx]:::ui
    API[FastAPI<br/>main.py /analyze<br/>async + run_in_threadpool]:::api
    DOC[document_parser<br/>paste / PDF / DOCX / URL]:::svc
    SENT[sentiment<br/>HF classifier — warmed in lifespan]:::svc
    TXT[text_encoder<br/>chunks 480 tokens, stride 400]:::svc
    MKT[market_data<br/>yfinance + 5-day volatility]:::svc
    FC[forecaster<br/>LSTM + TimeDecayAttention + ChunkAttentionPooler<br/>+ embedding_adapter 768 to 128]:::svc
    CONF[evaluation/conformal<br/>Lei-Wasserman split-conformal<br/>fallback gaussian z = 1.2816]:::eval
    XAI[evaluation/xai<br/>keyword-salience per sentence/token]:::eval
    DB[(db.py<br/>SQLite AnalysisRun + AnalysisResult)]:::store
    AUDIT[(audit.log<br/>append-only JSONL)]:::store
    OUT[AnalyzeResponse<br/>schemas.py]:::api

    UI -->|POST /analyze| API
    API --> DOC
    API --> SENT --> TXT
    API --> MKT
    SENT --> FC
    MKT --> FC
    TXT --> FC
    FC --> CONF
    API --> XAI
    FC --> OUT
    CONF --> OUT
    XAI --> OUT
    API --> DB
    API --> AUDIT
    OUT -->|JSON| UI
```

Two runtime modes select the path through `forecaster`:

- `fast`: checkpoint inference (cold start triggers a 252-day bootstrap once).
- `replay`: re-runs `/analyze` as of a past date, swaps in the walk-forward fold whose `train_end` precedes that date, filters analog retrieval to `event_date <= as_of_date`. PR #657 wired it; PR #666 routed the manifest path through `DATA_DIR`.

The `quick_train` and `real_train` runtime modes plus the `/train-jobs/{job_id}` queue were retired in PR #268; encoder fine-tuning and forecaster sweeps moved offline through `make train-*` targets.

Each request gets a fresh `run_id` (UUID) bound to a structlog `ContextVar` by `RunIdMiddleware`. The same `run_id` appears in every log line, error response, and audit-log entry.

→ Code map: `docs/REPO_TOUR.md §2`. Service boundaries: `03_System_Architecture.md`.

---

## 2. Offline ML training pipeline: what happens during `make data-prep` and `make train-batch`

```mermaid
flowchart TB
    classDef src fill:#fff7ed,stroke:#c2410c,color:#111
    classDef stage fill:#eff6ff,stroke:#2563eb,color:#111
    classDef store fill:#f1f5f9,stroke:#475569,color:#111
    classDef model fill:#f0fdf4,stroke:#16a34a,color:#111
    classDef eval fill:#fdf4ff,stroke:#a21caf,color:#111

    subgraph A["A. Approved sources"]
        direction TB
        HF[/Hugging Face<br/>gtfintechlab/fomc_communication<br/>2,480 sentences/]:::src
        KG[/Kaggle<br/>drlexus/fed-statements-and-minutes<br/>9,949 docs unlabelled/]:::src
        SCR[/Scraped Fed JSON<br/>1,019 rows across 8 source types/]:::src
        OP[/Op-Fed<br/>Keith et al. 2025 — 1,044 sentences<br/>159 stance, 486 MP, 1,042 opinion/]:::src
        GSS[/GSS factors<br/>Gurkaynak-Sack-Swanson IJCB 2005<br/>138 FOMC meetings, factor axis only/]:::src
    end

    subgraph B["B. Ingestion + label normalisation"]
        ING[source_ingestion<br/>--include-hf/-kaggle/-scraped/-op-fed/-gss-factors]:::stage
        NRM[label_normalization<br/>maps to hawkish/dovish/neutral<br/>sample_weight by provenance]:::stage
        QUAL[quality_validation<br/>near-dup 0.97<br/>text-hash collisions<br/>leakage checks]:::stage
        REG[(source_registry.jsonl<br/>data/raw/phase2/)]:::store
    end

    subgraph C["C. Pseudo-labelling (new in PR #120)"]
        TCH[Teacher<br/>FinBERT-FOMC seed 71]:::model
        CHK[chunk_max_pool<br/>aggregate per doc<br/>tau_chunk floor 0.50]:::stage
        JDG[Judge<br/>Gemini 2.5 Pro<br/>confidence_and_judge filter]:::model
        AUD[100-row stratified audit<br/>Wilson-95 +/- 0.07 on n=100<br/>publication gate >= 0.90 precision]:::eval
    end

    subgraph D["D. Training package"]
        PKG[training_package_builder]:::stage
        PKG_OUT[(data/processed/<br/>training_package_id/<br/>registry_normalized.parquet<br/>splits_train_val_test.parquet<br/>fold_manifest.json<br/>chunk_embeddings.parquet)]:::store
    end

    subgraph E["E. Training harnesses"]
        FT[phase3_finetune_batch<br/>6 encoders × 5 seeds<br/>BERT / FinBERT / FinBERT-FOMC<br/>FOMC-RoBERTa / DistilBERT / DeBERTa-v3]:::model
        ABL[phase4_attention_ablation<br/>6-cell grid<br/>Variant A + B + C × seeds]:::model
        FC[ForecasterModel<br/>LSTM / GRU / TCN / small Transformer]:::model
    end

    subgraph F["F. Evaluation"]
        CONF[evaluation/conformal<br/>fit split-conformal on val<br/>persist manifest next to checkpoint]:::eval
        BOOT[evaluation/bootstrap<br/>6-month blocks × 1000 resamples]:::eval
        REGIME[regime_aggregator<br/>pre-2020 / 2020 / 2022 windows<br/>emits ci_lo / ci_hi]:::eval
        XAI[evaluation/xai<br/>keyword salience baseline]:::eval
    end

    subgraph G["G. Outputs"]
        ART[(data/artifacts/<br/>phase3/, phase4_*/<br/>experiments/run_id/<br/>+ run_manifest.json)]:::store
        DBOUT[(data/db/fed_pulse.db<br/>history of every /analyze)]:::store
    end

    HF --> ING
    KG --> ING
    SCR --> ING
    OP --> ING
    GSS --> ING
    ING --> REG
    REG --> NRM
    NRM --> QUAL
    QUAL --> REG

    QUAL --> TCH
    TCH --> CHK
    CHK --> JDG
    JDG --> AUD
    AUD -->|pass tau| REG

    QUAL --> PKG
    PKG --> PKG_OUT
    PKG_OUT --> FT
    PKG_OUT --> ABL
    PKG_OUT --> FC

    FT --> ART
    ABL --> ART
    FC --> ART

    ART --> CONF
    ART --> BOOT
    ART --> REGIME
    ART --> XAI

    REGIME --> ART
    CONF --> ART
```

Block C (pseudo-labelling) ships in PR #120. The chunk-aggregated teacher addresses the failure mode where the HF pipeline auto-truncated FOMC minutes to the boilerplate intro (audit precision 0.30 vs ≥0.90 gate). `chunk_max_pool` is the default path.

→ Per-phase technical backlog: `06_Models_and_Methods.md`. Per-file alive-vs-historical status: `docs/REPO_TOUR.md §7` in the code repo.

---

## 3. DL request-flow detail: forecaster internals

```mermaid
flowchart TB
    classDef in fill:#fff7ed,stroke:#c2410c,color:#111
    classDef proc fill:#eff6ff,stroke:#2563eb,color:#111
    classDef model fill:#f0fdf4,stroke:#16a34a,color:#111
    classDef out fill:#fdf4ff,stroke:#a21caf,color:#111

    subgraph X["FOMC text input"]
        TXT[text]:::in
        DATE[document date]:::in
    end

    subgraph Y["NLP layer"]
        SS[sentiment score<br/>aggregate_label]:::model
        EMB[chunk embeddings<br/>per 480-token window]:::model
    end

    subgraph Z["Market layer"]
        MK[5-day market history<br/>close + volatility_5d]:::in
        ED[elapsed_time / 30<br/>per step]:::proc
    end

    subgraph FEAT["FeatureVector — 6 base features × 5 steps"]
        F[sentiment_score<br/>close<br/>volatility_5d<br/>close_change_pct<br/>volatility_change<br/>elapsed_time]:::proc
    end

    subgraph CORE["ForecasterModel core"]
        ADAPT[embedding_adapter<br/>768 to 128 + LayerNorm + GELU<br/>when text_channel = embeddings]:::model
        TDA[TimeDecayAttention<br/>exp -lambda x elapsed<br/>on sentiment column<br/>Variant A]:::model
        POOL[ChunkAttentionPooler<br/>q . K transpose / sqrt d<br/>values dampened by exp -lambda Delta t<br/>Variant B / Variant C]:::model
        RNN[Recurrent core<br/>LSTM default<br/>GRU / TCN / small Transformer via model_type]:::model
        HEAD[Linear head<br/>close + volatility per step]:::model
    end

    subgraph BANDS["Confidence bands"]
        Z80[Gaussian z = 1.2816<br/>fallback when no manifest]:::out
        CONF[Split-conformal<br/>when forecaster_best.conformal.json present]:::out
    end

    subgraph OUT["AnalyzeResponse"]
        SR[sentiment + score]:::out
        PR[predicted close + volatility]:::out
        SE[forecast series + bands]:::out
        XR[XAI per-sentence highlights]:::out
        CR[multi-axis + credibility cards<br/>currently fixture-driven for v2 axes]:::out
    end

    TXT --> SS
    TXT --> EMB
    DATE --> ED

    SS --> F
    MK --> F
    ED --> F
    EMB --> ADAPT

    F --> TDA
    ADAPT --> POOL
    TDA --> RNN
    POOL --> RNN
    RNN --> HEAD

    HEAD --> Z80
    HEAD --> CONF

    Z80 --> SE
    CONF --> SE
    HEAD --> PR
    SS --> SR
    TXT --> XR
    F --> CR
```

Variant A (time-decay attention on scalar sentiment) is the only variant that converges at the current 2.4k-stance-row corpus. Variants B and C wire in but fail to learn. Their λ_chunk barely moves over 200 epochs. The pattern matches a data-starved negative result rather than an architectural failure, and cross-encoder + cross-fold evidence supports that reading.

→ Architecture rationale: `04_Software_Design_Document.md`. Variant-by-variant ablation tables: `06_Models_and_Methods.md §9` (Retired roads).

---

## 4. Data structure on disk: what each directory means

```mermaid
flowchart TB
    classDef raw fill:#fff7ed,stroke:#c2410c,color:#111
    classDef proc fill:#eff6ff,stroke:#2563eb,color:#111
    classDef art fill:#fdf4ff,stroke:#a21caf,color:#111
    classDef ext fill:#fef9c3,stroke:#a16207,color:#111
    classDef live fill:#f0fdf4,stroke:#16a34a,color:#111

    subgraph RAW["data/ root"]
        JSONS[/per-source JSON<br/>fomc_statements 144<br/>fomc_minutes 148<br/>chair_speeches 173<br/>governor_speeches 553<br/>congressional_testimonies 64<br/>press_conferences 90<br/>beige_book 74<br/>regional_research 17/]:::raw
        PHASE2[/data/raw/phase2/<br/>source_registry.jsonl<br/>21,304 rows ingested across all sources (~92 unlabelled)/]:::raw
    end

    subgraph INTERIM["data/interim/"]
        LBL[/registry_labeled.jsonl<br/>post label_normalization/]:::raw
        QP[/registry_quality_passed.jsonl<br/>post quality_validation/]:::raw
        LLM[/llm_embeddings.parquet<br/>Variant C cache/]:::raw
    end

    subgraph PROCESSED["data/processed/training_package_id/"]
        RN[/registry_normalized.parquet/]:::proc
        SPL[/splits_train_val_test.parquet<br/>walk-forward fold assignment/]:::proc
        FM[/fold_manifest.json/]:::proc
        DM[/dataset_metadata.json/]:::proc
        CE[/chunk_embeddings.parquet<br/>per-chunk CLS embeddings/]:::proc
        QR[/quality_reports/]:::proc
    end

    subgraph ARTS["data/artifacts/"]
        P3[/phase3/<br/>NLP baseline + finetune batch/]:::art
        P4[/phase4_attention/<br/>Variant ablations + holdout_summary/]:::art
        AUD[/pseudo_label_audits/<br/>audit_set.csv<br/>audit_metrics.json<br/>policy_sweep.json/]:::art
        EXP[/experiments/run_id/<br/>pre-run-config + metrics.json + run_manifest.json/]:::art
        ALOG[/audit.log<br/>append-only JSONL<br/>ts run_id action before_hash after_hash/]:::art
    end

    subgraph EXT["data/external/ — staged external corpora"]
        OPF[/op_fed/<br/>opfed_v1.csv 1,044 rows<br/>SOURCES.lock MIT/]:::ext
        GSSE[/gss/<br/>gss_ijcb_2005.pdf<br/>gss_factors.csv 138 rows<br/>gss_surprises.csv 139 rows/]:::ext
        FPB[/financial_phrasebank/<br/>4,846 / 4,217 / 3,453 / 2,264 rows<br/>reserved for continued-pretraining/]:::ext
    end

    subgraph LIVE["live runtime stores"]
        DB[/data/db/fed_pulse.db<br/>SQLAlchemy 2.0<br/>AnalysisRun + AnalysisResult/]:::live
        SCH[/data/schema/labels.yaml<br/>multi-axis schema/]:::live
    end

    JSONS --> PHASE2
    PHASE2 --> LBL
    LBL --> QP
    QP --> RN

    OPF -.->|--include-op-fed| PHASE2
    GSSE -.->|--include-gss-factors| PHASE2

    RN --> SPL --> FM --> DM
    DM --> CE
    CE --> QR
```

The `data/` volume root is mounted as `/data` inside the backend container via `docker-compose.yml`. Most paths below are git-ignored. Only `data/.gitkeep`, `data/schema/labels.yaml`, `data/external/*/SOURCES.lock` provenance files, and the orientation READMEs live in the repo.

→ ER + table layouts: `07_Data_Schema.md`. Volume orientation: `data/README.md` in the code repo.

---

## 5. State of the art on `dev` (2026-05-14)

| Plane | Status |
| --- | --- |
| API surface | 9 endpoints, all with Pydantic response models. OpenAPI snapshot pinned. Async `/analyze` with threadpool offload. |
| Forecaster | 1,635-line file (Phase 7.1 decomposition target). 4 cores via `model_type`. Variant A wins fold-3 holdout by 8% over baseline. Conformal bands when manifest present. |
| NLP encoder | FinBERT-FOMC seed 71 (Phase-4 fine-tune winner, macro-F1 0.6455 on fold-2-test). 6-encoder battery available. |
| Pseudo-label | Chunk-aggregated teacher landed in PR #120. Re-audit + re-ablation against the expanded corpus is the next workflow operation. |
| Conformal | Split-conformal with Lei–Wasserman correction. Manifest persisted alongside checkpoint. Coverage curve via `evaluation/calibration`. |
| Multi-axis | Schema defined (`data/schema/labels.yaml`). Stance axis live, factor/certainty/topic axes scaffold-only. |
| Frontend | Next.js 14 dashboard at `/analyze`. Multi-axis cards, XAI panel, credibility panel (fixture-driven), history, FOMC calendar, watchlist. |
| Observability | structlog with `run_id` ContextVar. Typed error middleware. Append-only JSONL audit log. |
| CI | lint + typecheck + pytest + frontend + vuln-python + vuln-npm jobs. Dependabot weekly. Conventional Commits via gitlint. git-cliff CHANGELOG. |

Open items: GPU re-runs (forecaster alternatives benchmark, Variant C 6-cell ablation, regime-stratified eval, stronger LLM rerun), the multi-axis backend pipeline (#4.7 + #4.8), forecaster decomposition (#7.1), phase-named module cleanup (#7.2), full mypy strict (#7.3), Pandera boundaries (#7.9), Lighthouse + a11y pass (#6.14).

---

## See also

- `01_Progress_Snapshot.md`: current status, latest results, open risks.
- `03_System_Architecture.md`: C4 diagrams + component boundaries.
- `04_Software_Design_Document.md`: service-level rationale.
- `06_Models_and_Methods.md`: technical backlog with hyperparameter tables.
- `07_Data_Schema.md`: full eight-table ER and filesystem layout.
- `08_Test_and_Verification_Plan.md`: evaluation protocol, walk-forward splits.
- `11_ML_Lifecycle.md`: the strategic-plan version of section 2 above.
- `13_External_Corpora_Inventory.md`: full catalogue of labelled corpus candidates.
- `docs/REPO_TOUR.md` in the code repo: single-page code walkthrough.
