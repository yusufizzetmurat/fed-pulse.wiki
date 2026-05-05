# ML Lifecycle

End-to-end view of the data, training, and evaluation flow as of the 2026-05-05 scope extension. This page is the single overview that ties together the offline pipeline (`03_System_Architecture.md` §6), the deep-learning workstreams (`06_Deep_Learning_Roadmap.md`), and the evaluation surface (`08_Test_and_Verification_Plan.md`).

## Diagram

```mermaid
flowchart TB
    classDef source fill:#fff7ed,stroke:#c2410c,color:#111
    classDef stage fill:#eff6ff,stroke:#2563eb,color:#111
    classDef store fill:#f1f5f9,stroke:#475569,color:#111
    classDef model fill:#f0fdf4,stroke:#16a34a,color:#111
    classDef eval fill:#fdf4ff,stroke:#a21caf,color:#111
    classDef out fill:#fef2f2,stroke:#b91c1c,color:#111

    subgraph DA["1. Data acquisition"]
        direction TB
        S_FED[/FOMC text and Fed-adjacent corpus<br/>chair and governor speeches<br/>Congressional testimony<br/>press conferences<br/>regional research and Beige Book/]:::source
        S_MKT[/Yahoo Finance<br/>market history/]:::source
        S_KG[/Kaggle and Hugging Face<br/>labelled FOMC sentiment corpora/]:::source
        S_FPB[/Financial PhraseBank<br/>FiQA and SemEval-2017/]:::source
        SCRAPE[scraper.py and<br/>per-source adapters]:::stage
        S_FED --> SCRAPE
    end

    subgraph IN["2. Ingestion and normalisation"]
        direction TB
        ING[source_ingestion<br/>+ source_type tagging]:::stage
        NORM[label_normalization]:::stage
        QUAL[quality_validation<br/>+ near-dup filter]:::stage
        REG[(source_registry.jsonl)]:::store
        ING --> REG --> NORM --> QUAL --> REG
    end

    subgraph PL["3. Pseudo-labelling and audit"]
        direction TB
        T[Teacher<br/>FinBERT-FOMC seed 71]:::model
        J[Judge<br/>Gemini 2.5 Pro]:::model
        G[Gating policy<br/>confidence-only<br/>teacher-judge conjunction<br/>judge-only]:::stage
        A[100-row audit<br/>human + judge<br/>>= 0.90 precision gate]:::eval
        T --> G
        J --> G
        T --> A
        J --> A
        A -->|pass| G
    end

    subgraph TP["4. Training package"]
        direction TB
        PKG[training_package_builder]:::stage
        PKG_A[(processed/&lt;package_id&gt;/)]:::store
        DAPT[Domain-adaptive<br/>continued pretraining<br/>FinBERT × labelled<br/>financial corpora]:::model
        PKG --> PKG_A
    end

    subgraph TR["5. Model training"]
        direction TB
        FT[Encoder fine-tune batch<br/>5-6 encoders × 5 seeds<br/>BERT-base, DistilBERT,<br/>FinBERT, FinBERT-FOMC,<br/>FOMC-RoBERTa, DeBERTa-v3]:::model
        FT_A[(artifacts/phase3/<br/>finetune_batch/)]:::store
        FC[ForecasterModel<br/>LSTM / GRU / TCN / small Transformer<br/>+ Variant A — time-decay sentiment<br/>+ Variant B — FinBERT chunk attention<br/>+ Variant C — LLM embeddings]:::model
        FC_A[(artifacts/forecaster/)]:::store
        FT --> FT_A
        FC --> FC_A
    end

    subgraph EV["6. Evaluation"]
        direction TB
        HO[Forecaster holdout<br/>fast / quick_train / real_train<br/>× 5 seeds]:::eval
        REG_E[Regime-stratified eval<br/>calm / shock / hike windows]:::eval
        CAL[80% band calibration<br/>+ λ sweep + learnable λ]:::eval
        SRC[Source-type stratified<br/>analysis on the expanded<br/>fine-tune batch]:::eval
        LLM[LLM zero-shot baseline<br/>rerun on the official seeds]:::eval
    end

    subgraph OBS["7. Observability and reporting"]
        direction TB
        LS[(LangSmith<br/>traces + auto-evals + datasets<br/>+ annotation queue)]:::store
        SNAP[Progress Snapshot<br/>+ result tables]:::out
        THESIS[Project document<br/>+ poster + demo<br/>+ source bundle]:::out
    end

    S_MKT --> ING
    S_KG --> ING
    SCRAPE --> ING
    S_FPB --> DAPT

    QUAL --> T
    QUAL --> J
    G --> REG
    QUAL --> PKG

    PKG_A --> FT
    DAPT --> FT
    FT -.->|new teacher<br/>if winner changes| T
    PKG_A --> FC
    FT_A -->|encoder embeddings| FC

    FC_A --> HO
    FC_A --> REG_E
    FC_A --> CAL
    FT_A --> SRC
    PKG_A --> LLM
    J -. same model,<br/>second use .-> LLM

    J -.->|trace| LS
    LLM -.->|trace| LS

    HO --> SNAP
    REG_E --> SNAP
    CAL --> SNAP
    SRC --> SNAP
    LLM --> SNAP
    SNAP --> THESIS
    LS --> THESIS
```

## How to read it

1. **Data acquisition.** Three parallel source streams: FOMC and Fed-adjacent text scraped from `federalreserve.gov`, market history from Yahoo Finance, and labelled FOMC sentiment corpora from Kaggle / Hugging Face. Financial PhraseBank and similar labelled financial-sentiment corpora feed the optional domain-adaptive pretraining branch only — they do not appear in the evaluation surface.
2. **Ingestion and normalisation.** All scraped and labelled rows land in `source_registry.jsonl` with a `source_type` tag. `label_normalization` and `quality_validation` keep the registry the single source of truth; the near-dup filter runs on every change.
3. **Pseudo-labelling and audit.** The teacher (FinBERT-FOMC seed 71) and the judge (Gemini 2.5 Pro) score every unlabelled registry row independently. Three gating policies produce three candidate pseudo sets. A 100-row audit (human gold + judge double-annotation) gates the policy that goes into training; ≥0.90 teacher precision is the publication gate.
4. **Training package.** `training_package_builder` cuts versioned packages from the registry. Pseudo rows are tagged `label_origin = "pseudo"` and excluded from the reporting holdout per `benchmark-policy.md`. The optional domain-adaptive pretraining produces an alternative encoder checkpoint that fine-tuning can start from.
5. **Model training.** Two parallel branches: encoder fine-tune batch (5–6 encoders × 5 seeds) and forecaster training (LSTM / GRU / TCN / small Transformer × Variants A, B, C). Encoder embeddings feed Variants B and C of the forecaster.
6. **Evaluation.** Forecaster holdout across the three runtime modes, regime-stratified slicing, calibration audit on the 80% bands, source-type stratified analysis on the encoder batch, and the LLM zero-shot baseline rerun (using the same Gemini model that served as judge in step 3).
7. **Observability and reporting.** LangSmith traces every LLM call (judge, zero-shot baseline, embedding-API precompute) and hosts the audit dataset and its auto-evaluators. `01_Progress_Snapshot.md` aggregates the result tables; the project document is the final assembly.

## Where each work item plugs in

- #36 — `source_type` schema → step 2.
- #31 — pseudo-labelling pipeline → step 3, teacher arm.
- #37 — LLM-as-judge → step 3, judge arm and gating policies.
- #42 — LangSmith → step 7, instruments steps 3, 5 (Variant C precompute), 6 (LLM zero-shot).
- #32 — Fed-adjacent ingestion → step 1 with new sources, step 2 with new `source_type` values.
- #43 — encoder battery → step 5, fine-tune branch.
- #33 — domain-adaptive pretraining → step 4, optional branch.
- #41 — Variant C → step 5, forecaster branch.
- #26 — forecaster alternatives (GRU / TCN / Transformer) → step 5, forecaster branch.
- #39 — Variant B re-run on the expanded corpus → step 5, forecaster branch.
- #27 — regime-stratified eval → step 6.
- #28 — calibration and λ sweep → step 6.
- #29 — forecaster holdout → step 6.
- #40 — source-type stratified analysis → step 6, depends on #36 and #43.
- #38 — stronger LLM zero-shot baseline → step 6, second use of the judge model from step 3.

## Reference

- Architecture and component boundaries: `03_System_Architecture.md`.
- Workstream-level technical backlog with hyperparameters and risks: `06_Deep_Learning_Roadmap.md`.
- Evaluation protocol, walk-forward folds, regime windows: `08_Test_and_Verification_Plan.md`.
- Risk register: `09_Risk_Register.md`.
