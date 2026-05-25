# Fed Pulse

Short-horizon market forecasting from FOMC communication and market history. SWE 599 project at Boğaziçi University.

Code: [yusufizzetmurat/fed-pulse](https://github.com/yusufizzetmurat/fed-pulse). This wiki holds the planning, design, and research docs; the code repo holds the executable contracts (`benchmark-policy`, `data-and-training-contracts`, `run-templates`).

## Objective

Evaluate whether FOMC-text signals improve short-horizon market forecasts, and whether runtime adaptation is worth its latency / compute cost.

## Research questions

1. Does adaptation outperform static inference under the same split protocol?
2. What is the runtime cost (`p50`, `p95`, adaptation time)?
3. Is forecast quality stable across different market regimes?

## Scope

- **In scope:** forecasting pipeline, adaptation policy, evaluation, reproducibility, text + market feature integration.
- **Out of scope:** macroeconomic theory as a primary contribution.

## Runtime modes

- `fast` — checkpoint inference.
- `quick_train` — short bounded adaptation before inference.
- `real_train` — asynchronous training with longer history (252 trading days).

## Done criteria

- Every compared model uses the same official split + seed policy.
- Reports include quality and latency metrics with the version IDs declared in [Benchmark policy](https://github.com/yusufizzetmurat/fed-pulse/blob/dev/docs/benchmark-policy.md).
- Artifacts are versioned and reproducible.

## Start here

- [Pipelines at a Glance](14_Pipelines_at_a_Glance) — focused diagrams (online inference, offline training, forecaster internals, data structure on disk). Read this first if you want to grasp the system in five minutes.
- [Progress Snapshot](01_Progress_Snapshot) — current status, latest results, open risks.
- [Project Plan](05_Project_Plan) — phase roadmap and milestones.
- [Finalization Roadmap](16_Finalization_Roadmap) — four-panel dashboard plan from 2026-05-25 to 2026-06-05 submission.
- [Deep Learning Roadmap](06_Deep_Learning_Roadmap) — technical backlog.
- [ML Lifecycle](11_ML_Lifecycle) — strategic-scope view of data, training, evaluation (planning-era detail).

## Specification

- [Requirements](02_Software_Requirements_Specification) — functional + non-functional, each tagged Implemented / Planned / Stretch.
- [System Architecture](03_System_Architecture) — three-tier view, component boundaries, data flow.
- [Software Design Document](04_Software_Design_Document) — service-level design matching the reference commit.
- [Data Schema](07_Data_Schema) — target eight-table schema, filesystem layout.

## Verification, risk, decisions

- [Test and Verification Plan](08_Test_and_Verification_Plan) — evaluation protocol, walk-forward splits, regime windows.
- [Risk Register](09_Risk_Register) — IEEE-style risk table with mitigations.
- [Architecture Decision Records](12_Architecture_Decision_Records) — accepted decisions from 0001 onward.

## Research artefacts

- [External Corpora Inventory](13_External_Corpora_Inventory) — catalogue of candidate labelled sources (TDW, GSS, Aruoba-Drechsel, Cieslak-Schrimpf, Hansen-McMahon, Lucca-Trebbi, Shapiro-Wilson, Bauer-Bernanke-Milstein) with accessibility status.

## References

- [References and Citations](10_References_and_Citations) — bibliography with BibTeX and dataset access terms.
