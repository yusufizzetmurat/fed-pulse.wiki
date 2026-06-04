# Fed Pulse

Fed Pulse forecasts short-horizon equity-volatility regimes from FOMC communication and market history. The project is an SWE 599 study at Boğaziçi University and runs live at [fedpulse.yusufizzetmurat.com](https://fedpulse.yusufizzetmurat.com/). The code repository is [yusufizzetmurat/fed-pulse](https://github.com/yusufizzetmurat/fed-pulse); this wiki holds the design, research, and engineering documentation.

The system fuses a 77-dimensional input vector (credibility scores, monetary-policy surprise components, multi-axis stance, realised-volatility horizons, cross-asset close levels, linguistic and LLM-extracted features) with eight registered forecaster architectures (`lstm`, `lstm_attn`, `gru`, `tcn`, `transformer`, `dlinear`, `informer`, `tft`). The headline target is a three-class volatility-regime classifier on `forward_realized_vol_10d` with per-fold quantile cutoffs; an ensembled QLIKE-DLq head provides the RV point forecast.

## Headline result

Across walk-forward splits and the corner ablations logged in pages 16–26, a HAR-tercile classifier on past realised volatility beats every text+market fusion model evaluated so far at the 10-day horizon. FOMC text is descriptive of policy stance and credibility but is not predictive of short-horizon vol regimes under the current supervision regime. The repository ships the negative result with full reproducibility artefacts rather than overclaiming a text edge that does not generalise.

## Live system

- Deployment: [fedpulse.yusufizzetmurat.com](https://fedpulse.yusufizzetmurat.com/)
- Eight frontend pages: workspace (index), decisions, cross-bank, history, calendar, performance, research (Labs), settings
- Per-fold replay-mode pinned checkpoints with conformal prediction bands
- About 1,102 passing tests (unit, property, contract, regression)

## Research questions

1. Does FOMC-text fusion improve short-horizon volatility forecasts beyond a HAR baseline on the same split protocol?
2. Is forecast quality stable across volatility regimes and across central banks?
3. What is the latency cost of runtime adaptation versus checkpoint inference?

## Done criteria

- Every compared model uses the same official split and seed policy.
- Reports carry quality and latency metrics tagged with the version IDs declared in [`benchmark-policy`](https://github.com/yusufizzetmurat/fed-pulse/blob/dev/docs/benchmark-policy.md).
- Artefacts are versioned and reproducible from the pinned canonical DAPT encoder revision.

## Read the wiki

### Current state

| Page | Scope |
| --- | --- |
| [01 Progress Snapshot](01_Progress_Snapshot) | Latest status, results, and open risks |

### Specification

| Page | Scope |
| --- | --- |
| [02 Software Requirements Specification](02_Software_Requirements_Specification) | Functional and non-functional requirements with Implemented / Planned / Stretch tags |
| [03 System Architecture](03_System_Architecture) | Three-tier view, component boundaries, data flow |
| [04 Software Design Document](04_Software_Design_Document) | Service-level design against the reference commit |
| [07 Data Schema](07_Data_Schema) | Eight-table target schema and filesystem layout |
| [12 Architecture Decision Records](12_Architecture_Decision_Records) | Accepted decisions from ADR-0001 onward |

### Engineering

| Page | Scope |
| --- | --- |
| [08 Test and Verification Plan](08_Test_and_Verification_Plan) | Walk-forward splits, regime windows, contract tests |
| [11 ML Lifecycle](11_ML_Lifecycle) | Data, training, and evaluation lifecycle |
| [14 Pipelines at a Glance](14_Pipelines_at_a_Glance) | Online inference, offline training, forecaster internals, on-disk layout |
| [15 Data Integrity Report](15_Data_Integrity_Report) | Leakage audits, fold-boundary checks, parquet schema drift |

### Models and methods

| Page | Scope |
| --- | --- |
| [06 Models and Methods](06_Models_and_Methods) | Forecaster backlog, encoder choices, head architectures |

### Risk, references, corpora

| Page | Scope |
| --- | --- |
| [09 Risk Register](09_Risk_Register) | IEEE-style risk table with mitigations |
| [10 References and Citations](10_References_and_Citations) | Bibliography with BibTeX and dataset access terms |
| [13 External Corpora Inventory](13_External_Corpora_Inventory) | Catalogue of candidate labelled sources |

### Research findings

| Page | Scope |
| --- | --- |
| [16 Intraday Pivot Negative Result](16_Intraday_Pivot_Negative_Result) | Intraday-horizon experiment outcome |
| [17 Dense Forecasting and FOMC Text Verdict](17_Dense_Forecasting_and_FOMC_Text_Verdict) | Dense-forecast head and text-channel verdict |
| [18 Related Work: Text-Market Fusion](18_Related_Work_Text_Market_Fusion) | Literature comparison for text+market fusion |
| [19 Project History](19_Project_History) | Long-form record of the experimental arc |
| [20 Gated Fusion + InfoNCE Null](20_Gated_Fusion_InfoNCE_Comprehensive_Null) | Gated fusion and contrastive-objective ablations |
| [21 QLIKE Beats HAR Production Forecaster](21_QLIKE_Beats_HAR_Production_Forecaster) | QLIKE-DLq head selection and HAR comparison |
| [22 Follow-up Ablations: Surprise, Drift, Architecture](22_Followup_Ablations_Surprise_Drift_and_Architecture) | MP-surprise and architecture sweeps |
| [23 Late-Fusion Rebuild Null Confirmation](23_LateFusion_Rebuild_Null_Confirmation) | Late-fusion re-baseline result |
| [24 Volume Head and Stance Resolution](24_Volume_Head_and_Stance_Resolution) | Volume-target head and stance-axis resolution |
| [25 Text Alpha Search: Corners A, B](25_Text_Alpha_Search_Corners_A_B) | Targeted corner ablations for text alpha |
| [26 Edge Pushes: Reverse Direction and Stance Validity](26_Edge_Pushes_Reverse_Direction_and_Stance_Validity) | Reverse-direction probe and stance-validity check |
