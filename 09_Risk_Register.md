# Risk Register

IEEE-style risk table for the Fed Pulse project. Updated each review cycle. Last reviewed: 2026-04-18.

Likelihood and impact are 1–5. Exposure = Likelihood × Impact. Anything ≥ 12 is flagged as a top risk.

---

## Top risks (exposure ≥ 12)

| ID | Category | Description | L | I | Exp | Mitigation | Owner | Status |
|---|---|---|---|---|---|---|---|---|
| R-01 | Schedule | Attention + decay prototype slips past 2026-05-03, compressing project-writing time. | 4 | 4 | 16 | Keep the pure-LSTM baseline as the fallback; start the attention work the day the Phase-3 batch ships; time-box Variant B implementation to three working days before falling back to Variant A. | Yusuf | Open |
| R-02 | Data | Phase-3 batch fails or produces corrupt `metrics.json` close to the progress report deadline. | 3 | 5 | 15 | Run a smoke batch first (`make train-smoke`) before the official batch; verify each `metrics.json` loads cleanly; keep 48 hours of buffer before 2026-04-19. | Yusuf | Open |
| R-03 | Reproducibility | Checkpoint files, processed data, and experiment artefacts are not committed; a reviewer cannot reproduce the project numbers. | 4 | 3 | 12 | Publish a release tag on `fed-pulse` that includes the reporting-holdout training package and the final checkpoints; document the release in `10_References_and_Citations.md`. | Yusuf | Open |
| R-04 | Reviewer availability | Project reviewer unavailable in the final two weeks around submission. | 3 | 4 | 12 | Draft the full project by 2026-05-03; send the first complete draft before the progress report so feedback overlaps with the review window. Confirm reviewer availability dates at the 2026-04-19 checkpoint. | Yusuf | Open |

## Other tracked risks (exposure 6–11)

| ID | Category | Description | L | I | Exp | Mitigation | Owner | Status |
|---|---|---|---|---|---|---|---|---|
| R-05 | Modelling | Small labelled corpus → attention weights collapse to uniform. | 3 | 3 | 9 | Start with Variant A (scalar decay on sentiment); only introduce Variant B after baseline convergence; monitor attention entropy during training. | Yusuf | Open |
| R-06 | External dependency | Yahoo Finance rate-limits or changes its API shape. | 3 | 3 | 9 | The service already retries with holiday fallback; add a local CSV cache (`data/market_cache/`) as a Phase-5 item so the project demo does not need the network. | Yusuf | Open |
| R-07 | Licence | `hf_fomc_communication` terms (research-only) misused in the committed artefacts. | 2 | 4 | 8 | Contract already carries `license_scope`; enforcement check in `training_package_builder` must refuse to include research-only rows in any redistribution package. | Yusuf | Open |
| R-08 | Data drift | FOMC page layout changes on `federalreserve.gov`, scraper silently returns incomplete records. | 2 | 4 | 8 | Snapshot-test the scraper against a committed fixture (`tests/data/fomc_snapshot_2026-04.html`); add an assertion on expected record count per year. | Yusuf | Planned |
| R-09 | Hardware | RTX 4080 insufficient for planned experiments during a long training run (OOM, thermal). | 2 | 4 | 8 | Gradient accumulation already available in `train_model`; reduce batch size on retry; keep the CPU profile working for Phase-5 runs that do not need speed. | Yusuf | Open |
| R-10 | Pipeline | Near-duplicate filter too aggressive or too lax, affecting fold purity. | 2 | 4 | 8 | Include the near-dup threshold and the per-fold count in every `dataset_metadata.json`; sweep `{0.95, 0.97, 0.99}` once and commit the sweep result. | Yusuf | Open |
| R-11 | Scope | LLM zero-shot benchmark pulled into scope without time to execute cleanly. | 2 | 4 | 8 | LLM zero-shot runner is now a Phase 4 deliverable alongside fine-tune full batch, attention + decay, and embedding comparator. Triage order inside Phase 4: fine-tune full batch first, then attention + decay, then LLM zero-shot, then embedding comparator. | Yusuf | Open |
| R-12 | Latency | `fast` mode p95 drifts above 4 s as attention is added to the request path. | 3 | 2 | 6 | Cache chunk embeddings per document id; precompute text representations for known FOMC docs at start-up. | Yusuf | Open |

## Risks that have been closed

| ID | Description | Closed date | Resolution |
|---|---|---|---|
| R-C1 | From-scratch BERT exhausts the single-GPU budget. | 2026-03-26 | Fine-tuning only was adopted; from-scratch dropped from scope. |
| R-C2 | Three competing master plans in `SWE599 Project/`. | 2026-04-18 | Consolidated into `05_Project_Plan.md`; other files removed. |
| R-C3 | Documentation split across Turkish and English across 11 files. | 2026-04-18 | Consolidated into 13 English-only files. |

## Cadence

- Re-read this register at every review checkpoint.
- Update likelihood and impact scores immediately when a mitigation lands (move the row out of "top risks" if the new exposure < 12).
- Close risks by moving the row to "closed" and recording the resolution date.
