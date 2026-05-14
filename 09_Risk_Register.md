# Risk Register

IEEE-style risk table for the Fed Pulse project. Updated each review cycle. Last reviewed: 2026-05-14.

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
| R-13 | Encoder contamination | `gtfintechlab/FOMC-RoBERTa` was trained on the Trillion Dollar Words corpus that this project ingests as `hf_fomc_communication`. The 1-epoch smoke macro-F1 of 0.8409 on fold-2-test is almost certainly a test-leak signal. Reporting it as a peer-reviewed encoder result would mislead reviewers. | 4 | 3 | 12 | Exclude `gtfintechlab/FOMC-RoBERTa` from the primary NLP comparison table in the thesis. Cite the contaminated number as a ceiling reference only ("upper-bound for what's achievable on this corpus") in the discussion chapter. The encoder stays in `phase3_finetune_batch.ENCODERS` for completeness but `01_Progress_Snapshot.md §Phase-4 result summary` and the published headline table omit it. Independent encoders (BERT-base, FinBERT, FinBERT-FOMC, DistilBERT, DeBERTa-v3) carry the comparison. Documented in `docs/benchmark-policy.md §Contamination handling`. | Yusuf | Mitigated by policy |
| R-14 | Time coverage gap | Labelled stance corpus ends 2022-01-01 (TDW cutoff). Folds 4 and 5 of the expanding walk-forward carry zero test rows; `wf_fold_3` is the last usable holdout. The post-2022 window — the most market-relevant for thesis defence — has no labelled test slice. | 4 | 3 | 12 | (a) Run the chunk-aggregated teacher from PR #120 on recent FOMC statements (2022-2026); audit a 100-row stratified sample; if precision ≥ 0.90 use as an extended caveated holdout. (b) If the audit fails, document in the discussion chapter as a known limitation; frame post-2022 evaluation as future work; do NOT claim the model generalises to the post-2022 regime. Either path is intellectually honest. | Yusuf | Open |
| R-15 | Source-mix drift | Labelled sources have different stance priors (TDW skews hawkish 49/26/24; Op-Fed skews dovish 59/30/11). A walk-forward fold where train is heavy TDW and val/test is heavy Op-Fed (or vice versa) can let the model learn the source instead of the stance, inflating apparent generalisation. | 3 | 3 | 9 | `build_training_package.py` now emits `source_drift_max` per fold in `fold_manifest_*.json` and `source_drift_max_across_folds` in `dataset_metadata.json` (PR #122). The next data-prep run can either observe drift (`--source-drift-tolerance 0` default) or enforce a 15-percentage-point cap (`--source-drift-tolerance 0.15`). | Yusuf | Mitigated by code |
| R-16 | **TDW label-swap at ingestion (CRITICAL)** | `normalize_labels.py` historically mapped raw TDW class integers to the wrong stance names for two of three classes: `"2" → hawkish` and `"1" → neutral`, but the canonical TDW order is `class 0 → dovish, class 1 → hawkish, class 2 → neutral` (verified 2026-05-14 by reading sample sentences per integer class). Every fine-tune trained on the ingested registry learned the correct class distinctions but with hawkish ↔ neutral names swapped. Live `/analyze` returned "hawkish 0.997" on textbook-neutral input ("Committee will continue to monitor") and "neutral 0.998" on textbook-hawkish input ("rate hikes are warranted"); dovish was unaffected (class 0 mapping was correct). **Macro-F1, accuracy, and any name-independent metric are unchanged** — the model classifies correctly; only the display labels were inverted on two classes. Per-class precision / recall tables in Phase 3 / Phase 4 results have `hawkish` and `neutral` columns swapped throughout. The 91-row chunk-aggregated teacher pseudo-label output (`registry_pseudo_chunk_vote.jsonl`) has the same inversion: rows currently labelled "hawkish" are semantically neutral; rows labelled "neutral" are semantically hawkish; dovish rows are correct. | 5 | 4 | 20 | Fixed at the root in `normalize_labels.py` (HAWKISH_TOKENS gains "label_1"/"1"; NEUTRAL_TOKENS gains "label_2"/"2"). Fixed in `phase3_finetune_pilot.py::LABELS` so future fine-tunes pick up the canonical order. On-disk checkpoints patched in place by `scripts/patch_checkpoint_id2label.py` (model weights unchanged; only `config.json::id2label` and `label2id` swap classes 1 and 2). Regression test `test_normalize_labels_tdw_mapping.py` asserts canonical mapping at the source. Future re-runs are free of this bug; legacy Phase 3 / 4 per-class tables need a hawkish ↔ neutral rewrite when cited in the thesis. | Yusuf | Mitigated by code; thesis interpretation pending |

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
