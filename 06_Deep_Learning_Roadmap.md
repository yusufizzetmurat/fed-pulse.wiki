# Deep Learning Roadmap

Focused technical backlog for the ML-heavy work that is not yet in the code. Each item is written so a single focused working session can start from it. References back to `02_Software_Requirements_Specification.md` FR IDs and `05_Project_Plan.md` phases.

---

## 1. Attention over chunk embeddings with elapsed-time exponential decay

Maps to FR-23, FR-24, Phase 4.

### 1.1 Problem

The current `FeatureVector` uses the scalar sentiment score and a scalar `elapsed_time / 30` as two independent input features. This gives the LSTM no way to down-weight an old document on its own. It has to learn the interaction from data, which on a small corpus is unreliable. The cleaner approach is to impose the decay as a structural prior on the text-side representation before it meets the LSTM.

### 1.2 Formulation

Let `e(chunk_i)` be the embedding of the `i`-th 480-token chunk (taken from the final hidden state of the sentiment model for that chunk), and let `Δt_i` be the calendar days between the market row being scored and the document date.

The decay coefficient is

```
α(Δt_i) = exp(-λ · Δt_i)
```

with `λ > 0`. Two variants are in scope:

- **Variant A (scalar decay on sentiment).** Apply the decay to the existing scalar feature: `feature_1 := sentiment_score · α(Δt)`. No chunk-level embeddings needed. Cheap to implement; nearest to the current code.
- **Variant B (decay inside attention).** Build a single text representation via scaled-dot-product attention over chunks:

  ```
  q       = learned [1, d]
  K       = [e(chunk_i)]            shape [n_chunks, d]
  V       = [α(Δt) · e(chunk_i)]    shape [n_chunks, d]
  text_repr = softmax(q K^T / √d) V
  ```

  The decay lives in the values, not the keys, so attention still attends on content relevance. The pooled `text_repr` is concatenated to the feature vector (dimension expands from 6 to `6 + d`).

### 1.3 Hyperparameter choices

- `λ`: start with a fixed `λ = 1/30` (so an elapsed week has a coefficient ≈ 0.79, a month ≈ 0.37). Promote `λ` to a learnable scalar clamped to `[1e-4, 1]` once the fixed-`λ` variant converges.
- Embedding dimension `d`: use the sentiment model's hidden size (768 for `fomc-roberta`). Reduce via a learned `Linear(768, 64)` projection before concatenation so the LSTM input stays small.
- Attention query `q`: a single learned vector, not per-sample. A cross-attention over time-series state (`q` from LSTM hidden) is post-project work.

### 1.4 Work breakdown

1. Add `services/text_encoder.py` that wraps the sentiment model's backbone and returns both the scalar sentiment and a list of chunk embeddings. Roughly 80 lines.
2. Add a `use_attention` flag and optional `text_embedding` field to `FeatureVector`. Keep pure-LSTM default so nothing regresses.
3. Introduce `AttentionPooler` module in `forecaster.py` with Variant B. Gate by `use_attention`.
4. Change the training loop to accept optional text embeddings; everything else is unchanged.
5. Ablation: run the reporting holdout with Variant A only, Variant B only, both off, and both on. Expect four `metrics.json` files.
6. UI: add `series.attention_weights: [{chunk_text, weight}]` to `AnalyzeResponse`; render as a heatmap beside the sentiment card.

### 1.5 Risks

- Small corpus → attention collapses to uniform weights. Mitigation: start with Variant A before Variant B.
- Embedding extraction adds latency. Mitigation: cache chunk embeddings per document id in memory; `fast` mode stays under 4 s p95.
- `λ` too aggressive → model ignores text. Mitigation: log the mean realized decay per batch and watch it against validation loss.

### 1.6 Evidence needed in the project

- Table: combined RMSE and directional accuracy for the four variants on the reporting holdout.
- Figure: attention heatmap for 2–3 representative documents.
- Figure: learned (or swept) `λ` against validation loss.

---

## 2. Expanding the training corpus (labelled breadth + pseudo-labels + domain pretraining)

Maps to FR-25, Phase 6.

The labelled corpus is the single biggest constraint on Phase-3 and Phase-4 results, so Phase 6 pulls three independent levers.

**Lever 1: pseudo-labelling.** The scraped FOMC text on disk is roughly 4× the labelled corpus. Pushing it through a calibrated teacher (the Phase-4 fine-tune winner) and keeping only high-confidence predictions promotes it to training data. Rules and audit are in §2.1–§2.3 below.

**Lever 2: Fed-adjacent sources.** The Federal Reserve publishes a wider body of policy-analysis text with the same hawkish-dovish-neutral structure: chair and governor speeches, Congressional testimony transcripts, press-conference opening statements and Q&A, regional Fed bank research notes, and the Beige Book. These plug into the existing ingestion pipeline with a per-source adapter. New rows are tagged by `source_type` so regime-stratified analysis can filter them in or out. Same fold manifest, same seeds, same evaluation surface.

**Lever 3: domain-adaptive continued pretraining.** Araci's FinBERT was built by continuing the pretraining of BERT on Reuters TRC2 and fine-tuning on Financial PhraseBank. That recipe is directly transferable: we can re-run it with any combination of labelled financial sentiment corpora (Financial PhraseBank, FiQA, SemEval-2017 Task 5, TRC2) to push the encoder further into financial-domain vocabulary before our FOMC fine-tuning step. This is a methods-level lever, not a new evaluation corpus, so it does not touch the benchmark policy. Useful if the Phase-4 fine-tune full batch plateaus and we need a stronger starting point.

### 2.1 Problem

The scraper can pull every FOMC statement and minutes passage from 1994 onward, but labels only exist for the Trillion Dollar Words / Kaggle slices. The rest is unlabelled. If the teacher model is calibrated, self-training could expand the labelled set without a manual annotation effort.

### 2.2 Pipeline

```
scraped text ─▶ teacher (winner of FR-27) ─▶ keep if max_score ≥ τ ─▶ label_origin="pseudo" ─▶ source_registry.jsonl
                                                     │
                                                     └─▶ reject and log
```

Rules (all required by `fed-pulse/docs/benchmark-policy.md`):

- `τ` default 0.85. Swept in `{0.75, 0.85, 0.95}` for a paragraph in the project on the precision/recall trade.
- Pseudo rows are excluded from the reporting holdout.
- Near-duplicate filter runs after pseudo labels are added so a pseudo copy of a labelled passage cannot leak the label back into the training side of a fold.
- Each pseudo row records `teacher_model_id` and `teacher_model_version` for traceability.

### 2.3 Audit

Before the pseudo corpus enters any training package, manually label 100 pseudo rows and measure agreement. Require precision ≥ 0.90 on the audit sample. Record the audit output under `artifacts/pseudo_label_audits/`.

### 2.4 Work breakdown

1. `backend/app/data/pseudo_labeling.py` with CLI `python -m app.data.pseudo_labeling --teacher <model_version> --threshold 0.85`.
2. Extend `training_package_builder` to propagate `label_origin` into the quality report.
3. Audit sheet template under `docs/pseudo-label-audit-template.md`.

---

## 3. LLM zero-shot sentiment benchmark

Maps to FR-26, Phase 4.

### 3.1 Problem

The project contrasts embedding+LSTM with an LLM zero-shot baseline. Without the latter there is no independent evidence that fine-tuning small transformers is worth the effort.

### 3.2 Prompt template

Pinned in `prompts/llm_zero_shot_hawkish_dovish.txt`. Minimal and deterministic.

```
You classify U.S. Federal Open Market Committee passages by monetary-policy tone.
Tone is exactly one of: hawkish, dovish, neutral.
Return only the tone word, lowercased, with no punctuation, no explanation.

Passage:
<<<
{passage}
>>>

Tone:
```

Decoding: temperature 0, max output tokens 4, regex parse `^(hawkish|dovish|neutral)$` on the first non-whitespace token. Anything unparseable is mapped to `neutral` and counted as a parse failure.

### 3.3 Runner shape

`backend/app/data/llm_zero_shot_execution.py` with the same CLI shape as `phase3_training_execution.py`. Reads the same `registry_normalized.jsonl` and `fold_manifest_expanding_walk_forward.json`. Emits a `metrics.json` with the same schema so the aggregator in §4 treats it as just another model key (`llm_<vendor>_<model>_<prompt_version>`).

### 3.4 Candidate LLMs

Any API-accessible model that meets the policy in `fed-pulse/docs/benchmark-policy.md` and can be pinned by version. Exact vendor choice is not a project decision; the prompt template and the evaluation protocol carry the rigour. Budget caps and rate limits are configured via environment variables (the first case where the backend reads env vars. A `[Stretch]` that becomes necessary here).

### 3.5 Work breakdown

1. New module `llm_zero_shot_execution.py`.
2. Prompt file pinned and versioned (`prompt_v1`, `prompt_v2` bump on any change).
3. Dry-run mode that prints the first 10 prompts without calling the API.
4. Results committed under `artifacts/llm_zero_shot/`.

---

## 4. Multi-model comparison report

Maps to FR-27.

### 4.1 Goal

One `report.md` and `report.json` under `artifacts/reports/<report_id>/` that aggregates the Phase-3 results and the LLM zero-shot results into a single table with mean ± std across seeds and a winner per the benchmark policy.

### 4.2 Aggregation rule

Directly from `fed-pulse/docs/benchmark-policy.md`:

1. Macro-F1 (higher is better).
2. Worst-class F1 (higher is better).
3. Latency p95 (lower is better, tie-break).

Report must include: protocol id, dataset/feature/model/training-package version ids, runtime mode per run, fold/seed summary, mean ± std per metric, raw per-run rows, known deviations.

### 4.3 Work breakdown

1. `backend/app/data/benchmark_report.py` walks `artifacts/phase3/` and `artifacts/llm_zero_shot/`.
2. One `report.json` per aggregation; `report.md` is generated from it (not hand-edited).
3. Winner block printed at the top.

---

## 5. Integration order and why

1. **Attention + decay (Phase 4).** Primary project contribution, biggest source of novelty.
2. **NLP expansion (Phase 4), in parallel with attention.** Extend the fine-tune pilot (`phase3_finetune_pilot.py`, already committed for two encoders on fold 2 seed 11) to all three encoders and all five official seeds. Add the LLM zero-shot baseline (§3) and an embedding-model comparator (sentence-transformers or equivalent). Runs on the existing normalised registry and fold manifest.
3. **Forecaster alternatives (Phase 5).** GRU, TCN, and a small Transformer against the LSTM baseline on identical folds and seeds.
4. **Corpus expansion (Phase 6).** Three levers as in §2: pseudo-labelling the scraped rows, ingesting Fed-adjacent sources through the existing pipeline, and (optional) a round of domain-adaptive continued pretraining on Financial PhraseBank and similar labelled corpora. Pseudo rows carry `label_origin = "pseudo"` and stay out of the reporting holdout.

## 6. Status update (2026-04-19)

- Phase-3 zero-shot harness is seeded and produces reproducible per-seed artefacts. Sanity baselines (majority, random) land in the same aggregate.
- Two fine-tune pilots have landed: FinBERT (macro-F1 = 0.603) and FinBERT-FOMC (macro-F1 = 0.593) on the 167-row fold-2 test slice at seed 11. Both clear every sanity baseline and every zero-shot row. Two different checkpoints in the same neighbourhood after a short fine-tune indicates the lift is about training on the data, not the specific encoder.
- Phase 4 has three explicit workstreams: (a) attention + decay, (b) fine-tune full batch across all encoders and seeds, (c) LLM zero-shot + embedding-model comparator.
- Phase 6 has been promoted from "stretch" to a named phase in `05_Project_Plan.md`, with pseudo-labelling, Fed-adjacent sources, and the optional Financial-PhraseBank-style domain pretraining as the three levers.

## 7. Metrics to report

Across all items in this roadmap, the project will report:

- Forecasting: combined RMSE, close RMSE, volatility RMSE, MAPE, directional accuracy, calibration error on 80% bands.
- Classification: macro-F1, weighted-F1, accuracy, per-class P/R/F1.
- Runtime: p50, p95 latency; adaptation time; peak memory where available.

Each metric table is faceted by regime (pre-2020, 2020 shock, 2022 hikes) per `08_Test_and_Verification_Plan.md §3`.
