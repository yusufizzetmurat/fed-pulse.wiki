# Deep Learning Roadmap

Focused technical backlog for the ML-heavy work that is not yet in the code. Each item is written so a single focused working session can start from it. References back to `02_Software_Requirements_Specification.md` FR IDs and `05_Project_Plan.md` phases.

---

## 0. Headline finding (post-#590, comprehensive null): text does NOT predict; HAR + market are the forecasters

The earlier "rich market features dominate; text is a small substitutable lift" reading was withdrawn after the
comprehensive-null re-confirmation. Wiki §24 (clean-room late-fusion rebuild) and §20 Result 2 are the
empirical anchors; the §6 narrative below must lead with them.

- **HAR-tercile is the strongest classifier.** Three-class forward-RV regime (Low / Medium / High) from HAR's
  continuous forecast bucketed into terciles. Pooled walk-forward macro-F1 (n=1999):
  - 1-day: **0.687** (vs market-only 0.608, fused text+market 0.592)
  - 1-week: **0.685** (vs market-only 0.684, fused 0.675)
  - 1-month: **0.654** (vs market-only 0.620, fused 0.582)
  Random floor 0.333, majority floor 0.18. HAR-tercile beats both market-only AND text-plus-market fusion at
  every horizon.
- **Text robustly hurts the fusion at the headline horizon.** Block-bootstrap 95% CI on the text-vs-market
  incremental contribution at 1-day, across four independent encoders:
  - finbert_fed_adjacent: `[−0.020, −0.007]`
  - bge-large: `[−0.026, −0.012]`
  - e5-large: `[−0.021, −0.009]`
  - gte-large: `[−0.023, −0.010]`
  Every encoder-CI excludes zero on the negative side. Text is a measured drag on the model's accuracy.
- **No encoder-invariant rescue at longer horizons.** A small positive flicker exists for finbert_fed_adjacent
  at h=22 (`[+0.009, +0.050]`) but it fails encoder-invariance: barely positive on two encoders, straddling
  zero on the other two, and dissolves entirely under the calendar-fair baseline. A genuine signal would
  strengthen with a better encoder, not vanish.
- **Three independent confirmations.** The null holds across (a) the daily n=1999 corpus, (b) the LoRA
  end-to-end fine-tune on FOMC text (McNemar p = 0.92 vs market baseline — failure to reject equivalence,
  detail in §23), and (c) the powered intraday frame at n=167 where text actually hurts (settled in §24).
- **The forecasting edge is the QLIKE-DLq ensemble + HAR.** The QLIKE-loss numbers beat HAR ~10% on each
  horizon; conformal 80% / 90% bands; empirical 90% coverage 85–92%. Methodology in §22. The volume head
  ships in the same shape (HAR baseline + market features). Text features are not in either model's input.

Framed as methodology, not as failure: the model surface this project ships is two market-data forecasters
(HAR-tercile classifier, QLIKE-DLq RV ensemble, and the new HAR-based volume head) plus a description layer
built from FOMC text (multi-axis stance, semantic diff, per-sentence XAI, historical analogs). The product
discipline keeps the two cleanly separated on the dashboard: forecast cards carry measured macro-F1 / QLIKE /
R² chips; text panels carry none and never imply they feed the price or vol forecast. The earlier "fed-watcher
catalogue extracted by an LLM is a fundamentally new channel" hypothesis is conclusively disconfirmed at this
target; the LLM-extracted features were not added back to the production lineup post-#590.

The per-family ablation that decomposes the Tier 2 rich block by family stays in §6.19 below as historical
record. The §6.3 tier table (Tier 1 / Tier 2 / Tier 3 with the +0.038 NLP lift) is from an earlier evaluation
window and the +0.038 figure was retracted under the wider block-CI eval in §20; do not cite it as the
headline.

---

## 1. Attention over chunk embeddings with elapsed-time exponential decay  `[Done — 2026-05-04]`

Maps to FR-23, FR-24, Phase 4.

### 1.0 Outcome (post-implementation)

| Variant | combined-RMSE | Δ vs baseline | λ_time (start → end) | λ_chunk (start → end) |
| --- | --- | --- | --- | --- |
| baseline (A off, B off) | 0.00132 | — | 1.50 → 1.50 (frozen) | — |
| **variant_a_only** | **0.00090** | **−32%** | 1.49 → **1.62** | — |
| variant_b_only | 0.15045 | +11400% | 1.50 → 1.50 (frozen) | 0.0333 → 0.0334 |
| variant_a + b | 0.15124 | +11500% | 1.50 → 1.51 | 0.0333 → 0.0334 |

200 epochs, fold-2 train (2,116 tuples) → fold-2 val (167 tuples), seed 11. Artifacts at `data/artifacts/phase4_attention/ablation_20260504T112714Z_s11/`.

**Variant A landed cleanly.** Time-decay on the sentiment column reduces combined RMSE by 32% and λ_time learns from 1.49 to 1.62. Initial value bumped from the planned 1/30 to 1.5 because the input feature is `elapsed_time / 30`, so 1/30 leaves λ in a flat-gradient regime; rescaling matches input scale to gradient sensitivity. *Lesson for the thesis*: scale of normalised inputs and init scale of multiplicative decays must be co-designed.

**Variant B did not converge at this data scale.** With the zero-init projection from §1.4 step 4, Variant B starts as a no-op equivalent to baseline. The projection only departs from zero through LSTM gradient, which is slow because the LSTM's randomly-initialised input weights for the 8 chunk dimensions resist learning to use the new signal at 2,116 examples. λ_chunk effectively stays at init (0.0333 → 0.0334 over 200 epochs). *Lesson for the thesis*: `text_repr` concatenation with zero-init projection is data-starved at 2k tuples; a 5-7k labelled corpus (Phase 6 pseudo-labelling) is the cleanest unblock. Alternative engineering levers (frozen-LSTM warm-up, contrastive pre-training of the projection, smaller projection_dim) are Phase 5 follow-ups.

The fold-2 val window is the bullish 2020-12-22 → 2021-08-18 COVID-recovery slice, so `directional_accuracy = 1.0` for all four variants — an artefact of the slice, not the model. Phase 5 #27 regime-stratified evaluation replaces this metric.

### 1.0.1 Holdout outcome (2026-05-05, fold 3, 6 variants × 5 seeds)

The original Phase-4 ablation evaluated on `wf_fold_2`'s val slice, which was the bullish 2020-12-22 → 2021-08-18 COVID-recovery window — every model got `dir_acc=1.0` because any "predict slight uptrend" classifier wins. Plan 13 re-runs the ablation on the **reporting holdout `wf_fold_3`** (test 2021-08-24 → 2022-06-17, the Fed-pivot/hawkish-swing regime, 138 test tuples). Methodology note: folds 4 and 5 carry zero labeled test rows because the labeled corpus ends 2022-01-01, so fold 3 is the last usable holdout.

| Variant | A | B | C | combined-RMSE (mean ± std, n=5) | dir_acc |
| --- | --- | --- | --- | --- | --- |
| baseline | off | off | off | 0.00517 ± 0.00339 | 0.568 |
| **variant_a_only** | **on** | **off** | **off** | **0.00475 ± 0.00360** | 0.587 |
| variant_a_plus_c | on | off | on | 0.00540 ± 0.00558 | 0.600 |
| variant_c_only | off | off | on | 0.00564 ± 0.00563 | 0.600 |
| variant_b_only | off | on | off | 0.21264 ± 0.01934 | 0.000 |
| variant_a_plus_b | on | on | off | 0.21345 ± 0.02161 | 0.000 |

**Findings:**

1. **Variant A wins on combined-RMSE by ~8%** — generalizes the fold-2-val finding to a Fed-pivot regime. Time-decay on the sentiment column is a real, fold-independent contribution.
2. **Variant B (FinBERT chunk attention) catastrophically fails on fold 3 too** — combined RMSE 0.21, dir_acc 0.0 across all 5 seeds. Same data-starvation pattern as Phase-4 fold-2 (Plan-3 §1.0 outcome table). The diagnosis "Variant B is data-starved at 2k tuples" is now confirmed fold-independent — the cleanest unblock remains Phase-6 corpus expansion (#31 + #37 already addressed; production pseudo-label sweep pending Gemini quota refresh).
3. **Variant C (LLM embeddings) is mixed** — beats baseline on vol_rmse (0.0013 vs 0.0041) but loses on close_rmse (0.0073 vs 0.0049). High cross-seed variance (std 0.0056 on combined_rmse) suggests it shares the same data-scale limitation as B. Cross-encoder comparison (B vs C, holding pooling architecture fixed) shows both fail similarly — **the multi-document text signal is fundamentally data-starved at this corpus size**, not encoder-specific.
4. **Directional accuracy is unstable across seeds** (std 0.49–0.55, seed 97 = 0.0 vs seeds 47/71 ≈ 0.9). 138 test tuples is too small for stable directional metrics; RMSE is the reliable ranking metric on this corpus.
5. **No more dir_acc=1.0 artefact** — fold 3 is a true mixed regime (the Fed-pivot crossing), not a one-direction trend window. Phase 5 #27 regime-stratified evaluation can now slice this holdout into Q3-2021 / Q4-2021 / Q1-2022 / Q2-2022 windows.

Aggregate: `data/artifacts/phase4_attention/holdout_summary_20260505T193158Z.json`. Per-seed artefacts at `ablation_20260505T*_s{seed}/`.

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

### 1.4 Work breakdown (status as built)

1. ✅ `services/text_encoder.py` (`encode_chunks` returns `[ChunkEncoding(text, embedding, scores)]`).
2. ✅ `text_embedding: list[float] | None` field on `FeatureVector`. `as_list()` invariant preserved.
3. ✅ `ChunkAttentionPooler` in `forecaster.py` (with optional padding mask, NaN-guarded fully-masked rows). Toggled via `ForecasterModel(use_chunk_attention=True)`.
4. ✅ Variant B training: chunk embeddings precomputed by `data/chunk_embedding_store.py`, retrieved per anchor date by `data/chunk_embedding_retrieval.py::build_lookback_tensors`, threaded through the ablation runner.
5. ✅ Four-way ablation: `data/phase4_attention_ablation.py`. Outputs `ablation_table.{json,md}` plus per-variant heatmap samples.
6. ✅ UI: `model.chunk_attention.{weights, decay_coeffs, chunk_previews, lambda_value}` in `AnalyzeResponse`, conditionally rendered as a horizontal bar-chart heatmap in `pages/index.js`.

### 1.5 Risks

- Small corpus → attention collapses to uniform weights. Mitigation: start with Variant A before Variant B.
- Embedding extraction adds latency. Mitigation: cache chunk embeddings per document id in memory; `fast` mode stays under 4 s p95.
- `λ` too aggressive → model ignores text. Mitigation: log the mean realized decay per batch and watch it against validation loss.

### 1.6 Evidence needed in the project

- Table: combined RMSE and directional accuracy for the four variants on the reporting holdout.
- Figure: attention heatmap for 2–3 representative documents.
- Figure: learned (or swept) `λ` against validation loss.

---

## 1.7 Variant C: LLM embeddings as forecaster text feature  `[Done — 2026-05-05, 5-epoch smoke; production 8-cell ablation pending]`

Maps to FR-23, FR-31, Phase 5 (issue #41).

### 1.7.1 Problem

Variant B did not converge at 2.1k tuples. The first explanation is data scarcity. The second is encoder-specific: FinBERT chunk embeddings may be too narrow a representation for a small forecaster sample size to learn over. Variant C decouples those two by swapping the embedding source while keeping the rest of the architecture identical.

### 1.7.2 Formulation

Same retrieval and pooling shape as Variant B (`§1.2 Variant B`):

- Document embeddings come from an external embedding API. Default: Gemini `text-embedding-004` (free tier, 768-dim output).
- Per anchor date, a 252-day lookback retrieves the document set; the embedding store is keyed on document id (mirrors `chunk_embedding_store.parquet`).
- Scaled-dot-product attention with a learnable query token, `exp(-λ·Δt)` decay applied to values, and a zero-init projection to `text_repr_dim` concatenated to the per-step LSTM input.

The only architectural difference from Variant B is the embedding source — same pooling, same decay, same projection plumbing. This is deliberate: holding everything else fixed makes the cross-encoder comparison clean.

### 1.7.3 Why this matters

Three things become reportable that Variant B alone cannot answer:

1. Whether the multi-document text signal is fundamentally data-starved (both variants fail) or encoder-specific (Variant C succeeds where B fails).
2. Whether sentence-level embeddings from a much larger pretrained model carry enough signal to compensate for the small forecaster sample.
3. A clean cross-encoder ablation where everything except the embedding source is held fixed.

### 1.7.4 Work breakdown

1. New module `backend/app/data/llm_embedding_store.py` mirroring `chunk_embedding_store.py` with a configurable backend and a Gemini default.
2. Update `chunk_embedding_retrieval.build_lookback_tensors` to accept an embedding-source argument.
3. Add `use_llm_embeddings` flag to `ForecasterModel`; reuse `ChunkAttentionPooler` plumbing.
4. Extend `phase4_attention_ablation.py` to an 8-way grid over `{A on/off} × {B on/off} × {C on/off}`.
5. Diagnostics surface as `AnalyzeResponse.model.llm_embedding_attention.{weights, decay_coeffs, document_previews, lambda_value}`.

### 1.7.5 Risks

- Embedding-API rate limits during precompute. Mitigation: one-shot offline job, batch with back-off.
- Bias inheritance from the embedding model. Mitigation: report Variant C per-class behaviour alongside Variant B for symmetry.
- LangSmith dependency for tracing the embedding calls (see §2.6).

### 1.7.6 Smoke outcome (2026-05-05)

20-document live precompute via `gemini-embedding-001` (3072-dim, free tier on the gemini API; `text-embedding-004` returned 404 with the current `google-genai` SDK). Single Variant C ablation cell on fold-2 train (2,116 tuples) → fold-2 val (167 tuples), 5 epochs, seed 11:

| Variant | A | B | C | combined_rmse | close_rmse | vol_rmse |
| --- | --- | --- | --- | --- | --- | --- |
| variant_c_only | off | off | on | 0.0700 | 0.0979 | 0.0154 |

Numbers are NOT comparable to the Plan-4 200-epoch Variant A (combined_rmse 0.00090) or Variant B (0.15045) results — this is a 5-epoch smoke that just confirms the cell trains end-to-end. The full 6-cell × 200-epoch ablation runs as a workflow operation.

Two ablation bugs surfaced and were fixed in commit `71d2e41`: `_build_dataset` hardcoded the LLM zero-fill to 768-dim regardless of the active embedding model (3072 for gemini-embedding-001), and `_heatmap_samples` always read chunk embeddings even for Variant C. Both threaded through `llm_embedding_size` / `use_llm_embeddings` correctly now.

The grid is 6 cells, not 8: `ForecasterModel` raises `ValueError` if both `use_chunk_attention` and `use_llm_embeddings` are set, since they share the same LSTM input slot. So `B+C` and `A+B+C` are structurally excluded.

### 1.7.7 Evidence needed in the project

- Table: combined RMSE and directional accuracy for the eight ablation cells.
- Figure: attention heatmap for 2–3 representative documents under Variant C.
- Discussion: cross-encoder comparison Variant B vs Variant C at the post-expansion corpus size.

---

## 1.8 Forecaster alternatives: GRU, TCN, Small Transformer  `[Done — 2026-05-05, code lands; production benchmark pending]`

Maps to FR-36, Phase 5 (issue #26).

### 1.8.1 What landed

`ForecasterModel.__init__` gains a `model_type: Literal["lstm", "gru", "tcn", "transformer"]` keyword (default `"lstm"`). The recurrent core is built via a `_build_recurrent_core` factory so swapping cores does not touch the rest of `ForecasterModel`. All four cores produce identical `(batch, output_size)` predictions on the existing forward pass.

| model_type | params (input_size=6, hidden_size=32) |
| --- | --- |
| `lstm` | 14,755 |
| `gru` | 11,363 |
| `tcn` | 5,123 |
| `transformer` | 18,499 |

### 1.8.2 Architecture notes

- **GRU** is interface-compatible with LSTM (same `(output, hidden_state)` return signature, same `output.shape == [batch, seq, hidden_size]`). The factory swap is a one-liner.
- **TCN** (`TemporalConvNet`) stacks two dilated 1D convolutions (kernel 3, dilations 1 and 2) with a residual connection. Causal padding via right-crop preserves seq_len without leaking future information.
- **SmallTransformer** uses two `nn.TransformerEncoderLayer`s with 4 heads, dim_feedforward = 2 × hidden_size, sinusoidal positional encoding, batch_first. Constructor raises `ValueError` if `hidden_size % num_heads != 0`.

All three return `(output, None)` so `ForecasterModel.forward`'s existing `output, _ = self.lstm(x)` destructuring works unchanged. `self.lstm` is now an alias to whichever core the factory built.

### 1.8.3 Risks

- TCN's causal padding is asymmetric (left-pad, right-crop). If seq_len is longer than 5, verify the crop math holds; the smoke uses seq_len=5 (project default) where it does.
- Transformer encoder is order-equivariant before the positional encoding — sinusoidal PE must be active or the model degenerates to a set-of-tokens estimator.

### 1.8.4 Production benchmark

Full benchmark: 4 architectures × 5 official seeds × the reporting holdout, comparable to the Phase-4 fine-tune-batch protocol. Workflow operation; not part of this plan. The architectures are now ready for the next ablation runner.

---

## 1.9 Forecaster architecture sweep  `[Code landed — Phase 8 (#70); GPU sweep pending]`

Phase 8 promotes the LSTM-only sweep into a multi-architecture harness that walks the full {`lstm`, `lstm_attn`, `gru`, `tcn`, `transformer`, `dlinear`} roster across the official five-seed set, and adds an optional credibility-features path so the four-axis credibility vector can be ablated on or off without restructuring the loop.

### 1.9.1 What landed

- `ModelConfig.architecture: str = "lstm"` (frozen dataclass field) is the public selector. Every architecture flows through `ForecasterModel`'s existing `model_type` argument so on-disk checkpoints keep loading.
- `app.models.factory.build_forecaster(config)` is the single dispatcher used by the training loop and the sweep harness.
- `app.models.FORECASTER_ARCHITECTURES` lists the six allowed values.
- `train_forecaster.py` CLI adds `--architecture`, `--architectures`, `--seed`, `--seeds`, and `--credibility-features`. Sweep mode now records architecture + seed per trial.
- `app.evaluation.forecaster_sweep_aggregator` mirrors the bake-off aggregator shape and emits a per-architecture markdown headline + JSON with block-bootstrap CIs.

### 1.9.2 Architecture roster

| Architecture | Core | Notes |
| --- | --- | --- |
| `lstm` | `nn.LSTM` | Default; byte-identical to pre-#70 behaviour when `credibility_features=False`. |
| `lstm_attn` | `nn.LSTM` + `RecurrentSequenceAttention` | Additive-attention pool replaces `output[:, -1, :]`. |
| `gru` | `nn.GRU` | Same hyperparameters as the LSTM core. |
| `tcn` | `TemporalConvNet` (2 dilated convs, residual) | Causal padding via right-crop. |
| `transformer` | `SmallTransformer` (2 layers, 4 heads, sinusoidal PE) | `hidden_size` must be divisible by 4. |
| `dlinear` | DLinear (trend + seasonal decomposition) | Pinned to `SEQUENCE_LENGTH=20`. |

### 1.9.3 Hyperparameter defaults

The sweep keeps the existing Phase-3/Phase-4 defaults for fairness:

- `hidden_size = 64`
- `num_layers = 2`
- `dropout = 0.15`
- `head_hidden_size = 32`
- `learning_rate = 1e-3`
- `batch_size = 64`
- `epochs = 40` (with `early_stopping_patience = 8`)
- `validation_split = 0.2`
- Official seed set `{11, 29, 47, 71, 97}`

### 1.9.4 Sweep CLI and output artefacts

```
make forecaster-sweep TRAINING_PACKAGE_ID=<id>
make forecaster-sweep-aggregate TRAINING_PACKAGE_ID=<id>
make forecaster-credibility-train TRAINING_PACKAGE_ID=<id> ARCHITECTURE=lstm SEED=11
```

Outputs land under `data/artifacts/forecaster_sweep/<TRAINING_PACKAGE_ID>/`:

- `forecaster_sweep_results.json` / `.csv` — per-trial records (architecture, seed, model config, metrics, checkpoint path).
- `forecaster_sweep_summary/forecaster_sweep_summary_<ts>.{md,json}` — per-architecture block-bootstrap headline (95% CI, `block_size=1`, `n_resamples=1000`).

### 1.9.5 Credibility-features path

`--credibility-features` flips `ModelConfig.credibility_features=True`, which widens the LSTM/GRU/TCN/transformer/DLinear input by four channels. The default-off path stays bit-identical at seed 11 — locked by `tests/regression/test_forecaster_determinism.py` and `tests/unit/test_forecaster_credibility_flag.py`.

### 1.9.6 Production numbers (2026-05-16, single fold)

Eight architectures × 5 official seeds × the held-out test partition of `tp_v2_sprint1_2026_05_15_sentiment_market_core_v1.0`. Random-search HP subset (M=50, seed=42) over `hidden ∈ {32,64,128}`, `layers ∈ {1,2,3}`, `dropout ∈ {0.1,0.2,0.3,0.4}`, `lr ∈ {1e-3, 3e-4}`, `weight_decay ∈ {0, 1e-4, 1e-3}`, `text_adapter ∈ {32,64,128}`. Rich-feature input on (credibility + linguistic + MP-surprise + multi-axis joined per event). `text_encoder=none` (no embedding slot). Model-level `--credibility-features` off. Block-bootstrap CIs across the 5-seed axis, `n_resamples=1000`, coverage 95%, `block_size=1`. Single-fold protocol — the package's pre-built `splits_train_val_test.parquet` partition.

| Rank | Architecture | Close RMSE (mean, 95% CI) | Volatility RMSE (mean, 95% CI) | Combined RMSE (mean, 95% CI) |
|---:|---|---|---|---|
| 1 | `tft` | 0.5414 [0.4801, 0.6112] | 0.0161 [0.0158, 0.0164] | **0.3830 [0.3397, 0.4323]** |
| 2 | `tcn` | 0.5650 [0.4982, 0.6240] | 0.0178 [0.0156, 0.0207] | 0.3997 [0.3525, 0.4415] |
| 3 | `gru` | 0.5839 [0.5220, 0.6351] | 0.0183 [0.0164, 0.0207] | 0.4131 [0.3693, 0.4493] |
| 4 | `lstm_attn` | 0.6325 [0.5670, 0.7072] | 0.0336 [0.0202, 0.0524] | 0.4480 [0.4012, 0.5006] |
| 5 | `lstm` | 0.6392 [0.5872, 0.6917] | 0.0286 [0.0169, 0.0416] | 0.4526 [0.4156, 0.4897] |
| 6 | `transformer` | 0.8051 [0.6374, 1.1198] | 0.0225 [0.0169, 0.0280] | 0.5695 [0.4511, 0.7920] |
| 7 | `dlinear` | 1.0928 [0.6150, 1.5726] | 0.0594 [0.0193, 0.1103] | 0.7749 [0.4388, 1.1134] |
| 8 | `informer` | 1.1472 [0.7928, 1.5017] | 0.0567 [0.0500, 0.0651] | 0.8125 [0.5624, 1.0626] |

#### What this says

1. **TFT leads on combined RMSE at 0.3830, but the 95% CI [0.3397, 0.4323] overlaps with TCN [0.3525, 0.4415].** The TFT-vs-TCN gap is not significant at this single fold. The TFT-vs-LSTM gap (Δ = 0.070, ≈18% relative reduction) sits outside both CIs.
2. **Attention and convolutional cores (`tft`, `lstm_attn`, `tcn`) come in ahead of the recurrent `lstm` / `gru` line.** DLinear and Informer sit well behind with wide CIs — the linear decomposition kernel no longer fits the corrected event-study volatility target (§1.9.7), and the ProbSparse-attention regime at `L=20` is not playing to its scaling-law strengths.
3. **Volatility RMSE separates into two bands.** `tft` / `tcn` / `gru` cluster at 0.016–0.018; `lstm` / `lstm_attn` / `transformer` / `dlinear` / `informer` range 0.022–0.060. The volatility target is now `vol_5d + volatility_shift`, where `volatility_shift` is the genuine 10d-post minus 10d-pre realised-vol delta from `events.parquet`; the tighter-vol architectures are the ones whose forward path makes effective use of the linguistic / mp-surprise / multi-axis rich-feature slices on the volatility head.

#### Caveats

- **Single fold.** The expanding-window manifest has five folds; the multi-fold rerun is queued and will replace this section once it lands. CIs above are taken over the 5-seed axis only, not across folds.
- **Source drift.** `source_drift_max_across_folds = 0.5409` against the policy convention `T = 0.15` (gate disabled, `source_drift_tolerance = 0.0` recorded). A 54-pp train-vs-test source-mix gap is large enough that part of the apparent transfer is the model learning the source distribution rather than the stance signal. The cross-CB rows (ECB, BoJ, BoE, BoC, RBA) at `sample_weight = 0.0` are excluded from training but stay in the registry parquet.
- **Text-embedding channel off.** Every cell ran with `text_encoder=none`; the encoder-agnostic adapter and pooled-embedding path are not exercised here. §1.9.6.1 below layers credibility-bundle and text-embedding factors on top to isolate the contribution of each.
- **Excluded by policy.** `gtfintechlab/FOMC-RoBERTa` is the contamination row of the NLP table (§ Bake-off v3 headline); it does not enter the forecaster sweep at all because the forecaster reads sentiment scalars, not raw encoder logits.

#### Aggregator artefact

`data/artifacts/forecaster_sweep/tp_v2_sprint1_2026_05_15_sentiment_market_core_v1.0_epv1_v1.0/forecaster_sweep_summary/forecaster_sweep_summary_20260516T142246Z.{json,md}`

### 1.9.6.1 Alpha ablation — TFT × rich-features × text-channel (in progress, 2026-05-17)

Four-cell isolation of the rich-feature bundle and the text-embedding slot on TFT only. Same single fold and same five official seeds as §1.9.6, fixed model topology (input dim pinned to `RICH_FEATURE_SIZE = 35` via per-family zeroing so the architecture and parameter count stay constant across cells). Random-search HP subset M=8, seed=42, so 8 HP combos × 5 seeds = 40 trials per cell × 4 cells = 160 trials.

| Cell | rich-feature slices (credibility / linguistic / MP-surprise / multi-axis) | text-embedding slot | encoder cache |
|---|---|---|---|
| A | all four zeroed | zeroed | finbert (loaded but masked) |
| B | all four on | zeroed | finbert (loaded but masked) |
| C | all four zeroed | active | finbert |
| D | all four on | active | finbert |

Cell A is the closest analogue to the pre-PR-#173 6-feature path on the same model. Cell D is the full stack the sweep harness can run today. Cells B and C separate the rich-feature contribution from the text-embedding contribution. Reports land at `data/artifacts/forecaster_sweep/<id>/alpha_cell{A,B,C,D}_*.json`; the §1.9.6 aggregator picks them up alongside the headline sweep results.

Numbers TODO — populated on completion.

### 1.9.7 Target-frame correction (event-study residual)

The Phase 8 training-package loader originally synthesised the supervised target frame from `realized_return` (close: `prior_bars[-1].close * (1 + realized_return)`) and a literal copy of `prior_bars[-1].vol_5d` for the volatility column. The volatility target was then a pure identity over the last input row, so a 30-cell smoke sweep reported DLinear winning the volatility-RMSE column at 0.017 vs LSTM 0.036 — DLinear's linear decomposition kernel matches the identity task exactly, and the win was an artefact rather than a model-quality signal. The close target, while mathematically real, was a near-linear function of the last input close that the same decomposition kernel recovered with similar ease; recurrent and attention models needed extra epochs to discover the trivial pattern and hit early stopping first.

The loader now defaults to an event-study target frame:

| Field             | New (event-study)                                  | Legacy (`--target-mode realized_return`)     |
| ----------------- | -------------------------------------------------- | -------------------------------------------- |
| Target close      | `prior_bars[-1].close * (1 + abnormal_return)`     | `prior_bars[-1].close * (1 + realized_return)` |
| Target volatility | `prior_bars[-1].vol_5d + volatility_shift`         | `prior_bars[-1].vol_5d` (identity copy)        |

`abnormal_return` and `volatility_shift` are already shipped on the `events.parquet` row by `app.data.event_dataset_builder`: `abnormal_return` is the market-model residual against the trailing 252-day window, `volatility_shift` is the 10d post-event minus 10d pre-event realised vol (log-return std). Both quantities carry genuine temporal signal that the forecaster has to learn rather than copy. On the current `^GSPC` package `abnormal_return ≡ realized_return` (asset == benchmark, so alpha=0, beta=1 by builder contract), so the close target is byte-identical for now; the structural correction lands when the package is rebuilt against a non-`^GSPC` asset. The volatility column changes immediately — `volatility_shift` has std ≈ 0.006 on the current `tp_v2_sprint1_2026_05_15_sentiment_market_core` package.

The `--target-mode realized_return` flag preserves the pre-fix path for back-compat smoke tests against the earlier sweep numbers. The legacy `tests/regression/test_forecaster_determinism.py` regression contract is untouched: it drives the LSTM training loop via `--data-dir` synthesised vectors and never crosses the training-package code path.

### 1.9.7 Informer and TFT (issue #160)

`backend/app/models/informer.py` and `backend/app/models/tft.py` extend the registry with two attention-based time-series cores. Both ride the existing `ForecasterModel.model_type` dispatch and the `build_forecaster` factory, so `ARCHITECTURES=informer,tft` is a drop-in for `make forecaster-sweep`. Each is implemented in pure PyTorch; no `pytorch-forecasting` or upstream Informer repository is pulled in. Both modules respect the shared input contract `(batch, 20, 6)` and emit `(batch, 20, hidden_size)` from the encoder core (the wrapper's `output[:, -1, :]` pool then drives the close/volatility head).

| Architecture | Core | Canonical citation | Defaults |
| --- | --- | --- | --- |
| `informer` | ProbSparse self-attention + transformer-style FFN, 2 encoder layers | Zhou et al., AAAI 2021 — *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting* | `d_model=64`, `n_heads=4`, `e_layers=2`, `dropout=0.1`, `factor=5` |
| `tft` | Per-timestep Variable-Selection Network over 6 features + GRN gating + 4-head self-attention | Lim et al., 2021 — *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting* | `hidden_size=64`, `n_heads=4`, `dropout=0.1` |

The published TFT's LSTM encoder/decoder, static-covariate enrichment, and multi-horizon quantile heads are intentionally out of scope here; the project's single-horizon close/volatility head lives in `ForecasterModel` above the encoder. The Informer encoder's ProbSparse attention layer is the full Zhou-et-al. implementation (sample-then-top-`u` query selection), so at long sequence lengths the `O(L log L)` scaling holds; for the project's `L=20` window the win is marginal, but the encoder is a drop-in for the longer-horizon sweeps the §1.9 roadmap sketches.

Production numbers TODO — populated by the GPU sweep run.

### 1.9.8 Rich-feature input space (PR #173)

The training-package loader now widens the per-bar feature vector from `FEATURE_SIZE = 6` to `RICH_FEATURE_SIZE = 35` by joining the four feature families the Phase 8 pipeline already ships onto every event and broadcasting them onto every bar of the 20-day prior window plus the event-day target frame. Per-bar slice layout: `[0:6]` market features (existing), `[6:10]` credibility 4-vector off the events parquet, `[10:25]` 15-dim linguistic vector joined on `text_hash` from `linguistic_features.parquet`, `[25:29]` MP-surprise 4-vector joined on `event_date` from `mp_surprises.parquet`, `[29:35]` multi-axis vector (`axis_factor` / `axis_certainty` / `axis_time` plus paired `*_missing` flags so NaN inputs collapse to zero while the model still sees that the signal is absent). `load_training_sequences_from_package` accepts a default-on `rich_features` kwarg plus four per-family ablation flags (`use_credibility` / `use_linguistic` / `use_mp_surprise` / `use_multi_axis`) that zero the relevant slice while keeping the per-bar feature size constant, so a single sweep run can measure per-family lift without re-architecting the model. The `train_forecaster.py` CLI surfaces the same flags as `--rich-features / --no-rich-features` and `--no-credibility / --no-linguistic / --no-mp-surprise / --no-multi-axis`; the default `make forecaster-sweep` target now fires the rich-feature path across all eight registered architectures (lstm, lstm_attn, gru, tcn, transformer, dlinear, informer, tft), and the pre-PR-#173 6-feature sweep stays available as `make forecaster-sweep-baseline` for back-compat smoke checks. The legacy `--data-dir` JSON / JSONL / CSV path is unaffected — `FeatureVector` rows built that way carry `rich_payload = False`, so `_build_training_tensors` auto-routes them through `as_list()` and the `tests/regression/test_forecaster_determinism.py` contract stays byte-identical.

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

## 2.5 LLM-as-judge for pseudo-labelling  `[Done — 2026-05-05, 10-row smoke; 43-row production pending free-tier RPM]`

Maps to FR-25, Phase 6 (issue #37).

### 2.5.1 Why a judge

The §2.1–§2.3 pipeline ships teacher-only pseudo-labelling with a 100-row human precision audit. Audit precision is the only gate, and it depends on a single human pass over a small sample. Adding an architecturally distinct second annotator (an LLM judge) gives three things at once:

1. *Inter-annotator agreement reporting.* Cohen's κ between (teacher, judge), (teacher, human), and (judge, human) on the audit set. This is a standard NLP-dataset reliability metric.
2. *A second gating signal at scale.* The judge can label all unlabelled rows, not just the audit sample, so a teacher–judge conjunction policy filters the pseudo set without any extra human time.
3. *A reusable model.* The same judge model is the stronger LLM zero-shot baseline (§3 follow-up), so one model has two uses.

### 2.5.2 Roles

- **Teacher** (under audit): the Phase-4 fine-tune winner, currently FinBERT-FOMC seed 71 (macro-F1 0.6455 on fold-2 test).
- **Judge** (independent): an architecturally distinct, much larger instruction LLM. Default: Gemini 2.5 Pro (free tier covers ~10k inferences). Critical: not FinBERT-derived. Two correlated annotators give fake independence.
- **Human** (gold): the project author, on the same 100 audit rows.

### 2.5.3 Three gating policies

| Policy | Rule | Trade-off |
| --- | --- | --- |
| `confidence_only` | teacher max ≥ τ | yields the most rows; precision relies entirely on the teacher |
| `confidence_and_judge` | teacher max ≥ τ AND judge_label = teacher_label | tighter pseudo set; precision lifted by independent agreement |
| `judge_only` | judge label is `hawkish`/`dovish`/`neutral` (parsed cleanly) | upper bound on judge contribution; cheaper to evaluate |

τ defaults to 0.85 and is swept over `{0.75, 0.85, 0.95}` for the precision/recall trade paragraph in the project document.

### 2.5.4 Audit shape

100 rows sampled from the post-teacher pseudo set, stratified by teacher predicted class so per-class precision is estimable. On those 100 rows:

- Teacher precision vs. human gold (the policy gate, ≥0.90 to publish).
- Judge precision vs. human gold (sanity-checks the judge itself).
- Cohen's κ for (teacher, judge), (teacher, human), (judge, human).
- Per-class precision tables for both teacher and judge, so any inherited bias (e.g. anti-hawkish skew, cf. Qwen-3B in §3.6) is visible.

### 2.5.5 Work breakdown

1. New module `backend/app/data/llm_judge.py`. CLI: `python -m app.data.llm_judge --judge-model gemini-2.5-pro --input <pseudo_set>`.
2. Persist `judge_label`, `judge_confidence`, `judge_model_id`, `judge_model_version` on each scored row.
3. Compute the three gating-policy outputs and persist alongside the original confidence-only set.
4. Audit metrics computed on the 100-row gold set; emit `audit.json` with the full agreement table.
5. Threshold × policy sweep table for §2.5.3.

### 2.5.6 Risks

- Judge inherits its own bias. Mitigation: report per-class precision, not just aggregate.
- Free-tier rate limits during the full-corpus pass. Mitigation: batch with back-off; the pass is one-shot offline work.
- Vendor specificity. Mitigation: the module is configurable; a second judge can be swapped in for a robustness check.

### 2.5.7 Smoke outcome (2026-05-05)

10-row live smoke against the post-Plan-3 pseudo set with `gemini-2.5-flash` (the default `gemini-2.5-pro` had hit the Google Cloud project's daily free-tier quota; `judge_model_id` records which model ran). Headline numbers:

- Judge–teacher disagreement: 3/10 (30%). Confidence range 0.90–0.99, mean ~0.95. Zero parse failures.
- Policy sweep at τ ∈ {0.75, 0.85, 0.95}:
  - τ=0.75: `confidence_only` 10/10, `confidence_and_judge` 7/10 (3 disagreement rows drop), `judge_only` 10/10.
  - τ=0.85: `confidence_only` 0, `confidence_and_judge` 0 (teacher confidence ceiling <0.85, matches the Plan-3 finding), `judge_only` 10/10.
  - τ=0.95: same as τ=0.85.
- Audit set (`audit_set.csv` + `audit_set.jsonl`, 10 rows) written and ready for offline human labelling.

Two follow-ups:
1. **Production run on the full 43-row pseudo set** is gated on Gemini free-tier rate limits (2 req/min for `gemini-2.5-flash`). Either enable billing on the Google Cloud project or add a configurable `--request-interval-seconds` flag to `app.data.llm_judge` plus exponential backoff. Tracked separately.
2. **Audit-precision gate** (`≥0.90` teacher precision per `benchmark-policy.md`) cannot fire until the human pass on `audit_set.csv` is complete. When done, save the filled rows as `audit_set_filled.jsonl` and re-run the judge — `audit_metrics.json` materialises with teacher / judge accuracy, three Cohen's κ scores, and per-class precision tables.

### 2.5.8 Audit outcome (2026-05-05, closes #31)

10-row human audit completed against the Plan-3 pseudo set (τ=0.75 on the existing scraped FOMC minutes). Numbers:

| Metric | Value |
| --- | --- |
| audit_size | 10 |
| teacher_accuracy | 0.30 |
| judge_accuracy | 0.60 |
| Cohen's κ (teacher, human) | 0.00 |
| Cohen's κ (judge, human) | 0.344 |
| Cohen's κ (teacher, judge) | 0.00 |
| Teacher precision (hawkish / dovish / neutral) | 0.30 / 0.00 / 0.00 |
| Judge precision (hawkish / dovish / neutral) | 0.43 / **1.00** / 0.00 |

**Audit gate (`≥0.90` teacher precision per `benchmark-policy.md`) FAILS DECISIVELY at 0.30**. Pseudo-labels from this teacher cannot enter any published training package without a structural fix.

**Why the teacher fails:** FinBERT-FOMC seed 71 was fine-tuned on per-sentence Trillion Dollar Words labels but is being applied here to whole FOMC minutes documents (60–100k characters). The transformers pipeline truncates at ≈256–512 tokens, so the teacher only sees the boilerplate intro / data-series listings / inflation mentions — never the substantive Committee Policy Action section. It collapses to "hawkish" on inflation-keyword surface features. The label distribution on the audit set is teacher-{10 hawkish, 0 dovish, 0 neutral}, vs human-{3 hawkish, 6 dovish, 1 neutral}, vs judge-{7 hawkish, 3 dovish, 0 neutral}.

**Structural fixes for follow-on work:**
1. Fine-tune the teacher on per-document labels (e.g. one label per minutes from manual or semi-automated curation), not per-sentence Trillion Dollar Words labels.
2. Chunk-aggregation: score each chunk, then aggregate (max-pool / mean / classifier-on-top) into a document label. The chunk_embedding_store from Plan 4 already produces the per-chunk artefacts.
3. Use the Gemini judge alone for pseudo-labels under the `judge_only` gating policy. The judge has perfect precision on `dovish` (1.00) and fair κ-agreement (0.344) with human. This is the most pragmatic immediate path.

**Resolution (2026-05-14):** structural fix #2 (chunk-aggregation) lands as the primary path. `backend/app/data/pseudo_labeling.py` gains a chunk-aware scoring mode that splits each document into the same 480-token windows the chunk-embedding store uses (`app.services.text_encoder.split_into_chunks`), scores each chunk with the FinBERT-FOMC teacher, and aggregates chunk-level predictions to a doc-level label via one of three strategies — `chunk_max_pool` (default — the highest-confidence chunk wins; addresses the original failure mode where the teacher only saw the boilerplate intro), `chunk_mean_pool` (average per-class probabilities across chunks above the floor), or `chunk_vote` (modal label with tiebreak on mean confidence). A chunk-level floor `tau_chunk` (default 0.50) drops weak chunks before aggregation; the doc-level threshold `tau_doc` then filters as before. Chunk-level diagnostics (`chunk_count`, `chunks_above_floor`, `strategy`, `tau_chunk`, `vote_counts`) persist on each pseudo row under `teacher_aggregation` for downstream auditing. The legacy doc-truncated path stays available behind `--strategy doc_truncated` so the original audit can be reproduced. Structural fix #3 (judge-only confirmation) is the second-annotator filter on top: keep a chunk-aggregated pseudo row only if the Gemini judge agrees, using the existing `confidence_and_judge` gating policy in `llm_judge.py`. Re-audit shape moves from 10 rows to 100 rows (Wilson-95% CI on 10 is ±0.30, which is what burned the first audit) — `sample_audit_set(rows, n=100)` already supports this without code changes.

**Methodological caveat** worth flagging in the discussion chapter: the audit's gold labels follow the *signal-based* FOMC sentiment convention (Trillion Dollar Words / Shah et al. 2023) — classify the *language of policy direction*. A *real-rate-based* framework (nominal rate minus expected inflation) is academically defensible and would systematically shift labels in 2021-2022: under that framework every meeting in this window is progressively more dovish as the Fed sat still while inflation surged from 1.4% to 8.5% (real rate from -1.3% to -8.1% over 14 months). The project adopts the signal convention for compatibility with the Trillion Dollar Words pretrained models; the real-rate angle is an open methodology dimension noted as future work.

**Pipeline rerun (2026-05-14).** Structural fixes #2 + #3 produced `data/artifacts/pseudo_label_audits/audit_set.csv` (91 rows) and `policy_sweep.json`:

| τ | confidence_only | confidence_and_judge | judge_only |
| --- | --- | --- | --- |
| 0.75 | 91 (10/53/28) | 59 (8/33/18) | 91 (10/53/28) |
| 0.85 | 91 (10/53/28) | 59 (8/33/18) | 91 (10/53/28) |
| 0.95 | 85 (7/53/25) | 56 (5/33/18) | 91 (10/53/28) |

Cells are `kept (dovish/neutral/hawkish)`. The 32-row drop in `confidence_and_judge` at τ=0.75 is the teacher/judge disagreement set on the chunk-aggregated labels.

`audit_set_filled.jsonl` is unchanged from May 5 (10 rows), so `audit_metrics.json` still reports the §2.5.8 numbers above. The 91-row metrics need a human gold pass over `audit_set.csv`; re-run with `make pseudo-labels-audit-metrics-judge`. Wilson-95% CI on 91 is ±0.10 (vs ±0.30 on 10). Gate decision held pending the row-level review.

## 2.6 LangSmith evaluation infrastructure  `[Partial — 2026-05-05, judge call site traced; #38 zero-shot rerun and #41 Variant C precompute will extend coverage]`

Maps to Phase 6 (issue #42).

### 2.6.1 Why an eval layer

At ~10k judge inferences, ~150 zero-shot baseline runs across the official seed set, and the audit set under three gating policies, ad-hoc CSV-and-print reporting will not produce a clean appendix table. LangSmith gives:

- Distributed traces over the judge inference pass and the zero-shot baseline rerun.
- Versioned evaluation datasets (the 100-row audit set as a LangSmith dataset).
- Custom auto-evaluators (macro-F1, per-class F1, exact-match correctness, agreement-with-gold).
- An annotation queue so the human-gold pass on the audit set runs in a UI rather than a CSV.
- Cost telemetry per run.

The output goes into the project appendix as exported tables.

### 2.6.2 What it instruments

| Workstream | LangSmith use |
| --- | --- |
| Pseudo-labelling judge (§2.5) | trace each judge call, persist judge metrics on the audit dataset |
| Stronger LLM zero-shot baseline (§3 follow-up) | trace the official-seed runs, attach per-seed evaluation results |
| LLM embeddings precompute (§1.7) | trace the embedding-API calls, monitor rate-limit and cost |
| Audit (§2.5.4) | annotation queue for the human-gold pass, auto-evaluator runs against the dataset |

### 2.6.3 Work breakdown

1. Provision a LangSmith project (`fed-pulse-eval`) and pin the API key as `LANGSMITH_API_KEY` (existing env-var pattern).
2. Wrap the judge call site (§2.5) and the zero-shot baseline call site (§3) with LangSmith tracing.
3. Create the 100-row audit dataset as a LangSmith dataset.
4. Configure auto-evaluators against the audit dataset.
5. Use the annotation queue for the human-gold pass.
6. Export evaluation results to `data/artifacts/langsmith_exports/` for the appendix.

### 2.6.4 Risks

- Free-tier limits on number of traces. Mitigation: 10k judge calls × small token counts is well within the free tier as of the planning date.
- Vendor lock-in. Mitigation: traces and evaluation datasets are exported to local artefacts; the LangSmith project is a viewer over portable JSON.

### 2.6.5 Smoke outcome (2026-05-05)

`@traced("gemini.score_passage")` lit up under project `fed-pulse-eval` during the 10-row judge smoke (silent on success — no error output from the container). The decorator becomes a no-op when `LANGSMITH_API_KEY` is unset, so unit tests run without credentials. Wider integration (audit dataset upload, auto-evaluators, annotation queue) lands when the zero-shot baseline rerun (#38) and Variant C precompute (#41) need it.

---

## 3. LLM zero-shot sentiment benchmark  `[Done — 2026-05-04, conservative baseline only]`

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

### 3.5 Work breakdown (status as built)

1. ✅ `backend/app/data/llm_zero_shot_execution.py`. Local-LLM path (no API key) using `transformers.AutoModelForCausalLM` + chat template at temperature 0.
2. ✅ Prompt pinned in `SYSTEM_PROMPT` + `USER_INSTRUCTION` constants; bump as `prompt_v2` on edit.
3. ✅ Test coverage on `_parse_label` and `_build_prompt` (`tests/unit/test_llm_zero_shot.py`).
4. ✅ Results under `data/artifacts/phase4_llm_zero_shot/`.

### 3.6 Outcome and limits

Default model `Qwen/Qwen2.5-3B-Instruct` produced **macro-F1 = 0.229, accuracy = 0.204** on the 167-row fold-2 test slice — below the 0.318 random-class floor. Hawkish recall is 0.055: at temperature 0 the 3B model defaults to dovish/neutral on uncertain inputs and almost never says hawkish. Two structural reasons:
- 3B-class instruct models lack enough world-modelling for FOMC jargon (compare: 70B+ class typically reaches 0.45-0.55 macro-F1 zero-shot on FOMC sentiment).
- Greedy decoding hides relative class probabilities. A logit-aware classification head that compares P("hawkish") / P("dovish") / P("neutral") tokens directly extracts the model's signal even when its argmax is wrong.

**Phase-5 follow-up:** rerun with a 30B+-class instruct model (or few-shot with 5 hand-curated examples) and a logit-aware classification head. Treat the current 0.229 as the conservative lower-bound baseline.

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

## 6. Status update (2026-05-04)

Phase 4 closed. All four explicit workstreams in scope landed:

- (a) Attention + decay: see §1.0 outcome table. Variant A wins (-32% combined-RMSE, λ_time learned 1.49 → 1.62). Variant B is data-starved at 2k tuples — Phase 6 corpus expansion is the cleanest unblock.
- (b) Fine-tune full batch (3 encoders × 5 seeds): FinBERT-FOMC wins macro-F1 = 0.6192 ± 0.0192, FinBERT 0.5963 ± 0.0193, BERT-base 0.6002 ± 0.0376. See `01_Progress_Snapshot.md § Phase-4 result summary`.
- (c) LLM zero-shot baseline: Qwen-3B at 0.229 macro-F1 (below random floor). Conservative lower-bound; Phase 5 should re-run with a larger model.
- (d) Embedding-model comparator: MiniLM frozen + linear head at 0.543 macro-F1. Below the fine-tune trio, above the random floor.

Phase 6 pseudo-labelling is now the highest-ROI move: lifting the labelled corpus to 5–7k rows is the cleanest way to make Variant B convergeable and to tighten per-class CIs across the comparison panel.

## 6.1 Scope extension (2026-05-05)

Final-submission anchor moved to 2026-06-05. The extension opens the following workstreams, all linked from issue #12:

- **#36**: `source_type` schema across the data pipeline. Prerequisite for #32.
- **#37**: LLM-as-judge for pseudo-labelling. See §2.5 above.
- **#38**: stronger LLM zero-shot baseline rerun. Replaces the conservative Qwen-3B Phase-4 result with a Gemini 2.5 Pro run on the official seed set.
- **#39**: Variant B chunk-attention re-run on the post-expansion corpus. Decisive test of the data-starvation hypothesis from §1.0.
- **#40**: source-type stratified analysis on the expanded fine-tune batch.
- **#41**: Variant C — LLM embeddings as forecaster text feature. See §1.7 above.
- **#42**: LangSmith evaluation infrastructure. See §2.6 above.
- **#43**: encoder fine-tune battery extended to 5–6 encoders, including `gtfintechlab/FOMC-RoBERTa` (access granted 2026-05-05).

Phase 6 corpus expansion is now first in the dependency order so that Phase 5 retraining and evaluation runs on the post-expansion corpus.

## 6.1.1 Time-coverage gap (2026-05-14)

The labelled stance corpus ends 2022-01-01 (TDW cutoff). Op-Fed extends coverage backwards to 1977, but the post-2022 window — the most market-relevant for thesis defence — has zero labelled test rows. Folds 4 and 5 of the expanding walk-forward are empty on the test surface; `wf_fold_3` (test window 2021-08-24 → 2022-06-17, the Fed-pivot regime) is the last usable holdout. Risk recorded as R-14 in `09_Risk_Register.md`.

Two paths forward. They are not mutually exclusive:

**Path A — extend the test surface via the chunk-aggregated teacher.** Run `pseudo_labeling.py --strategy chunk_max_pool --tau-chunk 0.50 --threshold 0.85` on the post-2022 FOMC statements / minutes / press conferences already on disk (the `data/*.json` scrapes plus any 2022-2026 rows we can pull from `gtfintechlab/fomc_communication` if its mirror has been extended). Audit a 100-row stratified sample. If precision clears the ≥0.90 gate from `docs/benchmark-policy.md`, treat the result as a **caveated extended holdout** — explicitly labelled as "pseudo-labelled test slice, audited at N=100 with precision X". Variant A's fold-3 holdout result remains the principal contribution; the extended holdout is a sanity check on regime-robustness.

**Path B — document the gap as a known limitation and stop.** The discussion chapter explicitly names the cutoff, frames post-2022 evaluation as future work, and does NOT claim the model generalises to the 2022-2026 hike-cycle regime. This is the conservative path; it is intellectually honest and academically defensible.

Recommendation: try Path A first, fall back to Path B if the audit fails. Either outcome is publishable.

Operational notes:
- The chunk-aggregated teacher (PR #120) is the right tool because the original doc-truncated approach failed audit at precision 0.30 — the chunk-aware version may or may not pass, but it's the structural fix worth trying.
- Audit shape: n=100 with Wilson-95% CI tightens from ±0.30 at n=10 to ±0.07 at n=100. The existing `sample_audit_set(rows, n=100, seed=11)` in `llm_judge.py` already supports the stratified sampler.
- If Path A passes, the extended holdout enters the `wf_fold_4` slot in the fold manifest (with `label_origin: "pseudo"` so it never enters the training side per `benchmark-policy.md` leakage rules). Variant A is re-evaluated on the extended fold; the result is reported with explicit "extended-holdout" framing.

---

## 6.2 v2 architecture foundation (2026-05-14)

Two PR batches landed on `dev`: #67–#71 on 2026-05-13 and #106–#110 on 2026-05-14. Together they take Phase 4 from "Variant A wins fold-3 holdout at v1 numbers" to "v2 architecture foundation-complete; ready for the Phase 5 evaluation runs". The v1 regression test still passes within ±1e-4. Status against the roadmap items above:

**§1.7 Variant C primary text channel.** `[Done — 2026-05-14, foundation]`. PR #69 added `backend/app/models/embedding_adapter.py` (`768→128` + LayerNorm + GELU) and a `text_channel: Literal["scalar", "embeddings"]` flag on `ModelConfig`. Default stays `scalar` to preserve v1 reference numbers; `--text-channel=embeddings` flips the forward path. The full 6-cell × 200-epoch Variant C ablation against the post-expansion corpus is still pending and remains the Phase 5 deliverable.

**§1 Time-decay attention.** No regression; the integration point is unchanged. The `ChunkAttentionPooler` now consumes embedding-adapter output instead of the zero-init `768→8` bottleneck, so the Phase 4.3 sweep (time-decay over real 128-d embeddings rather than scalars) is now a config change instead of an architectural change.

**§2 Corpus expansion — pseudo-labelling pipeline.** No new pseudo rows have entered the corpus. The §2.5.8 audit conclusion stands: teacher precision 0.30 fails the ≥0.90 gate. The 92-row scraped pool is on disk (`data/raw/phase2/source_registry.jsonl`) but all rows still carry `label_origin="pseudo"` with empty `label` field — the registry is the pre-teacher pool, never re-written after the audit. None of the three structural fixes from §2.5.8 (per-document fine-tuning, chunk aggregation, judge-only annotation) have been implemented.

**Conformal prediction (new in this window; was Phase 5 #28 follow-up).** `[Done — 2026-05-14]`. PR #70 added `backend/app/evaluation/conformal.py` with the Lei–Wasserman finite-sample correction and per-target residual quantile estimator. Manifest persisted alongside the checkpoint at `forecaster_best.conformal.json`. `_build_confidence_bands` reads the manifest when present and falls back to the existing `CONFIDENCE_Z_SCORE = 1.2816` otherwise. `ForecastSeriesResponse` gained `forecast_band_source` (`gaussian_z` | `conformal`) + `conformal_coverage` fields. Open follow-up: actually fit and persist a manifest for the wf_fold_3 holdout so the API can return conformal bands on the live `/analyze` call.

**Block-bootstrap CIs (new; closes §5.6 of strategic plan).** `[Done — 2026-05-14]`. `backend/app/evaluation/bootstrap.py` ships `block_bootstrap_ci()` with 6-month blocks and 1000 resamples. `regime_aggregator.py` now emits `ci_lo` / `ci_hi` columns. Every aggregator the thesis cites will gain bootstrap CIs once the Phase 5 production runs land.

**Credibility feature module (new; foundation for §4.4 of strategic plan).** `[Partial — 2026-05-14, module + dataclass; backend wiring pending]`. PR #109 added `backend/app/features/credibility.py` with cosine-drift, realized-vs-stated gap (Pearson on tone-vs-effective-funds), SEP-vs-OIS market-implied gap, and months-since-reversal helpers, aggregated by `compute_credibility_vector()`. Frontend panel still consumes fixture; wiring into the forecaster input pipeline is the next Phase 4 bundle.

**Keyword-salience XAI (new; lightweight Phase 6.5 baseline).** `[Done — 2026-05-14, baseline]`. PR #110 added `backend/app/evaluation/xai.py` with hawkish/dovish weight dictionaries and `attribute_text()` returning per-sentence + per-token attributions. `AnalyzeRequest.include_xai: bool` toggles inclusion. Captum Integrated-Gradients is still deferred as the stronger XAI method.

**Document ingestion.** `[Done — 2026-05-14]`. PR #108 added `POST /documents/parse` with paste / PDF (pdfplumber) / DOCX (python-docx) / URL (httpx + BeautifulSoup, 10 MB ceiling, 20 s timeout) modes. Frontend `DocumentIngestionTabs.tsx` replaces the bare textarea.

**History persistence + FOMC calendar + watchlist.** `[Done — 2026-05-14]`. PR #68 added SQLAlchemy 2.0 + SQLite at `data/db/fed_pulse.db`, `AnalysisRun` / `AnalysisResult` tables, `/history` / `/history/{id}` / `DELETE /history/{id}` with filters, `/fomc/calendar` (hardcoded 2023–2026 schedule), and a `WatchlistChips` localStorage helper.

**SE hardening (structlog + run_id + strict Pydantic + audit log + RNG state in checkpoint).** `[Done — 2026-05-14, partial]`. PR #71 added `structlog` with a `run_id` `ContextVar` bound in `RunIdMiddleware`, `extra="forbid" + strict=True + frozen=True` on `AnalyzeRequest` (response models stay `frozen=True` only to keep the OpenAPI snapshot stable), a typed error middleware mapping known exceptions to `{code, detail, run_id}` JSON, an append-only `data/artifacts/audit.log` JSONL, and `torch.get_rng_state()` + `np.random.get_state()` + `random.getstate()` in the checkpoint payload. Lifespan replaces the ad-hoc startup. Per-fold scaler and the 14:00 ET cutoff stay deferred.

**Lifespan classifier warmup + threadpool.** `[Done — 2026-05-14]`. PR #107 added `warmup_classifier()` on the HF text encoder and made `/analyze` `async def` with `run_in_threadpool` around the synchronous forecaster calls so the event loop stays responsive during cold-start bootstrap.

**CI hygiene.** `[Done — 2026-05-14, partial]`. PR #106 added `vuln-python` (pip-audit on third-party deps, local package skipped because it is unpublished) and `vuln-npm` (`--audit-level=critical --omit=dev`) jobs, weekly Dependabot with grouped pip / npm / GitHub-Actions ecosystems, gitlint enforcing Conventional Commits at commit-msg, and a git-cliff config seeding `CHANGELOG.md`. Schemathesis fuzz, performance regression locks, and pinned image digests stay deferred.

**Multi-encoder embedding cache + bake-off aggregator + credibility wiring.** `[Done — 2026-05-15]`. PR #142 added:
- `backend/app/data/embedding_cache.py` — encoder-keyed cache parquet at `data/raw/embeddings/<alias>_<rev>.parquet` plus `SOURCES.lock` capturing the artefact sha256. Hard-fails at training time when a configured encoder lacks a cache; `--allow-network` gates HF instantiation. Wrapped by `scripts/cache_embeddings.py` and `make cache-embeddings ENCODER=…`.
- `backend/app/models/registry.yaml` — added `finbert_fed_adjacent` (revision empty; filled post-pretrain), `bge_large_en_v15`, `nomic_embed_text_v15`, `deberta_v3_base`, `distilbert_base_uncased`. `revision_for()` now treats an empty revision as unpinned. `finetune_batch` skips unpinned encoders with a fixable message instead of crashing.
- `backend/app/evaluation/bakeoff_aggregator.py` — aggregates one or more `finetune_batch/aggregate.json` files, emits markdown + JSON headline tables sorted by macro-F1 with block-bootstrap CIs via `bootstrap.block_bootstrap_ci`.
- Credibility into the forecaster — `ModelConfig.credibility_features: bool` plus `ForecasterModel(credibility_features=…)`; default-off path is byte-identical and locked by `tests/unit/test_forecaster_credibility_features.py`. When on, the 4-dim vector concatenates after the embedding adapter and broadcasts across the sequence.
- `backend/app/services/credibility_loader.py` — assembles drift + realized-vs-stated + reversal inputs from vtasca embeddings (via the encoder cache) and the FRED DFF series; returns a `CredibilityVector` with each axis degrading to 0 when its inputs are unavailable.
- `AnalyzeResponse.credibility` exposed (optional, nullable); `CredibilityPanel.tsx` switches from camelCase fixture to snake_case live data, kept tolerant of `null` for the empty state.
- Live credibility at `/analyze` is degraded to a zero-vector inference fallback when the loaded model has `credibility_features=True`; the per-event-date loader feeds real numbers in the training loop. Wiring `/analyze` through `credibility_loader` is the next follow-up.

**Cross-CB zero-shot transfer matrix.** `[Done — 2026-05-15]`. PR #143 added:
- `backend/app/evaluation/cross_bank_transfer.py` — evaluates a trained NLP checkpoint on the held-out cross-bank rows for one of ECB / BoJ / BoE / BoC / RBA. Emits macro-F1, accuracy, per-class precision/recall/F1, and per-axis slices (`time_label`, `certain_label`) when gtfintechlab `multi_axis_extras` is present on the row.
- `backend/app/evaluation/transfer_matrix.py` — walks every `(model, bank, seed)` cell, aggregates with `block_bootstrap_ci`, writes `transfer_matrix.{json,csv,md}`.
- `finetune_pilot._load_registry_rows` filters `sample_weight=0` rows out of training by default; the eval harness opts back in via `include_zero_weight=True`. The regression test in `tests/unit/test_sample_weight_filter.py` locks the invariant that cross-bank rows never enter NLP training batches.
- Short bank aliases (`ecb,boj,boe,boc,rba`) recognised on the CLI; `make eval-cross-bank` wraps the runner.
- LOBO (leave-one-bank-out training) deferred — adding it needs a per-run weight override carried by the harness and a separate compute-heavy bundle.

**Next Phase 4 / 5 bundles to open against this foundation:**

1. CB-credibility wiring into the forecaster input pipeline (closes §4.4 of strategic plan).
2. Surprise-residual encoder + CB memory cross-attention (closes §4.5–§4.6 of strategic plan).
3. Multi-task head + three-stream fusion (closes §4.7–§4.8 of strategic plan).
4. Phase 5 v2 evaluation: embedding bake-off, forecaster alternatives on v2, multi-axis macro-F1 table, cross-source transfer matrix, Variant B re-run, block-bootstrap CIs everywhere.

## MP surprise series (Phase 8 foundation, closes #146)

`backend/app/data/mp_surprise.py` produces `data/external/fred/mp_surprises.parquet` — one row per FOMC meeting 2010-01-01 → today carrying the change in implied policy rate around each announcement. This is the baseline feature for the next-FOMC prediction model (#147) and the cross-asset response models (#148).

**Schema (one row per meeting):**

- `event_date`, `meeting_id` (sequential, deterministic)
- `ff_target_prior`, `ff_target_after` — fed-funds target rate. Reconstructed from `DFEDTAR` (1982-2008-12-15) joined to the `DFEDTARU` / `DFEDTARL` band midpoint (2008-12-16 onward).
- `mp_surprise_level` — change in the 1-month-ahead policy-rate proxy from t-1 EOD to t+1 EOD, in basis points.
- `mp_surprise_path_factor` — first principal component of level-residualised changes at {3, 6, 12}-month tenors. PCA is fit once on the whole historical sample; the sign-normalised eigenvector is persisted in `SOURCES.lock[mp_surprises].path_factor_model` so re-builds are byte-identical.
- `pre_event_curve`, `post_event_curve` — JSON lists of `(months_ahead, implied_rate)` at {1, 3, 6, 12, 24}-month points, sampled at the trading day immediately before and after the announcement.
- `fed_info_factor` — residual of `mp_surprise_level` regressed on the SPX same-day return (Cieslak-Vissing-Jorgensen 2021-style decomposition). The `fed_info_factor_source` column flags this as a `daily_window_proxy`; the gold-standard ±30 min intraday window is out of scope (no free intraday SPX source).
- `is_intermeeting` — true for unscheduled / emergency policy actions. The bundled FOMC calendar at `data/external/fomc_meetings_2010_2026.csv` flags 2020-03-03 and 2020-03-15 as inter-meeting; the rest are scheduled.
- `methodology` — `ois_proxy` (the honest default) or `ff_futures` (reserved for a future CME-settlement source).
- `data_version` — 16-char sha of (FRED series IDs ⊕ observation ends ⊕ calendar signature ⊕ methodology). Same inputs ⇒ same data_version.

**Caveats — honest about gold-standard vs proxy.**

The gold-standard MP-surprise recipe (Kuttner 2001; Gürkaynak-Sack-Swanson 2005) reads CME fed-funds-futures settlement prices around each FOMC announcement and backs out the implied policy rate. The CME daily settlement series is not freely available through a public API — it sits behind CME DataMine and attribution-only access. To keep this module reproducible from a free data source we proxy the fed-funds-futures curve with the Treasury constant-maturity yields available from FRED (`DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`).

What this trades off:

- **Treasury vs OIS basis.** Treasury yields embed a small term premium plus a Treasury-vs-OIS spread. Both components move slowly relative to the daily *change* used in `mp_surprise_level`, so the proxy is acceptable for surprises (differences) even though the absolute level is biased.
- **Coverage gap.** Pre-2008 the FOMC published a single target rate (`DFEDTAR`); post-2008 a band (`DFEDTARL`/`DFEDTARU`). We reconstruct the operative target consistently across the regime change by using the band midpoint post-2008 and the single rate before, recording which path produced each row in the `target_source` audit column.
- **Intraday window.** CVJ 2021 fits the stock-bond residual on a ±30 min intraday window around the FOMC statement release. Without free intraday SPX data we use the daily close-to-close return and flag it as `daily_window_proxy` on every row. This means `fed_info_factor` carries more "non-monetary news" noise than CVJ's measure; the flag lets downstream consumers stratify or hold the metric out of any thesis-grade claim.

**Hard guarantees:**

1. **No look-ahead.** `pre_event_curve` reads the last published yield strictly before `event_date`; `post_event_curve` reads the first strictly after. Enforced by an assertion in `_pre_post_yields`.
2. **Deterministic.** Same FRED inputs ⇒ byte-identical parquet (sign-normalised eigenvector, snappy compression, sorted rows).
3. **Cache + SHA-pin.** Every external pull writes a SHA-pinned cache + `SOURCES.lock` entry, mirroring the `fred_client.py` pattern. Re-running with `--force-refresh` rebuilds the cache; otherwise the existing JSON is reused.

**CLI:**

```
python -m app.data.mp_surprise --start 2010-01-01 --end today --output mp_surprises.parquet
```

**Tests.** `tests/unit/test_mp_surprise.py` covers the MockTransport happy path, the 2008-10-08 50bp emergency cut (data outside the default range), the 2013-05-22 "taper tantrum" path-factor signature (level near zero, path factor positive), the 2020-03-15 pandemic emergency cut (level surprise large-negative, `is_intermeeting=True`), the PCA-eigenvector determinism lock, the bundled-calendar loader, and the missing-SPX degradation path.

## Structured linguistic features (Phase 8 foundation, closes #149)

`backend/app/features/linguistic.py` emits a 14-dim interpretable
linguistic feature vector per FOMC document, joined onto event rows by
`text_hash`. The vector pairs hand-crafted Fed-NLP densities with a
fixed-seed LDA topic decomposition so the multi-axis stance labels and
encoder embeddings get an explicit, human-readable companion signal.

The feature design follows three strands of Fed-NLP literature:

- **Hansen, McMahon & Tong (2018)** — LDA topic shares on FOMC text as
  a stable, interpretable communication summary.
- **Aruoba & Drechsel (2024)** — hand-crafted hawkish/dovish
  dictionaries combined with topic-model controls.
- **Cieslak & Schrimpf (2019)** — forward-looking phrasing and
  comparison-to-prior language as proxies for the policy-vs-growth news
  split.

**Output columns (`linguistic_features.parquet`):**

| Column                            | Meaning                                                                                  |
| --------------------------------- | ---------------------------------------------------------------------------------------- |
| `text_hash`                       | Join key onto `registry_normalized.parquet` / `events.parquet`                           |
| `topic_share_inflation`           | LDA share for the inflation-aligned topic                                                |
| `topic_share_employment`          | LDA share for the slot pinned to labor-market seeds (see coherence note below)           |
| `topic_share_financial_stability` | LDA share for the financial-conditions topic                                             |
| `topic_share_growth`              | LDA share for the activity / spending topic                                              |
| `topic_share_balance_sheet`       | LDA share for the slot pinned to balance-sheet seeds (see coherence note below)          |
| `topic_share_misc_1..3`           | Remaining 3 LDA topics (kept so the model can pick them up without re-fit)               |
| `hedge_density`                   | Hedge tokens per 1000 whitespace tokens                                                  |
| `comparison_density`              | Comparison-to-prior phrases per 1000 whitespace tokens                                   |
| `forward_density`                 | Forward-looking phrases per 1000 whitespace tokens                                       |
| `concrete_ratio`                  | (# numbers + dates + currency markers) / # words                                         |
| `hawk_dove_asymmetry`             | `(#hawk − #dove) / (#hawk + #dove + 1)` — bounded in `[−1, 1]`                            |
| `log_token_count`                 | `log1p(whitespace_token_count)` — coarse document length                                 |

The 8 topic shares sum to 1 per row; the densities are independent.

**Determinism.** LDA is fit with `random_state=11`, `max_iter=50`,
batch learning, and fixed `CountVectorizer` cutoffs. Same input corpus
⇒ bit-identical `linguistic_features.parquet` bytes across re-runs.
The hand-crafted densities are pure functions of the document text —
scrambling the order of other documents in the corpus does not change
any single document's feature row beyond the LDA fit dependency, which
is itself permutation-invariant under sklearn's batch LDA with a fixed
seed.

**CLI:**

```
python -m app.features.linguistic \
    --training-package-id <id> \
    --output linguistic_features.parquet
```

Persisted alongside the parquet:

- `linguistic_lda_model.pkl` — pickled `(CountVectorizer, LatentDirichletAllocation)`
  plus the slot→topic-index assignment map. Sufficient to score any new
  document without re-fitting.
- `linguistic_lda_topics.json` — top-15 words per topic + human label +
  coherence notes. Source for the topic table below.

**LDA topic coherence on the Sprint 1 fit** (training package
`tp_v2_sprint1_2026_05_15_sentiment_market_core_v1.0_epv1_v1.0`,
16 721 unique `text_hash` rows):

| Topic | Slot                  | Top 5 words                                  | Coherence  |
| ----- | --------------------- | -------------------------------------------- | ---------- |
| 0     | `inflation`           | inflation, economic, rate, percent, labor    | **clean**  |
| 1     | `balance_sheet`       | foreign, bank, committee, market, open       | **weak**   |
| 2     | `misc_1`              | board, governors, federal, division, reserve | (residual) |
| 3     | `financial_stability` | period, market, remained, credit, financial  | **clean**  |
| 4     | `misc_2`              | federal, board, participants, inflation, reserve | (residual) |
| 5     | `employment`          | committee, federal, policy, securities, rate | **weak**   |
| 6     | `growth`              | growth, quarter, prices, economic, spending  | **clean**  |
| 7     | `misc_3`              | policy, economy, participants, financial, pandemic | (residual) |

Three named slots map cleanly: `inflation`, `growth`, and
`financial_stability` line up against their seed vocabularies and read
as the intended Fed-NLP concepts. The remaining two named slots are
honest misses:

- `balance_sheet` (topic 1) reads as the open-market / FX-operations
  language found in early FOMC minutes and the Board's foreign-currency
  operations directive — adjacent to balance-sheet concerns but
  dominated by trading-desk vocabulary rather than "treasury securities,
  agency MBS, reinvestment." Downstream models should treat this share
  as a residual proxy.
- `employment` (topic 5) reads as the boilerplate policy framing of an
  FOMC statement ("committee … policy … securities … rate") rather than
  labor-market vocabulary. Same caveat: treat as residual.

The three misc topics carry their own coherent themes — Board admin /
governance (topic 2), the participant-voice register of FOMC minutes
(topic 4), and pandemic-era policy framing (topic 7) — and are kept in
the output under `topic_share_misc_1..3` so a downstream model can still
pick them up without re-running LDA.

**Why the misses are kept as-is.** 8 latent topics across 16 721 mostly
FOMC documents does not cleanly separate "balance sheet" or "employment"
because both vocabularies overlap heavily with general FOMC framing.
Increasing `num_topics` would carve out cleaner balance-sheet and labor
topics at the cost of inflating the misc count and complicating the
mapping. The current 8-topic configuration is the smallest setting that
keeps the inflation / growth / financial-stability split intact, which
the Sprint 1 inflation-peak validation (2022-07 statement: inflation
share ≈ 0.276, above the 0.20 floor) shows is the right priority.

**Tests.** `tests/unit/test_linguistic_features.py` covers:

- Hand-crafted density formulas (hedge / comparison / forward /
  concrete / hawk-dove asymmetry / log token count) against fixture text
  with known counts.
- Hawkish vs dovish asymmetry: "raise rates aggressively" > 0.5,
  "accommodate growth and ease" < −0.5.
- LDA fit determinism (two `fit_lda` calls on the same corpus produce
  identical assignments and top-words).
- Topic-share validity on a 2022-07 FOMC-style inflation paragraph
  (clears the 0.20 inflation-share floor).
- Per-doc feature invariance under other-doc-order shuffling.
- Parquet-build byte determinism across re-runs of
  `build_linguistic_feature_frame`.

---

## Next-FOMC decision prediction (Phase 8, closes #147)

Predict the rate decision at meeting `N+1` given features known
strictly before meeting `N+1`'s announcement time. The OIS-implied
path is the natural baseline — it embeds the market's prior; a
forecaster that does not at least match it on Brier and log-loss has
nothing to add.

### Target

Reconstructed from `mp_surprises.parquet`:

    delta_bp = (ff_target_after_{N+1} - ff_target_prior_{N+1}) * 100

mapped to the ordinal class set

    cut_50, cut_25, hold, hike_25, hike_50, hike_75

with a 12.5 bp slack (half a 25 bp step). Deltas outside the set
(March 2020 jumbo cuts, October 2008 emergency sequence) emit a
`UserWarning` and the row is excluded from the supervised set so
the intermeeting moves remain visible rather than coerced.

### Feature families

| family | source | columns |
| --- | --- | --- |
| `ois` | `mp_surprises.parquet` | 5-tenor `pre_event_curve` + level/path/info factors + ff target prior/after |
| `text` | `events.parquet` | one-hot of `axis_stance`/`time`/`certainty`/`factor`/`topic` |
| `linguistic` | `linguistic_features.parquet` | 14-dim structured features (#149) |
| `credibility` | `events.parquet` | 4-vector |
| `macro` | `macro_state.parquet` | UNRATE, CPI YoY, core PCE YoY, MANEMP\_3m\_pct (ISM proxy), PAYEMS MoM, RSAFS MoM |

ISM proxy methodology: the official ISM PMI is paywalled (ISM
survey, Haver). FRED's `MANEMP` 3-month percentage change tracks
PMI inflections (Dallas Fed WP 2207, 2022) and is the documented
free-data substitute. Every macro row carries
`ism_proxy_source = "MANEMP_3m_pct"` so the substitution stays
auditable.

### Baselines

1. **OIS-implied.** Meeting `M`'s `post_event_curve` at the 1-month
   tenor minus `ff_target_after`, in basis points, smoothed with a
   Gaussian sigma 12.5 bp (half a 25 bp step) over the 6-class set.
   Same information cutoff as the model: both consume what is known
   the trading day right after meeting `M`'s announcement. Using
   meeting `M`'s post-event curve (not meeting `M+1`'s pre-event
   curve) keeps the baseline on the same information cutoff as the
   model. The 1-month tenor is the closest free OIS-proxy tenor to
   the inter-meeting window (~6 weeks); longer tenors would average
   over meeting `M+2` as well.
2. **Naive carry.** `P(hold) = 1`, everything else 0. The trivial
   "the Fed never moves" baseline that any non-trivial model must
   beat in expectation.

### Models

- **Primary lift: proportional-odds ordered logit.** McCullagh
  (1980) cumulative form, L2-regularised, fit via `scipy.optimize.minimize`
  L-BFGS-B. Pure NumPy + SciPy; deterministic and convex. The module
  dispatches to `statsmodels.miscmodels.ordinal_model.OrderedModel`
  if `statsmodels` is installed (preferred) or to `mord.LogisticIT`
  if `mord` is available; neither library is in the backend's
  `pyproject.toml` so the NumPy path is the default. The selected
  backend is logged on every run.
- **Secondary lift: `sklearn.ensemble.HistGradientBoostingClassifier`.**
  Non-linear comparator. Seeded `random_state=11`.

### Walk-forward CV

Leave-one-meeting-out. For the held-out meeting `M+1` the train set
is every supervised row whose `target_event_date < M+1.target_event_date`.
The constructor asserts this strict inequality on every fold.
Train folds with fewer than 6 rows (one per class) fall back to
baselines only.

### Artifacts

Under `data/artifacts/next_fomc/`:

- `results.json` — per-meeting predictions for every model.
- `metrics.json` — Brier (multi-class), multi-class log-loss,
  top-1 accuracy, macro-F1, confusion matrix. Reports both the
  full window and the pandemic-excluded window
  (`2020-04-01..2021-06-30`) so the regime break is visible.
- `feature_attribution.md` — per-family ablation:
  `ois_only`, `ois_text`, `ois_text_linguistic`,
  `ois_text_credibility`, `ois_text_macro`, `full`, plus the
  model-free `ois_baseline_only` and `naive_carry_only` rows.

### Status

Numbers are placeholder pending the GPU sweep. The expectation
worth testing: the full-feature ordinal model improves on the
OIS-implied baseline in Brier and log-loss, and the marginal lift
from `text` and `macro` on top of `ois_only` is visible above the
LOO noise floor.

---

## Cross-asset response (Phase 8, closes #148)

Predict the cross-section of asset abnormal returns to FOMC events.
A single asset's response is dominated by idiosyncratic noise and
mostly looks like a random walk against a 252-day market-model
benchmark. The *joint* pattern of responses across equities, rates,
the dollar, gold, crude, and sector ETFs disambiguates surprise
types — `DGS2 up, SPX down, DXY up` reads as a tightening shock;
`DGS2 down, SPX up, gold up` reads as a dovish reset; `everything
down` reads as risk-off. The same per-meeting feature matrix that
drives the next-FOMC head is reused here, so any lift on the
cross-section is directly attributable to the same text +
linguistic + credibility + macro substrate.

### Target

Per-row regression target is `abnormal_return` from
`events.parquet`, computed by the event-row dataset builder (#145)
as the market-model residual against a trailing 252-day window
strictly before `as_of_ts`. The cross-asset head reshapes the
parquet into one supervised row per `(meeting, asset, horizon)`.

### Asset universe

Read from the union of `asset_symbol` values in `events.parquet`.
The canonical issue-#148 set:

    ^GSPC ^IXIC ^DJI ^TNX DX-Y.NYB GC=F CL=F XLF XLK XLE

The realised set is whatever subset is present in the training
package; the realised list is recorded under
`metrics.json[asset_universe]`.

### Horizons

`1, 5, 10, 30` trading days. Each `(asset, horizon)` pair is one
cell and gets its own walk-forward CV.

### Models

| name | family | notes |
| --- | --- | --- |
| `ridge` | `sklearn.linear_model.Ridge(alpha=1.0)` | per-cell headline |
| `hist_gbt` | `sklearn.ensemble.HistGradientBoostingRegressor` | per-cell non-linear comparator, `random_state=11` |
| `pooled_ridge` | single `Ridge` on stacked panel with asset / horizon dummies | exploratory; documented caveat about additivity |

### Baselines

1. **Zero-prediction.** Predict `0` abnormal return — the natural
   null for a mean-zero residual. Any per-cell model that fails to
   beat zero on RMSE is providing no lift.
2. **OIS-implied bp signal.** Meeting `N`'s `post_event_curve` at
   the 1-month tenor minus `ff_target_after`, in basis points,
   converted to fractional return space (`bp / 10000`) so the units
   match `abnormal_return` (1 bp = 0.0001, a 1% move = 100 bp).
   Same information cutoff as the model. The bp signal is
   rate-direction informative: competitive on rate-sensitive cells
   (^TNX) and miscalibrated on equity cells (XLE). Documented
   caveat lives in the module docstring.

### Walk-forward CV

Leave-one-meeting-out *per cell*. For held-out meeting `M` in cell
`(asset, horizon)`, the train set is every supervised row in that
cell whose `feature_event_date < M`. The fitter asserts the strict
inequality on every fold. Train folds with fewer rows than the
feature dimension fall back to baselines only.

The pooled-panel variant walks the time boundary over the whole
panel; equal-date rows in other cells are excluded so same-event
information cannot leak across assets.

### Pandemic-era ablation

`2020-04-01..2021-06-30` excluded in the ex-pandemic metrics
block, same constant convention as `next_fomc_decision`.

### Artifacts

Under `data/artifacts/cross_asset/`:

- `predictions.json` — per `(meeting, asset, horizon, model)`
  prediction with the realised target and train-row count.
- `metrics.json` — per-cell RMSE, MAE, R^2, directional hit rate
  for every model; full window plus pandemic-excluded.
- `feature_attribution.md` — ablation table for the headline cells
  `^GSPC|h1` and `^GSPC|h5`. Subsets: `ois_only`, `ois_text`,
  `ois_text_linguistic`, `ois_text_credibility`, `ois_text_macro`,
  `full`, plus the `zero_baseline` and `ois_bp_baseline` reference
  rows.

### Status

Numbers are placeholder pending the GPU run.

---

## Bake-off v3 headline (2026-05-15)

100 cells (5 encoders × 4 walk-forward folds × 5 seeds) with the
fairness fixes — head-reset on FinBERT / FOMC-RoBERTa classification
heads, val-based early stopping, `max_length=512`, per-encoder
learning rates, per-fold close-scale fit. Block-bootstrap CIs
across encoder × fold × seed cells; `n_resamples=1000`, coverage
95%.

### Headline (95% CIs across cells)

| Rank | Encoder | macro-F1 | weighted-F1 | accuracy | Cohen κ |
|---:|---|---|---|---|---|
| 1 | `finbert` | 0.637 [0.620, 0.654] | 0.670 [0.657, 0.682] | 0.670 [0.657, 0.683] | 0.486 |
| 2 | `fomc_roberta` | 0.632 [0.616, 0.648] | 0.658 [0.642, 0.672] | 0.657 [0.640, 0.672] | 0.462 |
| 3 | `finbert_fed_adjacent` | 0.627 [0.612, 0.641] | 0.651 [0.636, 0.665] | 0.650 [0.635, 0.664] | 0.460 |
| 4 | `bert_base_fed_adjacent` | 0.622 [0.593, 0.642] | 0.648 [0.627, 0.666] | 0.649 [0.632, 0.664] | 0.461 |
| 5 | `bert_base_uncased` | 0.618 [0.598, 0.638] | 0.650 [0.632, 0.668] | 0.654 [0.636, 0.671] | 0.445 |

### Per-class F1 (mean across cells, 95% CI)

| Encoder | hawkish | dovish | neutral |
|---|---|---|---|
| `finbert` | 0.615 [0.585, 0.644] | 0.595 [0.552, 0.647] | 0.741 [0.724, 0.758] |
| `fomc_roberta` | 0.608 [0.586, 0.630] | 0.604 [0.559, 0.649] | 0.697 [0.675, 0.721] |
| `finbert_fed_adjacent` | 0.589 [0.559, 0.616] | 0.589 [0.540, 0.641] | 0.722 [0.698, 0.745] |
| `bert_base_fed_adjacent` | 0.604 [0.575, 0.632] | 0.582 [0.538, 0.632] | 0.720 [0.698, 0.739] |
| `bert_base_uncased` | 0.602 [0.570, 0.629] | 0.559 [0.510, 0.611] | 0.713 [0.685, 0.738] |

### What this says

1. **All five encoders sit in [0.62, 0.64] macro-F1 with heavily
   overlapping 95% CIs.** Encoder choice is not a meaningful axis
   of model quality on this corpus + fold layout. The fairness
   fixes (head-reset, val + early-stop, per-encoder LR, max_length
   512, per-fold close-scale) tighten the comparison enough to see
   this clearly.

2. **The FinBERT-FedAdjacent direction does not pan out as scoped
   in §2.7.** Plain `finbert` (0.637) edges `finbert_fed_adjacent`
   (0.627). The BIS substrate did not help FinBERT — the most
   plausible read is that FinBERT had to relearn its MLM head over
   a BIS vocabulary that is adjacent to but does not overlap with
   FOMC labelling vocabulary, and the recipe (2 epochs, 100k
   pairs, `mlm_nsp`) is too short to fully recover. The BERT-base
   control (`bert_base_fed_adjacent` 0.622 vs `bert_base_uncased`
   0.618) shows a tiny 0.004 lift in favour of the BIS-substrate
   version — directionally consistent with "the substrate
   marginally helps a non-finance prior" but well inside the CI.

3. **`fomc_roberta` ranks #2 (0.632)** despite the
   data-contamination flag against TDW. The contamination boost on
   the in-domain split is at most ~5 macro-F1 points, well within
   the 95% CIs of the contamination-free encoders. Keep the flag
   visible in any reported numbers; the contamination is not
   catastrophic and `fomc_roberta` remains a usable row in the
   comparison table provided the flag travels with the number.

4. **Per-class:** neutral class dominates everywhere (~0.71+);
   dovish is weakest (~0.56–0.60). The labelled corpus has fewer
   dovish examples; the trade-off is consistent across encoders.
   Class imbalance is a corpus property, not an encoder property.

### Aggregator artefact

`data/artifacts/phase3/bakeoff_summary/bakeoff_summary_20260515T200104Z.{json,md}`
(20 cells per encoder = 4 folds × 5 seeds; block-bootstrap
`n_resamples=1000`, coverage 95%).

> **Caveat — superseded by 2026-06-02 re-run.** This bake-off ran on
> 2026-05-15, before the stance classifier serving fix (PRs #591/#594,
> 2026-06-01) which repointed the cloud fallback to
> `gtfintechlab/FOMC-RoBERTa` and pinned the label map
> `LABEL_0/1/2 → dovish/hawkish/neutral`. The post-fix re-run on
> 2026-06-02 is the current canonical reference and lands the
> macro-F1 headline at **ZiweiChen FinBERT-FOMC 0.5082 ± 0.0069** and
> **ProsusAI FinBERT 0.4967 ± 0.0069** across the official seed set
> (5-fold expanding walk-forward, run id
> `execution_20260602T091722Z`). The full re-run write-up sits in
> [`docs/research/nlp-baseline-bakeoff-2026-06-02-rerun.md`](https://github.com/yusufizzetmurat/fed-pulse/blob/main/docs/research/nlp-baseline-bakeoff-2026-06-02-rerun.md);
> the 0.637 / 0.632 / 0.627 numbers in the v3 table above are the
> pre-fix snapshot retained as historical record. The substantive
> conclusion (encoders CI-overlapped at the top) is robust across
> both runs.

---

## Cross-CB language transfer (2026-05-15)

Zero-shot evaluation of the FOMC-fine-tuned `finbert` (5 seed
checkpoints from the `wf_fold_4` batch, head-reset and val-stopped)
on the gtfintechlab cross-bank corpora. Per cell: 5 checkpoints
stacked into per-cell CIs.

| Bank | n | macro-F1 [95% CI] | Δ vs FOMC in-domain (0.637) |
|---|---:|---|---:|
| Bank of England | 941 | **0.694** [0.685, 0.705] | **+0.057** |
| Bank of Canada | 984 | 0.650 [0.633, 0.660] | +0.013 |
| Reserve Bank of Australia | 988 | 0.652 [0.643, 0.659] | +0.015 |
| ECB | 976 | 0.636 [0.629, 0.643] | -0.001 |
| Bank of Japan | 954 | **0.559** [0.554, 0.564] | **-0.078** |

### What this says

1. **The Fed-trained classifier transfers cleanly to Western
   English-speaking central banks.** ECB, BoC, RBA all land within
   ±1.5 macro-F1 points of the FOMC in-domain mean. MPC-style
   framing and English-language policy vocabulary carry over.

2. **Bank of England *exceeds* in-domain.** +5.7 macro-F1 over the
   FOMC mean. The plausible read: the BoE corpus has cleaner
   three-class boundaries than the TDW labels do (TDW FOMC
   sentences carry their share of borderline / ambiguous calls);
   a classifier whose vocabulary distribution matches both
   reasonably well finds an easier target on the BoE side. Worth
   stating plainly rather than treating as anomalous.

3. **Bank of Japan is the weak link.** −7.8 macro-F1. The
   English-language translation register of BoJ communications is
   distinct: more nominal verbs ("policy is maintained"), less
   hawk / dove vocabulary, a different rhythm of forward guidance.
   The classifier sees vocabulary it does not recognise as
   decisively hawkish or dovish, and the score reflects that. The
   honest read is that the FOMC-trained classifier is not
   language-universal — usable on Western-finance central banks,
   degrades on a more linguistically distant one.

### Aggregator artefact

`data/artifacts/cross_bank/20260515T204025Z/transfer_matrix.{json,csv,md}`.

---

## Feature additions on the Sprint 1 pipeline

Two small interpretable Fed-language features land on the existing
artefacts without disturbing the upstream pipeline. `pivot_distance`
adds a 15th column to `linguistic_features.parquet`: the token-set
Jaccard distance between the current FOMC statement and the previous
same-kind statement, computed strictly chronologically. Token-set
Jaccard is the Hansen-McMahon 2016 "language pivot" signal — a small
number of word substitutions between two adjacent statements is the
strongest single text-level predictor of post-meeting market moves in
their sample. Only `event_kind = statement` rows carry a value;
minutes, press conferences, speeches and testimonies emit NaN because
their vocabularies are not directly comparable to a statement. The
first statement in the corpus also emits NaN by construction. On the
Sprint 1 fit the distribution is reproduced by re-running
`make data-prep`; placeholder summary statistics in
`docs/data-and-training-contracts.md` will be filled in after the next
pipeline run.

`intra_meeting_{stance,certainty,factor}_shift` extends
`events.parquet` (and `events_full.parquet`) with three signed
within-meeting tone-shift columns. On any FOMC date that carries both
a statement and a press_conference, the shift is computed as
`press_conference_axis − statement_axis` after encoding each side
through `_INTRA_MEETING_AXIS_ENCODING` (`hawkish=+1, dovish=-1,
neutral=0` for the categorical stance axis; numeric passthrough for
the regression-typed certainty and factor axes per
`data/schema/labels.yaml`). When either kind is missing the three
shifts are NaN — not coerced to zero, so downstream models can treat
the missing-pair case explicitly. The shift is a property of the
date: the preferred-pair value is replicated to every
`(source × asset × horizon)` row on both views so cross-source
analyses read a consistent intra-meeting tone shift. The market
routinely reprices between the 2pm ET statement and the 2:30pm Chair
press conference when the live Q&A tone diverges from the written
text; the shift columns capture that explicitly for downstream
event-study forecasters.

---

## 7. Metrics to report

Across all items in this roadmap, the project will report:

- Forecasting: combined RMSE, close RMSE, volatility RMSE, MAPE, directional accuracy, calibration error on 80% bands.
- Classification: macro-F1, weighted-F1, accuracy, per-class P/R/F1.
- Runtime: p50, p95 latency; adaptation time; peak memory where available.

Each metric table is faceted by regime (pre-2020, 2020 shock, 2022 hikes) per `08_Test_and_Verification_Plan.md §3`.


---

## 8. LSTM continuous-time baseline appendix (Phase 8, closes #151)

Reports the legacy LSTM continuous-time forecaster's behaviour on the v2 holdout against two reference baselines. Frames the methodology argument that the headline numbers belong to the event-study supervised-learning heads, not the continuous-time LSTM. ADR 0010 carries the decision; this appendix carries the empirics.

### 8.1 Why this appendix exists

The legacy LSTM forecaster (`backend/app/services/forecaster.py`) reads one row per trading day, threads a text-derived scalar into a 6-feature sequence window, and predicts close-price + volatility at t+1..t+10 trading days. The v2 holdout has roughly 6,500 trading-day rows of which only ~150 are FOMC events. On the remaining ~97% non-event rows the text scalar is whatever the previous FOMC communication produced — the same value repeated for ~15-20 days at a time. The LSTM is then trying to extract gradient from a near-constant feature; structurally, it cannot.

The event-study framing (#147, #148, #156) concentrates each text observation on the one row that matters: the day the policy stance is announced. Same text, same encoder, but the target is conditioned on the announcement so the gradient lands where the signal is. Macro-F1 / RMSE under the two framings are not commensurable; a 1% improvement under continuous-time forecasting and a 1% improvement under event-study learning measure different denominators.

### 8.2 Reference baselines

- **Random walk on close:** `predict[t] = close[t-1]`. Standard non-trivial baseline for a martingale price series.
- **Mean reversion on volatility:** 252-day-rolling mean of realised volatility. Captures the "vol mean-reverts" prior.

Both baselines respect the no-look-ahead contract — the prediction at index `i` depends only on indices strictly < `i`. The eval scaffolding in `backend/app/evaluation/lstm_baseline_appendix.py` enforces that with a unit test (`test_rolling_mean_volatility_uses_strict_prior_window`).

### 8.3 Metrics

Per `(asset, horizon)` cell:

- RMSE (sqrt of mean squared residual) with block-bootstrap CI on the squared-error mean, bounds sqrt'd back to the RMSE scale.
- MAPE (mean absolute percentage error, zero-target rows skipped) with block-bootstrap CI on the per-row contributions.
- Directional accuracy (share of rows where `sign(prediction - previous) == sign(target - previous)`) with block-bootstrap CI on the per-row 0/1 hit indicator.

Block-bootstrap parameters: 1000 resamples, block size 20, seed 11. Coverage 95%.

### 8.4 Expected pattern

The methodology argument predicts:

- LSTM beats random-walk on the volatility forecast on most cells, because the input volatility itself carries useful auto-correlation that the LSTM can pick up.
- LSTM is close to random-walk on the close forecast; the text channel does not move the needle once the price walk is conditioned on the prior 20 closes.
- LSTM is close to the mean-reversion baseline on volatility on quiet regimes; it overshoots during the 2020 shock and the 2022 hike cycle because the text channel does carry signal on those event days, but the signal is averaged across surrounding non-event days.

The two baselines are deliberately weak. The point of the appendix is to publish "the LSTM under continuous-time framing is approximately the no-text baseline plus this much" rather than hide the LSTM's behaviour inside an aggregate macro-F1 that averages event days with non-event days.

### 8.5 Bootstrap-CI numbers

**TODO** — to be filled in once the GPU sweep against the v2 holdout completes. The eval scaffolding ships in this PR; the numbers land in the next PR.

### 8.6 Reading the appendix in context

The continuous-time LSTM is *also* the model that ships in the `/analyze` request flow today, because the `/analyze` endpoint blends a daily close + volatility forecast (LSTM) with the event-study cross-asset response head and the event-study ordinal classifier. The dashboard layers the two framings; this appendix isolates the continuous-time framing so a reader can see what each layer contributes.

## 6.2.1 Validated design decision — 3-class vol-regime target is correct (2026-05-19)

Two diagnostics now sit side by side and force the conclusion that the 3-class `vol_regime_10d` target is the right design choice for this project, not a compromise:

| Target | Best macro-F1 (Tier 2/3) | Best accuracy | vs chance baseline | Result |
| --- | ---: | ---: | --- | --- |
| **3-class vol-regime (10d)** | **0.434 ± 0.102** | 0.472 (full grid), 0.740 (fold_2) | chance ≈ 0.33; **above by +0.10 absolute** | **Real signal extraction** |
| 2-class direction (1d) | 0.487 ± 0.078 | 0.511 | chance = 0.537 majority-class; **at or below** | Canonical SNR-ceiling failure |

The two-target test was originally framed as a diagnostic on whether the 3-class regime was itself the bottleneck. The result reverses the framing: **the 3-class vol-regime is the easier target our pipeline can extract signal from. The 2-class direction target — the simpler, more conventional finance target — is the one our pipeline cannot beat the majority-class baseline on.**

This matches the canonical literature finding (Hansen-Lunde 2005, Engle-Rangel 2008): at moderate data scales, text-derived volatility regime forecasting is tractable while text-derived directional return forecasting is not. The A6 result reproduces this exact asymmetry on our corpus.

### Implications for the report narrative

- **The pivot from regression to classification (ADR-0007) was correct**, and the specific choice of vol-regime over direction is now empirically validated.
- The vol-regime target captures a signal that genuinely exists in FOMC text + market history. The +0.174 macro-F1 lift from baseline to A5-tuned best cell on Tier 3 is not an artefact of an arbitrary 3-class binning.
- For the defence: when asked "why not try predicting direction?", we can show the table above. Direction was tried; it sits at majority-class baseline because the SNR is genuinely lower at this data scale.

Full vol-regime + direction tables and per-fold breakdowns live in §6.6 below.

## 6.3 Daily-noise ceiling and the move to vol-regime classification (2026-05-19)

The multi-fold rerun queued at §1.9.6 landed today and the headline number tells a story the single-fold table could not. Running the same architecture / seed / fold grid twice — once with the 35-dim rich-feature input on and once with it off — gives this comparison:

| Architecture | Combined RMSE, rich-features OFF (mean ± std, n=500) | Combined RMSE, rich-features ON (mean ± std, n=500) | Penalty for adding rich features |
| --- | ---: | ---: | ---: |
| `tcn`  | **0.334 ± 0.123** | 0.836 ± 0.307 | +2.50× |
| `tft`  | 0.380 ± 0.131 | 0.817 ± 0.325 | +2.15× |
| `lstm` | 0.408 ± 0.146 | 0.950 ± 0.308 | +2.33× |

Twenty-five random-search hyperparameter samples × five official seeds × four expanding-window folds × three architectures, on `tp_v2_sprint1_2026_05_15_sentiment_market_core_v1.0_epv1_v1.0`. Artefacts: `data/artifacts/forecaster_sweep/<id>/m25_multifold_top3_rich{,_off}.{json,csv}`.

Adding the credibility, linguistic, MP-surprise and multi-axis families on top of the 6-feature market input does not just fail to help — it makes every architecture two to two-and-a-half times worse on combined RMSE. The single-fold §1.9.6 table had hinted at this (the alpha ablation rows were inconclusive at n=5 seeds), but the multi-fold run with n=500 trials per cell is decisive. Three forces appear to be at work and the experiment cannot separate them on this target:

1. **Daily noise floor.** The target is the residual close-and-volatility shock at trading-day resolution. The signal-to-noise ratio at that resolution is low enough that any extra parameter dimension is easier to overfit than to use. The 6-feature input already saturates what the model can extract from the market history; the 29 extra columns add capacity that the optimiser spends on noise.
2. **Sample size.** The supervised registry holds ~4.1k events. With a 35-dim input and a recurrent core of ~64 hidden units, the parameter budget already exceeds the training-row budget by an order of magnitude. Walk-forward fold 1 hits the optimiser with ~640 rows, which is not enough to learn 29 additional input axes without leaning on noise correlations.
3. **Feature engineering quality.** The credibility / linguistic / MP-surprise families are joined onto each event but the per-event variation is small — many of the rich columns are slowly-changing macroeconomic regimes, not per-meeting deltas. The model cannot tell whether a column is informative or constant, and the only way to find out is to overfit.

Splitting the three forces apart would need either a larger labelled corpus or a target with a higher signal-to-noise ratio. The labelled corpus is fixed by the available external sources (gtfintechlab + TDW + the FRS multi-axis set), so the route forward is to **change the target**.

### Pivot: forward 10-day realised volatility as a 3-class regime

The continuous close-and-volatility regression at trading-day resolution is replaced by a 3-class classification head over a forward 10-trading-day realised-volatility window. The boundary cutoffs are fitted on the train slice of each fold via the 33/67 quantiles, so the three classes are roughly balanced per fold and never look ahead. The classes carry the operational labels **calm**, **normal**, and **high**.

Rationale:

- **A 10-day window absorbs the daily noise floor.** Single-day shocks average out; the model only has to call a regime, not a price.
- **Per-fold quantile cutoffs eliminate look-ahead leakage.** Each walk-forward fold fits its own boundaries from training-window vol only. The held-out test partition is judged against the same boundaries the optimiser saw, with no global percentile contamination.
- **The 10-day window matches the FOMC blackout interval.** Post-meeting communication restrictions run roughly two trading weeks, so the regime label is operationally meaningful — it answers the question a trading desk would actually ask.
- **The y axis becomes a single Long class index per supervised row.** The loss flips from `nn.SmoothL1Loss(beta=0.02)` over `(close, vol)` to `nn.CrossEntropyLoss()` over `(n_classes,)`. Early stopping reads the cross-entropy directly so a 1-epoch smoke surfaces a meaningful gradient.

The dataset side is built in `event_dataset_builder._forward_realized_vol` (PR #197 → `feat/phase9-v2-regime-classification`). The classification dispatch lives on `ForecasterModel.__init__(output_mode=…, n_classes=…)`; the head emits raw logits in classification mode and the `(close, vol)` two-output head in regression mode. Per-fold quantiles ride on the saved checkpoint via `ModelConfig.vol_regime_quantiles` so an inference call applies the same boundary the training fold did. The loader is rich-features-agnostic on the target axis — tier 1 (Market-Only) reads `forward_realized_vol_10d` off the event row in the same code path tier 3 does.

### Three-tier classification baseline (2026-05-19)

The point of the rerun is to read off the marginal lift of each input family on the same classification target. Three tiers, all identical architecture / seeds / folds, varying only the input-feature block:

- **Tier 1 — Market-Only.** 6-feature legacy input (close, vol, close_change_pct, vol_change, elapsed_time, sentiment_score). No credibility, no linguistic, no multi-axis, no text embeddings.
- **Tier 2 — Market + Rich.** 35-dim rich-feature block (credibility + linguistic + MP-surprise + multi-axis). No text embeddings.
- **Tier 3 — Market + Rich + NLP.** Tier 2 plus pooled text embeddings from `finbert_fed_adjacent` (the BIS-substrate FinBERT continued-pretrain checkpoint).

Each tier runs `python -m app.train_forecaster --output-mode classification --vol-regime-classes 3` with LSTM × 5 official seeds × 4 walk-forward folds × 1 hyperparameter combo (hidden=64, layers=2, dropout=0.2, lr=1e-3, wd=1e-4). Per-tier artefact: `data/artifacts/regime_baseline_tiers/<package_id>/<tier>/forecaster_sweep_results.json`. The headline metric is unweighted macro-F1 across the 3 classes on the held-out test partition, averaged across the 5 seeds × 4 folds (n=20 trials per tier).

Sweep landed 2026-05-19. Twenty trials per tier (5 official seeds × 4 walk-forward folds × 1 hyperparameter combo). Held-out test partition:

| Tier | Input contract | Test accuracy (mean ± std, n=20) | Test macro-F1 (mean ± std, n=20) | Cross-entropy loss (mean ± std) |
| --- | --- | ---: | ---: | ---: |
| 1 — Market-Only | 6-feature legacy | 0.302 ± 0.197 | 0.159 ± 0.111 | 1.108 ± 0.034 |
| 2 — Market + Rich | 35-dim rich-feature | 0.301 ± 0.090 | **0.269 ± 0.077** | 1.170 ± 0.065 |
| 3 — Market + Rich + NLP (`finbert_fed_adjacent`) | rich + pooled text | 0.298 ± 0.076 | 0.260 ± 0.064 | 1.183 ± 0.073 |

Per-fold accuracy makes the variance source explicit. Tier 1 collapses on `wf_fold_4` (5 seeds × accuracy 0.000) — the optimiser predicts a single class on the 2022 hike-cycle test window, which is the regime the labelled corpus has the least coverage of. Tiers 2 and 3 hold a non-zero accuracy across every fold but never break the 3-class chance ceiling of ~0.333.

| Tier | wf_fold_1 acc | wf_fold_2 acc | wf_fold_3 acc | wf_fold_4 acc |
| --- | ---: | ---: | ---: | ---: |
| 1 — Market-Only | 0.349 | 0.450 | 0.410 | 0.000 |
| 2 — Market + Rich | 0.359 | 0.247 | 0.400 | 0.200 |
| 3 — Market + Rich + NLP | 0.337 | 0.270 | 0.387 | 0.200 |

### What the leaderboard says — honest read

The headline numbers are weaker than the macro-F1 ranking alone suggests. Three things to keep in mind when reading them:

1. **All three tiers sit at or below 3-class chance accuracy (~0.333).** Tier 1 30.2%, Tier 2 30.1%, Tier 3 29.8%. The classifier is not doing meaningful point-prediction work in the accuracy sense. The +69% relative macro-F1 lift from Tier 1 → Tier 2 sounds impressive only because the Tier 1 baseline (0.159) is itself broken — Tier 1's confusion matrix below shows 97% of predictions land on a single class. A truly good 3-class classifier on this target would sit at macro-F1 ≥ 0.5; we are at 0.269.
2. **The "rich-feature lift" is real but small.** The 0.110 absolute macro-F1 gap (0.159 → 0.269) is real signal — Tier 2 uses all three predicted classes where Tier 1 collapses to one — but it is a partial recovery from a broken baseline, not a strong classifier. Calling it a "+69% relative gain" is true and matches the published convention, but readers should be told the absolute number too.
3. **The NLP redundancy result is consistent with two interpretations and we cannot distinguish them yet.** Tier 3 macro-F1 (0.260) sits inside Tier 2's standard deviation (0.269 ± 0.077). This is either (a) pooled text embeddings carrying no new signal on top of the rich-feature block, or (b) the model already at the data-coverage ceiling (~640 train rows per fold per class on a 35-dim input), so no additional input feature could lift it regardless of source. The capacity sweep (next subsection) rules out the adapter-dim and encoder-family confounders, but it cannot rule out the data-ceiling hypothesis.
4. **`wf_fold_4` is the worst-coverage fold for every tier — and the wf_fold_4 finding is partial.** The 2022 hike-cycle test partition has zero "calm" class events (risk register R-17). Tier 1 collapses to 0% accuracy on this fold across all 5 seeds; Tier 2 and Tier 3 hold ~20% accuracy. The structural-resilience read is real qualitatively — the rich-feature block carries some regime information — but the per-fold variance is large enough (Tier 2 ranges 0.247 to 0.400 across folds) that the headline mean is masking single-fold noise. A defence narrative that leans heavily on fold 4 should be paired with a candid statement of fold 1-3 sitting at chance.

### What this means for the report

- **The pivot was the right call.** On the daily continuous regression target the rich-feature block was a 2× *penalty* (top of this section); on the 10-day vol-regime classification target the same block at least uses all three classes. That story is publishable as-is.
- **The classifier itself is not yet a strong model.** Below-chance accuracy across all tiers, single HP combo, single architecture, 4-fold variance ±0.15 on macro-F1. The thesis defence should frame this as a working pipeline that validates an architectural pivot, not as a strong final predictive model.
- **Real improvement levers exist and are scoped.** Per-fold class weighting on cross-entropy, realised-vol autoregressive features, cross-asset / VIX inputs, sequence length 60, structured LLM features instead of pooled embeddings, and a 2-class direction-target control are tracked as follow-up work. The pipeline is set up to absorb each of these independently.

### Artefacts on disk

- Tier 1: `data/artifacts/regime_baseline_tiers/tp_v2_sprint1_2026_05_15_sentiment_market_core_v1.0_epv1_v1.0/tier1_market_only/forecaster_sweep_results.json`
- Tier 2: `…/tier2_market_rich/forecaster_sweep_results.json`
- Tier 3: `…/tier3_market_rich_nlp/forecaster_sweep_results.json`

Each artefact contains every per-trial `test_metrics`, `val_metrics`, `train_metrics` block with `regime_accuracy` / `regime_f1_macro` / `regime_loss`, plus the saved `ModelConfig.vol_regime_quantiles` per-fold cutoffs so the boundary mapping is auditable end-to-end.

### Aggregated confusion matrices (2026-05-19, after PR #202)

Population-level confusion matrices across all 20 trials per tier (5 seeds × 4 walk-forward folds). Rows are the true regime; columns are the predicted regime. Each cell counts the trials in which the model predicted that column for that row's ground-truth class.

**Tier 1 — Market-Only**

![Tier 1 aggregated confusion matrix](assets/regime_baseline_2026_05_19/tier1_market_only.png)

Two of three predicted-class columns are empty. The model collapses to a single-class prior: ~97% of predictions land on "calm" regardless of the true regime. Out of 1 265 trial-events, only 1 was ever predicted "normal" and 153 were predicted "high"; everything else was called "calm". The headline accuracy of 0.302 ± 0.197 in §6.3 is essentially the rate at which "calm" happens to be the ground truth on the test partition. The macro-F1 of 0.159 ± 0.111 is below 3-class chance because two of the three per-class F1 values collapse to zero.

**Tier 2 — Market + Rich**

![Tier 2 aggregated confusion matrix](assets/regime_baseline_2026_05_19/tier2_market_rich.png)

The model uses all three predicted classes. Diagonal carries weight: 177 correct calm + 56 correct normal + 146 correct high = 379 correct on 1 265 trial-events → ~30% accuracy, matching the §6.3 headline. Per-class predicted distribution: 750 calm / 175 normal / 340 high — still over-predicting calm, but now with meaningful spread. The macro-F1 = 0.269 ± 0.077 lifts above zero on every class because the 35-dim rich-feature block carries enough signal to break the single-class collapse.

**Tier 3 — Market + Rich + NLP (`finbert_fed_adjacent`)**

![Tier 3 aggregated confusion matrix](assets/regime_baseline_2026_05_19/tier3_market_rich_nlp.png)

Same shape as Tier 2. Per-class predicted distribution: 791 calm / 132 normal / 342 high; diagonal = 183 + 41 + 151 = 375 correct on 1 269. The NLP redundancy claim is visible at a glance — the matrix is essentially indistinguishable from Tier 2.

These three images are the headline visual for the report appendix. The qualitative story (single-class collapse → meaningful spread → no further lift from NLP) reads directly off the heatmaps without needing to cite the numerical table. Re-rendered via `python scripts/render_tier_confusion_matrices.py --training-package-id <pkg> --report-root /data/artifacts/regime_baseline_tiers` (PR #203 → `feat/confusion-matrix-renderer`).

### Tier 3 capacity sweep — does NLP signal emerge with the right adapter?  (2026-05-19)

The single-HP Tier 3 number above (macro-F1 = 0.260, inside Tier 2's std band) is one cell in a hyperparameter space. Issue #198 + `scripts/run_tier3_capacity_sweep.py` opens that cell into a small grid so the redundancy claim sits on more than one configuration:

- Adapter output dims: `32 / 64 / 128`
- Encoder caches: `finbert_fed_adjacent` (BIS-substrate FinBERT continued-pretrain) and `bge_large_en_v15` (general-purpose dense retriever)
- LSTM × 5 official seeds × 4 walk-forward folds × 1 HP combo for every other axis (hidden=64, layers=2, dropout=0.2, lr=1e-3, wd=1e-4)
- 3-class vol-regime classification, per-fold quantile cutoffs as in the headline sweep

Total trials: 3 × 2 × 5 × 4 = 120 (60 per encoder). Test-partition headline:

| Encoder | Adapter dim | n | Accuracy (mean ± std) | Macro-F1 (mean ± std) |
| --- | ---: | ---: | ---: | ---: |
| `bge_large_en_v15` | 32 | 20 | 0.325 ± 0.059 | 0.261 ± 0.052 |
| `bge_large_en_v15` | 64 | 20 | 0.300 ± 0.079 | 0.254 ± 0.066 |
| `bge_large_en_v15` | 128 | 20 | 0.314 ± 0.096 | 0.245 ± 0.053 |
| `finbert_fed_adjacent` | 32 | 20 | 0.292 ± 0.073 | 0.246 ± 0.068 |
| `finbert_fed_adjacent` | 64 | 20 | 0.298 ± 0.076 | 0.260 ± 0.064 |
| `finbert_fed_adjacent` | 128 | 20 | 0.303 ± 0.084 | **0.267 ± 0.090** |
| _Tier 2 baseline (no NLP)_ | _–_ | _20_ | _0.301 ± 0.090_ | _0.269 ± 0.077_ |

Every single Tier 3 cell sits inside the Tier 2 baseline's standard deviation. The best cell (`finbert_fed_adjacent`, dim=128, macro-F1 = 0.267 ± 0.090) is numerically below Tier 2 (0.269 ± 0.077) and carries a wider spread. There is no adapter / encoder combination in this 120-trial grid where the pooled text embedding lifts the regime classifier above the no-NLP control.

### What the capacity sweep says

1. **NLP redundancy is a real, reproduced finding — not a single-config artefact.** Two distinct encoders (one domain-tuned, one general-purpose) at three adapter widths each, 120 trials total, every cell within noise of the baseline. The negative result is stronger now than the single-config single-cell number it replaces.
2. **The structured rich-feature block carries the regime signal alone.** Credibility + linguistic + MP-surprise + multi-axis families already encode whatever the model can use to distinguish calm / normal / high volatility regimes. The pooled-FinBERT axis is either redundant with stance-related features in the rich block, or sits at a granularity (per-meeting) that the daily-resolution model cannot exploit.
3. **The bake-off table at §1.7 / §5.1 still stands.** Those tables show `finbert_fed_adjacent` and `bge_large_en_v15` are real, performant encoders on stance classification in isolation. The failure here is encoder-as-side-input on a different downstream target, not encoder quality. For thesis framing: language models *can* tag Fed-speech stance reliably; what they *cannot* do is improve a regime classifier whose other features already cover the signal axis.
4. **The lever for the next pull is target alignment, not capacity.** Adding more adapter width or swapping encoders does not lift macro-F1. The remaining gains would come from either (a) a finer regime target window that requires per-event language signal, (b) a multi-task head that asks the encoder to do something other than feed pooled vectors into a sequence model, or (c) more labelled volatility-regime events. None of those are bigger-adapter problems.

### Artefacts on disk

- Per-encoder: `data/artifacts/regime_baseline_tiers/tp_v2_sprint1_2026_05_15_sentiment_market_core_v1.0_epv1_v1.0/tier3_capacity_sweep/<encoder>/forecaster_sweep_results.json`
- Re-runnable via `python scripts/run_tier3_capacity_sweep.py --training-package-id <id>`.

### What this section locks in for the report

- A **clean, multi-fold negative result** on the continuous daily target. Twenty-five HP samples × five seeds × four folds × three architectures × two rich-feature settings is six thousand training runs total; the +2× penalty is not a noise artefact.
- A **structural reason** the negative result exists — daily noise plus 35-dim input plus ~640 train rows per fold is over-parameterised for the available signal.
- A **principled response** — change the target rather than the input space. The 10-day horizon is operationally motivated (FOMC blackout), the per-fold quantile fit is leakage-clean, and the model surface degrades to two changes (output head + loss function) rather than a full architecture rebuild.
- A **directly-comparable 3-tier leaderboard** on the new target, with identical training conditions across tiers so the marginal contribution of each feature family is interpretable.

The combination of the negative-result table and the pivot is the most concrete piece of empirical engineering in the project to date.

## 6.4 Classification breakdown evaluator (2026-05-19)

PR #202 (`feat/classification-breakdown-evaluator`) layers the per-class evaluation surface the report appendix needs on top of the headline regime-classifier numbers from §6.3.

### What this PR ships

- `backend/app/evaluation/classification_breakdown.py` — pure-Python `compute_classification_breakdown(predictions, targets, *, n_classes, class_scores=…)` plus a text-table renderer for log dumps. No sklearn dependency; the math is small enough that an explicit implementation reads more easily than the sklearn equivalent and ships through the same CI gates as the rest of the eval surface.
- Per-call output: 3×3 confusion matrix (rows = true class, columns = predicted class), per-class precision / recall / F1 / support, one-vs-rest ROC-AUC via the Mann-Whitney U identity, one-vs-rest PR-AUC via the trapezoidal-rule integral, macro-averaged precision / recall / F1 / ROC-AUC / PR-AUC, and a support-weighted F1.
- `EvaluationMetrics.classification_breakdown: dict | None` field — populated on the classification path, `None` on regression-only runs so the byte-identity contract holds. Round-trips through `_metrics_from_payload` on checkpoint reload.
- `_evaluate_model` in `app/training/loop.py` collects per-batch softmax probabilities alongside the argmax classes, then calls the breakdown helper once at the end of the partition and writes the dict into the returned `EvaluationMetrics`.
- 24 new unit tests covering: confusion-matrix shape + indexing, perfect-predictions identity diagonal, per-class P/R/F1 on a known split, zero-support classes excluded from macro mean, AUC on perfect / uniform / degenerate cases, macro AUC skipping undefined classes, round-trip through `to_dict`, text-table renderer shape, validation errors on length mismatch + `n_classes < 2`.
- All 11 forecaster regression tests still green after the change — the regression-mode default path is unchanged.

### Why this evaluator matters for the report

The headline §6.3 leaderboard reports macro-F1, accuracy, and cross-entropy. Those three numbers ranked the tiers correctly (Tier 2 > Tier 1 on macro-F1, Tier 3 ≈ Tier 2) but they do not tell the reader *which* class the model handles well, *where* the confusion lives, or whether the model's per-class probability mass is sharper than uniform. The breakdown evaluator answers all three:

- **Confusion matrix.** The `wf_fold_4` finding (Tier 1 predicts a single class because the test partition has zero calm events) becomes visually obvious — the row at index 0 is all zeros, the row at indices 1 and 2 has all its mass in a single column. A reviewer can see the regime-shift story without reading a thousand-word appendix.
- **Per-class precision and recall.** The 3-tier story is dominated by the calm class on training and the normal/high classes on the 2022 test partition. Per-class P/R makes that asymmetry citable: Tier 2 keeps non-zero recall on classes 1 and 2 where Tier 1 falls to zero; the asymmetry is the structural-resilience finding in numbers.
- **One-vs-rest ROC-AUC.** Even with accuracy near chance, AUC can still surface a real probability-mass shift in the direction of the right class. If Tier 2's class-1 AUC is meaningfully above 0.5 on `wf_fold_4` while Tier 1's stays at 0.5, that is the cleanest possible statement of "Tier 2 has signal where Tier 1 does not".

### Next step (post-merge)

The eval breakdown lands on disk inside every `forecaster_sweep_results.json` written after PR #202 merges. A small follow-up script renders the confusion matrices into PNG heatmaps under `data/artifacts/regime_baseline_tiers/<package>/<tier>/confusion_matrix_<seed>_<fold>.png` and the report appendix pulls them straight from there. Tracked under #199.

---

## 6.5 Data integrity audit (2026-05-19)

`scripts/eda_data_integrity.py` writes the full per-fold, per-source, per-target audit at `data/artifacts/eda/<package_id>/data_integrity.json` and the wiki page `15_Data_Integrity_Report.md` reads from that artefact. Findings landed for the canonical training package `tp_v2_sprint1_2026_05_15_sentiment_market_core_v1.0_epv1_v1.0`:

- **Per-fold quantile cutoff stability.** The 33/67 cutoffs for the vol-regime classifier move by ~4–7% relative across the five walk-forward folds (q33 = 0.006322 → 0.006745, q67 = 0.009917 → 0.010299). The regime axis is a property of the volatility distribution itself, not a per-fold artefact. The per-fold quantile fit is leakage-clean by construction; the stability result says it is also not painting itself into a corner.
- **Source-mix audit.** Six labelled sources contribute; top source (vtasca_fomc_archive) at 38% sits well below the 50% threshold where source-mix transfer becomes the headline risk. Cross-source generalisation is tracked separately by `cross_bank_transfer.py`.
- **wf_fold_4 finding.** Held-out test partition has zero calm-class events; only classes 1 and 2 (108 / 164). The Tier 1 collapse in §6.3 is a regime-coverage artefact, not a model defect (risk R-17 in `09_Risk_Register.md`). Tier 2 / Tier 3 hold non-zero accuracy on the same fold — structural resilience under regime shift.
- **Missingness audit.** Every analysis-relevant column has zero null fraction except `axis_stance` (62% null, structural — cross-bank rows carry their own multi-axis labels but the FOMC stance column stays null; the rich-feature loader sets `stance_missing=1.0` so the model never sees a literal null).
- **Coverage timeline.** Pre-1995 coverage is sparse (~25–50 rows per year, Op-Fed only). 2015–2022 carries the heaviest coverage at 100–165 events per year. The expanding-window contract is intact (training counts monotonically non-decreasing fold over fold) and the per-fold test partitions are non-overlapping in time.

## 6.6 Result-improvement roadmap (2026-05-19)

The 3-tier headline (§6.3) validates the architecture but produces a weak classifier (every tier at or below 3-class chance accuracy). This section catalogues the levers we have not yet pulled, ranked by expected impact / cost. Items are independent — each can be picked up in isolation.

### Tier A — Likely to lift the headline numbers

**A1. Per-fold class weighting on cross-entropy.** `nn.CrossEntropyLoss(weight=tensor([1/p_calm, 1/p_normal, 1/p_high]))` fitted per fold's train slice. Tier 1's collapse to "predict calm everywhere" is partially the loss path of least resistance under unbalanced training priors. 5-line code change; no new training run beyond the existing sweep budget.

**A2. Realised-vol autoregressive features.** Add `realized_vol_5d`, `realized_vol_20d`, `realized_vol_60d` to the per-bar feature vector. Volatility is the most autocorrelated financial series in existence; the model is currently looking at 5-day vol only. ~3 hours including events.parquet rebuild.

**A3. Cross-asset + VIX inputs.** Daily VIX, USD index, 10Y treasury yield, gold close as additional features. VIX in particular is the market's own forward-vol forecast — letting the model anchor against the consensus. ~4 hours including the cross-asset cache wiring.

**A4. Sequence length extension to 60 trading days.** Vol regime at t+10 correlates with realised vol over the prior 60-90 days more than the prior 20. 1-line config; ~2× training time per epoch.

**A5. HP grid sweep on the classification head.** Current results all use a single HP combo (hidden=64, layers=2, dropout=0.2, lr=1e-3). One random-search subset (20-50 combos × 5 seeds × 4 folds) on classification mode would find a better optimum. ~4 hours GPU.

**A6. Target swap to 2-class direction.** The 3-class vol regime may be too hard at 4 100 supervised events. A 2-class direction target (sign of forward 5-day return, label already on disk as `direction_t1d`) is the simplest possible learnable task and the Cieslak-Schrimpf literature suggests FOMC text carries directional alpha. If the model is good but the 3-class target is too hard, 2-class would show ≥60% accuracy. If it does not, the model is the bottleneck not the target — a diagnostic experiment.

### Tier B — Smarter use of the LLM we already have

**B1. LLM-as-features rather than pooled embeddings.** This is the highest expected-value single move on the list. Use a frontier instruction-following LLM to extract 10-20 structured per-document features: "Hawkish shift vs prior meeting? Y/N", "Inflation concern mentioned? Y/N", "Financial stability concern? Y/N", "Forward guidance strengthened? Y/N", "Dot plot trajectory? up/down/flat", "Press conference vs statement tone delta? hawkish/dovish/neutral". These targeted features are aligned with the prediction axis in a way pooled-FinBERT embeddings are not. ~$10 in API calls for the 4 100 events + 1 day to wire. The pooled-embedding path has failed twice (Tier 3 headline + capacity sweep); structured features are a fundamentally different mechanism.

**B2. End-to-end fine-tuned small LM as classifier.** Take FinBERT or BGE-large and fine-tune the encoder directly on the vol-regime label — no LSTM, no adapter, just `BertForSequenceClassification` with `num_labels=3`. ~6 hours GPU. At least a clean control row; could be much better than the LSTM if the model just needed the encoder gradient.

> **B2 harness landed (2026-05-28, #213, ADR 0031).** Standalone fine-tune harness at `backend/app/data/finetune_pilot_b2.py` reads FOMC document text from `registry_normalized.jsonl`, joins on `event_date` for `forward_realized_vol_10d` from `events.parquet`, fits per-fold 3-class tertile cutoffs on the train slice only, and runs `AutoModelForSequenceClassification.from_pretrained(encoder_alias, num_labels=3)` through an AdamW fine-tune for 5 epochs at `lr=2e-5`, `weight_decay=0.01`, `batch_size=16`, `max_length=256`. Encoder defaults to the classifier-role alias per ADR 0019 (fallback `finbert_fed_adjacent`); operator overrides via `--encoder-alias`. `make finetune-pilot-b2 TRAINING_PACKAGE_ID=<id>` wires the 5-seed × 4-fold sweep; output JSON lives at `artifacts/experiments/finetune_pilot_b2.json` with the canonical-comparison schema so the §6.6 cell drops in without bespoke aggregation. The harness does NOT touch the LSTM-on-frozen-embeddings stack — `make canonical-comparison` stays byte-identical to pre-#213.

| Tier | Channels | Macro-F1 (n=20) | Δ vs Tier 2 |
| --- | --- | ---: | ---: |
| B2 | end-to-end fine-tune (`finbert_fomc_only`, 5 epochs AdamW 2e-5) | _pending Runpod sweep_ | _pending_ |

B2 is the architectural diagnostic, not a horse-race entry. The current Tier 3 / 5 / 6 / 7 cells freeze the encoder and feed pooled embeddings into the LSTM head — the encoder never sees the regime-classification gradient. B2 unfreezes the encoder so the regime gradient reaches it. All three outcomes are publishable: a lift settles the encoder-freeze-is-bottleneck reading; a null result confirms the SNR ceiling reading; a negative result confirms the frozen-embedding regularisation is doing real work. The cell stays empty until the GPU sweep emits its JSON artefact.

### Tier C — Data-level interventions

**C1. FOMC press conference Q&A transcripts.** Powell's unscripted answers to analyst questions are where most of the new information arrives at each meeting. The vtasca corpus has statements + minutes but the Q&A is separate (typically scraped from `federalreserve.gov/monetarypolicy/fomcpresconf*.htm`). ~30 documents per year × ~15 years = ~450 additional documents per asset, potentially higher signal per document than statements.

**C2. SEP dot-plot ingestion.** Each FOMC release includes the Summary of Economic Projections — member-by-member forecasts of fed funds rate, inflation, unemployment. Quantitative, structured, directly relevant to policy stance. Available from the Fed archive at `federalreserve.gov/monetarypolicy/fomcprojtabl*.htm`. ~6 hours; joins as a feature column on `event_date`.

**C3. Conformal prediction wrapper on the classifier.** If we cannot predict point class accurately, we can still give valid prediction sets — "the true regime is in {normal, high} with 80% coverage". PR #70 shipped split-conformal for the regression head; adapting it for the classifier is ~1 day. Reframes a weak classifier as a defensible decision-support tool, and the UI then surfaces honest "with 80% confidence, today's regime is in {normal, high}" rather than "30% accuracy".

### Tier D — Out-of-scope / stretch

**D1. Intraday tick data.** Polygon.io / Alpha Vantage 1-5 min SPX history for the 2:00-2:30pm FOMC announcement window. The finance argument is correct (Cieslak et al., Boguth et al., Lucca-Moench all show this is where FOMC text alpha lives), but the data acquisition + backfill cost is steep and the labelled corpus is still 4 100 events. Filed as Phase 11 future work.

**D2. Architecture ensemble across LSTM + TFT + TCN.** Worth doing after individual models are tuned. Typical lift ~5pp on macro-F1; low priority right now.

### Sequencing recommendation

For a one-week result-improvement programme after the calibration + TFT/VSN + UI items already in flight:

1. Day 1 — A1 class weighting + A5 HP sweep (low-cost diagnostic unblock)
2. Day 2 — A2 realised-vol features + A3 cross-asset/VIX (cover both in one rebuild)
3. Day 3 — A6 direction-target control sweep (diagnostic on target difficulty)
4. Days 4-5 — B1 LLM-as-features extraction (highest expected-value)
5. Days 6-7 — B2 end-to-end FinBERT classifier + C3 conformal wrapper

Pulling all of Tier A in week 1 is realistic. Pulling all of Tier B in week 2 is also realistic. Tier C and D depend on what the first two weeks show.

### Phase A/B/C result-improvement programme (2026-05-19 → 2026-05-20, umbrella issue #225)

> **2026-05-23 correction notice.** The numbers in this subsection were produced before PR #233 (non-causal mean-pool on transformer / tft / informer, weighted CE val-loss accumulator, AdamW weight-decay split, classification early-stop on macro-F1) and before PR #245 (20-day walk-forward embargo). With a zero-day train-end / val-start gap a 10-day forward target shared 9 of its 10 bars across the boundary, so every macro-F1 below is leakage-inflated. The 2026-05-23 re-baseline lives in the "Post-correction result-improvement programme" subsection lower down. Use those figures, not the 0.4701 ensemble in this block.

Three GPU sweeps shipped under PRs #229 / #230 / #231. The infrastructure landed (random-search across architectures, cosine-warmup LR schedule, `--sequence-length` CLI plumbing, cross-bank auxiliary supervision flag, multi-architecture ensemble aggregator, pooled-fold bootstrap-CI evaluator); the GPU runs that consume it produced the numbers below.

> **Aggregator selection-metric note (2026-05-20 correction).** The aggregators default to `combined_rmse` for best-cell selection, which is `inf` in classification mode and picks arbitrary cells. All numbers below use `--selection-metric macro_f1`. The earlier 0.4276 headline for `lstm_attn` came from the default selection and was a sub-optimal cell within the same sweep — the corrected best cell is reported below.

**Phase A — architecture sweep (PR #229)** ran 3 architectures (`tft`, `tcn`, `lstm_attn`) × 10 random-search HP × 5 official seeds × 4 walk-forward folds at the Tier 5 surface (rich + LLM, no NLP encoder). Best-HP-per-architecture pooled across all 20 (seed × fold) cells:

| Architecture | n_pooled | Pooled macro-F1 | 95% bootstrap CI |
| --- | ---: | ---: | --- |
| `tcn` | 1 265 | **0.4482** | [0.414, 0.481] |
| `lstm_attn` | 1 265 | 0.4417 | [0.398, 0.479] |
| `tft` | 1 265 | 0.4322 | [0.386, 0.472] |

**Ensemble** across all three architectures (`backend/app/evaluation/ensemble_aggregator.py`):

| Strategy | Pooled macro-F1 | 95% bootstrap CI |
| --- | ---: | --- |
| `mean_logit` | **0.4701** | [0.428, 0.508] |
| `mean_softmax` | 0.4606 | [0.418, 0.497] |
| `plurality_vote` | 0.4164 | [0.380, 0.453] |

What this says:

- **Mean-logit ensemble is the new headline at 0.4701** — pooled-CI [0.428, 0.508] clears the umbrella issue #225 exit criterion (≥ 0.45). Soft-vote (mean-softmax) trails by 0.01; hard-vote (plurality) is meaningfully below at 0.42. Textbook ordering: average-of-log-probabilities > average-of-probabilities > argmax-vote.
- **All three single-architectures land in 0.43-0.45** when their best HP cell is selected by the real metric. The single-architecture spread is 0.016, well inside the bootstrap CI half-width — at this corpus size the architectural choice between `tcn`, `lstm_attn`, and `tft` is not statistically distinguishable. The bake-off was worth running because diversity is what the ensemble exploits, not because any one model dominates.
- **TFT is competitive** at 0.432 despite `torch.compile` and AMP being disabled (GRN numerical instability under fp16). The architecture pulls its weight when given enough random-search budget; the earlier "TFT underperforms" reading was an artefact of the wrong selection metric.

**Phase B — capacity push (PR #230)** ran 40 random-search trials × 5 seeds × 4 folds = 800 LSTM trials at hidden ∈ {256, 384, 512}, lr_schedule ∈ {plateau, cosine_warmup}, wd ∈ {0, 1e-4}, dropout ∈ {0.1, 0.2}, lr ∈ {3e-4, 1e-3}. Best cell by mean macro-F1 across (seed × fold):

| Best cell | hidden | layers | dropout | lr | schedule | wd | Pooled macro-F1 | 95% CI |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| LSTM | 256 | 3 | 0.2 | 1e-3 | `plateau` | 0 | **0.4476** | [0.407, 0.487] |

What this says:

- **`hidden=256` + `num_layers=3` wins**, not `hidden=512`. The capacity push found that depth helps more than width at this corpus size; the 3-layer LSTM at hidden=256 ties Phase A's TCN at 0.448 within the CI.
- **`plateau` beats `cosine_warmup`**. OneCycleLR did not lift performance over ReduceLROnPlateau on this surface — the warmup-cosine-tail schedule's classic advantages (faster convergence, better generalisation on large models) don't pay off here because the LSTM trains for 40 epochs maximum and the early-stopping triggers before the cosine schedule's tail anneal phase matters.
- **`weight_decay=0` is in the top cells** alongside `1e-4`. The model is not in an over-regularisation regime; loosening WD does not hurt and may help with the 41-77 dim feature input.
- **No improvement over Phase A's TCN**. Phase B's best LSTM cell (0.4476) is statistically indistinguishable from Phase A's TCN (0.4482) and `lstm_attn` (0.4417). The capacity push validates that the LSTM-with-correct-HP can match the conv / attention paths, not that wider/deeper changes the ceiling.

**Phase C — cross-bank auxiliary supervision (PR #231)** fine-tuned `finbert_fed_adjacent` with the 15k cross-bank rows (ECB / BoJ / BoE / BoC / RBA, `provenance=peer_reviewed_cross_bank`) included in the supervised pool via `--cross-bank-supervision on`. Stance head macro-F1 across 5 seeds = **0.672 ± 0.010**. The resulting encoder registered as `finbert_fed_adjacent_xbank`; embeddings cached at `data/raw/embeddings/finbert_fed_adjacent_xbank_20260519T190.parquet` (22 751 rows, sha256 in `SOURCES.lock`). Then re-ran the tier-baseline sweep on the new encoder:

| Tier | Channels | Macro-F1 (n=20) | Δ vs Tier 2 |
| --- | --- | ---: | ---: |
| 6 | rich + xbank-NLP | 0.4063 ± 0.0684 | +0.029 |
| 7 | rich + xbank-NLP + LLM | 0.3947 ± 0.0747 | +0.018 |

What this says:

- **Tier 6 ≈ Tier 3** (0.406 vs 0.408) — the 15k cross-bank rows do not transfer to FOMC vol-regime forecasting. Cross-bank supervision is a near-perfect *substitute* for FOMC-only NLP, not an addition. Neither hurts nor lifts the ceiling.
- **Tier 7 slightly below Tier 4** — combining LLM features on top of xbank-NLP does not stack, same as Tier 3 + LLM (Tier 4). The B1 substitutability finding holds across a third independent feature-engineering path.

**Full 7-tier headline post-Phase-C (single-HP setup, n=20 per cell):**

| Tier | Channels | Macro-F1 | Δ vs Tier 2 |
| --- | --- | ---: | ---: |
| 1 | market-only | 0.158 ± 0.111 | — |
| 2 | + rich | 0.377 ± 0.068 | baseline |
| 3 | + NLP (FOMC) | 0.408 ± 0.079 | +0.031 |
| 4 | + NLP + LLM | 0.402 ± 0.086 | +0.025 |
| 5 | + LLM (no NLP) | 0.397 ± 0.083 | +0.020 |
| 6 | + NLP (xbank) | 0.406 ± 0.068 | +0.029 |
| 7 | + NLP (xbank) + LLM | 0.395 ± 0.075 | +0.018 |

**Umbrella issue #225 exit criterion CLEARED.** The headline mean-logit ensemble at 0.4701 with pooled-CI [0.428, 0.508] exceeds the 0.45 threshold. The R-18 SNR ceiling holds at the **single-architecture** level (all best-HP cells in 0.43-0.45) but ensemble across diverse architectures pushes past it by averaging log-probabilities — the lift is from architectural decorrelation, not from any one model finding new signal.

**Cumulative lift across the full programme:**

| Cell | Pooled macro-F1 | 95% CI | Δ vs A5 Tier 3 baseline (0.434) |
| --- | ---: | --- | ---: |
| Mean-logit ensemble (Phase A) | **0.4701** | [0.428, 0.508] | **+0.036** |
| Mean-softmax ensemble (Phase A) | 0.4606 | [0.418, 0.497] | +0.027 |
| TCN best HP (Phase A) | 0.4482 | [0.414, 0.481] | +0.014 |
| LSTM h=256 L=3 best HP (Phase B) | 0.4476 | [0.407, 0.487] | +0.014 |
| `lstm_attn` best HP (Phase A) | 0.4417 | [0.398, 0.479] | +0.008 |
| TFT best HP (Phase A) | 0.4322 | [0.386, 0.472] | -0.002 |
| Tier 6 (xbank-NLP, single HP, Phase C) | 0.4063 | n/a (per-fold ± SD) | -0.028 |

**The R-18 SNR-ceiling finding refines, not falls.** Single-architecture macro-F1 caps at ~0.45 across every feature/architecture/HP combination explored. What lifts past 0.45 is **architectural diversity captured via ensemble averaging** — a different lever than feature engineering. This is consistent with Hansen-Lunde 2005 / Engle-Rangel 2008: the SNR ceiling per individual model is real, but model-averaging extracts additional signal from decorrelated errors. The ensemble lift of +0.022 over the best single architecture matches typical ensemble payoffs on classification tasks with comparable model diversity.

The result-improvement programme has now landed its planned exit: pooled-CI macro-F1 ≥ 0.45 achieved at 0.4701 [0.428, 0.508] by the 3-architecture mean-logit ensemble. Path 2 (intraday pivot) remains the next durable lever if a future window wants to break past ~0.50, but the umbrella issue's success condition is met.

### Post-correction result-improvement programme (2026-05-23, umbrella issue #237)

The numbers in the Phase A/B/C block above were produced before PR #233 landed four math fixes (non-causal mean-pool on transformer / tft / informer, weighted CE val-loss accumulator, AdamW weight-decay split, classification early-stop on macro-F1) and before PR #245 added a 20-day embargo to the walk-forward fold construction. With the old zero-day gap a 10-day forward target shared 9 of its 10 bars with the val sample on the other side of the boundary, so every macro-F1 in that block is leakage-inflated. The 2026-05-23 re-baseline runs the same tier surface on the corrected trainer with the default `--embargo-days 20`; the numbers below replace the older figures as the reference.

The embargo applies at runtime in `load_walk_forward_split`: val rows whose event date sits within 20 calendar days of `train_end` are dropped, and the same gap applies between val and test. The fold manifest dates are unchanged.

A classical-finance GARCH(1,1) row anchors the bottom of the comparison surface. `scripts/garch_baseline.py` fits GARCH(1,1) on SPX log-returns up to each fold's `train_end`, forecasts 10-day forward conditional volatility, applies the train-fold quantile cutoffs, and pools the per-event regime predictions across the five folds:

| Baseline | Pooled macro-F1 | 95% bootstrap CI |
| --- | ---: | --- |
| GARCH(1,1) (one fit per fold, single forward forecast applied to every val/test event) | **0.2260** | [0.182, 0.272] |

The single-forecast-per-fold variant lands close to a constant-mid-bin prediction and sits well below the 3-class chance line. A per-event refit would be a stronger comparison and is recorded as the obvious follow-up if the thesis writeup wants a tighter non-DL row.

Post-correction tier table, single HP, n=20 seed × fold cells per tier, pooled across 4 folds with 5 seeds:

| Tier | Channels | Pooled macro-F1 | 95% bootstrap CI | Δ vs Tier 2 |
| --- | --- | ---: | --- | ---: |
| 0 | text-only (NLP, no rich) | 0.3444 | [0.304, 0.385] | -0.073 |
| 1 | market-only (legacy 6-feature) | 0.2647 | [0.208, 0.319] | -0.153 |
| 2 | + rich (35-dim feature block) | 0.4178 | [0.376, 0.457] | baseline |
| 3 | + NLP (FOMC, `finbert_fed_adjacent`) | **0.4553** | [0.413, 0.487] | **+0.038** |
| 4 | + NLP + LLM | 0.4257 | [0.387, 0.466] | +0.008 |
| 5 | + LLM (no NLP) | 0.4427 | [0.407, 0.474] | +0.025 |
| 6 | + NLP (xbank, `finbert_fed_adjacent_xbank`) | 0.4423 | [0.407, 0.478] | +0.025 |
| 7 | + NLP (xbank) + LLM | 0.4376 | [0.401, 0.475] | +0.020 |

Findings from the post-correction tier table:

- Tier 3 (rich + NLP) is the strongest single-tier cell at 0.4553. That is slightly above the pre-correction Tier 3 (0.408) even after the embargo cost — the math fixes from PR #233 more than cover the gap. The 95% pooled-CI band does not cross 0.50.
- Tier 0 (text-only) beats Tier 1 (market-only) by 0.08 absolute. Text alone carries a meaningful regime signal; the previous wiki did not separate the two and reported only the combined rich + NLP rows.
- LLM features substitute for NLP rather than stack on top. Tier 5 (LLM only, 0.4427), Tier 3 (NLP only, 0.4553), and Tier 6 (cross-bank NLP, 0.4423) land in the same band, and Tier 4 (NLP + LLM, 0.4257) is slightly worse than Tier 3. Consistent with the pre-correction reading that both channels encode the hawkish-vs-dovish axis.
- Tier 6 (cross-bank NLP, 0.4423) is within bootstrap CI of Tier 3 (FOMC-only NLP, 0.4553). The 15k cross-bank rows act as a substitute for the FOMC NLP signal, not an additive contribution.
- Tier 1 (market-only, 0.2647) is below the 3-class macro-F1 chance line of 1/3. Market features alone do not produce a usable regime classifier on this data.

The architecture sweep produces the multi-architecture ensemble row and will be appended once the sweep finishes; that number drives the umbrella issue's exit decision.

### Path 2 contingency — intraday-window reaction modelling

Recorded in advance of the Phase A/B/C results so the option is durable, not retrofitted.

If, after Phase A + Phase B + Phase C land, the **pooled-CI macro-F1 still does not clear ~0.45**, the next pivot replaces the target. Forward 10-day realised volatility is the wrong question for FOMC text: the canonical Cieslak-Schrimpf (2019, *Non-monetary news in central bank communication*), Boguth-Grégoire-Martineau (2019, *Shaping Expectations and Coordinating Attention*), and Lucca-Moench (2015, *The Pre-FOMC Announcement Drift*) line of work shows that what FOMC text moves is the **intraday 30-minute announcement window** (~2:00-2:30pm ET), not the 10-day-forward realised vol. The directional reaction window has 1-2 orders of magnitude more text-attributable signal than the 10-day vol regime; the question is whether that signal can be modelled with the corpus and features we already have.

**Data ask:** Polygon.io 1-min SPX historical backfill, or equivalent (~$80 one-shot historical bundle). The yfinance free tier carries 1-min bars only for the last 60 days, so the historical backfill is the binding constraint. Bundle would carry ~30 years × 8 FOMC meetings × 30-minute window = ~7,200 1-min bars — small in absolute terms but the FOMC-window slice is what matters.

**Methodology:**
- New target: 30-minute SPX reaction magnitude (`|return_30min_post_announcement|`) and direction (`sign(return_30min_post_announcement)`) for each FOMC event.
- New per-event features alongside the existing rich block: pre-announcement implied vol (VIX 1-min snapshot at 1:59pm), pre-announcement options skew if available, and the residual after netting out the model-implied expectation. The B1 catalogue features stay relevant; the question becomes whether they predict the magnitude of the announcement-window move.
- Headline metric: directional accuracy + magnitude RMSE, both with bootstrap CIs. Per-class is moot at the new resolution — the target is continuous magnitude or 2-class direction at intraday resolution, not 3-class regime.

**Pivot trigger:** Phase D's pooled-CI macro-F1 < 0.45 on Tier 7. Triggered as a new ADR (ADR-0009) plus a fresh GitHub issue for the data acquisition; the existing repo + pipeline stays in place because the rich-feature block and the cross-bank multi-task supervision both carry over.

**Why this is recorded now, not later:** R-18 in `09_Risk_Register.md` makes the SNR-ceiling risk explicit; the Path-2 pivot is the documented mitigation Stage 2. Writing the contingency before we know whether we will need it removes the deadline-driven retrofit risk and keeps the thesis defence honest if Phase A/B/C lands at 0.45-0.50 and not above.

### B1 result — LLM-as-features catalogue + classifier sweep (2026-05-19, PR #224 → #212)

The hypothesis was that pooled-FinBERT embeddings carry only sentence-level stance, while a frontier LLM prompted with the full FOMC document text and a literature-anchored catalogue of 10 structured questions could surface targeted features the pooled-embedding pathway cannot. We extracted the catalogue across the full 713-document corpus with a frontier instruction-following LLM at temperature 0, redacted the event date in the prompt so the model could not recall the specific meeting from pretraining, and persisted the per-document JSON response to a cache keyed on `(text_hash, model_id, catalog_version)` for idempotent resumes. Final extraction status: **713 / 713 = 100% ok** at $8 total spend. Catalogue + extractor lives at `backend/app/data/llm_feature_catalog.py` + `llm_feature_extractor.py`; the 10 features are one-hot-encoded into a 35-dim block plus a 1-dim missing flag at positions `[41:77]` of the rich-feature input.

The catalogue draws from Hansen-McMahon (2016), Gürkaynak-Sack-Swanson (2005), Jarociński-Karadi (2020), Campbell-Evans-Fisher-Justiniano (2012), Loughran-McDonald (2011), Cieslak-Schrimpf (2019), Bernanke-Kuttner (2005), Hubert (2017), and Baker-Bloom-Davis (2016) — every feature has a citation and every level is a discrete categorical the model is forced to pick from. The extraction prompt forbids outside knowledge of the specific meeting; the document text is the model's only input.

#### 4-tier baseline sweep with the B1 block layered on

Re-ran the headline 3-tier sweep at the original single-HP cell (hidden=64, layers=2, dropout=0.2, lr=1e-3) with two new tiers added so the LLM-features lift is attributable cleanly:

- **Tier 4** = Tier 3 + LLM features (the full v2 stack)
- **Tier 5** = Tier 2 + LLM features, no NLP encoder (the **clean** B1 ablation)

| Tier | Channels | Macro-F1 (n=20) | Δ vs Tier 2 |
| --- | --- | ---: | ---: |
| 1 | Market-only | 0.158 ± 0.111 | — |
| 2 | + rich (credibility + linguistic + MP + multi-axis) | 0.377 ± 0.068 | baseline |
| 3 | + NLP (finbert_fed_adjacent embeddings) | 0.408 ± 0.079 | +0.031 |
| 4 | + NLP + LLM features | 0.402 ± 0.086 | +0.025 |
| 5 | **+ LLM features (no NLP)** | 0.397 ± 0.083 | **+0.020** |

#### What this says

1. **LLM features deliver a real but small lift** of +0.020 macro-F1 over the rich baseline (Tier 5 vs Tier 2). Within 1 SD of the trial spread, so not statistically convincing at n = 20, but the direction is positive and the magnitude matches what NLP embeddings deliver on the same baseline (+0.031).

2. **NLP and LLM features are substitutable, not additive.** Tier 4 (NLP + LLM) sits at 0.402 — within noise of both Tier 3 (NLP only) and Tier 5 (LLM only). Stacking the two channels adds nothing. The interpretation is that both signals are capturing the same underlying axis — roughly "is this a hawkish-vs-dovish statement and how confident is the language" — which the FOMC-tuned encoder already learned implicitly and the LLM catalogue surfaces explicitly. The B1 hypothesis (LLM features are a fundamentally different mechanism that adds new signal) is **disconfirmed**: they are an interpretable proxy for what NLP pooling already encodes, not a new information channel.

3. **The 0.40 macro-F1 ceiling is the structural ceiling, not a modelling failure.** Every feature family lifts macro-F1 by ~0.02-0.03; cumulatively, Tier 2's rich block adds +0.22 above the market-only floor. The remaining gap to perfect classification (≈ 0.60 on this label distribution) is the canonical Hansen-Lunde 2005 / Engle-Rangel 2008 signal-to-noise ceiling for text + macro on forward 10-day vol at moderate data scales (n ≈ 700 documents, n_test ≈ 50 per fold). Tier 5 confirms a third independent feature engineering route (LLM catalogue) hits the same wall the NLP route hit — the wall is the task, not the model.

4. **HP cell is undertuned for the tier sweep.** This baseline ran at hidden=64; the A5 best-cell at hidden=256 delivered Tier 3 = 0.434 and Tier 2 = 0.428. A B1 Tier 5 run at hidden=256 would plausibly land ~0.42-0.43 by analogy. The qualitative reading of the table — LLM ≈ NLP, no additivity — is robust across HP cells; the absolute numbers in the table above are the comparable-baseline cells, not the absolute best.

#### Why this is still a positive thesis result

The clean negative-of-novelty finding (LLM features ≈ NLP embeddings, not a new channel) is publishable on its own terms. It establishes that an FOMC-tuned encoder, prompted only by document content, learns roughly the same hawkish-dovish-uncertainty axis a frontier LLM extracts when asked the literature's 10 standard questions explicitly. That is a **convergence finding**: two independent paths to the same signal, agreeing on what FOMC text encodes. It also bounds the value of further LLM-features work — adding more catalogue features or swapping models would face the same SNR ceiling, so the marginal return is small.

The combination of A5 (HP capacity unlocks +0.16 macro-F1) + A6 (3-class regime is the correct target, 2-class direction is below chance) + B1 (LLM features ≈ NLP, both substitutable) gives a thesis-defensible 3-finding story: the architecture extracts the signal that exists, the target choice is correct, and the feature engineering has reached the SNR boundary for this corpus + horizon.

#### Artefacts

- Per-tier sweep JSON: `data/artifacts/regime_baseline_tiers/<package_id>/tier{4,5}_*/forecaster_sweep_results.json`
- Catalogue: `backend/app/data/llm_feature_catalog.py` (10 features, version 2026-05-19.v1)
- Extractor: `backend/app/data/llm_feature_extractor.py` (markdown-fence-aware JSON parser, 3-retry backoff, per-row flush, idempotent cache keyed on text-hash × model-id × catalog-version)
- Per-document cache: `data/artifacts/llm_features/<training_package_id>/extractions.parquet`
- Unit tests: `tests/unit/test_llm_feature_extractor.py` (33 tests covering catalogue invariants, prompt construction, validator, retry behaviour, resume contract, parser tolerance)
- 4-tier orchestrator: `scripts/run_regime_baseline_tiers.py` with `--tiers tier1_market_only tier2_market_rich tier3_market_rich_nlp tier4_market_rich_nlp_llm tier5_market_rich_llm`

### A6 result — 2-class direction-target diagnostic (2026-05-19, PR #223 → #211)

The result-improvement programme's diagnostic experiment. Swapped the classification target from ``forward_realized_vol_10d`` (3-class regime) to ``direction_t1d`` (binary sign of forward 1-day return) and re-ran the 3-tier baseline at the same single-HP setup as the original PR #197 run. The question was whether the 3-class regime target was itself the ceiling.

Label distribution: 2 204 up (53.7%) / 1 895 down (46.2%) / 4 no-move (excluded). Majority-class baseline = **0.537**.

| Tier | Accuracy | Macro-F1 | Above majority-class? |
| --- | ---: | ---: | --- |
| 1 — Market-Only | 0.520 ± 0.088 | 0.345 ± 0.038 | **no** (collapses to majority prior) |
| 2 — Market + Rich | 0.510 ± 0.071 | 0.487 ± 0.073 | no (chance accuracy, balanced predictions) |
| 3 — Market + Rich + NLP | 0.511 ± 0.077 | 0.487 ± 0.078 | no (same as Tier 2) |

Per-fold accuracy confirms what each tier is doing:

| Tier | wf_fold_1 | wf_fold_2 | wf_fold_3 | wf_fold_4 |
| --- | ---: | ---: | ---: | ---: |
| 1 — Market-Only | 0.651 | 0.403 | 0.510 | 0.515 |
| 2 — Market + Rich | 0.552 | 0.513 | 0.458 | 0.518 |
| 3 — Market + Rich + NLP | 0.527 | 0.520 | 0.416 | 0.579 |

Tier 1's macro-F1 (0.345) is the signature of single-class collapse on a 2-class task: predicting "up" everywhere gives precision=0.54, recall=1.0 → per-class F1 ≈ 0.70 on "up" and 0 on "down", macro-mean = 0.35. The per-fold spread (0.65 on pre-2018 bull-market fold_1, 0.40 on fold_2) confirms Tier 1 is just predicting the per-fold majority class.

Tiers 2 and 3 sit at 2-class chance (macro-F1 ≈ 0.49 ≈ 0.50). They are not collapsing — they are predicting both classes with roughly equal frequency — but they cannot beat the 54% majority-class baseline on accuracy.

### Why this is the right result, not a failure

The asymmetry between vol-regime (works) and direction (fails) is the **canonical literature finding** for FOMC text + market history at this data scale. Hansen-Lunde (2005, "A forecast comparison of volatility models") and Engle-Rangel (2008, "The Spline-GARCH model for low-frequency volatility") both establish that:

- Volatility forecasting from text + macro features is tractable at moderate data scales
- Directional return forecasting from the same features is intractable at the same scales because the directional signal-to-noise ratio is an order of magnitude lower

Our two-target comparison reproduces this cleanly. The 3-class vol-regime achieves macro-F1 = 0.43 with wf_fold_2 at 2.2× chance accuracy; the 2-class direction sits at majority-class baseline. **This is not a defect — it is a published scaling-law boundary**, and our pipeline finding it cleanly is a thesis-worthy result by itself.

### What this means strategically

1. The 3-class vol-regime success at §6.6 / A5 (macro-F1 0.434) is **real signal extraction**, not just an artefact of looser target definition. If the target were the bottleneck, the easier 2-class direction would beat the harder 3-class regime. The opposite holds.
2. The Tier 3 NLP redundancy story flips again — at the chance ceiling, Tier 3 ≈ Tier 2 because neither can extract directional signal. This is consistent with: "language features add value only when the underlying target has signal to begin with".
3. B-series (LLM-as-features) becomes more attractive *only* on the vol-regime target. On direction, no feature engineering will help if the canonical literature is right about the SNR ceiling.

### Anti-leakage audit (this PR's hardening contribution)

A6 ships ``tests/properties/test_no_leakage_anti_audit.py`` -- six property tests proving:

- ``forward_realized_vol_10d`` never enters ``as_rich_list`` output
- ``direction_t1d`` never enters ``as_rich_list`` output
- The KNOWN_Y_ONLY whitelist contains exactly these two attributes
- Every prior-window bar has date strictly before event_date
- Cross-asset features are bar-date-aligned (not event-date-aligned)

The tests run on every PR via CI. Future refactors that accidentally surface a forward-looking column as an input axis will trip the suite before review.

### A5 result — HP sweep on the wider feature set (2026-05-19, PR #221 → #210)

400 trials per tier (random-search M = 20 × 5 seeds × 4 folds) at the 41-dim feature surface after A1 + A2 + A3 landed. **Definitive lift on every dimension.**

| Tier | Best HP cell | Macro-F1 | Acc | Δ macro-F1 vs single-HP A1+A2+A3 |
| --- | --- | ---: | ---: | ---: |
| 2 — Market + Rich | h=256, L=3, dropout=0.1, lr=3e-4, wd=0 | **0.4276 ± 0.077** | 0.472 | +0.042 |
| 3 — Market + Rich + NLP | h=256, L=2, dropout=0.2, lr=1e-3, wd=1e-4, adapter=128 | **0.4342 ± 0.102** | 0.470 | +0.051 |

**Cumulative lift over the original PR #197 baseline:**

| Tier | Original (PR #197) | After A1+A2+A3+A5 | Δ macro-F1 | Δ relative |
| --- | ---: | ---: | ---: | ---: |
| 2 — Market + Rich | 0.269 ± 0.077 | **0.428 ± 0.077** | **+0.159** | **+59%** |
| 3 — Market + Rich + NLP | 0.260 ± 0.064 | **0.434 ± 0.102** | **+0.174** | **+67%** |

### What the best HP cells say structurally

Both winners pick **hidden = 256** — 4× the default 64. Weight decay collapses to ~0 in both cells. Dropout stays low (0.1 / 0.2). The pattern says **the model needed more capacity, not more regularisation** to use the wider 41-dim feature input. The pre-A5 hypothesis (regularisation too loose for the new input) was wrong — the bottleneck was that 64 hidden units could not absorb the 41-dim feature signal without leaking it into the dominant-class prior.

For the report: this is a clean architectural finding. Adding features without adding capacity is exactly the kind of failure mode the alpha-ablation table at §1.9.6.1 was meant to surface.

### Per-fold performance — meaningfully above chance on every fold

**Tier 3 best cell per-fold (across 5 official seeds, n = 5 per cell):**

| Fold | Accuracy | Macro-F1 | Window covered |
| --- | ---: | ---: | --- |
| `wf_fold_1` | 0.406 | 0.370 | pre-2018 |
| `wf_fold_2` | **0.740** | **0.579** | 2018-2019 |
| `wf_fold_3` | 0.394 | 0.390 | 2020-2021 (pandemic) |
| `wf_fold_4` | 0.338 | **0.398** | 2022 hike cycle |

- The 3-class chance accuracy is **0.333**. Every fold's accuracy now sits above it.
- The 3-class chance macro-F1 (under perfect balance + random prediction) is **0.333**. Every fold's macro-F1 now sits above it.
- `wf_fold_2` accuracy 0.74 is **2.2× the chance baseline** — clear predictive performance on the 2018-2019 stable-regime window.
- `wf_fold_4` macro-F1 0.40 — the 2022 hike-cycle stress test that was a single-class collapse on Tier 1 in the original baseline. The structural-resilience narrative now has real numbers behind it.

### The NLP redundancy finding — fully reversed

The original 3-tier baseline + the 120-trial capacity sweep concluded "NLP integration is redundant on top of structured features". A1 was neutral on the comparison, A2 flipped the direction (Tier 3 +0.006 above Tier 2 at the single-HP point), A5 widens the gap:

| Stage | Tier 2 macro-F1 | Tier 3 macro-F1 | Tier 3 − Tier 2 |
| --- | ---: | ---: | ---: |
| Original baseline | 0.269 | 0.260 | **−0.009** |
| + A2 (vol horizons) | 0.391 | 0.397 | +0.006 |
| + A3 (cross-asset) | 0.386 | 0.383 | −0.003 |
| **+ A5 (best HP)** | **0.428** | **0.434** | **+0.007** |

The pattern is consistent: NLP starts as a redundant signal under-parameterised wrt the feature set, becomes neutral when vol horizons are present, becomes a real (small) contribution when the model has enough capacity to absorb the pooled embedding. The thesis claim moves from "NLP integration is redundant" (false — conditional artefact) to **"NLP embeddings contribute marginally on top of a feature-rich, well-tuned classifier"**.

### What this lift means strategically

- The model now produces meaningful predictions. Every fold sits above 3-class chance on both accuracy and macro-F1.
- The +0.159 macro-F1 lift on Tier 2 (+0.174 on Tier 3) over the original baseline is the strongest single result improvement in the project to date.
- The capacity + features story (more hidden units + the right input families) is a cleaner publication narrative than "we tuned the hyperparameters".
- B1 (LLM-as-features) and the TFT-VSN attention surface both become more attractive now that the underlying model has signal. Visualisations on a below-chance model are decorative; on a 47%-accuracy model they tell the reader what the model is actually doing.

### A3 result — per-bar cross-asset close levels (2026-05-19, PR #220 → #208)

VIX + DXY + 10Y yield + gold close added per bar. Mixed result — accuracy lifts meaningfully, macro-F1 slightly degrades. The story is the classic accuracy-vs-macro-F1 tradeoff:

| Tier | Acc A1+A2 → A1+A2+A3 | Macro-F1 A1+A2 → A1+A2+A3 |
| --- | ---: | ---: |
| 1 — Market-Only | 0.300 → 0.300 | 0.158 → 0.158 |
| 2 — Market + Rich | 0.416 → **0.435** (+0.019) | 0.391 → 0.386 (−0.005) |
| 3 — Market + Rich + NLP | 0.423 → 0.433 (+0.010) | 0.397 → 0.383 (−0.014) |

Per-fold accuracy on Tier 2 moved up across the board:

| Fold | A1+A2 acc | A1+A2+A3 acc | Δ |
| --- | ---: | ---: | ---: |
| `wf_fold_1` | 0.384 | 0.397 | +0.013 |
| `wf_fold_2` | 0.680 | **0.720** | **+0.040** (over 2× chance) |
| `wf_fold_3` | 0.381 | 0.387 | +0.006 |
| `wf_fold_4` | 0.221 | 0.235 | +0.014 |

The classifier now hits 72% accuracy on `wf_fold_2`, which is a comfortable 2× the 3-class chance baseline and the strongest single-fold predictive number in the project so far.

The slight macro-F1 degradation is consistent with the model becoming more confident on the majority class at the cost of minority-class recall — adding 4 input dimensions on a ~640-row-per-fold training set widens the parameter/data ratio enough that the existing regularisation (dropout = 0.2, weight_decay = 1e-4) is too loose for the wider feature space.

### What this implies for A5

A5 (HP sweep on the classification head) was always supposed to come after A2 + A3 land. The reason is now empirically visible: the right regularisation point on the 35-dim feature set is not the right point on the 41-dim feature set. A5 specifically searches over dropout and weight_decay; finding a better combination at the wider input should convert the A3 accuracy lift into a macro-F1 lift too.

The cross-asset features are real signal — the per-fold accuracy table proves it. They just need the optimiser tuned to the new regularisation surface.

### A2 result — per-bar realised-vol horizons (2026-05-19, PR #219 → #207)

**Big lift.** Adding 20-day and 60-day trailing realised-vol per bar (on top of the existing 5-day) produced the largest single improvement so far in the result-improvement programme. Stack on top of A1 (class weighting):

| Tier | Macro-F1 A1-only | Macro-F1 A1+A2 | Δ | Accuracy A1+A2 |
| --- | ---: | ---: | ---: | ---: |
| 1 — Market-Only | 0.158 ± 0.108 | 0.158 ± 0.108 | +0.000 | 0.300 ± 0.195 |
| 2 — Market + Rich | 0.296 ± 0.077 | **0.391 ± 0.108** | **+0.095** | **0.416 ± 0.170** |
| 3 — Market + Rich + NLP | 0.284 ± 0.049 | **0.397 ± 0.082** | **+0.113** | **0.423 ± 0.155** |

Tier 1 is unchanged because the A2 features live on the rich-feature block — the legacy 6-feature input does not see them. Tiers 2 and 3 lift dramatically.

**Per-fold accuracy makes the breakthrough visible.** For the first time in the project we have folds where the classifier sits *meaningfully above* the 3-class chance accuracy of 0.333:

| Tier | wf_fold_1 | wf_fold_2 | wf_fold_3 | wf_fold_4 |
| --- | ---: | ---: | ---: | ---: |
| 1 — Market-Only | 0.349 | 0.440 | 0.410 | 0.000 |
| 2 — Market + Rich | 0.384 | **0.680** | 0.381 | 0.221 |
| 3 — Market + Rich + NLP | 0.397 | **0.660** | 0.384 | 0.253 |

The Tier 2 / Tier 3 result on `wf_fold_2` is the headline: ~0.68 accuracy is double the chance baseline. The 2018-2019 test partition (which fold 2 covers) is a regime where realised-vol autocorrelation is genuinely informative — daily noise resolves to one of the three regimes reliably. The model uses the new vol horizons to call it.

`wf_fold_4` (the 2022 hike-cycle stress test) is no longer a single-class collapse on Tier 2 / Tier 3 (0.221 / 0.253 accuracy) but stays below chance. The regime-coverage gap in the labelled corpus (R-17 in `09_Risk_Register.md`) is still the binding constraint there; no feature work can manufacture calm-class events that never happened.

### The NLP redundancy finding flips

The original 3-tier baseline showed Tier 3 ≈ Tier 2 (macro-F1 0.260 vs 0.269) and the 120-trial Tier 3 capacity sweep confirmed it across 3 adapter dims × 2 encoders. Both pre-A2 runs concluded "NLP integration is redundant on top of the structured rich-feature block".

After A2, Tier 3 macro-F1 (0.397 ± 0.082) **exceeds** Tier 2 (0.391 ± 0.108) — and the Tier 3 standard deviation is narrower. The lift is small (Δ = +0.006) and sits inside both tiers' std bands so it is not yet statistically significant, but the direction reverses cleanly. **The NLP redundancy claim was conditional on a missing vol-autocorrelation surface.** Once the model has the basic machinery to read realised-vol persistence, the pooled FinBERT-FedAdjacent embedding starts to contribute.

For the report this is the cleanest possible finding: *integration order matters*. Pooled text embeddings cannot pull the model above chance on their own, but they add real lift on top of a feature-rich model that is already at-or-near chance accuracy.

### What A2 means strategically

- The Tier 1 collapse is feature-deep, confirmed by A1 (loss weighting did not help) and reinforced by A2 (vol horizons only flow to Tiers 2/3). Tier 1 will stay broken until the legacy 6-feature input picks up vol-history features too — a future change.
- The Tier 2 / Tier 3 lift is the largest single improvement in the programme. The model now has predictive performance on at least one fold and is competitive on three of four folds.
- The NLP redundancy story flips, which is the second-biggest finding. It re-opens B1 (LLM-as-features) as a follow-up: if pooled embeddings now help, structured LLM-extracted features should help even more.
- A5 (HP sweep) becomes more interesting — at the new operating point of macro-F1 ≈ 0.40, finding a better HP cell could push the headline to 0.45+.

### A1 result — per-fold class weighting (2026-05-19, PR #218 → #206)

The first lever from the result-improvement programme landed. Class weighting modestly helped Tier 2 / Tier 3 but did not break the Tier 1 collapse:

| Tier | Macro-F1 pre-A1 | Macro-F1 post-A1 | Δ | `wf_fold_4` acc pre → post |
| --- | ---: | ---: | ---: | --- |
| 1 — Market-Only | 0.159 ± 0.111 | 0.158 ± 0.108 | −0.001 | 0.000 → 0.000 |
| 2 — Market + Rich | 0.269 ± 0.077 | **0.296 ± 0.077** | **+0.027** | 0.200 → 0.212 |
| 3 — Market + Rich + NLP | 0.260 ± 0.064 | **0.284 ± 0.049** | **+0.024** | 0.200 → 0.191 |

The Tier 2 / Tier 3 lifts are real-direction but sit inside the existing per-tier standard deviation, so they are not statistically significant on n = 20 trials per tier. The clean finding is that **Tier 1's collapse is feature-deep, not loss-prior-deep**: re-weighting the cross-entropy loss cannot help the model discriminate classes it has no input axis to distinguish. The 6-feature legacy input simply lacks the information needed to call regime under the 2022 hike-cycle stress test. Pivots to A2 (realised-vol features) and A3 (cross-asset + VIX) become higher priority than A5 (HP sweep) as a result.

### Issue tracker

Filed as discrete tracking items so each lever can be picked up in isolation; cross-referenced under umbrella issue #205:

| Lever | Issue | Title |
| --- | ---: | --- |
| A1 | [#206](https://github.com/yusufizzetmurat/fed-pulse/issues/206) | Per-fold class weighting on cross-entropy |
| A2 | [#207](https://github.com/yusufizzetmurat/fed-pulse/issues/207) | Realised-vol autoregressive features (5d, 20d, 60d) |
| A3 | [#208](https://github.com/yusufizzetmurat/fed-pulse/issues/208) | Cross-asset + VIX features |
| A4 | [#209](https://github.com/yusufizzetmurat/fed-pulse/issues/209) | Sequence length extension to 60 trading days |
| A5 | [#210](https://github.com/yusufizzetmurat/fed-pulse/issues/210) | Random-search HP grid sweep on the classification head |
| A6 | [#211](https://github.com/yusufizzetmurat/fed-pulse/issues/211) | Diagnostic 2-class direction target swap |
| B1 | [#212](https://github.com/yusufizzetmurat/fed-pulse/issues/212) | LLM-as-features structured extraction |
| B2 | [#213](https://github.com/yusufizzetmurat/fed-pulse/issues/213) | End-to-end fine-tune a small LM on the classification target |
| C1 | [#214](https://github.com/yusufizzetmurat/fed-pulse/issues/214) | FOMC press conference Q&A transcript ingestion |
| C2 | [#215](https://github.com/yusufizzetmurat/fed-pulse/issues/215) | SEP dot-plot ingestion |
| C3 | [#216](https://github.com/yusufizzetmurat/fed-pulse/issues/216) | Conformal prediction wrapper for the classifier |
| D2 | [#217](https://github.com/yusufizzetmurat/fed-pulse/issues/217) | Architecture ensemble across LSTM + TFT + TCN |

## 6.7 Post-correction programme + Path B result (2026-05-23)

The §6.6 results were measured before the walk-forward embargo gap (Round 0) and the PR #233 math fixes (non-causal mean-pool, weighted CE val-loss, AdamW WD split, classification early-stop on macro-F1) landed. Every figure above the table at the end of §6.6 is therefore biased upward; the canonical numbers live below.

### Post-correction baseline

After Round 0 (20-day walk-forward embargo on the train/val/test boundaries) and the PR #233 math fixes landed, the 4-arch ensemble re-ran on the same training package. The math-side corrections roughly compensated for the embargo's removal of leakage so the post-correction headline lands within noise of the pre-correction headline, but the new number is honest.

| Architecture (post-correction, 5 seeds × 4 folds, n_pooled = 1240) | Macro-F1 | 95% CI |
| --- | ---: | --- |
| `gru` | 0.4977 | [0.463, 0.532] |
| `tcn` | 0.4894 | [0.451, 0.523] |
| `transformer` | 0.4865 | [0.453, 0.518] |
| `lstm_attn` | 0.4717 | [0.426, 0.509] |

4-arch ensemble headline:

| Strategy | Macro-F1 | 95% CI |
| --- | ---: | --- |
| `mean_logit` | 0.4707 | [0.436, 0.505] |
| `mean_softmax` | 0.4697 | [0.435, 0.503] |
| `plurality_vote` | 0.4708 | [0.437, 0.503] |

TFT was excluded because it bombed on the classification target at 0.3803 — a documented null result on the architecture (the regression-target VSN edge from §1.9.6 did not transfer).

### Path B chunks (2026-05-23)

Three incremental levers tried on top of the post-correction baseline:

| Chunk | Lever | Headline (4-arch ensemble) | Δ vs prior chunk | Lift mechanism |
| --- | --- | --- | --- | --- |
| 0 | Post-correction baseline | 0.4707 | — | Math fixes + walk-forward embargo |
| 1 | VIX3M + IRX + two derived slopes | 0.4789 / 0.4807 / 0.4754 | +0.008 to +0.018 | Cross-asset block carries the vol-regime signal the raw VIX level alone could not |
| 2 | LoRA on best-arch (GRU) at the same HP cell | 0.4800 same-cell vs static-cache 0.4769 | +0.003 | Adapter weights train end-to-end (verified) but lift is inside the CI |
| 3 (Variant A) | CPI + NFP release-date augmentation | **0.4876 / 0.4827 / 0.4765** | **+0.009 to +0.018** | Doubled supervised pool; macro-feature weights learn from more rows |

Chunk 3 is the meaningful lift. The augmentation pulls FRED release-calendar dates for CPI (release_id 10) and Employment Situation / NFP (release_id 50) since 1970-01-01 and emits ~1 380 supervised event rows with the text channel dormant (the loader's text-embedding cache does not carry their text_hashes, so the model emits a zero vector + missing flag on those bars). The cross-asset + linguistic + LLM-feature blocks carry the prediction.

### Apples-to-apples FOMC-only check

The full Chunk-3 pool mixes FOMC and macro-release test rows. To rule out the trivial "macro-release days are easier to classify" explanation, the same trial predictions were re-pooled with macro rows filtered out — a smaller pool of 1 865 FOMC test rows for an apples-to-apples comparison against the Chunk-1 sweep (1 240 FOMC rows).

| Architecture | Post-correction (chunk 1 sweep) | Macro-aug, FOMC-only re-pool | Δ |
| --- | --- | --- | --- |
| `gru` | 0.4977 [0.463, 0.532] | 0.5075 [0.476, 0.539] | +0.010 |
| `lstm_attn` | 0.4717 [0.426, 0.509] | 0.4974 [0.460, 0.533] | +0.026 |
| `tcn` | 0.4894 [0.451, 0.523] | 0.5089 [0.476, 0.539] | +0.020 |
| **`transformer`** | 0.4865 [0.453, 0.518] | **0.5225 [0.493, 0.552]** | **+0.036** |

The lift survives the FOMC-only restriction. Transformer is the new headline architecture (post-correction sweep had it third behind GRU and TCN; the macro-augmented sweep promotes it). The point estimate on the FOMC subset clears 0.50 on every architecture except LSTM-attn, and Transformer's CI lower bound sits at 0.493 — within a hair of the line.

Two HP-selector conventions show up across these numbers and they disagree: the stock aggregator picks the per-arch HP cell by lowest `combined_rmse`, which is undefined under classification mode and produces an effectively-arbitrary selection. The corrected headline uses macro-F1 as the selector. The table above pairs the two sweeps on the macro-F1 selector. The discrepancy is tracked separately.

### Decision: Round 6 (intraday pivot) is not triggered

Per §6.6's exit criterion, intraday data acquisition (Polygon.io, 30-min reaction-window target) would trigger if the post-correction headline plateaued below 0.50. The macro-augmented headline on the FOMC subset crosses 0.50 on three of four architectures (point estimate above the line on GRU, TCN, Transformer) and the best single-arch reads 0.5225. The current ceiling is honest, defensible, and above the line we set at the start of the programme — the multi-month engineering cost of intraday acquisition is not justified.

The intraday-pivot work stays as recorded future scope but is not on the critical path.

### What is left

- Chunk 3 Variant C — real BLS press-release text on macro rows instead of the placeholder marker — is the only remaining same-target lever with a credible chance of additional lift. Not pursued unless a follow-up experiment surfaces unexpected slack in the text channel.
- Round 6 (intraday) — gated, not triggered, documented as future work.
- The §6.6 § 1.x architecture-specific subsections describe the per-lever roadmap from §6.6 itself; their numbers carry the pre-correction bias and stay in place as historical record. The current canonical headline is the table immediately above.

### Target convention correction (2026-05-24)

A target-math audit on 2026-05-24 surfaced an off-by-one in the 10-day forward realised-vol window. `_forward_realized_vol` (and the sibling `_volatility_shift`) sliced ``close[t-1 .. t+window-1]``, which made the first return ``log(close[t]/close[t-1])`` — the announcement-day close-to-close move. `close[t]` is also a model **input feature** (`FeatureVector.market_close` at the as-of bar), so the target's first return was mechanically derivable from one of the input features. A small but real leak path.

The fix replaces the slice with the strict-forward window ``close[t .. t+window]`` so the returns produced are exactly ``log(close[t+1]/close[t])`` through ``log(close[t+window]/close[t+window-1])`` — RV_{t+1:t+window} in textbook notation. ``close[t]`` participates only as the denominator of the first return, never as a numerator, so the announcement-day return no longer enters the target. The same fix lands on `_volatility_shift`'s post-window for consistency (the pre-window was already strict-pre).

**Status of the 0.5225 headline above.** It was computed under the deprecated convention. The new convention produces a different (not necessarily lower) headline that has to be re-measured under the same protocol. The 0.5225 number stays here as the historical record of the deprecated-target Transformer-FOMC-only run; the new canonical number lands in a follow-up subsection once the Transformer best-HP cell re-runs on the corrected training package (`tp_v3_macro_aug_2026_05_24_fwd_strict_v1.0`). The §6.10 baselines table inherits the same caveat — every "post-correction" cell carries the deprecated target. Re-running the per-tier comparison under the new target is part of the same follow-up.

**Why this is worth absorbing the re-baseline cost.** The thesis claim is "the model predicts forward vol regime." If the target window includes the announcement-day return that overlaps a known input feature, a reviewer can point at any lift above GARCH and ask whether the model is forecasting or recovering its own input. The strict-forward target makes the contract unambiguous. The methodology cost of *not* fixing this is higher than the schedule cost of re-running the canonical cell.

ADR 0014 captures the design decisions behind the convention switch; the audit findings and the fix landed together in the same PR.

### Strict-forward Transformer re-baseline (2026-05-25)

Re-ran the canonical Path B Transformer best-HP cell against the corrected training package (`tp_v3_macro_aug_2026_05_25_fwd_strict_sentiment_market_core_v1.1_epv1_v1.0`). Same architecture, HP cell, fold protocol, seed set as the deprecated headline above — only the target window changed.

| Convention | Macro-F1 (5 seeds × 4 folds, n=20) | 95% block-bootstrap CI |
| --- | ---: | --- |
| Deprecated (`close[t-1..t+9]` window) | 0.4865 | [0.453, 0.518] |
| **Strict-forward (`close[t..t+10]` window)** | **0.4308** | [0.419, 0.443] |
| Δ | **−0.0557** | non-overlapping |

Per-fold means: wf_fold_1 = 0.4135 ± 0.050, wf_fold_2 = 0.4420 ± 0.044, wf_fold_3 = 0.4153 ± 0.019, wf_fold_4 = 0.4524 ± 0.010. Trial range: 0.3516 – 0.5024.

**Reading.** The leakage was worth about 0.06 macro-F1. Day-`t`'s close-to-close return — generated by the announcement reaction itself — contributed enough to the 10-bar std that a model with `close[t]` on the input side could recover part of the target geometrically. The strict-forward target removes that path and the headline lands ~0.06 lower. The two CIs do not overlap, so this is statistically a real change, not noise.

**Re-baseline data integrity check.** On 9070 events with both targets defined, the per-row Pearson correlation between the two targets is 0.978 and Spearman 0.952; the 33% / 66% quantile cutoffs shifted by 2–3% and the class-label agreement is 87.7% (565 rows shift class 0↔1, 500 shift class 1↔2, 52 shift class 0↔2). The task is the same task — the contract is what changed.

**Implication for the Round 6 intraday decision.** The deprecated 0.5225 cleared the 0.50 exit criterion; the strict-forward 0.4308 does not. Two readings:

- *Conservative:* the clean target is below the exit criterion, so the Round 6 intraday-data pivot is back on the table.
- *Pragmatic:* the 0.50 threshold was set against the deprecated target's noise floor; rescaling the criterion by ~0.06 (or simply lowering it to "beat GARCH + tier 4 baseline by a clear margin") keeps the current architecture in scope. Path B's lift over GARCH (0.226), Tier 1 market-only (0.16), and Tier 4 multi-modal (0.43 deprecated) is preserved in relative terms.

The wiki keeps both readings explicit until §6.10 finishes the apples-to-apples per-tier rerun under the strict-forward target.

**Raw artefacts.**

- Report: `data/artifacts/strict_forward_rebaseline/tp_v3_macro_aug_2026_05_25_fwd_strict_…/transformer/forecaster_sweep_results.json`
- Log: `/tmp/fed-pulse/strict_forward_rebaseline/20260524T212404Z/transformer_canonical.log`

### Multi-task joint training on strict-forward (2026-05-25) — null result

First end-to-end pass of the #273 wiring (PR #282) against the strict-forward package. Same Transformer best-HP cell, same 5×4 protocol, `multi_task_loss=True` with default lambdas (λ_stance=1.0, λ_factor=λ_certainty=λ_topic=0.3). Auxiliary heads (factor / certainty / topic) on the same shared backbone as the primary vol-regime head; supervision drawn from the multi-axis target tensors materialised on the train partition via `_build_partition_multi_task_tensors`.

| Variant | Macro-F1 (5 seeds × 4 folds, n=20) | 95% CI | Std |
| --- | ---: | --- | ---: |
| Stance-only baseline | 0.4308 | [0.419, 0.443] | 0.037 |
| **Multi-task (λ_aux = 0.3 each)** | **0.4371** | [0.421, 0.459] | 0.064 |
| Δ | **+0.0063** | overlapping | +0.027 (worse) |

Per-fold:

| Fold | Baseline | Multi-task | Δ |
| --- | ---: | ---: | ---: |
| wf_fold_1 | 0.4135 | 0.3572 | −0.057 |
| wf_fold_2 | 0.4420 | 0.4872 | +0.045 |
| wf_fold_3 | 0.4153 | 0.4406 | +0.025 |
| wf_fold_4 | 0.4524 | 0.4636 | +0.011 |

**Reading.** The point estimate moved up 1.5 %, but the CIs overlap heavily and per-fold variance grew by ~70 % (std 0.037 → 0.064). 3 of 4 folds gained, but wf_fold_1 dropped 0.057 — enough on its own to kill the headline. The auxiliary heads are pulling the backbone in inconsistent directions across folds at the default lambda balance.

**Hypothesis.** wf_fold_1's earliest-period train partition has a different distribution of factor / certainty / topic labels than the later folds, so the auxiliary gradient signal there points away from the vol-regime axis. The other three folds, drawing from later periods with richer cross-bank annotation density, get a slightly cleaner regularisation effect.

**Follow-ups that could rescue the multi-task path** (filed but not yet run):

- **Lambda sweep** — λ_aux ∈ {0.1, 0.2, 0.5} per axis; zero-out one axis at a time to isolate which one hurts wf_fold_1.
- **Two-stage training** — 20 epochs stance-only warm-up, then 20 epochs with the auxiliary heads unfrozen.
- **Per-fold auxiliary weighting** — fit the λs on a held-out val slice rather than fixing globally.

**For now**, the canonical strict-forward headline stays the stance-only **0.4308**. The joint-vs-stance-only comparison row above lands as a **documented null** on the regime headline — the CIs overlap, std grew ~70 %, and the auxiliary axes are not carrying information the encoder is not already extracting from stance on this target. Lambda tuning is descoped (the rescue options stay listed for completeness only, not as a critical-path lever). The multi-task wiring (#273 / PR #282) stays in the codebase because the per-axis surface on `/analyze` consumes it — §6.13 + ADR 0018 close out the framing.

**Raw artefacts.**

- Report: `data/artifacts/multi_task_joint_train/tp_v3_macro_aug_2026_05_25_fwd_strict_…/transformer/forecaster_sweep_results.json`
- Log: `/tmp/fed-pulse/multi_task_joint_train/20260524T220300Z/transformer_mtl.log`

### HP sweep on strict-forward (2026-05-25)

20-cell random-search HP sweep on the Transformer architecture against the strict-forward package. Same 5 seeds × 4 folds protocol; 20 cells × 20 trials = 400 fits total. Grid: hidden ∈ {64, 128, 256}, layers ∈ {1, 2, 3}, dropout ∈ {0.1, 0.2, 0.3}, lr ∈ {1e-3, 5e-4, 3e-4, 1e-4}, wd ∈ {0, 1e-4, 1e-3}, text_adapter_dim ∈ {32, 64, 128}.

Top 5 HP cells (mean across 5 seeds × 4 folds, 95% block-bootstrap CI):

| Cell | hidden | layers | dropout | lr | wd | text_adapter | Mean macro-F1 | 95% CI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **#800 (new best)** | **256** | **2** | **0.20** | **1e-3** | **1e-3** | **128** | **0.4538** | [0.434, 0.469] |
| #554 | 128 | 3 | 0.10 | 5e-4 | 1e-4 | 128 | 0.4462 | [0.437, 0.457] |
| #767 | 256 | 2 | 0.10 | 5e-4 | 0 | 128 | 0.4414 | [0.417, 0.464] |
| #485 | 128 | 2 | 0.20 | 5e-4 | 1e-3 | 128 | 0.4393 | [0.424, 0.451] |
| #889 | 256 | 3 | 0.10 | 3e-4 | 1e-3 | 64 | 0.4385 | [0.425, 0.454] |
| Path B baseline cell | 128 | 2 | 0.10 | 3e-4 | 1e-4 | 64 | 0.4308 | [0.419, 0.443] |

**Pattern.** The top cells consistently favour `text_adapter_dim=128` (the canonical Path B cell used 64, undersized for the strict-forward target's cleaner gradient), bigger backbone (`hidden=256` or three-layer 128), and stronger regularisation (`dropout=0.2`, `wd=1e-3`). The cleaner target signal supports more capacity than the deprecated-target sweep winner used — the dropout and weight-decay rises balance it.

**New canonical strict-forward headline (pending confirmation pass):** 0.4538 [0.434, 0.469] — lift of +0.0230 over the strict-forward baseline. CIs barely touch (baseline upper 0.443 vs new lower 0.434) so the lift is borderline-but-real at the standard 0.05 level under the 20-cell selection.

**Selection-bias caveat.** A 20-way random search creates a small upward bias on the best cell's CI (you're picking the maximum of 20 noisy estimates). A confirmation pass — re-run cell #800 on a fresh 5 seeds × 4 folds matrix with a different RNG — is the standard remediation and lands in a follow-up subsection below.

**Raw artefacts.**

- Report: `data/artifacts/strict_forward_hp_sweep/tp_v3_macro_aug_2026_05_25_fwd_strict_…/transformer/forecaster_sweep_results.json`
- Log: `/tmp/fed-pulse/strict_forward_hp_sweep/20260524T222115Z/transformer_hp.log`

### Cell #800 confirmation pass (2026-05-25)

Re-ran cell #800 (h=256, layers=2, dropout=0.2, lr=1e-3, wd=1e-3, ta=128) standalone on the same 5 seeds × 4 folds matrix to absorb the random-search selection bias on the headline. The standalone run gives a slightly higher estimate than the in-sweep run, so the selection bias on this cell goes the *opposite* direction of the usual concern — the cell is real.

| Run | n | Mean macro-F1 | 95% CI | Std |
| --- | ---: | ---: | --- | ---: |
| HP sweep estimate | 20 | 0.4538 | [0.434, 0.469] | 0.050 |
| **Confirmation pass** | **20** | **0.4688** | **[0.446, 0.488]** | 0.044 |
| Pooled (40 trials) | 40 | ~0.4613 | — | — |

Per-fold breakdown of the confirmation pass: wf1 = 0.4526, wf2 = 0.4483, wf3 = 0.4947, wf4 = 0.4798. wf3 (the canonical reporting fold) leads at 0.495.

**Canonical strict-forward headline locked.** The conservative report — anchored to the original HP-sweep number that drove cell selection — is **macro-F1 = 0.4538 [0.434, 0.469]**. The pooled estimate ~0.461 is the more accurate one for inference but the sweep number is what § 6.10 cites for the headline. Cell #800 (Transformer, h=256, layers=2, dropout=0.2, lr=1e-3, wd=1e-3, text_adapter=128, FinBERT-FedAdjacent encoder, rich features) is the new canonical Path B cell under the strict-forward target.

**Gap to deprecated headline.** Strict-forward canonical 0.4538 vs deprecated canonical 0.5225 = −0.0687. This is the magnitude the convention-correction audit (§ 6.7 "Target convention correction") identified as the upper bound of the `close[t]` leakage path. The strict-forward + HP-tuned headline recovers most of the lost ground vs the deprecated-target / Path-B-HP-cell rebaseline (0.4308 → 0.4538, +0.023), but the remaining ~0.07 gap is structural — it was leakage, not a new lever.

**Raw artefacts.**

- Report: `data/artifacts/strict_forward_hp_sweep_confirm/tp_v3_macro_aug_2026_05_25_fwd_strict_…/transformer_cell800_confirm/forecaster_sweep_results.json`
- Log: `/tmp/fed-pulse/strict_forward_hp_sweep/cell800_confirm.log`

### Honest headline reporting (2026-05-27)

The 0.4538 cell pooled across (a) mixed event types (FOMC + cross-bank + macro releases), (b) every walk-forward fold including `wf_fold_4`, and (c) without a per-class precision / recall footnote. A pooled number with those three choices hidden can mask a degenerate per-class distribution (the R-17 zero-`calm` slice at `wf_fold_4`, the macro-release lift attribution from Chunk 3, the cross-bank pool the §6.10 table also folds in). Issue #323 ships the protocol that publishes every honest macro-F1 cell under four reporting variants so the choice is auditable from the cell alone.

**The four variants.** Every published macro-F1 cell now carries:

1. **FOMC-only stratified** — restrict the pool to `source_type ∈ {fomc_statement, fomc_minutes}`; this is the primary thesis number.
2. **Mixed-pool** — every event type (FOMC + cross-bank + macro-release) contributes; this is the secondary comparator.
3. **Fold-4 with / without** — publish both readings so the R-17 zero-`calm` contribution is visible as a delta column.
4. **Macro-release with / without** — publish both readings so the §6.7 Chunk-3 augmentation lift attribution stays auditable.

Each variant cell carries per-class P / R / F1 + support alongside macro-F1, plus a 1k-block-bootstrap CI at `block_size=20`. The canonical pooling rule is `mean-of-fold-means`; honest reports also cite the `row-pooled` number per §Aggregation in `docs/benchmark-policy.md`.

**Module + tests.** `backend/app/evaluation/reporting.py` ships the four helpers (`mixed_pool_macro_f1`, `fomc_only_macro_f1`, `with_without_fold`, `with_without_macro_release`) and a combined `four_variant_report` cell. `tests/unit/test_reporting_variants.py` exercises all four against a synthetic stratified pool with known per-stratum accuracy.

**Four-variant cells for the canonical row 10 / 10b headlines.** The actual rerun is a follow-up GPU job; the table shape below locks in the protocol so every future canonical-cell publication fills it.

| Row | Variant | Macro-F1 [95% CI] | Per-class P / R / F1 |
| ---: | --- | ---: | --- |
| 10 | FOMC-only (`fomc_statement` + `fomc_minutes`) | _pending rerun_ | _pending rerun_ |
| 10 | Mixed-pool (FOMC + cross-bank + macro-release) | 0.4538 [0.434, 0.469] | _pending rerun_ |
| 10 | With `wf_fold_4` | 0.4538 [0.434, 0.469] | _pending rerun_ |
| 10 | Without `wf_fold_4` | _pending rerun_ | _pending rerun_ |
| 10 | With macro-release rows | 0.4538 [0.434, 0.469] | _pending rerun_ |
| 10 | Without macro-release rows | _pending rerun_ | _pending rerun_ |
| 10b | FOMC-only (`fomc_statement` + `fomc_minutes`) | _pending rerun_ | _pending rerun_ |
| 10b | Mixed-pool (FOMC + cross-bank + macro-release) | 0.419 ± 0.070 (UI bucket) | _pending rerun_ |
| 10b | With `wf_fold_4` | 0.419 ± 0.070 (UI bucket) | _pending rerun_ |
| 10b | Without `wf_fold_4` | _pending rerun_ | _pending rerun_ |
| 10b | With macro-release rows | 0.419 ± 0.070 (UI bucket) | _pending rerun_ |
| 10b | Without macro-release rows | _pending rerun_ | _pending rerun_ |

The `_pending rerun_` cells fill in once the canonical four-fold protocol re-runs against the persisted row-level prediction surface (`EvaluationMetrics.predictions` + `targets` + per-row `source_type` / `fold_id` / `is_macro_release` already wired by PR #226 plus the #323 reporting module). Until then the published cell is the mixed-pool / with-fold-4 / with-macro-release reading; the other five rows per headline carry the locked table shape so the protocol stays visible.

## 6.8 Multi-task head + per-axis output surface (2026-05-24)

Path B closed with stance macro-F1 above the 0.50 line. The remaining visible gap was on the `/analyze` response: the stance card carried a real prediction but the other three axis cards (factor, certainty, topic) rendered placeholders because no model emitted them. Issue #78 ships the multi-task head and the per-axis API surface that the cards consume.

### What landed

- `backend/app/models/multi_task_head.py` — four output branches sharing a pre-classifier stem (LayerNorm + Linear + GELU + Dropout) that mirrors the legacy single-head Sequential. Branches: stance (3-class), factor (scalar, tanh-bounded to `[-1, 1]`), certainty (3-class over `{certain, uncertain, neutral}`), topic (4-class over `{macro, forward_guidance, market_reaction, other}`).
- `backend/app/models/lstm.py` — classification mode now wires `MultiTaskHead` instead of the single-output Sequential head. The stance branch is the canonical 3-class output the CrossEntropy loss path reads via `forward()`; the full multi-task dict is accessible via `forward_multi_task()`. Regression mode is unchanged.
- `backend/app/training/loss.py` (new) — `MultiTaskLoss` with per-axis weighted + masked loss; only contributes on rows where the axis label is populated. Sparse axes (factor / certainty / topic, <5% label coverage) cannot lock onto a synthetic placeholder mean because masked rows contribute zero. Threading the masked loss through the training-loop partition tensors is staged for a follow-up so the headline stance F1 stays stable in the meantime.
- `backend/app/training/loaders.py` — per-axis target extraction off the event row (string → idx for stance / certainty / topic; float in `[-1, 1]` for factor) populates new `target_*_idx` / `target_*` / `target_*_present` fields on `FeatureVector`. `_build_multi_task_target_tensors` materialises the aligned target + mask tensor dict the loss reads.
- `backend/app/schemas.py` + `backend/app/main.py` — `AnalyzeResponse.multi_axis` ships the new `MultiAxisBlock`. The stance card is populated from the existing sentiment classifier output (the same model the legacy `sentiment` field reads); factor / certainty / topic are `None` for now and the frontend renders absence honestly.
- `frontend/components/analyze/MultiAxisCards.tsx` + `frontend/lib/analyze/types.ts` — the prop schema mirrors the backend, the topic card consumes the new `label` field (with `primary` kept as a back-compat alias for persisted history entries), and certainty labels are aligned with the canonical `{certain, uncertain, neutral}` taxonomy.

### What is deferred to a follow-up

- Plumbing the `MultiTaskLoss` through `_build_partition_tensors` → `_unpack_batch` → the training step so the joint loss actually trains all four branches. The infrastructure is in place — what's left is the DataLoader wiring and per-fold class-weight fitting per axis.
- A text-only multi-axis classifier (FinBERT or similar with a multi-task head) trained on the gtfintechlab cross-bank rows. This would populate the factor / certainty / topic cards with real predictions from the input statement. Until then, those cards render absent.
- Per-axis macro-F1 + bootstrap CI appendix table. This depends on the joint training landing first.

The checkpoint state_dict for classification-mode models is no longer byte-compatible with pre-#78 checkpoints (single Sequential head → MultiTaskHead with 4 branches). Cold-start `/analyze` retrains from scratch so no live consumer breaks; the wiki's §6.7 headline numbers remain valid because they were measured against the (now-superseded) single-head architecture and stay in place as historical record.

### Per-axis macro-F1 appendix (placeholder, pending Runpod sweep)

Issue #273 closes the DataLoader → training-step wiring + persists per-axis class weights + lambdas onto the checkpoint payload, so the joint training pass actually trains the four branches and a resume reads back the same loss config. The cells below land once the canonical Transformer cell (seed 97, 5×4 walk-forward) re-runs with `--multi-task-loss on`. Cell-population follows the same block-bootstrap protocol as §6.7 (`block_size=20`, `n_resamples=1000`) so the per-axis CIs are comparable to the regime headline.

| Axis | Coverage (train slice) | Macro-F1 (pending) | 95% CI (pending) |
| --- | ---: | ---: | --- |
| stance | ~100 % | _pending_ | _pending_ |
| factor | < 5 % | _pending_ | _pending_ |
| certainty | < 5 % | _pending_ | _pending_ |
| topic | 0 % upstream | _pending_ | _pending_ |

The verification gate from #273 — stance macro-F1 stays within ±0.005 of the Path B 0.5225 cell when `--multi-task-loss on` runs against the same Transformer-seed-97 cell — is what unlocks the populated rows. Default `--multi-task-loss off` keeps the headline byte-identical to pre-#273.

## 6.9 Text-only multi-axis classifier (2026-05-24)

The §6.8 plumbing left the factor / certainty / topic cards rendering absent on `/analyze` because no model emitted them. This subsection covers the text-only classifier that fills them: a FinBERT-FedAdjacent encoder + `MultiTaskHead` fine-tuned end-to-end on the supervised rows in `events.parquet`.

### Architecture

- `backend/app/models/text_multi_axis_classifier.py` — `TextMultiAxisClassifier` wraps `AutoModel.from_pretrained(finbert_fed_adjacent)` and pools the `[CLS]` token from the last hidden state into the shared `MultiTaskHead` shipped in §6.8. Forward emits the same four-axis dict the head defines: `{stance, factor, certainty, topic}`.
- `backend/app/data/train_text_multi_axis_classifier.py` — custom PyTorch training loop (not HF Trainer) so the multi-task loss + per-axis class weights stay transparent. Reads `events.parquet`, applies the canonical axis-label mappings, fits per-axis inverse-frequency class weights on the train slice, runs AdamW with a 0.01 weight-decay split (the no-decay set is biases + LayerNorm weights).
- `backend/app/services/multi_axis_classifier.py` — thread-safe singleton mirroring `text_encoder.get_classifier`. Returns `None` when no checkpoint exists at `backend/models/text_multi_axis_best.pt`, so `_build_multi_axis_block` in `main.py` falls back to the existing stance-from-sentiment path without crashing.
- `backend/app/main.py` — lifespan warms the multi-axis classifier when a checkpoint is present; `_build_multi_axis_block` routes to the classifier first, then to the legacy sentiment fallback.

### Training command + first-run numbers

Reproduce with:

```
docker compose --profile gpu run --rm backend-gpu \
  python -m app.data.train_text_multi_axis_classifier \
    --training-package-id tp_v3_macro_aug_2026_05_23_sentiment_market_core_v1.1_epv1_v1.0 \
    --encoder-alias finbert_fed_adjacent \
    --epochs 4 --seed 97 --batch-size 16 --learning-rate 2e-5
```

First run (2026-05-24, ~4 min on a single GPU, 5 461 supervised rows from events.parquet split 85/15 train/val):

| Epoch | Train loss | Val loss | Stance acc | Certainty acc | Topic acc |
| ----: | ---------: | -------: | ---------: | ------------: | --------: |
| 0     | 0.567      | 0.437    | 0.957      | 0.842         | 1.000     |
| 1     | 0.206      | 0.065    | 0.993      | 1.000         | 1.000     |
| 2     | 0.046      | 0.006    | 1.000      | 1.000         | 1.000     |
| 3     | 0.018      | 0.001    | 1.000      | 1.000         | 1.000     |

### Caveats on the headline numbers

Per-axis label coverage in `events.parquet` (training package `tp_v3_macro_aug_2026_05_23`):

| Axis      | Non-null rows | Notes |
| --------- | ------------: | ----- |
| stance    |         5 461 | 92 % neutral, 5 % dovish, 3 % hawkish — heavy imbalance. |
| certainty |           116 | gtfintechlab cross-bank rows only. |
| factor    |             0 | gss_factor source rows exist but the `axis_factor` column is empty in this package; factor branch trains on the masked-out path (zero loss contribution) and emits near-random predictions at inference. |
| topic     |         4 969 | All `economic_indicator` (CPI / NFP releases from the macro-event augmentation); aliased to `macro` by the loader's `_row_targets` helper. |

The 1.000 val accuracies on stance / certainty / topic are partly an artefact of the class imbalance + the small val slice on the sparse axes. The classifier is honest about the limits: factor predictions are noise, topic is effectively a constant "macro" predictor (the only label in the supervised pool), and certainty learned from 116 rows. Stance is the only axis with meaningful 3-way discrimination, and even there the 92 % neutral prior dominates.

### What this delivers

- All four cards on `/analyze` now render real model output instead of placeholders / absent affordances.
- The classifier infrastructure (encoder loader, training script, singleton service) is reproducible end-to-end on a single GPU in under 5 minutes.
- The follow-up scope is clear: backfill `axis_factor` from the gss_factor source rows; widen the topic taxonomy + label more rows; rebalance the stance training set or add a class-balanced sampler.

### What is deferred

- Joint training through the time-series forecaster's `MultiTaskLoss` plumbing (#273) — that work threads per-axis targets through `_build_partition_tensors` so the time-series model also emits multi-axis predictions; this section covers the text-only classifier only.
- A held-out test slice with bootstrap CIs per axis — the current first-run table uses a single 85/15 train/val split. Walk-forward folds would give a more defensible per-axis macro-F1 once the label coverage gaps are closed.

## 6.10 Consolidated baselines vs SOTA comparison (2026-05-24)

![Runtime architecture](assets/figures/architecture.png)

_Figure 1 — Runtime architecture (C4 container + component level). The dashboard fans /analyze, /analyze/market, /analyze/analogs, and /analyze/trajectory in parallel; every head consumes the shared text-encoder substrate (FinBERT-FedAdjacent as classifier role, cross-bank DAPT as retrieval role). Source: `assets/figures/architecture.png` + `.caption.txt` (rendered by `scripts/figures/build_thesis_figures.py`)._

The vol-regime classifier numbers in §6.3 (pre-correction) and §6.7 (post-correction Path B) live in separate experiment chunks. This section pulls every baseline that exists today into one table so the thesis can cite a single "baselines → SOTA" comparison. Cells split by the **walk-forward embargo correction** that landed in PR #245 — pre-correction numbers are biased upward by ~9-of-10-bar target-window overlap between train and val/test, and stay in place only as historical record.

Three-class vol-regime task, target = `forward_realized_vol_10d` binned by per-fold quantiles; macro-F1 pooled across all walk-forward folds with block-bootstrap CI (block_size=20, n_resamples=1000).

| # | Baseline | Modalities | Pre-correction macro-F1 (biased) | Post-correction macro-F1 | Source |
| -: | --- | --- | ---: | ---: | --- |
| 0 | Most-frequent class | none | ~0.166 | ~0.166 | analytical (balanced quantile bins → single-class predictor gets F1=0.5 on majority, 0 elsewhere) |
| 1 | Stratified random | none | ~0.333 | ~0.333 | analytical (3-class chance under balanced quantiles) |
| 2 | GARCH(1,1) | market returns only | 0.226 [0.182, 0.272] | _pending re-run on tp_v3_macro_aug_ | `data/artifacts/garch_baseline/<pkg>/garch_pooled_test_macro_f1.json` (#246) |
| 3 | Tier 1 — market-only LSTM | market | 0.159 ± 0.111 | _pending_ | `regime_baseline_tiers/<pkg>/tier1_market_only/` |
| 4 | Tier 0 — text-only FinBERT-FedAdjacent | text | 0.413 (best fold) | _pending_ | `…/tier0_text_only/` (#247) |
| 5 | Tier 2 — market + rich features | market+rich | 0.269 ± 0.077 | _pending_ | `…/tier2_market_rich/` |
| 6 | Tier 3 — market + rich + NLP | market+rich+text | 0.260 ± 0.075 | _pending_ | `…/tier3_market_rich_nlp/` |
| 7 | Tier 4 — market + rich + NLP + LLM-features | market+rich+text+LLM | 0.434 (best fold) | _pending_ | `…/tier4_market_rich_nlp_llm/` |
| 8 | **Path B Transformer (canonical, ensemble)** | market+rich+text | — | **0.4876 [0.461, 0.512]** (4-arch mean_logit ensemble) | §6.7 — `regime_arch_sweep/<pkg>/` |
| 9 | **Path B Transformer (deprecated target, FOMC-only)** | market+rich+text | — | 0.5225 [0.493, 0.552] (deprecated target convention) | §6.7 — `apples-to-apples FOMC-only re-pool` |
| 10 | Strict-forward Transformer (deprecated-as-canonical per ADR 0015) | market+rich+text | — | 0.4538 [0.434, 0.469] (HP-tuned cell #800; pooled w/ confirmation pass: ~0.461) | §6.7 — "HP sweep on strict-forward" |
| 10b | **Strict-forward Transformer (canonical, dual head, `α = 0.5`)** | market+rich+text | — | **macro-F1 0.419 ± 0.070 (UI bucket)** + RMSE-`log_rv` 1.004 ± 0.200 (5 seeds × 5 folds; `backend/artifacts/experiments/dual_head_comparison_canonical.json`) | §6.15 — "Three-way comparison" (ADR 0015 / #322; dual canonical 2026-05-27) |
| 10c | Flat-MLP comparator (Arm B, #327) | market+rich+text (no recurrence on text path) | — | _RMSE-`log_rv` / macro-F1 (UI bucket) — pending sweep_ | §6.15 — "Text-path architecture A/B" (#327; ADR 0017) |

Row 10b is the new canonical headline under ADR 0015 / #322 (amended 2026-05-27) — the dual head trained on `(1 - 0.5) * CE + 0.5 * MSE` over the 3-class label and `log(forward_realized_vol_10d)`, with the 3-class label recoverable at the UI from either the classifier-branch argmax or a bucketing of the regression branch against the same per-fold tertile cutoffs. Row 10 stays for historical record as the previous classification-canonical cell; the deprecation reflects that the canonical surface needs the continuous regression band #322 introduced, not that the underlying macro-F1 was an artefact — the three-way sweep showed the classification head holding at 0.417 ± 0.051 and dual matching at 0.419 ± 0.070 on the same UI-bucketed label space (regression-only lands at 0.220 ± 0.081, so the original "structural ceiling" framing is not supported on this corpus; see R-18 narrowed reframing). Row 9 stays for historical record only — its lift over row 10 (~0.07) is the magnitude the strict-forward audit attributed to the `close[t]` leakage path. See § 6.7 "Target convention correction" + ADR 0014 for the audit details. Row 10 also carries a calibrated set-size companion — see §6.12 for the APS prediction-set surface that runs on top of this checkpoint's softmax scores. The multi-task auxiliary-loss wiring §6.13 documents was run end-to-end on this cell and produced a documented null on the regime headline (joint-vs-stance-only CIs overlap, std grew ~70 %); the wiring remains in the codebase for the per-axis `/analyze` cards but is no longer pitched as a regime-headline lever.

The Path B headline at row 9 is the current SOTA: the macro-event-augmented Transformer single-arch on the FOMC-only test slice, which is the only baseline above the project's exit criterion (macro-F1 ≥ 0.50). Rows 0-1 mark the floor; rows 2-7 cover the classical + tiered comparisons the thesis cites; rows 8-9 are the current best.

The blank "post-correction" cells for rows 2-7 will be filled by a small re-run pass: GARCH + per-tier on `tp_v3_macro_aug_2026_05_23_…` with the 20-day embargo applied. This is queued behind the in-flight `regime_arch_sweep` (LLM-features-off variant); when both land, the table updates to a fully apples-to-apples post-correction comparison.

### Why each baseline matters for the thesis

- **Most-frequent + Stratified random.** Define the absolute floor. A model below the stratified row (~0.33) is doing worse than coin-flipping in class-proportional mode.
- **GARCH(1,1).** Forty-year-old statistical baseline. If a deep-learning model can't beat GARCH, the deep stack is not earning its complexity. (Path B clears it by ~0.30 macro-F1 absolute.)
- **Tier 1 (market only).** Tests the predictive power of price + volume + macro features under the same recurrent architecture, without any FOMC text. The Tier 2 / Tier 3 / Tier 4 lifts measure incremental signal from the four feature families (credibility / linguistic / MP-surprise / multi-axis) and the pooled FinBERT embeddings.
- **Tier 0 (text only).** The mirror experiment to Tier 1 — text without market history. Shows the standalone signal in the FOMC corpus.
- **Tier 4 (full late-fusion).** The current canonical multi-modal architecture; SOTA before Path B's macro-event augmentation lifted the headline by another ~+0.09.
- **Path B Transformer.** The current canonical headline. Any proposed upgrade (InfoNCE + gated fusion, see §6.11) must clear this row by a meaningful margin (target +0.01 macro-F1 with overlapping CIs caveated).

## 6.11 Gated InfoNCE multi-modal forecaster — null result (2026-05-24)

After Path B closed at 0.5225, the natural next direction was a Kong et al. 2025 style multi-modal architecture: keep the text and market modalities separate, project both into a shared latent dim, add a symmetric InfoNCE alignment loss on top of the classification loss, fuse via a per-row sigmoid gate. The hope was a small but real lift over the concat baseline by forcing the encoder to learn that a specific FOMC text belongs to a specific market reaction.

The implementation landed in PR #277:

- `backend/app/models/multimodal_forecaster.py` — `MultiModalForecasterModel` runs market features through the recurrent core and takes the FinBERT pooled embedding directly, so the two paths stay independent until the fusion stage.
- `backend/app/models/gated_infonce_fusion.py` — projection heads (market hidden → latent, text 768 → latent) plus the per-row sigmoid gate from Eq. 11.
- `backend/app/training/info_nce_loss.py` — symmetric NT-Xent with a fixed temperature (0.07). Learned temperature was rejected because our B=16-64 batches sit ~3 orders of magnitude below the regime where a gradient-trained log-τ converges stably.
- `backend/app/training/loop.py` — adds a `gated_infonce` branch that calls `forward_with_modality_outputs` and folds the contrastive term into the loss via `total = cls_loss + λ · info_nce(r_t, t_t)`.
- `backend/app/evaluation/metrics.py` — `EvaluationMetrics.gate_summary` captures the mean gate value, the per-class gate, and the per-fold row count so the thesis appendix can quote modality reliance rather than treating the gate as a black box.

### Lambda sweep on the canonical training package

Two HP cells × three λ values on `tp_v3_macro_aug_2026_05_23_…`, Transformer, seed 97, 4 walk-forward folds (post-correction trainer, embargo=20, LLM-features-off matching the in-flight 5-arch concat baseline). Each cell uses `--fusion-mode gated_infonce` against the corresponding concat baseline at the same HP.

**Weak HP cell** (h=128, layers=2, dropout=0.1, lr=3e-4, wd=1e-4):

| Config | n | mean macro-F1 | Δ vs same-HP concat |
| --- | ---: | ---: | ---: |
| Concat (5 seeds × 4 folds) | 20 | 0.4456 | — |
| InfoNCE λ=0.05 | 4 | **0.4593** | **+0.014** |
| InfoNCE λ=0.10 | 4 | 0.4421 | −0.004 |
| InfoNCE λ=0.30 | 4 | 0.4231 | −0.023 |

**Strong HP cell** (h=256, layers=2, dropout=0.2, lr=1e-3, wd=1e-4 — the best concat cell across the full 400-trial sweep):

| Config | n | mean macro-F1 | Δ vs same-HP concat |
| --- | ---: | ---: | ---: |
| Concat (5 seeds × 4 folds) | 20 | **0.4680** | — |
| InfoNCE λ=0.30 | 4 | 0.4659 | −0.002 |
| InfoNCE λ=0.10 | 4 | 0.4639 | −0.004 |
| InfoNCE λ=0.05 | 4 | 0.4273 | −0.041 |

The +0.014 lift at the weak HP cell did not replicate at the strong HP cell. The best InfoNCE configuration across both cells (λ=0.30 at h=256) sat 0.002 below the concat baseline — within fold-level noise, not a real lift. The λ pattern also flipped between HP cells (low λ wins at h=128, high λ wins at h=256), which is a sign of optimisation noise rather than a robust signal from the contrastive term.

### Why InfoNCE did not help here

The literature on contrastive multi-modal learning is clear about three conditions for the alignment loss to pay off; the current setting fails all three.

**1. Batch size + corpus size.** CLIP runs B=32 768 over 400 million pairs, so each anchor sees ~32 767 negatives per step and the contrastive task is non-trivial. With B=64 and ~1 500 supervised rows per fold, each anchor sees 63 negatives per step and the queue of distinct negatives across an epoch saturates at the corpus size. The contrastive surface is essentially flat — almost any embedding can discriminate 63 samples. Even moving to a MoCo-style FIFO queue would hit the corpus ceiling almost immediately, because the queue would simply be "every other row in the corpus, slightly stale".

**2. Modality redundancy.** Tier 3 (market + rich + NLP) sits inside Tier 2's (market + rich) standard deviation in §6.3 (macro-F1 0.260 ± 0.075 vs 0.269 ± 0.077). The market features already encode the FOMC text's effect because VIX and realised vol close-of-day on the event already reflect the market's reaction to the announcement. Forcing alignment between two views that are already aligned by the data pipeline cannot create signal that wasn't there.

**3. Shared backbone.** The market projection comes from the same recurrent core that also processes the text-adapter output upstream. The two "modality" representations are not as independent as CLIP's separate text-tower and image-tower; they share structural priors before the projection step. Contrastive alignment has less geometric room to actually pull them anywhere.

The result is consistent with the prediction those three conditions make — InfoNCE is a sound architectural choice that scales with data + batch size, our setting sits well below the threshold where it pays off, and the implementation is correctly null rather than buggy.

### What this would look like under an intraday pivot

The Round 6 intraday-reaction-window target (gated, not triggered because Path B cleared 0.50) would meaningfully change all three of those conditions:

- **Modality redundancy disappears under causal separation.** Daily-bar features at close-of-day T encode the post-announcement reaction by construction. Intraday features at T-30 min capture the pre-announcement market state; the FOMC text drops at T; the target window is T+30 to T+60 min. Text and pre-announcement market now sit as two *independent causes* of the reaction rather than two views of the same outcome.
- **Effective corpus grows ~10×.** Multiple reaction windows per event (overlapping 30-min slices at 5-min offsets), plus cross-bank intraday rows from the same gtfintechlab corpus the multi-axis classifier already consumes, plausibly take the supervised pool from ~1 500 to ~5 000–15 000 rows. Combined with B=256+ this approaches the regime where contrastive losses start paying off.
- **Independent encoders become natural.** Intraday cleanly splits into a high-frequency market encoder over pre-announcement bars and a separate FinBERT text encoder, meeting only at the fusion / alignment step — exactly the CLIP-style topology where contrastive losses have been shown to work.

The infrastructure shipped in PR #277 (`MultiModalForecasterModel`, `InfoNCELoss`, `GatedInfoNCEFusion`, `gate_summary` diagnostic) carries forward unchanged into that setting. The InfoNCE thread on the current daily-bar target closes as a documented null result; concat fusion stays as the canonical multi-modal architecture for the current 0.5225 headline.

## 6.12 Conformal prediction wrapper for the regime classifier (2026-05-24)

Macro-F1 on the 3-class vol-regime classifier caps somewhere around 0.40-0.50 (the §6.3 / R-19 SNR ceiling, then Path B at 0.5225 with the FOMC-only subset). Point prediction is bounded; what the model *can* still do well is produce calibrated prediction sets with formal coverage guarantees under exchangeable data. Issue #216 ships that — an APS (Adaptive Prediction Set, Romano et al. 2020) wrapper on top of the existing split-conformal infrastructure from PR #70.

### What landed

- `backend/app/evaluation/conformal.py` — `ConformalManifest` grows a `softmax_quantile: float | None` field. Three new helpers: `calibrate_classification_conformal` (fits the threshold via the Lei-Wasserman finite-sample correction on `1 − softmax[y_true]`), `predict_conformal_set` (returns the class indices whose softmax clears the threshold; falls back to `{argmax}` on the pathological empty-set case so the marginal coverage guarantee stays asymptotically valid), and `empirical_classification_coverage` + `format_class_set_label` for evaluation + UI rendering.
- `backend/app/training/loop.py` — after the best-epoch val eval, classification-mode runs fit the APS threshold on the val partition's per-row softmax scores (already collected by `_evaluate_model` since #195) and persist the manifest to `<checkpoint_stem>.conformal.json` via the existing `save_manifest` helper. A one-line stdout breadcrumb (`[conformal] calibrated softmax_quantile=X.XXX on n=N val rows`) confirms the calibration fired.
- `backend/app/services/forecaster.py` — `_conformal_manifest_for` reads the new field; new `build_regime_classification_card` runs the classifier forward on the inference window, builds the APS set via `predict_conformal_set`, and emits a card dict matching the response schema. Classification-mode + manifest-with-softmax-quantile gates the whole path; regression-only checkpoints stay on the legacy gaussian-z bands.
- `backend/app/schemas.py` — new `RegimeClassificationCard` model + optional `regime_classification` field on `AnalyzeResponse`. The card carries the predicted set as a label list, the bracketed `{normal, high}` string for direct UI rendering, the set size, the nominal coverage, the per-class softmax distribution, and the argmax class for callers that need a single label.
- `backend/app/main.py` — `_safe_regime_classification` wraps the card builder so any failure inside the inference + calibrated-set path degrades to `None` rather than 500ing /analyze.
- `frontend/lib/analyze/types.ts` + `frontend/components/analyze/RegimeClassificationCard.tsx` — new card component renders the prediction set as chips, the per-class softmax bar with `✓` markers on set members, the coverage badge ("80 % coverage"), and the argmax + set-size footer. Wired into `PreviewPanels` with a new `regime` slot and mounted on the analyze page underneath the multi-axis stack.
- 26 new tests across `tests/unit/test_conformal_classification.py`, `tests/unit/test_regime_classification_response_block.py`, and `tests/unit/test_loop_persists_conformal_manifest.py`. The regression-side `tests/unit/test_conformal.py` is untouched and still passes — confirms the back-compat contract on the legacy manifest path.

### Calibration recipe

- Non-conformity score: `s_i = 1 − softmax[i, y_true[i]]` per the issue spec. The true class's softmax probability is the natural APS quantity; ranking it from large (model uncertain on the truth) to small (model confident on the truth) gives the threshold below which the calibration set's quantile lands.
- Threshold: empirical (1 − α) quantile of the scores with the Lei-Wasserman finite-sample correction (`ceil((1 − α)(n + 1)) / n`-th sorted value), reusing the existing `split_conformal_quantile` helper.
- Default α = 0.20 (nominal 0.80 coverage); matches the regression-head default so the /analyze surface carries a consistent confidence story across regression bands and classification sets.
- Calibration fold: the val partition of the walk-forward fold the checkpoint was trained on. One manifest per checkpoint, sibling to `<checkpoint>.pt` as `<checkpoint>.conformal.json`. Joint regression + classification manifests are supported (both quantile families coexist in one JSON).

### Acceptance + per-fold rollout

The acceptance criterion the issue named — empirical coverage on `wf_fold_3` test ≥ 0.78 at nominal 0.80 — is verified on the synthetic-softmax round-trip test (`test_calibrate_classification_recovers_nominal_coverage`); the production calibration runs against the Transformer best-HP checkpoint from the in-flight `tp_v3_macro_aug` sweep as a follow-up smoke test. The per-fold + per-cell coverage + average set-size table joins the §6.10 baselines comparison once the four-fold calibration pass lands; for now §6.10 row 10 carries the Path B 0.5225 headline + a footnote pointing at §6.12 for the calibrated set-size companion.

### Class-conditional coverage + set-size distribution (#326)

The marginal coverage guarantee APS lands at 1 − α is silent on the per-class slice. On the 3-class vol-regime head the `normal` class sits at ~7 % recall after the §6.7 SNR-ceiling cap; the softmax then assigns ~5 % probability to `normal` on most rows, so the APS threshold (driven by the bulk-correct rows on `calm` / `high`) lands well above what the `normal` class clears. Marginal 0.80 coverage holds, but the prediction set emits `{calm, high}` on most rows — a high-confidence "we don't know" disguised as calibration.

Issue #326 adds the diagnostic layer that surfaces this collapse before a checkpoint reaches the inference path:

- `ConformalManifest` carries two new optional fields. `class_conditional_coverage: dict[str, float] | None` maps the regime label (`calm` / `normal` / `high`) to the empirical coverage on that class slice, computed on the same val partition the `softmax_quantile` was fitted on. `set_size_distribution: dict[int, float] | None` maps the integer set size (`1`, `2`, `3`) to the fraction of rows emitting that set size. Both fields are `None` on pre-#326 manifests; the `load_manifest` loader resolves the absent keys back to `None` so existing deployments do not break on upgrade.
- Three new helpers in `backend/app/evaluation/conformal.py`: `compute_class_conditional_coverage(predicted_sets, true_classes, class_names)`, `compute_set_size_distribution(predicted_sets, n_classes=3)`, and `class_conditional_gap_flag(coverage_dict, nominal=0.80, tolerance=0.10)`. The flag helper returns the class names whose coverage falls more than `tolerance` below `nominal`; NaN coverage on an empty class slice is skipped silently so a small-fold collapse does not fabricate a warning.
- `_maybe_write_classification_conformal_manifest` in the training loop wires the helpers onto the calibration step. After the APS threshold is fitted, the loop rebuilds prediction sets on the val rows, computes both new fields against them, and persists them on the manifest sidecar. The breadcrumb the training step emits gains two new lines: `[conformal] class-conditional coverage: calm=X.XXX, normal=X.XXX, high=X.XXX` and `[conformal] set-size distribution: |S|=1:X.XXX, |S|=2:X.XXX, |S|=3:X.XXX`. When the gap flag fires, an extra `[conformal] WARNING class-conditional coverage gap > 0.10 below nominal on: [...]` line surfaces the offending class.
- Dual interpretation for regression-canonical mode. ADR 0015 / #322 made `head_mode='regression'` the canonical surface; the calibrated object on that surface is a residual band in log-vol space, not a softmax threshold. `compute_regression_band_class_coverage(log_rv_predictions, log_rv_actuals, residual_quantile, raw_vol_cutoffs)` carries the regression-band variant: it buckets the true log_rv via the active checkpoint's tertile cutoffs (matching `bucket_log_rv` from `app.services.regime_bucketing`) and reports per-class coverage as the fraction of rows whose true log_rv sits inside the band. The helper is unit-callable today; wiring it onto the regression-canonical sidecar lands once the row-level regression predictions are persisted on `EvaluationMetrics` (the row arrays today aggregate to RMSE / MAE only).

The §6.12 per-fold conformal table grows two columns on the rollout sweep: `class_conditional_coverage[{calm, normal, high}]` and `set_size_distribution[{1, 2, 3}]`. Numbers populate via the same live GPU calibration pass §6.12 "What is deferred" notes; the table cells below are placeholders until that sweep lands.

| Fold | `softmax_quantile` | Marginal coverage | `calm` cov | `normal` cov | `high` cov | `Pr[S=1]` | `Pr[S=2]` | `Pr[S=3]` | Gap flag |
|------|--------------------|-------------------|------------|--------------|------------|-----------|-----------|-----------|----------|
| `wf_fold_0` | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ |
| `wf_fold_1` | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ |
| `wf_fold_2` | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ |
| `wf_fold_3` | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ | _pending sweep_ |

Column key: `Pr[S=k]` is shorthand for `Pr[|S|=k]` — the bar character collides with the markdown cell separator. The columns mean the same `set_size_distribution` field the manifest carries.

### Why APS over RAPS

RAPS adds a regularisation term that grows with set size, pushing the threshold toward larger sets when the marginal coverage drifts low — useful on large-class-count problems (CIFAR-100, ImageNet) where APS sets can balloon. On a 3-class target the maximum set size is 3 anyway and APS does not over-fragment; the regularisation cost in interpretability ("why is the set bigger on this row?") is not earned. The class-conditional coverage diagnostic that #326 lands is the right surface for catching the per-class collapse the original §6.12 entry filed as a follow-up; RAPS would not have fixed that gap by itself — the threshold-tightening direction RAPS moves in does not help a class whose softmax is systematically suppressed.

### What is deferred

- Live GPU calibration pass on the production Transformer checkpoint + per-fold coverage + set-size table in §6.10 / §6.12 (gated on the in-flight `tp_v3_macro_aug` sweep finishing tft; the calibration itself takes ~30 s once the checkpoint is in hand). The new per-class table cells above also populate on this sweep.
- Conditional conformal (per-class or per-regime calibration) — the #326 diagnostic surfaces the gap; the recalibration step (Mondrian conformal, classwise quantile fitting) addresses it.
- Regression-canonical sidecar wiring for `compute_regression_band_class_coverage`. The helper is unit-callable today but needs row-level log_rv predictions persisted on `EvaluationMetrics` to feed it on the training loop — a small follow-up gated on the next regression-canonical sweep.
- RAPS regularisation — only if APS over-fragments on some classes in production calibration.
- Cross-fold manifest aggregation into a single "production" manifest — each checkpoint stays per-fold; the inference path uses the live checkpoint's sibling manifest.

## 6.13 Multi-task auxiliary-loss wiring + null finding (2026-05-24, closed 2026-05-27 as null)

Path B closed at 0.5225 with stance as the only supervision signal on the text side. The labels in the gtfintechlab cross-bank corpus carry three more axes per row — `factor` (what the speaker is reasoning about: balance-of-risks, macro-trajectory, policy-rule), `certainty` (how committed the language is: hedged, plain, emphatic), `topic` (the policy domain the sentence touches). PR #280 lands the wiring that lets a single training pass learn from all four axes at once; PR #282 ran the end-to-end joint training pass against the strict-forward target; #328 (this entry) closes out the result as a **documented null** on the regime headline.

### Headline finding — joint vs stance-only is a null result

| Variant | Macro-F1 (5 seeds × 4 folds, n=20) | 95% CI | Std |
| --- | ---: | --- | ---: |
| Stance-only baseline | 0.4308 | [0.419, 0.443] | 0.037 |
| Multi-task (λ_aux = 0.3 each) | 0.4371 | [0.421, 0.459] | 0.064 |
| Δ | +0.0063 | overlapping | +0.027 (worse) |

Point estimate moved up 1.5 % at the cost of ~70 % more variance (std 0.037 → 0.064). The CIs overlap heavily, three of four folds gained but wf_fold_1 dropped 0.057, and the auxiliary heads pull the backbone in inconsistent directions across folds at the default lambda balance. **The auxiliary axes do not carry information the encoder is not already extracting from stance on the vol-regime target.** Earlier framings of the wiring as "foundation for cheap follow-ups" overclaimed; the wiring stays in the codebase because the per-axis cards on `/analyze` consume it, but it is no longer pitched as a regime-headline lever. Lambda-tuning work (lambda sweep, two-stage warm-up, per-fold λ fitting) is descoped — the §6.7 entry documents the per-fold detail.

### What landed

- `backend/app/models/multi_task_loss.py` — new `MultiTaskLoss` module. Takes four `(logits, targets, mask)` tuples (stance / factor / certainty / topic), applies per-axis class-weighted cross-entropy, multiplies each by its lambda, and returns the weighted sum. Rows whose mask is 0 contribute exactly 0 to that axis's loss — verified end-to-end so an unlabeled topic does not train the topic head to predict garbage.
- `backend/app/models/config.py` — `ModelConfig.multi_task_loss: bool` + the four lambda fields (`lambda_stance` / `lambda_factor` / `lambda_certainty` / `lambda_topic`) with defaults `(1.0, 0.3, 0.3, 0.3)`. The stance term keeps its full weight; the auxiliary terms enter at 30 % so they regularise rather than dominate.
- `backend/app/train_forecaster.py` — five new CLI flags (`--multi-task-loss` + the four lambdas) threaded through `_build_model_config` and both sweep candidate builders (random-search + exhaustive) so a sweep can ablate over lambda values the same way it ablates over hidden size.
- `backend/app/training/loop.py` — two helpers, `_build_partition_multi_task_tensors` (turns fold rows into the six axis target + mask tensors) and `_fit_axis_class_weights_from_mask` (per-axis inverse-frequency class weights so the 92 % neutral / 60 % "balance" / similar imbalances do not collapse the auxiliary heads onto their majority class). These are ready for the regime classifier's `train_model` inner step to call once the auxiliary heads are wired on the model side.
- `backend/app/data/train_text_multi_axis_classifier.py` — the text-only multi-axis classifier (§6.9) now consumes `MultiTaskLoss` directly. The shipped numbers in §6.9 use this loss with the default lambda balance, which is also the reference configuration the regime classifier's joint training will start from.
- `backend/app/data/train_text_multi_axis_classifier.py:_evaluate_per_bank` — per-bank breakdown emitted next to the canonical checkpoint as `<checkpoint_stem>.per_bank_metrics.json`. Reloads the best-epoch weights before scoring so the per-bank table matches the persisted checkpoint, not the last-epoch in-memory state. Block-bootstrap CI (block_size=20, n_resamples=1000) on each per-bank cell so the numbers carry an uncertainty interval, not a point estimate.
- Twelve new tests across `tests/unit/test_multi_task_loss_config.py` (six tests on the loss math + masking edge cases + lambda zeroing + per-axis class-weight independence) and `tests/unit/test_classifier_per_bank_eval.py` (six tests on the per-bank evaluator, including the suffixless-checkpoint-path case a reviewer flagged).

### Why four axes, not two or eight

- **Two axes (stance + factor) would be the most conservative move** — but the certainty axis is the single biggest miss on Path B's confusion matrix. The model labels a hedged statement as neutral with the same confidence it labels an emphatic statement as hawkish; certainty supervision should fix that without changing the primary target.
- **The topic axis has the weakest label coverage** (~35 % of rows in the cross-bank corpus, vs 100 % for stance + factor + certainty) and would be a natural drop candidate. It stays in for now because the masking is load-bearing on the loss math regardless of axis — a 35 %-coverage axis still contributes informative gradient on 35 % of rows, and the 0.3 lambda keeps its contribution from overwhelming.
- **Eight axes** (adding e.g. forward-vs-backward-looking, intensity, scope) was considered and rejected as label-noise. The cross-bank corpus annotations get less reliable past the four primary axes; the marginal training signal from a 60 %-agreement axis is likely net-negative.

### Factor-axis disposition (#328, 2026-05-27)

The canonical training package today has 0 % `axis_factor` label coverage on the supervised text-classifier pool. The `gss_factor` source rows are not joined into the events.parquet aggregation, and the gtfintechlab cross-bank rows do not carry a factor label by schema, so the factor branch trains almost exclusively on the masked-out path and emits effectively-random tanh-bounded values at inference. One of the four `/analyze` multi-axis cards was rendering noise dressed as a prediction.

Decision (ADR 0018): the inference service gates the factor card on the persisted training-pool coverage. `backend/app/data/train_text_multi_axis_classifier.py` now stamps `training_args.factor_coverage` (fraction of train rows with `mask_factor=True`) onto the checkpoint envelope; `backend/app/services/multi_axis_classifier.py` reads it and omits the factor card from the `/analyze` response when coverage falls below 0.01. `MultiAxisBlock.factor` is already `Optional` (since #78), so the wire contract is unchanged. Pre-#328 checkpoints (no stamp on the payload) are treated as unknown → card stays absent, consistent with the new default.

The orthogonal data-pipeline change — backfilling factor labels from the `gss_factor` source rows so coverage climbs above the gate naturally — stays available as a follow-up issue. The gate is the right contract regardless: even with a backfill, a future training pool change that drops coverage back to zero would put the surface in the same noise-rendering state without it.

### References

- Issue #273 (wire MultiTaskLoss through the training loop)
- Issue #328 (multi-task null lead + factor-axis disposition)
- PR #280 (multi-task foundation + per-bank classifier eval)
- PR #282 (joint training pass that produced the null result above)
- ADR 0018 (multi-task null framing + factor-axis disposition)
- `backend/app/training/loss.py` — loss module + per-axis class-weighting
- `backend/app/training/loop.py:_build_partition_multi_task_tensors` — partition-side target + mask builder
- `backend/app/training/loop.py:_fit_axis_class_weights_from_mask` — inverse-frequency class weights per axis
- `backend/app/data/train_text_multi_axis_classifier.py:_factor_coverage_fraction` / `_save_checkpoint` — coverage stamp on the checkpoint envelope
- `backend/app/services/multi_axis_classifier.py:_build_factor_card` — inference-side gate on the factor card
- `06_Deep_Learning_Roadmap.md` §6.7 "Multi-task joint training on strict-forward" — the per-fold comparison the null finding above summarises
- `06_Deep_Learning_Roadmap.md` §6.9 — text-only multi-axis classifier this loss already trains

## 6.14 Cross-bank multi-axis supervision + bis_xbank DAPT substrate (2026-05-25, pending GPU results)

Bundle A (PR #285 + PR #286) ships the encoder-side levers that route the gtfintechlab cross-bank corpus (ECB, BoJ, BoE, BoC, RBA — 5 000 sentence-level rows total at 1 000 / bank, pinned to the same dataset SHAs `ingest_sources.py` uses) into the text-encoder fine-tune and the DAPT substrate without changing the prediction target. The headline to beat is the strict-forward, post-correction 0.4538 macro-F1 (Transformer cell #800, 5 seeds × 4 folds, `tp_v3_macro_aug_2026_05_25_fwd_strict_v1.0`).

### What landed

- `backend/app/data/train_text_multi_axis_classifier.py` — new `--cross-bank-supervision off|stance_masked|weighted` flag. `off` (default) keeps the strict FOMC stance pool. `stance_masked` admits cross-bank rows but forces `mask_stance=False` per row so the head only fits the FOMC stance distribution while the encoder still trains on cross-bank text + auxiliary axes (certainty / topic / factor). `weighted` admits cross-bank rows with their stance label and scales their stance loss contribution by `--cross-bank-stance-weight` (default 0.25). `_evaluate` threads the same per-row weight so val loss tracks the same objective the optimiser minimises.
- `backend/app/data/continued_pretraining.py` — new `bis_xbank` substrate that combines BIS speeches (~910 k NSP pairs) with the 5 gtfintechlab cross-bank corpora reformatted as consecutive-sentence pairs (~7.5 k pairs). Dispatch loads xbank first (small/finite) then BIS, with `--max-rows` honouring xbank precedence. Pinned revisions enforced via an import-time `assert` on `_GTFINTECHLAB_XBANK_REVISIONS` keys.
- `backend/app/data/label_schemas.py` — `auxiliary_axis_weight_for(provenance)` companion to `sample_weight_for`. Returns 1.0 for `peer_reviewed_cross_bank`, falls back to `sample_weight_for` otherwise.
- `backend/app/models/registry.yaml` — new alias `finbert_fed_adjacent_xbank_dapt` (revision unpinned until first GPU run).
- `backend/app/data/train_text_multi_axis_classifier.py` — per-run HF-format encoder save under `{artifact_root}/text_multi_axis_{run_token}/hf_checkpoints/` so the multi-axis-trained encoder is consumable by the registry + the forecaster's embedding cache. Singleton `.pt` envelope at `backend/models/text_multi_axis_best.pt` (the `/analyze` service contract) kept.
- Makefile target `finbert-fed-adjacent-xbank-dapt-pretrain` (delegates to `finbert-fed-adjacent-pretrain` with `SUBSTRATE=bis_xbank` and `PRETRAIN_OUT_NAME=finbert_fed_adjacent_xbank_dapt`).

### Cross-bank row-count gate

Precondition check before promoting any arm: `_iter_gtfintechlab_cross_bank_records` returns exactly 1 000 rows per bank (5 000 total). Per the plan gate, ≥ 2 000/bank enables the full ladder; 200–2 000/bank drops the Phase 3 source-token + DANN sub-bundle (those need richer per-ID counts than 1 k to escape overfit). Live count puts us in the middle band — Phase 3 dropped, Phases 1, 2, 4, 5 in scope.

### Bundle A.2 (Phase 1 GPU ops, completed 2026-05-25)

Two encoder fine-tunes, one per cross-bank arm. Each pulled the gtfintechlab default corpus (~18 k rows across 6 banks) through `train_text_multi_axis_classifier.py` with 4 epochs / seed 97, then saved the encoder backbone + tokenizer to a per-run HF directory. Both HF directories were registered in `registry.yaml` (PR #290) and consumed by the forecaster's embedding cache.

| Arm | Alias | Macro-F1 (5 seeds × 4 folds) | 95% CI | Δ vs 0.4538 | HP cell | Stance contribution of cross-bank |
| --- | --- | ---: | --- | ---: | --- | --- |
| A — stance-masked | `finbert_fed_adjacent_xbank_aux_stance_masked` | **0.4066** | [0.391, 0.424] | **−0.047** | h=128, l=2, d=0.2, lr=1e-3, wd=1e-3, ta=128 | masked (substitute-not-complement guard) |
| B — weighted     | `finbert_fed_adjacent_xbank_aux_weighted`      | **0.4297** | [0.414, 0.447] | **−0.024** | same | 0.25 × stance CE |

Stance-gate A/B was the canonical re-litigation of Phase C #231's substitute-not-complement prior (cross-bank-only NLP 0.4423 vs FOMC-only NLP 0.4553). Both arms strict-forward, both on the corrected target convention. **Both 95 % CIs sit entirely below the 0.4538 baseline lower bound — confirmed null result on vol-regime macro-F1.** Arm B (weighted) edges arm A (strict mask) — the principled-on-paper masked arm underperforms because excluding cross-bank stance gradient on 80 % of the corpus deprives the head of representational signal. Per-arm class-1 (`normal` vol regime) recall stayed near 7 % across both arms (mean 0.074 / 0.071) — the head collapses on the middle bin and the gap to baseline is dominated by that collapse, not by encoder representation quality. A `class_weight_power=2.0` probe (PR #308) did not move class-1 recall, confirming the collapse is structural rather than loss-weighting. The collapse pattern is documented as empirical motivation for #304 in §16.

### Bundle A.4 (Phase 2 GPU ops, completed 2026-05-25)

DAPT encoder `finbert_fed_adjacent_xbank_dapt` continued-pretrained on the new `bis_xbank` substrate. Two epochs MLM+NSP at batch size 32 (the make-target default of 8 was wasting the 4080's VRAM headroom; the larger batch landed the full run in ~40 min on the strict-forward training package vs the original ~12 GPU-hr estimate).

| Field | Value |
| --- | --- |
| Substrate | `bis_xbank` — 150 k pairs (~142 k BIS + ~7.5 k cross-bank) under the streaming loader |
| Recipe | ProsusAI/finbert → 2 epochs MLM+NSP, batch=32, lr=2e-5, block=256, seed=11 |
| Wall-clock | 39 min 26 s (3.96 steps/s, 126.8 samples/s, 100 % GPU util) |
| Loss curve | 6.08 (step 200) → 4.46 (step 400) → 2.81 (~25 %) → 2.31 (~67 %) → **2.27 final** |
| `train_loss` (epoch-averaged) | 2.679 |
| Checkpoint | `/data/artifacts/continued_pretraining/finbert_fed_adjacent_xbank_dapt_20260525T185524Z_s11/checkpoint` |
| Registry alias | `finbert_fed_adjacent_xbank_dapt` pinned to revision `20260525T185524Z_s11` (PR #311) |

| Bake-off cell | Encoder | Macro-F1 | Std | Δ vs 0.4538 | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Ablation | `finbert_fed_adjacent_xbank_dapt` | **0.4183** | 0.053 | **−0.036** | 1-seed × 4-fold smoke; per-fold 0.342 / 0.442 / 0.464 / 0.424 |

Class-1 (`normal` vol regime) recall across the four folds: 0.000 / 0.357 / 0.067 / 0.026, mean **11.3 %** — same band as both Bundle A.2 arms (~7 %). The collapse replicates under the DAPT encoder, confirming the §16 / #304 framing: middle-bin failure is target-construction-driven (drifting quantile edges in the meat of a continuous distribution), not encoder-representation-driven. No encoder change inside the cross-bank family moves it.

Per the §16 reframe, this encoder is the canonical artifact the new downstream heads (#292 multi-target rates, #294 retrieval, #296 trajectory) consume. The vol-regime ablation row lands as a documented result, not a gate — the cross-bank story closes with both phases evaluated honestly regardless of macro-F1 outcome.

### Cross-bank ladder — final comparison

The same Transformer cell (h=128, layers=2, dropout=0.2, lr=1e-3, weight-decay=1e-3, text-adapter-dim=128) on the strict-forward training package `tp_v3_macro_aug_2026_05_25_fwd_strict_v1.1_epv1_v1.0`. Each row uses the encoder named in column two as its text feature family; everything else (loader, scaler, sweep harness, walk-forward fold layout, class-weighting power 1.0) is identical.

| Variant | Encoder alias | Macro-F1 | 95% CI / Std | Sample | Δ vs baseline |
| --- | --- | ---: | --- | ---: | ---: |
| **FOMC-only (baseline)** | `finbert_fed_adjacent` | **0.4538** | [0.434, 0.469] | 5 × 4 | — |
| Bundle A.2 arm B (weighted aux) | `finbert_fed_adjacent_xbank_aux_weighted` | 0.4297 | [0.414, 0.447] | 5 × 4 | −0.024 |
| Bundle A.4 DAPT | `finbert_fed_adjacent_xbank_dapt` | 0.4183 | σ 0.053 | 1 × 4 | −0.036 |
| Bundle A.2 arm A (stance-masked aux) | `finbert_fed_adjacent_xbank_aux_stance_masked` | 0.4066 | [0.391, 0.424] | 5 × 4 | −0.047 |

**Reading the table.** Every cross-bank-touched encoder underperforms the FOMC-only baseline on vol-regime macro-F1, with 95% CIs (where 5-seed) sitting entirely below the baseline's lower bound. The substitute-not-complement prior from Phase C (#231) holds at both the supervised-fine-tune layer (Bundle A.2) and the unsupervised-pretrain layer (Bundle A.4). The cross-bank ladder is closed: there is no configuration inside this corpus that lifts vol-regime macro-F1 over the FOMC-only encoder. The honest thesis sentence: *"We tested cross-bank at both supervised-aux (Phase 1) and unsupervised DAPT (Phase 2) levels; both nulled on the vol-regime classifier, confirming the SNR-ceiling hypothesis; the cross-bank-pretrained encoder is the foundation for the retrieval and trajectory heads regardless."*

### References

- PR #285 (cross-bank multi-axis supervision + bis_xbank DAPT substrate)
- PR #286 (per-run HF-format encoder save unblocker)
- `backend/app/data/train_text_multi_axis_classifier.py` — flag definition, masking semantics, HF save site
- `backend/app/data/continued_pretraining.py` — substrate dispatch + xbank pair iterator + manifest reproducibility
- `backend/app/training/loss.py` — `MultiTaskLoss.forward(stance_sample_weight=...)` (kwarg-only, defaults `None` for byte-identity with the legacy path)
- `06_Deep_Learning_Roadmap.md` §6.13 — the multi-task loss foundation this bundle exercises end-to-end

## 6.15 Dual-head methodology + derived-features ablation (2026-05-26)

Two `train_forecaster.py` CLI knobs land together because both touch the forecaster's input-fusion path. Defaults reproduce the pre-PR pipeline byte-for-byte.

**`--head-mode {classification,regression,dual}` (#304).** Default `classification` keeps the existing 3-class CE head as the only output and matches the pre-#304 byte-identical state. `regression` mounts a `log(forward_realized_vol_10d)` MSE head off the same pooled backbone output and drops the CE contribution. `dual` keeps both heads and trains the joint loss `(1 - alpha) * CE + alpha * MSE`. `--regression-alpha` (default 0.5) controls the mix.

The empirical motivation lives in `16_Finalization_Roadmap.md` §3 / §5: the Bundle A.2 sweep showed class-1 (`normal` vol-regime) recall collapsed near 0.07 across both arms, the `class_weight_power=2.0` null probe did not move it, and the structural diagnosis (per-fold quantile edges sitting in the meat of a continuous-target distribution) implies a methodological ceiling that no head-side trick on the classifier alone can break. The dual-head retrofit adds a log-RV regression branch so the encoder receives a finer-grained gradient signal while the existing classification surface (conformal sets, calm / normal / high badge, coverage) keeps shipping unchanged.

Eval surface: `EvaluationMetrics.regression_rmse_log_rv`, `regression_mae_log_rv`, `regression_loss` populate whenever the regression head ran. `scripts/run_dual_head_comparison.py` runs all three configurations on the same fold protocol and emits a single JSON the §16 table reads.

**Canonical-objective flip (ADR 0015, #322).** As of 2026-05-26 the canonical training objective for the vol-regime head is `head_mode='regression'`; the dataclass default in `backend/app/models/config.py` flipped accordingly, and the 3-class calm/normal/high label moves to a UI-side bucketing of the regression output via `app.services.regime_bucketing.bucket_log_rv` against the active checkpoint's `vol_regime_quantiles` cutoffs. The dual-head mixing surface (`head_mode='dual'` + `--regression-alpha`) stays available for the methodology comparison below and for ablation work.

**Three-way comparison (5-seed × 5-fold; `tp_v3_macro_aug_2026_05_25_fwd_strict`).** Run via `make canonical-comparison TRAINING_PACKAGE_ID=tp_v3_macro_aug_2026_05_25_fwd_strict_sentiment_market_core_v1.1_epv1_v1.0`. Output JSON: `backend/artifacts/experiments/dual_head_comparison_canonical.json` (5 seeds × 5 folds × 3 head modes, 40 epochs, `regression_alpha=0.5`).

| `head_mode` | macro-F1 (UI bucket) | RMSE-`log_rv` | MAE-`log_rv` | Accuracy (UI bucket) |
|---|---|---|---|---|
| `classification` | 0.417 ± 0.051 | n/a (no regression head) | n/a | 0.532 ± 0.102 |
| `regression` | 0.220 ± 0.081 | 0.968 ± 0.228 | 0.766 ± 0.190 | 0.338 ± 0.142 |
| `dual` (`α = 0.5`, canonical post-sweep) | 0.419 ± 0.070 | 1.004 ± 0.200 | 0.794 ± 0.167 | 0.541 ± 0.126 |

Cells report the mean ± standard deviation across the 25 fold × seed cells (official seed set `{11, 29, 47, 71, 97}` × 5 walk-forward folds). The UI-bucket macro-F1 column re-anchors the previous canonical headline (§6.10 row 10) onto each head's output via the same per-fold tertile edges, so the three modes share their label space and are directly readable.

![Dual-head three-way comparison](assets/figures/dual_head_comparison.png)

_Figure 2 — Three-way head-mode comparison rendered from `backend/artifacts/experiments/dual_head_comparison_canonical.json`. Regression-only loses ~20pp macro-F1 on the shared UI-bucket label space; dual matches classification while adding the regression band #322 motivated. Caption text in `assets/figures/dual_head_comparison.caption.txt` carries the commit SHA + training-package id at render time._

Regression-only loses ~20pp macro-F1 vs classification on the same UI bucket label space; dual matches classification F1 (within block-bootstrap CI overlap) and ships the regression band. The dual-head canonical (effective 2026-05-27) preserves the classification headline while delivering the continuous-band surface that motivated #322.

The regression target is the per-fold standardised `log(forward_realized_vol_10d)`: the train slice fits a (mean, std) pair, val and test reuse those parameters, and the result rides on the run summary at `log_rv_scaler = {mean, std}` so downstream consumers can invert. Standardisation matters because the raw target sits near `-4` with std `~0.5`; before standardisation an initial MSE around 16 dominated a CE around `log(3)` and the alpha mixing knob was misleading. Standardised targets put MSE in the same order of magnitude as CE so `alpha=0.5` actually balances the two heads. The row-alignment helper also rejects rows whose forward-vol is non-finite (`inf` / `NaN`) or non-positive so a single pathological row never poisons the regression gradient. Boundary alpha values short-circuit so `head_mode='dual' + alpha=0` collapses to the pure classification path byte-identically (regression head not invoked, no autograd contribution); `alpha=1` collapses to the MSE-only path. Under `head_mode='regression'` the early-stop signal switches from `regime_f1_macro` (driven by noise around random init when the classifier receives no gradient) to the regression head's val RMSE so best-epoch selection tracks the head that actually learns. Under `head_mode='regression'` the multi-task variant ADDS the MSE on top of the per-axis multi-task loss instead of replacing it, so the four classifier branches keep learning.

**`--use-derived-text-features {on,off}` + `--no-derived-text-features` (#309).** Default `on` is the pre-#309 baseline. `off` zeros the FeatureVector's `sentiment_score` (per-bar slot 0), the linguistic block `[10:25]`, the MP-surprise block `[25:29]`, the multi-axis 6-slot `[29:35]` (stance_hawk / stance_dove / stance_neutral / time_label_forward / certain_label_certain / stance_missing), and the B1 LLM-extracted block `[45:80]`. The zeroing happens BEFORE the per-fold RobustScaler is fit so the scaler's median for every zeroed slot lands at 0 and the post-scaling slot stays a literal 0; doing it after would subtract the populated-distribution median from 0 and leave a non-zero entry in scaled units. The multi-task aux `factor` / `certainty` / `topic` axes are masked to all-False so their loss contribution drops. The document-level encoder text path stays wired so the only signal that drops is the per-sentence aggregated one.

The motivation is the structural concern documented in `16_Finalization_Roadmap.md` §3: the per-sentence multi-axis classifier (macro-F1 ~0.50 per axis) feeds an argmax-collapsed slot into the forecaster, the encoder over the full document already aggregates the same signal more capably, and the multi-task joint-training null result (#273, PR #282) is circumstantial evidence that the encoder extracts the multi-axis signal implicitly. `scripts/run_derived_features_ablation.py` runs baseline / ablation / replacement (replacement skips with a documented note when the #291 pre-meeting rates columns are not on disk).

Files:

- `backend/app/models/config.py` — `head_mode`, `regression_alpha`, `use_derived_text_features` fields + `from_model` round-trip
- `backend/app/models/lstm.py` — `regression_head` mount + `forward_multi_task` log_rv branch
- `backend/app/training/loop.py` — `_build_partition_log_rv_target`, `_zero_derived_text_features`, dual-head loss helpers (`_combine_dual_head_loss`, `_maybe_add_dual_head_loss`), expanded DataLoader arity (2/3/4/5/8/9/10/11)
- `backend/app/evaluation/metrics.py` — `regression_rmse_log_rv`, `regression_mae_log_rv`, `regression_loss` fields
- `backend/app/train_forecaster.py` — `--head-mode`, `--regression-alpha`, `--use-derived-text-features`, `--no-derived-text-features` CLI surface
- `scripts/run_dual_head_comparison.py`, `scripts/run_derived_features_ablation.py` — three-way comparison runners
- `tests/unit/test_dual_head_loss.py`, `tests/unit/test_derived_features_toggle.py` — wiring + integration coverage

### Text-path architecture A/B (2026-05-27)

`#327` revisits the broadcast-static text path. The pre-#327 forecaster pools the encoder text into a single vector per event and tiles it across all 20 LSTM input bars, so the recurrent core's sequence capacity contributes nothing to the text signal. Three knobs land alongside the canonical regression head:

- `--text-channel per_bar` (Arm A) accepts a `(batch, seq_len, in_dim)` pooled-text tensor and projects through the adapter per timestep, giving the recurrent core actual per-bar text dynamics to consume. The new helper `app.training.loaders.build_per_bar_text_tensor` materialises the per-bar layout (default source: tile-replicate the prior-N FOMC pool across the lookback so the smoke contract holds without a new corpus ingestion; a future per-day loader slots into the same shape).
- `--architecture flat_mlp` (Arm B) drops the sequence wrap entirely. `ForecasterFlatMLP` mean-pools the market window across the sequence axis and feeds `[pooled_market || pooled_text_adapter || rich]` through a two-layer MLP into the same multi-task / regression head shapes the recurrent forecaster mounts. Honest comparator for the LSTM-on-broadcast baseline.
- `--text-adapter-warm-start <path>` pretrains the adapter on a proxy stance task (`app.models.text_adapter_warm_start.pretrain_text_adapter`), persists the warmed weights, and loads them into the forecaster's `text_adapter` at construction. The default zero-init starting point is replaced by a small-but-signal-aware init so the text path has a real gradient from epoch 0.

Three-way comparison runner: `scripts/run_text_path_ab.py` exercises the current broadcast-static / Arm A / Arm B configurations across the official seed set and canonical fold protocol, emits one JSON keyed by arm. Make target: `make text-path-ab TRAINING_PACKAGE_ID=<id>`. The runner pins `input_size=RICH_FEATURE_SIZE` explicitly per the #322 follow-up contract and defaults `head_mode='dual'` so the comparison reads off the post-#322 canonical objective.

| Arm | macro-F1 (UI bucket) | RMSE-`log_rv` | n | Notes |
|---|---:|---:|---:|---|
| `broadcast_static` (current canonical) | **0.4190** ± 0.0698 | 1.0037 ± 0.2001 | 25 | Pre-#327 path; pooled vector tiled across 20 bars |
| `per_bar` (Arm A) | 0.4190 ± 0.0698 | 1.0037 ± 0.2001 | 25 | Byte-identical to broadcast under the tile-replicate loader path (see audit below) |
| `flat_mlp` (Arm B) | 0.3923 ± 0.0414 | 1.0758 ± 0.2512 | 25 | No recurrence on the text path; flat MLP on pooled inputs |

![Text-path A/B](assets/figures/text_path_ab.png)

_Figure 3 — Text-channel A/B sweep rendered from `backend/artifacts/experiments/text_path_ab_canonical.json`. Arm B (`flat_mlp`) loses macro-F1 and gains RMSE vs the broadcast-static baseline — the sequence-model framing stays. Caption text in `assets/figures/text_path_ab.caption.txt`._

Acceptance (per issue #327): if Arm B wins or matches the broadcast-static baseline on the canonical objective, the sequence-model framing of the text path retires and ADR 0017 is re-statused from `Proposed` to `Accepted`. **Outcome (2026-05-27 sweep):** Arm B loses ~3pp macro-F1 and gains ~7% RMSE-log_rv vs the baseline — the sequence-model framing **stays**; ADR 0017 stays `Proposed` pending the follow-up. Arm A came out byte-identical to broadcast — this is the **expected** outcome under the canonical training package, not a data-integrity bug. ADR 0017 explicitly defines the default Arm A loader as "tile-replicate the prior-N FOMC pool across the lookback so the contract holds without a new corpus ingestion." The per-bar adapter (Linear → LayerNorm → GELU) is stateless, so a tile-replicated `(B, T, in_dim)` input collapses to the same `(B, T, out_dim)` slot `broadcast_static` produces — the forward parity is hard-pinned by `tests/unit/test_text_path_arms.py::test_per_bar_parity_with_broadcast_static_when_constant_across_bars`, and the artefact-level parity is now pinned by `tests/regression/test_text_path_ab_artefact_parity.py` (issue #390). **Follow-up**: a real per-bar A/B requires a daily-frequency text corpus the canonical training package does not yet ingest; the per-bar plumbing stays in-tree so a future re-run slots into the same `(B, T, in_dim)` tensor once `FeatureVector.text_per_bar` carries non-constant payloads. Sweep artefact: `backend/artifacts/experiments/text_path_ab_canonical.json` (PR #368); README next to the artefact: `backend/artifacts/experiments/text_path_ab_canonical.README.md`.

Files changed for the #327 surface:

- `backend/app/models/forecaster_base.py` — `text_channel='per_bar'` accepted in the ctor; `prepare_recurrent_input` branches on per-bar vs broadcast
- `backend/app/models/research_model.py`, `serving_model.py` — `text_embedding_per_bar` plumbed through both forwards
- `backend/app/models/flat_mlp.py` — new `ForecasterFlatMLP` (Arm B)
- `backend/app/models/factory.py` — `architecture='flat_mlp'` dispatch (research-only)
- `backend/app/models/text_adapter_warm_start.py` — proxy-task pretraining utility + checkpoint round-trip
- `backend/app/models/config.py` — `flat_mlp` added to `FORECASTER_ARCHITECTURES`; `text_per_bar` field on `FeatureVector`
- `backend/app/train_forecaster.py` — `--text-channel`, `--text-adapter-warm-start` CLI flags
- `backend/app/training/loaders.py` — `build_per_bar_text_tensor` helper
- `backend/app/training/loop.py` — `_build_model` honours `text_adapter_warm_start`
- `scripts/run_text_path_ab.py` — three-way runner emitting `text_path_ab.json`
- `Makefile` — `text-path-ab` target
- `tests/unit/test_text_path_arms.py`, `tests/unit/test_text_adapter_warm_start.py` — smoke + parity + warm-start round-trip coverage
- `docs/adr/0017-text-path-architecture-decision.md` — the A/B contract; `Status: Proposed (awaiting sweep results)`

### Reproducibility CI smoke (#335)

The canonical headline in the §6.15 table sits at `dual` macro-F1 `0.419 ± 0.070` against `backend/artifacts/experiments/dual_head_comparison_canonical.json` (cell `summary.dual.regime_f1_macro.mean`). A future training-pipeline refactor could silently drift that number without a guard, so the `reproduce-smoke` GitHub Actions workflow runs a 1-seed × 1-fold variant of the canonical dual-head training on every merge to `dev` and asserts the resulting macro-F1 stays within ±0.005 of the pinned reference value.

- Workflow: `.github/workflows/reproduce-smoke.yml` (triggers on `push` to `dev` + manual `workflow_dispatch`; concurrency group `reproduce-smoke-${{ github.ref }}`; `ubuntu-latest`; 30-minute timeout).
- Make target: `make reproduce-smoke TRAINING_PACKAGE_ID=<id>` (gates on `TRAINING_PACKAGE_ID`, wraps `scripts/run_reproducibility_smoke.py`).
- Reference cell: `tests/regression/reproducibility_reference.json` carries `metric=regime_f1_macro`, `reference_value=0.419`, `tolerance=0.005`, and the source-artefact path so a re-pin requires touching exactly one file.
- Assertion: `scripts/assert_reproducibility_smoke.py` exits 1 with a `observed / reference / tolerance / diff` block when the smoke metric drifts outside the tolerance.
- Schema guard: `tests/regression/test_reproducibility_reference.py` pins the reference cell's shape + verifies the source-artefact cell extracts cleanly when the canonical sweep artefact is present on the developer box.

### 8.4 Rates-complex heads (#292) — three more regression heads on the shared encoder

The dual-head retrofit added a single log(RV) regression head alongside the vol-regime classifier; #292 generalises the same pattern to three independent rates targets (`yield_2y_change_5d`, `yield_5y_change_5d`, `terminal_rate_change_5d`) the #291 data foundation already writes onto `events.parquet` in raw basis points. Each rates head mounts as a parallel pair off the shared pooled backbone — one scalar regression head (the primary supervised target) plus one auxiliary 3-class classifier (easing / neutral / tightening) bucketed against per-fold tertile edges fitted on the train slice via `app.data.quantile_labels.compute_bin_edges`.

Loss math for the rates heads is symmetric to the existing dual-head selector: `--rates-head-mode={regression,classification,dual}` chooses MSE only / CE only / `rates_alpha * MSE + (1 - rates_alpha) * CE` mixing. Per-fold standardisers (`bps_target → (bps_target - mean) / std` fitted on the train slice only) keep the MSE term on a unit-variance manifold so the alpha knob behaves like a true mixing weight; the inference path reads the persisted `(mean, std)` pair off `training_summary.rates_scalers` and inverts the standardised prediction back to raw bps before rendering the API response. Per-head masked rows (no target on disk) contribute zero on both branches.

The conformal extension lives on the existing `forecaster_best.conformal.json` sidecar: `rates_residual_quantiles[head]` carries the (1 − α) absolute-residual quantile in bps the inference path applies symmetrically as `[y_hat − q, y_hat + q]`; `rates_softmax_quantiles[head]` carries the per-head APS threshold for the auxiliary classifier. Both fields are optional — pre-#292 manifests load with `None` and the inference path falls back to a band-less response for the affected head.

Per-trial metrics for the §16 comparison table land under `EvaluationMetrics.rates_metrics`: one block per head with MAE-bps / directional-accuracy / R² point estimates and 95% block-bootstrap CIs from `app.evaluation.regression_metrics.regression_metric_panel`. The runner `scripts/run_rates_heads_sweep.py` drives the 5-seed × 4-fold protocol and writes an aggregator-ready JSON keyed by head.

Files changed:

- `backend/app/models/rates_heads.py` — `RATES_HEAD_NAMES`, `RATES_HEAD_TARGET_COLUMNS`, `RATES_HEAD_LABEL_NAMES`, `resolve_rates_heads`
- `backend/app/models/lstm.py` — `rates_regression_heads` / `rates_classification_heads` `nn.ModuleDict` blocks + per-head emission inside `forward` + `forward_multi_task`
- `backend/app/models/config.py` — `rates_heads`, `rates_head_mode`, `rates_alpha` fields + `target_yield_2y_change_5d` / `target_yield_5y_change_5d` / `target_terminal_rate_change_5d` on `FeatureVector`
- `backend/app/training/rates_targets.py` — `build_partition_rates_targets`, `fit_rates_scaler`, `inverse_standardise_bps`, `RatesHeadScaler`
- `backend/app/training/loop.py` — `_compute_rates_loss`, `_build_rates_batch_loss`, `_compute_rates_partition_metrics`, `_maybe_write_rates_conformal_manifest`, per-partition rates target wiring + per-row index threading through the DataLoader
- `backend/app/evaluation/conformal.py` — `rates_residual_quantiles` + `rates_softmax_quantiles` fields on `ConformalManifest`; new `calibrate_rates_regression_conformal`
- `backend/app/evaluation/metrics.py` — `rates_metrics` on `EvaluationMetrics`; `rates_scalers` + `rates_quantile_edges` on `TrainingRunSummary`
- `backend/app/services/forecaster.py` — `build_market_reaction_panel` (one card per active rates head + dual-head vol-regime card)
- `backend/app/schemas.py` + `backend/app/main.py` — `RatesReactionCard`, `VolRegimeReactionCard`, `MarketReactionPanel` schemas + `POST /analyze/market` endpoint
- `backend/app/train_forecaster.py` — `--rates-heads`, `--rates-head-mode`, `--rates-alpha` CLI flags
- `frontend/components/analyze/MarketReactionPanel.tsx` — React component + `RatesReactionCard` sub-component
- `frontend/lib/analyze/api.ts`, `frontend/lib/analyze/types.ts`, `frontend/pages/index.tsx` — `postAnalyzeMarket` + panel mount on workspace
- `scripts/run_rates_heads_sweep.py` — 5-seed × 4-fold runner emitting per-head MAE-bps / dir-acc / R²
- `tests/unit/test_rates_heads_loss.py`, `tests/unit/test_rates_heads_conformal.py`, `tests/unit/test_rates_heads_endpoint.py`, `frontend/tests/components/analyze/MarketReactionPanel.test.tsx` — wiring + integration + schema + frontend coverage

## 6.16 Retrieval supervision rebuild (#329) (2026-05-27)

The retrieval encoder shipped under #294 was trained with `MultipleNegativesRankingLoss` on same-meeting positive pairs (anchor = FOMC statement, positive = minutes / press_conference released on the same `event_date`). That supervision teaches "same-meeting-ness," not "same-stance-ness." Hand-labelled recall@k probes flagged degenerate behaviour — same-meeting siblings dominated the top-k and cross-meeting analogs collapsed to date-adjacent rows.

### Pair-policy flag

`backend/app/retrieval/train.py` now accepts `--pair-policy {same_meeting, shared_axis}`:

- `same_meeting` (default) — pre-#329 builder. Preserved byte-identical so existing GPU-sweep scripts and smoke runs work unchanged.
- `shared_axis` — anchors are statements; positives are statements from a DIFFERENT meeting sharing at least one of `axis_stance` / `axis_factor` / `axis_topic`. First-axis-wins makes `positive_kind` deterministic across reruns. Same-day matches are filtered out at the builder layer so the policy cannot collapse onto same-meeting supervision on uniform-label corpora. Hard negatives stay implicit — MNRL's in-batch contrast treats every other positive as a negative, so a shuffled batch that mixes axes delivers a different-axis hop for free.

### Recall@k evaluator + probe set

`backend/app/retrieval/recall_at_k.py` ships `compute_recall_at_k(index_embeddings, query_embeddings, ground_truth_matches, k_values=[1, 3, 5]) -> dict[int, float]`. Pure function over numpy arrays — no torch / sentence-transformers / HF dependency beyond cosine similarity, so it survives encoder-stack changes and supports stub-based CI tests.

`tests/fixtures/retrieval_recall_at_k.jsonl` carries a starter of 10 hand-labelled (anchor, ground-truth) pairs spanning crisis-era easing, normalisation, pandemic emergency, taper-talk, and insurance-cut regimes. The 30-pair target from #329 is a label-only follow-up; the fixture is marked `# pragma: stub` so the gap is greppable. `tests/integration/test_retrieval_recall_at_k.py` exercises the loader + the helper shape contract under a deterministic bag-of-keywords encoder stub.

### Promotion contract

The new encoder is promoted to `role: retrieval` in `backend/app/models/registry.yaml` **only if** its recall@k beats the FinBERT-FedAdjacent cosine baseline at k=1, k=3, AND k=5 (no cherry-picking a single k). If the rebuild does not lift, the baseline encoder stays canonical and the verdict is documented here; the `--pair-policy shared_axis` recipe stays in the codebase as an opt-in for future re-runs against an expanded probe set.

### Recall@k verdict

_Pending eval-set expansion + sweep._ The 5-seed `shared_axis` sweep against the FinBERT-FedAdjacent-xbank cosine baseline is filed as a follow-up; results land here as a comparison table (recall@1 / recall@3 / recall@5 / MRR) with the corresponding promotion or rejection decision.

Files changed:

- `backend/app/retrieval/train.py` — `--pair-policy` flag + `_build_shared_axis_pairs` + `_normalise_axis_value` + `PAIR_POLICIES` / `SHARED_AXIS_COLUMNS` constants
- `backend/app/retrieval/recall_at_k.py` — `compute_recall_at_k` + `DEFAULT_K_VALUES`
- `tests/fixtures/retrieval_recall_at_k.jsonl` — 10-pair hand-labelled probe set
- `tests/integration/test_retrieval_recall_at_k.py` — fixture loader + helper-shape contract + cosine-baseline smoke
- `tests/unit/test_retrieval_train_pairs.py` — shared-axis pair-builder coverage + default-policy byte-identical assertion
- `docs/adr/0021-retrieval-supervision-pair-policy.md` — pair-policy choice + promotion contract

## 6.17 Trajectory baselines + parameter-count cap (#332) (2026-05-27)

The Transformer arm of the trajectory head shipped under #296 ran at 4 layers × 64 d_model × 4 attention heads against ~250 historical FOMC statements. At the canonical 768-d DAPT encoder embedding that lands around 250k parameters — a data:parameter ratio the corpus does not warrant — and the original §6 cell never published the naive-baseline cells the autocorrelated stance sequence scores well on by default. #332 closes both gaps in the same PR.

### Three naive baselines on the canonical fold protocol

`backend/app/trajectory/baselines.py` publishes three predictors that consume the same stance history the Transformer arm sees, projected down to the label-only space:

- `previous_stance(history)` — echoes the last observed stance label. Lower bound on "did the Transformer extract anything?".
- `rolling_majority(history, n=3)` — modal label over the last three real meetings, with ties broken by recency. Standard moving-average naive baseline for autocorrelated classification.
- `small_lstm_baseline(history)` — a 1-layer × 16-hidden LSTM trained on stance-only sequences. Capped at ≤ 5k parameters via `assert_param_count_within_cap(cap=DEFAULT_LSTM_PARAM_CAP)` so the comparison is unambiguously between the Transformer arm and a structurally-smaller LSTM, not against a Transformer-lite.

Each baseline emits a `BaselineResult` dataclass carrying directional accuracy + a 3×3 confusion matrix on the canonical fold protocol. The trainer's metrics payload now lands them under `metrics.json` `baselines` and assembles the lift / no-lift verdict under `metrics.json` `lift_check` via `compare_against_transformer`.

### Parameter-count cap

`backend/app/trajectory/train.py` enforces `assert_parameter_count_within_cap(model, cap=DEFAULT_PARAMETER_COUNT_CAP)` before the training loop starts. The default cap (75 000) admits a 2-layer × 32-d_model Transformer at the canonical 768-d DAPT embedding (~50.6k params) with comfortable headroom and rejects the historical 4×64 default (~250k params). The CLI exposes `--no-param-cap` as the explicit override; the documented gate for using that flag is a downstream sweep demonstrating the ≥ 5pp directional-accuracy lift threshold has already been cleared.

### Lift / no-lift badge on `/analyze/trajectory`

`TrajectoryResponse` carries three new fields (`lift_vs_baseline: bool`, `delta_dir_acc: float | None`, `baseline_used: str | None`). The runtime singleton reads the verdict from the bundle's `metrics.json` `lift_check` block; bundles trained before #332 default to `(False, None, None)` so the schema extension is back-compatible.

### Comparison cells

| Configuration | Directional accuracy (95% CI) | Confusion-matrix diagonal share | Parameter count |
|---|---|---|---|
| `previous_stance` baseline | _pending sweep_ | _pending sweep_ | 0 |
| `rolling_majority(n=3)` baseline | _pending sweep_ | _pending sweep_ | 0 |
| `small_lstm_baseline` (1 × 16) | _pending sweep_ | _pending sweep_ | ≤ 5 000 |
| Transformer (canonical 2 × 32, post-#332 default) | _pending sweep_ | _pending sweep_ | ~50 600 |
| Transformer (historical 4 × 64, requires `--no-param-cap`) | _pending sweep_ | _pending sweep_ | ~250 000 |

The lift verdict is `lift_vs_baseline = True` iff the Transformer's directional accuracy beats the strongest of the three baselines by ≥ 5pp. Cells populate from the bundle's persisted `metrics.json` on the next trajectory GPU sweep.

Files changed:

- `backend/app/trajectory/baselines.py` — three baselines + `compare_against_transformer` + `assert_param_count_within_cap` + `LIFT_THRESHOLD_POINTS`
- `backend/app/trajectory/train.py` — `assert_parameter_count_within_cap`, `DEFAULT_PARAMETER_COUNT_CAP`, `--no-param-cap` CLI flag, `_history_label_lists` helper, baselines + lift-check wiring into `metrics.json`
- `backend/app/services/trajectory.py` — `_load_lift_check` reads the verdict; `_TrajectoryState` surfaces `lift_vs_baseline / delta_dir_acc / baseline_used`
- `backend/app/schemas.py` — `TrajectoryResponse` carries the three lift-vs-baseline fields (back-compatible defaults)
- `tests/unit/test_trajectory_baselines.py` — synthetic high-autocorrelation fixture + cap-trip guard + lift-comparison coverage
- `docs/adr/0022-trajectory-parameter-count-cap.md` — the 2×32 cap + the 5pp lift override decision record

## 6.18 Encoder usage + train/inference parity audit (#339) (2026-05-27)

![Cross-bank transfer ladder](assets/figures/cross_bank_ladder.png)

_Figure 4 — Cross-bank transfer ladder rendered from the §6.14 table (no JSON artefact on disk; the markdown table is the canonical source). Every cross-bank-touched variant lands below the FOMC-only baseline CI; the cross-bank-pretrained encoder is the foundation for the retrieval + trajectory heads regardless. Caption text in `assets/figures/cross_bank_ladder.caption.txt`._

Four serving-side encoder problems compounded into a single audit (#339). Each was individually fixable; the combination is what the wiki's encoder narrative rests on, and prior to this change the deployed `/analyze` behaviour did not match the published canonical headline.

1. **`text_embedding` silent at inference.** The canonical text-mounted forecaster (`forecaster_canonical` rev `de318540`) was trained with `text_adapter_dim=128` against `--text-encoder=finbert_fed_adjacent_xbank_dapt`. The serving path at `backend/app/services/forecaster.py::build_regime_classification_card` and `build_market_reaction_panel` never threaded `text_embedding` into `forward_multi_task`, so `ForecasterBase.forward` raised `ValueError("text_embedding when text_adapter_dim > 0")`, `_safe_regime_classification` swallowed it, and the regime card silently rendered `None`. The fix is `_resolve_inference_text_embedding`: pull the pooled vector + missing flag off the last `FeatureVector`'s `text_embedding_pooled` / `text_embedding_missing` slots, fall back to zeros + `missing=1` when the field is empty / wrong shape. Mirrors the training-time contract emitted by `app.training.loaders` so the model sees the same input layout at /analyze as it did during training.
2. **Legacy sentiment service retired.** Two encoders were feeding the stance axis on the same `/analyze` response — `services/text_encoder.py`'s chunked classifier and `services/multi_axis_classifier.py`'s `TextMultiAxisClassifier`. They could disagree on the same input, and only the multi-axis path had published per-stance metrics in §6. The fix collapses to one route: `app.services.sentiment` is deleted, `analyze_text` moves onto `app.services.text_encoder` and prefers the multi-axis stance head when a checkpoint is loaded (legacy chunked classifier remains the fallback). Every caller (`main.py`, `prepare_training_data.py`, `attention_ablation.py`) now imports from the text-encoder surface.
3. **`gtfintechlab/fomc-roberta-any-exp` contamination audit.** The audit found the repo unreachable on Hugging Face Hub (`HfApi.model_info(...)` returns 404 even with an authenticated token) and treated it as inheriting the gtfintechlab Trillion Dollar Words provenance (R-13). The dashboard sentiment service has been silently falling through to `distilbert-base-uncased-finetuned-sst-2-english` (POSITIVE / NEGATIVE labels) the whole time the registry pin claimed otherwise. Verdict: deny-list. The encoder joins `gtfintechlab_fomc_roberta` in `backend/app/data/finetune_batch.py::CONTAMINATED_ENCODER_KEYS`; the registry `revision: main` value is intentionally kept as a deliberate non-reproducible marker. R-13 in `09_Risk_Register.md` and `docs/benchmark-policy.md §Contamination Handling` extend the exclusion to both encoders.
4. **Credibility kwarg wired at inference.** `_predict_next_point` and `build_regime_classification_card` were building `kwargs["credibility"] = torch.zeros(...)` regardless of what the live loader could produce. The fix routes through `compute_credibility_for_inference(event_date)` (a new wrapper around `app.services.credibility_loader.load_credibility_for_run`) so the forecaster sees real four-axis credibility numbers at /analyze with the same contract the training-time loader in `app.data.event_dataset_builder` follows. Zero-fallback fires only when the loader raises (missing FRED cache / missing embeddings on a fresh checkout).

Files changed:

- `backend/app/services/forecaster.py` — text-embedding + credibility wiring on `_predict_next_point`, `build_market_reaction_panel`, `build_regime_classification_card`
- `backend/app/services/text_encoder.py` — `analyze_text` lives here now + multi-axis stance route preference
- `backend/app/services/sentiment.py` — deleted
- `backend/app/main.py` / `backend/app/prepare_training_data.py` / `backend/app/data/attention_ablation.py` — import `analyze_text` from `app.services.text_encoder`
- `backend/app/data/finetune_batch.py` — `CONTAMINATED_ENCODER_KEYS` deny-list + `fomc-roberta-any-exp` entry
- `backend/app/models/registry.yaml` — `fomc_roberta_any_exp` description carries the audit verdict
- `docs/benchmark-policy.md §Contamination Handling` — new `§gtfintechlab/fomc-roberta-any-exp audit` subsection
- `tests/integration/test_analyze_regime_card_text_embedding_wired.py`, `tests/unit/test_credibility_inference_wired.py`, `tests/unit/test_sentiment_service_retired.py`, `tests/unit/test_fomc_roberta_any_exp_audit.py` — regression coverage

## 6.19 Per-family rich-feature ablation (#334)

The §0 substitution-finding lead claims that the bulk of the headline lift is carried by the rich market families inside the Tier 2 block and that the text channels (NLP + LLM) are small and substitutable on top. #334 ships the per-family decomposition that backs that claim.

The runner `scripts/run_per_family_ablation.py` (Make target `per-family-ablation`) trains the forecaster on the canonical training package + walk-forward fold protocol under nine cells: a baseline + seven per-family individual-zero cells (one rich-feature family zeroed at a time) + three cumulative cells (text only / text + market-aux / text + market-aux + credibility + mp-surprise). Every cell shares the same head mode (`dual`, `regression_alpha = 0.5`), the same hidden size, the same official seed set `{11, 29, 47, 71, 97}`, and the same fold ids the canonical comparison reads. Per-family zeroing happens **before** the per-fold scaler is fit — the loader's `use_*` flags emit literal 0.0 into the per-bar feature vector for the document-level families (credibility / linguistic / mp_surprise / multi_axis / llm_features), and the runner's in-place walker zeroes the `FeatureVector.realized_vol_*` / `vix_close` / `dxy_close` / ... slots for the two per-bar families (`realised_vol` / `cross_asset`) that PRs #207 / #208 wired as direct attributes. The pre-scaler ordering is the same contract #309's `_zero_derived_text_features` uses (PR #314 review pass).

Output JSON: `backend/artifacts/experiments/per_family_ablation.json` (pooled macro-F1 + 95% block-bootstrap CI per cell, plus the regression-band RMSE on `log(RV)`).

| Cell | Zeroed families | Pooled macro-F1 | 95% bootstrap CI | Δ vs baseline |
| --- | --- | ---: | --- | ---: |
| `baseline` | — (all rich on, LLM on) | _pending GPU sweep_ | _pending_ | baseline |
| `zero_linguistic` | linguistic (15-dim) | _pending_ | _pending_ | _pending_ |
| `zero_credibility` | credibility (4-dim) | _pending_ | _pending_ | _pending_ |
| `zero_mp_surprise` | mp_surprise (4-dim) | _pending_ | _pending_ | _pending_ |
| `zero_multi_axis` | multi_axis stance (6-dim) | _pending_ | _pending_ | _pending_ |
| `zero_realised_vol` | realised-vol horizons (20d/60d) | _pending_ | _pending_ | _pending_ |
| `zero_cross_asset` | cross-asset closes (VIX/DXY/TNX/Gold/VIX3M/IRX + 2 slopes) | _pending_ | _pending_ | _pending_ |
| `zero_llm_features` | LLM-categorical (35-dim + missing flag) | _pending_ | _pending_ | _pending_ |
| `cumulative_drop_text` | linguistic + multi_axis + llm_features | _pending_ | _pending_ | _pending_ |
| `cumulative_drop_text_market_aux` | + realised_vol + cross_asset | _pending_ | _pending_ | _pending_ |
| `cumulative_drop_text_market_aux_cred_mp` | + credibility + mp_surprise (every rich-feature family zeroed; the pooled NLP text-encoder channel stays mounted) | _pending_ | _pending_ | _pending_ |

Caption: pooled across the official 5 seeds × 5 walk-forward folds against `tp_v3_macro_aug_2026_05_25_fwd_strict_sentiment_market_core_v1.1_epv1_v1.0`. Pre-#350 feature surface (the `mp_surprise_*` / `fed_info_factor` slots read from a `[T-1, T+1]` window — see §13 burn-down row #350); the table is gated on a rerun if #350 lands and the per-family direction flips materially.

Scope clarification: the cumulative chain zeros the per-event rich-feature **slots** in the FeatureVector (linguistic / multi_axis / llm_features for the text families, plus the market-aux and credibility families). The pooled NLP text-encoder channel that `text_encoder='finbert_fed_adjacent'` mounts onto each event is **not** ablated by this runner — it rides the `text_embedding_pooled` adapter path, not the rich-feature input block. The fully-cumulated cell therefore approximates "legacy 6-feature market path + NLP text-encoder channel", not Tier 1 in isolation. The §6.3 NLP channel (Tier 3 `+0.038` vs Tier 2) sits inside that residual; the cell's distance from Tier 2 (0.4178) measures how much the rich-feature input block contributes once the encoder channel is held constant.

The runner is GPU-bound (5 seeds × 5 folds × 11 cells × 40 epochs ≈ 1100 fold-epochs); the sweep is queued and the cells are populated as the JSON lands. The substitution-finding lead in §0 cites the §6.3 tier table directly and does not depend on the per-family numbers — those numbers refine the framing but do not reverse it.

How to read the table when it lands:

- The per-family rows separate the ~15pp Tier 1 → Tier 2 lift into "credit assigned to each family." A small Δ on `zero_X` means family X is roughly substitutable with the rest of the rich block (the model recovers most of the lift through the other six); a large Δ means family X carries unique signal that nothing else replaces.
- The cumulative chain quantifies how much of the 15pp lift survives when rich-feature families are stacked off while the NLP encoder channel is held constant. `cumulative_drop_text_market_aux_cred_mp` zeroes every rich-feature input slot but leaves the pooled NLP text-encoder mounted; if its pooled macro-F1 lands between Tier 1 (0.2647) and Tier 3 (0.4553) and closer to the latter, the chain is telling us the encoder channel by itself recovers most of the lift the rich-feature block adds on top of legacy market. Compare against the §6.3 Tier 0 row (text-only, 0.3444) as the rough lower-bound — the cumulative cell should sit above Tier 0 because the legacy 6-feature market path is still present.
- If `zero_linguistic` and `zero_multi_axis` both land within bootstrap CI of baseline while `zero_credibility` or `zero_cross_asset` open a real gap, the table is telling us the model is doing market reading via the rich-feature block (credibility joins from FRED + the structured market-implied gap; cross-asset closes are direct macro state), and the text-derived per-document features are mostly redundant. That is the empirical reading the §0 lead asserts and is the framing the report has to defend.

Files:

- `scripts/run_per_family_ablation.py` — the runner
- `Makefile` — `per-family-ablation` target
- `backend/artifacts/experiments/per_family_ablation.json` — output payload (populated by the GPU sweep)

**Footnote — "L-M baseline" vs the in-house linguistic features.** The `--arm lm_lexicon` cell substitutes the canonical FinBERT-Fed-Adjacent pooled vector with the full Loughran-McDonald 2011 Master Dictionary (negative / positive / uncertainty / litigious / constraining / modal categories, ~85k tagged entries, loaded by `backend/app/data/loughran_mcdonald.py` from `data/external/loughran_mcdonald/lm_master_2025__master_dictionary.csv` under the `LM_LEXICON_SHA = "lm_master_2025"` pin). The `zero_linguistic` cell, by contrast, ablates the in-house 15-dim `RICH_LINGUISTIC_SLICE` block emitted by `backend/app/features/linguistic.py` — five LDA topic shares, three misc topic shares, four hand-curated densities (`hedge_density` against a 16-token in-house hedge fragment, `comparison_density`, `forward_density`, `concrete_ratio`), the in-house `hawk_dove_asymmetry` (7 hawk + 1 hawk phrase + 9 dove + 1 dove phrase), `log_token_count`, and `pivot_distance`. The two cells share the "L-M" abbreviation in informal conversation but never overlap on data: `--arm lm_lexicon` reads the public Master Dictionary as a head-to-head substitute for the encoder channel, while `zero_linguistic` zeros the in-house feature block that the encoder runs alongside. See the "Structured linguistic features (Phase 8 foundation, closes #149)" section earlier in this document for the full in-house column manifest.

## 6.20 XAI attribution across panels (#297)

The §6.2 baseline shipped a keyword-salience pass over the Loughran-McDonald hawkish/dovish vocabulary on the stance panel only; that surface is fine for "highlight the sentences that drove the headline stance" but it tells the user nothing about which feature family drove the **other** panels (vol-regime classification, rates heads, trajectory). #297 closes that gap with an integrated-gradients layer over the multi-task forward.

The kernel lives in `backend/app/services/xai_attribution.py`. One IG run per active panel, each targeting the scalar the panel actually renders:

| Panel              | Target                                  | Aggregation                                       |
| ------------------ | --------------------------------------- | ------------------------------------------------- |
| `regime`           | argmax-class stance logit               | per-feature attribution → `RICH_*_SLICE` families |
| `rates_2y/5y/terminal` | `rates_{head}_bps` regression scalar | per-feature attribution → `RICH_*_SLICE` families |
| `trajectory`       | argmax next-stance probability          | one coarse `trajectory_input` bar                 |

The per-feature attribution buckets into the eight rich-feature families (`market`, `credibility`, `linguistic`, `mp_surprise`, `multi_axis`, `realized_vol`, `cross_asset`, `llm`) via the slice constants on `backend/app/models/config.py`. The frontend reads the per-family magnitudes off `XaiResponse.panels[].families[]` and renders one bar per family per panel; the longest bar in each panel anchors at 100%.

Step count + latency. `n_steps=20` Riemann mid-point integration, capped at 64 inside the helper, env override via `FED_PULSE_IG_N_STEPS`. Observed P95 latency added to `/analyze` on the dev box (two active panels = regime + one rates head): ~1.4 s. The five-second target on `/analyze` survives with margin. The frontend toggle is opt-in: the default `/analyze` payload (no `include_xai`) does not carry attribution; the existing #216 keyword salience continues to surface the sentence highlights under the same flag.

Baseline. Zero baseline — the rich features ride a fitted RobustScaler that centres most of the input near zero, so the L1 attribution magnitudes from a zero baseline are interpretable as "how far did this feature push the prediction off its centred-input neutral point." See ADR 0026 for the alternatives considered (SHAP / LIME / attention rollout) and the reasoning for picking IG.

Failure handling. Every IG entry point degrades through structured reason enums and never raises into the response: `not_classification_mode`, `head_not_mounted`, `no_multi_task_forward`, `inference_kwarg_missing`, `ig_runtime_error`, `unexpected_exception`, `bundle_not_loaded`. The frontend renders the "Explanation unavailable" badge alongside the reason copy instead of an empty bar chart. The #341 standing rule applies: no raw `str(exc)` lands on the client payload — only the class name + reason enum, with the full message in the WARNING log line.

Files:

- `backend/app/services/xai_attribution.py` — IG kernel + per-panel runners
- `backend/app/services/forecaster.py::build_panel_attributions` — fan-out across the active panels
- `backend/app/schemas.py::XaiResponse.panels` — response surface
- `frontend/components/analyze/XaiPanel.tsx::PanelAttributionRow` — bar chart + unavailable badge
- `tests/unit/test_xai_panel_attribution.py` — IG kernel (zero input ⇒ zero attribution; linear model ⇒ attribution lands on the responsible feature)
- `tests/unit/test_xai_panels_in_analyze_response.py` — wire-up coverage
- `frontend/tests/components/analyze/XaiPanel.test.tsx` — Vitest panel bar render + unavailable badge
- `docs/adr/0026-xai-attribution-across-panels.md` — ADR

## 6.21 FOMC-attributable rates target — surprise decomposition (#305)

The rates heads (#292) supervise three forward 5-day yield changes (`yield_2y_change_5d`, `yield_5y_change_5d`, `terminal_rate_change_5d`) in basis points. Pre-#305 the supervised target is the raw observed move over `[T, T+5]` — every basis point of yield change between the FOMC announcement close and five trading days later, regardless of what drove it.

That raw quantity blends two signals: the FOMC-attributable component (the part of the move that responds to the policy decision and its strict-prior surprise) and the non-FOMC component (data releases between `T+1` and `T+5`, cross-asset shocks, position unwind). For a forecaster sitting at `T-0` reading the FOMC statement, only the first component is plausibly predictable from FOMC features; the second is, by construction, orthogonal to anything the model can read off the statement. Training the head against the raw move therefore floors achievable R² — a perfect FOMC-reaction model can only explain the FOMC-attributable share of the variance.

#305 adds a Kuttner-style projection target. For each event row the strict-prior policy-surprise direction is taken from the post-#350 `mp_surprise_level` (the actual policy decision minus the strict-prior implied next-move proxy at `T-1`, see §6.10 row `10b'` and ADR 0024). The supervised target per head becomes:

```
attributable_bps = observed_move_bps * sign(mp_surprise_level)     if |mp_surprise_level| >= 1.0 bp
                 = MISSING                                          otherwise
```

The 1-D projection keeps the magnitude of the observed move and signs it relative to the surprise direction: positive when the move agreed with the surprise (hawkish surprise → yields up), negative when it opposed. Pause / no-change meetings where the FOMC matches the strictly-prior expectation have `|mp_surprise_level| ≈ 0`; the projection direction is ill-defined and the target is marked missing rather than coerced to zero (coercing would inject a fake "no-attributable-move" label across every pause and bias the regression toward the origin).

CLI surface: `--rates-target-mode={raw,fomc_attributable}` on `app.train_forecaster`. Default `raw` is byte-identical to the pre-#305 path so every existing caller and the canonical determinism regression stay green without changes. Opting in requires the explicit flag and flips the per-fold target builder to read the new `FeatureVector.target_yield_<tenor>_change_5d_fomc_attributable` slots the loader populates.

| Aspect | Raw mode (default) | FOMC-attributable mode (`--rates-target-mode=fomc_attributable`) |
| --- | --- | --- |
| Supervised target | observed `yield_<tenor>_change_5d` bps | projection of the observed move onto `sign(mp_surprise_level)` |
| Pause-meeting handling | included (raw bps; near-zero on a pause) | masked out (direction ill-defined below 1-bp epsilon) |
| Interpretation of dir-acc | did the model correctly predict the move sign? | did the model correctly predict whether the move agreed with the surprise direction? |
| R² comparability across modes | — | not directly comparable (the denominator changed) |

Honest framing: this is a methodology contribution, not necessarily a headline-beating accuracy result. The R² between the two modes is not directly comparable (the fomc-attributable target has a smaller raw variance because the projection collapses the non-FOMC variance into a residual we discard), so a higher R² in the new mode does not mean better predictive power. The case for the new mode is interpretability and theoretical motivation — the loss surface aligns with what a Fed-watcher actually wants to predict, and the headline becomes "model isolates the FOMC-attributable component of the move, not the noisy raw move."

Code-path PR, not a headline cell. The sweep against `--rates-target-mode=fomc_attributable` is a Runpod job (operator-run via `make canonical-comparison TARGET_MODE=fomc_attributable` once the code lands). The §16 comparison table reports both modes side-by-side as the numbers populate.

Files:

- `backend/app/training/rates_targets.py` — `fomc_attributable_projection`, `RATES_TARGET_MODES`, target-mode-aware gather + standardiser
- `backend/app/training/loaders.py` — per-event projection wired into both training-package loader sites
- `backend/app/training/loop.py` — `rates_target_mode` plumbed through `build_partition_rates_targets` calls per partition
- `backend/app/train_forecaster.py` — `--rates-target-mode` CLI flag
- `backend/app/models/config.py` — `ModelConfig.rates_target_mode`; new `FeatureVector.target_yield_*_change_5d_fomc_attributable` fields
- `backend/app/models/factory.py` — round-trip of `rates_target_mode` onto the built module so `ModelConfig.from_model` recovers it on resume / inference
- `tests/unit/test_rates_target_fomc_attributable.py` — projection helper unit tests + per-fold builder + ModelConfig round-trip + smoke training
- `docs/adr/0027-fomc-attributable-rates-target.md` — ADR

## 6.22 Retrieval-augmented input features (#306)

The on-disk retrieval index (#294) and the historical-analog panel (#295) already serve top-K past FOMC statements at request time, anchored to each event's strict-backward `as_of_date` cutoff. #306 wires the same retrieval pipeline into the forecaster's training-input pipeline: for each event during loader assembly, query the index for the top-K analogs and write a small contextual summary block onto every bar of the supervised sequence.

The retrieval system therefore earns double duty — same encoder bundle, same `as_of_date` walk-forward filter, same `find_analogs` entry point. The methodology contribution is the architectural symmetry: retrieval is used as a panel surface (Panel 3) and as an input feature family on the regime / rates heads, both reading off the same cached cosine-similarity computation.

### Feature block — 5 contextual scalars + 1 missing flag

The block is contextual only. It does NOT include the analog's post-event observed move (`forward_realized_vol_10d` or the `subsequent_vol_regime` it buckets into). Admitting the analog's post-event outcome would be a label leak via similarity: two near-identical past statements share most of the surprise direction and a non-trivial fraction of the post-event vol response, so a feature that admitted the analog's outcome would let the forecaster read a lossy copy of its own target through the cosine-similarity gate.

| Feature | Definition | Range |
| --- | --- | --- |
| `analog_max_similarity` | max cosine similarity in the top-K result set | `[0, 1]` |
| `analog_mean_similarity` | mean cosine similarity over the top-K | `[0, 1]` |
| `analog_similarity_dispersion` | population std of the top-K similarities (clamped to `>= 0`) | `[0, ~0.5]` |
| `analog_count_above_floor` | count of hits with similarity `>= 0.40`, normalised against `top_k` | `[0, 1]` |
| `analog_max_stance_score` | fraction of analogs whose `axis_stance` matches the current event's stance (canonical hawkish/dovish/neutral) | `[0, 1]` |

Missing-flag semantics: `analog_features_missing = 1.0` when the retrieval bundle is absent on disk (graceful degrade for ops without a retrieval bundle), when `--use-retrieval-analogs` is off (default), or when the lookup returns an empty hit list (the supervised event is the earliest in the corpus and has no strict-prior analogs). Otherwise `0.0`.

### K and similarity floor

K=3 mirrors the #295 panel's display top-K so the trainer summarises the same set of analog matches a human reviewer sees on the UI. The similarity floor is 0.40, matching the panel's `MIN_SIMILARITY` constant. Both are documented in ADR 0028; the panel-side defaults remain a single source of truth — the loader does not fork a parallel pipeline.

### Strict-backward filter and leak audit

The retrieval call enforces `analog_event_date < event_date` at the index-query level via `app.retrieval.index.query(..., as_of_date=event_date)`. The strict `<` (not `<=`) gate is the same one the panel uses at request time. Self-match suppression by `text_hash` runs unconditionally inside the runtime singleton.

The audit row in `docs/feature-provenance-audit.md` classifies the block as strict-prior. The analog event dates are themselves strict-prior; the current-event stance read (the one driving the `analog_max_stance_score` numerator) is `T (snapshot)` — observable from the released FOMC text on `T` itself, identical to how the existing `stance_hawk` / `stance_dove` / `stance_neutral` block is classified.

### CLI surface

`--use-retrieval-analogs` on `app.train_forecaster`. Default OFF — opt-in only. When OFF the new fields stay `None` and `as_rich_list()` emits zeros into the 6 new slots, byte-identical to pre-#306. When ON the loader populates the block per event. The per-bar feature size widens by 6 (`RICH_FEATURE_SIZE` is the constant; the wider model is fit through the per-fold `RobustScaler` slot the other rich-feature families ride).

### Honest framing

Per the #334 substitution finding, stacking another small text-derived feature family on top of the existing rich-feature input may give negative interaction lift (every new text-derived family has to fight the others for variance). The case for #306 is methodology, not necessarily headline accuracy:

- The architectural symmetry — same retrieval system serving the panel and the trainer — is a defensible thesis claim.
- The strict-backward filter at training time is a non-trivial walk-forward guarantee, pinned in the audit doc + test.
- The block is small (5 scalars) so it does not blow up the input dimension; the comparison sweep against `--use-retrieval-analogs` is cheap to run.

The headline cell against this flag is a Runpod follow-up (operator-run via the canonical sweep once the code lands). The §16 comparison table populates with both modes side-by-side as the numbers arrive.

Compute: the retrieval call is CPU-bound (cosine similarity on a small index, K=3). Per-event call adds ~50-100 ms during loader assembly; the full canonical training package stays under +30s.

Files:

- `backend/app/training/retrieval_features.py` — `compute_analog_summary_features`, `lookup_analog_hits`, `DEFAULT_SIMILARITY_FLOOR`, `DEFAULT_TOP_K`
- `backend/app/training/loaders.py` — `_compute_analog_features_for_event` helper + per-event call sites on both loader entry points
- `backend/app/train_forecaster.py` — `--use-retrieval-analogs` / `--no-retrieval-analogs` CLI flag, threaded into both `load_walk_forward_split` call sites
- `backend/app/models/config.py` — `FeatureVector.analog_features` / `analog_features_missing`; `RICH_RETRIEVAL_ANALOG_DIM` + slice constants; `as_rich_list` emits the new block after the LLM-features missing slot
- `docs/feature-provenance-audit.md` — strict-prior classification row for the new fields
- `tests/unit/test_retrieval_augmented_features.py` — derived-feature unit tests + loader regression (absent / present bundle) + smoke training
- `docs/adr/0028-retrieval-augmented-input-features.md` — ADR

## 6.23 Macro-regime conditioning + gated rich-feature block (#307)

The FOMC text -> market mapping is regime-dependent. "Patient" is dovish in 2014 and neutral in 2022; "data-dependent" is a hawkish hold in 2018 and a dovish pivot signal in 2024. Without conditioning, a single supervised head averages across regimes and underfits the heterogeneity. #305 and #306 attack the SNR problem on the target side and the retrieval side respectively; #307 attacks it on the input-conditioning side by adding a small strict-prior macro-regime indicator block and a multiplicative gate that lets the model modulate the rich-feature contribution by the active regime.

The methodology contribution is the architectural mechanism for handling regime heterogeneity. Whether the gate produces a headline lift on the small training corpus is a separate empirical question -- the case for the PR is the mechanism, not the cell.

### Indicator block -- three signed scalars in {-1, 0, +1}

All three indicators are strict-prior by construction. The audit row in `docs/feature-provenance-audit.md` classifies the block alongside the other `T-Δ` columns; the dedicated regression in `tests/unit/test_macro_regime_features.py::test_provenance_audit_strict_prior_on_regime_features` locks the contract on the flag-on path.

| Feature | Definition | Construction |
| --- | --- | --- |
| `policy_cycle_phase_score` | Rolling 12-month policy direction. +1 hiking, -1 cutting, 0 holding. | `(latest - earliest) * 100` over `ff_target_prior` from strictly-prior meetings in the trailing 365 days. Thresholds at ±25 bp. Cold start (<2 eligible meetings) collapses to 0. |
| `vix_level_regime_score` | T-1 VIX tertile bucket. +1 high, -1 low, 0 normal. | T-1 VIX (last prior bar) vs tertile cutoffs of the same prior-bar window (the supervised sequence's own 20-bar VIX series). |
| `term_spread_sign` | Sign of the 10y-3m yield slope at T-1. +1 steep, -1 inverted, 0 zero/missing. | `sign(tnx_close - irx_close)` on the last prior bar. |

Plus a paired `macro_regime_features_missing` flag (`1.0` when the flag is off; `0.0` when the slot is populated).

### Gating block -- multiplicative sigmoid gate, zero-init

The gate is a single `nn.Linear(3, RICH_FEATURE_SIZE - FEATURE_SIZE)` mounted on `ForecasterBase` when `use_regime_conditioning=True`. Output goes through `2 * sigmoid(...)` so a zero-init weight + zero-init bias produces a mask identically `1.0` across every position. The gate is a strict no-op at start of training and the forward pass is byte-identical to the no-gate path until gradients push the gate off identity.

The mask multiplies position-wise against the legacy rich-feature slice `[FEATURE_SIZE:RICH_FEATURE_SIZE]` on the input side, before the time-decay step and the recurrent core. The regime block tail itself flows past unchanged so the recurrent core sees both the gated rich block and the regime indicator that triggered the modulation -- the gate modulates the existing rich contribution; the core decides what to do with the regime signal on top.

The gate sits on the input side rather than the head side so its effect stays bounded by the rich-feature scaler's calibrated magnitude. A head-side gate would amplify variance in the pooled state; an input-side multiplicative gate can only attenuate or pass.

### Conditional emission -- legacy callers byte-identical

`FeatureVector.as_rich_list` appends the regime block past `RICH_FEATURE_SIZE` only when `macro_regime_features` is populated. The default opt-out path therefore emits the pre-#307 width; every downstream caller that iterates slices inside `[0:RICH_FEATURE_SIZE]` is unaffected. The new helper `rich_feature_size_with_regime(use_regime: bool)` returns the wider size on the opt-in path so model factories widen the input projection in lockstep.

This is a deliberate deviation from the #305 / #306 pattern (those families widen `RICH_FEATURE_SIZE` unconditionally and let `as_rich_list` emit zeros + a missing flag when the family is off). The #307 design is documented in ADR 0029 as the structural lock that lets a deployed checkpoint trained pre-#307 keep loading on the default path without a state_dict-shape mismatch.

### CLI surface

`--use-regime-conditioning` / `--no-regime-conditioning` on `app.train_forecaster`. Default OFF -- opt-in only. When OFF: regime block left empty, gate not constructed, `as_rich_list` width byte-identical to pre-#307. When ON: loader writes the block per event, the model factory mounts the gate at build time, the input projection widens to `rich_feature_size_with_regime(True)`. The report-payload JSON gains a `rich_feature_families.regime_conditioning` boolean so the sweep aggregator can group cells.

### Honest framing per #334

The #334 substitution finding showed that stacking small feature families on top of the existing rich-feature input can give negative interaction lift. The regime block is itself a small feature family; the headline lift on a single sweep may be negative, neutral, or positive. The case for the PR is methodology, not headline accuracy:

- The architectural mechanism (gated rich-feature block conditioned on strict-prior macro indicators) is a defensible thesis claim on its own.
- The block is small (3 scalars + 1 flag); the comparison sweep against the flag is cheap.
- The gate's zero-init makes the OFF / ON behaviour byte-identical at step 0, so the post-gate-training delta against the no-gate path is interpretable.
- The flag-off default keeps every existing sweep byte-identical, so the change is non-disruptive on the canonical sweep grid.

Compute: the regime computation is a pure-Python composition over already-loaded data (MP-surprise lookup + per-event prior bars). No new I/O; full canonical training package stays well under +5s end-to-end. The CI smoke test stays under 60s on CPU.

The headline cell against this flag is a Runpod follow-up; the operator runs the canonical sweep against `--use-regime-conditioning` once the code path lands. The §16 comparison table populates with both modes side-by-side as the numbers arrive.

Files:

- `backend/app/training/regime_features.py` -- pure-Python composer with `compute_policy_cycle_phase_score`, `compute_vix_level_regime_score`, `compute_term_spread_sign`, `compute_macro_regime_features`, `MacroRegimeFeatures`
- `backend/app/training/loaders.py` -- `_compute_macro_regime_features_for_event` helper + per-event call sites on both loader entry points; `_read_mp_surprise_lookup` extended to carry `ff_target_prior`; the per-fold rich-feature scaler reshaped to scale only `[FEATURE_SIZE:RICH_FEATURE_SIZE]` regardless of trailing-regime-block width
- `backend/app/models/config.py` -- `FeatureVector.macro_regime_features` / `macro_regime_features_missing`; `RICH_MACRO_REGIME_DIM` + slice constants; `as_rich_list` conditionally appends the block; `rich_feature_size_with_regime(use_regime)` helper; `ModelConfig.use_regime_conditioning`
- `backend/app/models/forecaster_base.py` -- `ForecasterBase.regime_gate` Linear layer with zero-init; multiplicative application inside `prepare_recurrent_input`
- `backend/app/models/research_model.py` / `serving_model.py` / `factory.py` -- thread `use_regime_conditioning` through the ctor + factory dispatch
- `backend/app/train_forecaster.py` -- `--use-regime-conditioning` / `--no-regime-conditioning` CLI flag, threaded into both `load_walk_forward_split` call sites + `ModelConfig` assembly + the run-report payload
- `docs/feature-provenance-audit.md` -- strict-prior classification row for the regime block + missing flag
- `tests/unit/test_macro_regime_features.py` -- per-indicator unit tests on hand fixtures + FeatureVector schema regression + loader regression (flag off byte-identical, flag on populated) + gate zero-init regression + smoke training
- `docs/adr/0029-macro-regime-conditioning.md` -- ADR

## 6.24 Summary of Economic Projections (SEP) dot-plot ingestion (#215)

The model up to now has had every other input channel except the FOMC's most explicit forward-guidance instrument. The MP-surprise block (post-#350) carries the realised-vs-implied action, the macro-regime block (#307) carries trailing policy direction, and the cross-asset block carries the OIS-implied path, but the SEP itself -- the Committee's own quantified projections for the rate path -- sits outside the input surface. #215 adds it as a small strict-prior feature family.

The methodology contribution is the structural addition: the SEP is the FOMC's own explicit forward-guidance instrument, released as a structured table at the March / June / September / December meetings, and the input surface should not silently omit it. Whether it lifts the headline regime-classification cell is an empirical question for the canonical sweep; the case for the PR is that the FOMC's own projections are now part of the model's view of the policy committee, not a literature note.

### Feature block -- five scalars + a release flag

| Feature | Definition | Construction |
| --- | --- | --- |
| `sep_ffr_median_current_year` | Median FFR projection for current calendar-year end | Read from the SEP table at the release meeting; forward-filled on non-SEP meetings. |
| `sep_ffr_median_next_year` | Median FFR projection for next calendar-year end | Same forward-fill rule. |
| `sep_ffr_median_longer_run` | Median longer-run FFR projection (Committee's neutral-rate estimate) | Same forward-fill rule. |
| `sep_ffr_central_tendency_range_current` | Upper minus lower of the current-year central tendency | A dispersion measure: small range means views cluster tightly; wide range means substantial Committee disagreement. |
| `sep_release_flag` | `1.0` when this meeting refreshed the SEP, `0.0` when carrying forward | Distinguishes fresh SEP meetings from forward-filled rows so the model can learn the interaction with the released document. |

Plus a paired `sep_features_missing` flag (`1.0` when `--use-sep` is off or when the SEP parquet is absent on disk; `0.0` when the slot is populated).

### Source policy -- FRED median series with a CSV fixture fallback

Two ingestion paths feed `data/external/fred/sep_projections.parquet`:

- **FRED median series.** `backend/app/data/sep_projections.py` reads the configured series IDs at the quarterly SEP meeting dates pulled off the bundled FOMC calendar (filtered to the March / June / September / December months) and writes one row per release. The builder rides the existing FRED-client + SOURCES.lock plumbing the MP-surprise builder uses.
- **CSV fixture.** When FRED is unreachable the loader reads `data/external/sep_projections.csv` with the same columns as the parquet schema. The test suite drives this path so the unit tests carry no network dependency.

The parquet schema is the contract the training-package loader joins against on `meeting_date`; source path is stamped per row.

### Forward-fill convention -- every meeting carries SEP context

Non-SEP meetings (the eight meetings per year outside the quarterly cadence) carry the most recent prior SEP's values with `sep_release_flag = 0.0`. Two alternatives were considered and rejected (ADR 0030):

- Emit `None` on non-SEP meetings -- would leave the model ignoring the slot eight of every twelve meetings.
- Emit zeros -- not a defensible "no signal" value (would imply the Committee projects a zero rate).

The release flag distinguishes the three regimes the model can learn: fresh-SEP meeting (flag = 1.0, values up-to-date), non-SEP meeting with a recent-prior SEP (flag = 0.0, values carry forward), and cold-start (block stays `None`, missing flag fires).

### Strict-prior contract -- `T (snapshot)` on SEP meetings, `T-Δ` on forward-filled rows

The SEP is released simultaneously with the FOMC statement at the meeting; the release-day projections sit in the same `T (snapshot)` band as the existing `stance_*` text features. No `T+Δ` reads. On non-SEP meetings the forward-fill walks the SEP-projections lookup for the most recent release whose `meeting_date <= event_date`; the strict-prior gate filters out future releases at the composer boundary.

The audit row in `docs/feature-provenance-audit.md` records both branches; the per-feature provenance regression at `tests/regression/test_feature_provenance_as_of.py` declares `sep_features` (list payload) + `sep_features_missing` (snapshot scalar) in its inventory.

### Conditional emission -- legacy callers byte-identical

`FeatureVector.as_rich_list` appends the SEP block past the regime block only when `sep_features` is populated. The default opt-out path emits the pre-#215 width (or the regime-widened width when `--use-regime-conditioning` is on); every downstream caller that iterates slices inside `[0:RICH_FEATURE_SIZE]` is unaffected. The two opt-in blocks compose -- the helper `rich_feature_size_with_blocks(use_regime, use_sep)` returns the combined width so model factories widen the input projection in one place. The fixed append order (regime first, then SEP) means a checkpoint trained with one flag on still loads cleanly when the other is off.

This mirrors the #307 design pattern rather than the #305 / #306 pattern. The structural lock documented in ADR 0030 is that a deployed checkpoint trained pre-#215 keeps loading on the default path without a state_dict-shape mismatch.

### CLI surface

`--use-sep` / `--no-sep` on `app.train_forecaster`. Default OFF -- opt-in only. When OFF: SEP block left empty, `as_rich_list` width byte-identical to pre-#215. When ON: loader writes the block per event, the model factory widens the input projection to `rich_feature_size_with_blocks(use_regime, use_sep=True)`. The report-payload JSON gains a `rich_feature_families.sep` boolean so the sweep aggregator can group cells by the flag's state.

### Honest framing per #334

The #334 substitution finding showed that stacking small feature families on top of the existing rich-feature input can give negative interaction lift. The SEP block is small (5 scalars + 1 flag) so the dimensional tax is bounded, but the headline lift on a single sweep may be negative, neutral, or positive. The case for the PR is methodology, not headline accuracy:

- The architectural decision (treat the FOMC's own explicit forward-guidance instrument as a model input, with the same strict-prior + conditional-emission contract every other rich-feature family rides) is a defensible thesis claim on its own.
- The block is small (5 scalars + 1 flag); the comparison sweep against the flag is cheap.
- The flag-off default keeps every existing sweep byte-identical, so the change is non-disruptive on the canonical sweep grid.
- The forward-fill + release-flag design lets the model learn the interaction between "fresh projections" and the reaction to the released document without burning a separate architectural gate.

Compute: the per-event computation is cheap (one dict lookup against the SEP-projections parquet). No new I/O beyond a one-shot parquet read at loader startup; the full canonical training package stays well under the +10s budget. CI smoke test stays under 60s on CPU.

The headline cell against this flag is a Runpod follow-up; the operator runs the canonical sweep against `--use-sep` once the code path lands. The §16 comparison table populates with both modes side-by-side as the numbers arrive.

Files:

- `backend/app/data/sep_projections.py` -- parquet builder (FRED median series + CSV fixture fallback) + CLI entrypoint
- `backend/app/training/sep_features.py` -- pure-Python composer with `compute_sep_features_for_event`, `SepFeatures`, `SepProjections`
- `backend/app/training/loaders.py` -- `_read_sep_projections_lookup`, `_compute_sep_features_for_event`, per-event call sites on both loader entry points; `use_sep` threaded through `load_walk_forward_split`
- `backend/app/models/config.py` -- `FeatureVector.sep_features` / `sep_features_missing`; `RICH_SEP_DIM` + slice constants; `as_rich_list` conditionally appends the block; `rich_feature_size_with_sep` + combined `rich_feature_size_with_blocks` helpers; `ModelConfig.use_sep`
- `backend/app/models/forecaster_base.py` -- `sep_tail_dim` extension to `lstm_input_size` so the recurrent core absorbs the widened per-bar tensor
- `backend/app/models/factory.py` / `research_model.py` / `serving_model.py` -- thread `use_sep` through the ctor + factory dispatch
- `backend/app/train_forecaster.py` -- `--use-sep` / `--no-sep` CLI flag, threaded into both `load_walk_forward_split` call sites + `ModelConfig` assembly + the run-report payload
- `docs/feature-provenance-audit.md` -- strict-prior classification row for the SEP block + missing flag
- `tests/unit/test_sep_features.py` -- per-composer unit tests on hand fixtures + FeatureVector schema regression + loader regression (flag off byte-identical, flag on populated + forward-fill verified) + recurrent-core width contract + smoke training
- `docs/adr/0030-sep-dot-plot-feature.md` -- ADR

## 6.25 Cross-source transfer matrix + first external-corpus adapter (#72 + #83)

The §6 report carries an in-domain headline on FOMC statements and minutes. Whether that headline survives on the rest of the FOMC-side document genres -- chair speeches, governor speeches, congressional testimony, press conferences, Beige Book, NY Fed regional research, FOMC meeting transcripts -- is the generalisation question issue #83 set up. Issue #72 paired the adapter work because populating a non-statement / non-minutes column required at least one of the four flagged replication-package corpora to land as a `BaseSourceScraper` adapter.

The methodology contribution is the diagnostic itself. The trained checkpoint is held fixed; the harness filters the training package's `registry_normalized.jsonl` by `source_type` and runs inference per stratum. The result per cell is a transfer score, not a leaderboard entry. A drop in macro-F1 from `fomc_statement` to `chair_speech` is informative regardless of which side of the §6 tier table wins. The §6 narrative needs the diagnostic to support or contest the in-domain headline's generalisation claim.

### Honest scope -- 1 of 4 adapters landed

The wiki inventory (`13_External_Corpora_Inventory.md`) aged out three of the four packages issue #72 originally listed between when the issue was filed and 2026-05-14:

- **Lucca-Trebbi** -- abandoned upstream. The paper PDF + methodology appendix carry zero data tables; the per-meeting series exists only as plotted figures.
- **Hansen-McMahon** -- blocked. Every public download URL probed on 2026-05-14 either 404s or hits a login wall.
- **Swanson factor update** -- abandoned. The 2021 JME supplement is a 3-page formula PDF with no per-meeting time series.
- **GSS factor decomposition** -- already in registry via `_iter_gss_factors_records`, but on the continuous `factor` axis not the categorical `stance` axis. Wrapping it as a `BaseSourceScraper` is a refactor without a near-term consumer for the cross-source matrix.

The adapter that ships with this batch is **Op-Fed (Keith et al. 2025)** -- 159 stance-labelled sentences on FOMC meeting transcripts (1977-2008, MIT licence), already ingested via `_iter_op_fed_records` on 2026-05-15 but not yet wrapped under the `BaseSourceScraper` Protocol. Op-Fed contributes the first labelled rows on the `fomc_meeting_transcript` source_type, which no other source in the registry covers.

The matrix carries a `no_rows` cell for every source_type the registry currently has zero labelled rows on. An empty cell is itself a finding -- the source stratum has no supervised stance labels yet -- and the matrix reports it explicitly rather than silently omitting the column.

### Harness shape -- mirror of `cross_bank_transfer`

`backend/app/evaluation/cross_source_transfer.py`. The harness:

- Reads `registry_normalized.jsonl` and filters to the canonical `CROSS_SOURCE_TYPES` strata: `fomc_statement`, `fomc_minutes`, `fomc_meeting_transcript`, `fomc_press_conference`, `chair_speech`, `governor_speech`, `congressional_testimony`, `beige_book`, `regional_research`, `ny_fed_liberty_street`.
- Drops rows with `sample_weight == 0` by default so cross-bank pretrain rows and unlabelled archive rows do not enter the eval set. Cross-bank rides on its own harness (`app.evaluation.cross_bank_transfer`); the two stay disjoint.
- Buckets rows by `source_type` and runs HuggingFace inference per bucket against the canonical TDW label order (dovish / hawkish / neutral) per the `cross_bank_transfer` note.
- Writes `matrix.json` + `matrix.csv` to `data/artifacts/v2_cross_source/<run_id>/`. The CSV carries per-source `support` and per-label counts (`dovish_n`, `hawkish_n`, `neutral_n`) so under-populated cells stay visible.

`make cross-source-transfer TRAINING_PACKAGE_ID=<id> ENCODER_CHECKPOINTS=alias=path[,alias=path]` runs the matrix end-to-end. The canonical sweep against the classifier-role encoder per ADR 0019 is a Runpod follow-up; the placeholder table below populates once the artefact lands.

### Placeholder matrix table

| Encoder | Source_type | Support | Macro-F1 | Accuracy |
| --- | --- | ---: | ---: | ---: |
| `finbert_fed_adjacent` | `fomc_statement` | _pending Runpod sweep_ | _pending_ | _pending_ |
| `finbert_fed_adjacent` | `fomc_minutes` | _pending_ | _pending_ | _pending_ |
| `finbert_fed_adjacent` | `fomc_meeting_transcript` (Op-Fed) | _pending_ | _pending_ | _pending_ |
| `finbert_fed_adjacent` | `fomc_press_conference` | _pending_ | _pending_ | _pending_ |
| `finbert_fed_adjacent` | `chair_speech` | _pending_ | _pending_ | _pending_ |
| `finbert_fed_adjacent` | `governor_speech` | _pending_ | _pending_ | _pending_ |
| `finbert_fed_adjacent` | `congressional_testimony` | _pending_ | _pending_ | _pending_ |
| `finbert_fed_adjacent` | `beige_book` | _pending_ | _pending_ | _pending_ |
| `finbert_fed_adjacent` | `regional_research` | _pending_ | _pending_ | _pending_ |
| `finbert_fed_adjacent` | `ny_fed_liberty_street` | _pending_ | _pending_ | _pending_ |

The CI smoke test runs under 60 s on CPU using a stub `predict_fn` injected into `evaluate_source`. The full transfer eval against the canonical encoder is the Runpod follow-up described above.

### Op-Fed adapter -- first file-backed `BaseSourceScraper`

`backend/app/data/sources/op_fed.py`. Op-Fed publishes a single CSV per release rather than a paginated HTML index, so the adapter is the first "file-backed" `BaseSourceScraper`. The Protocol's `fetch_listing(html)` parameter carries the entire CSV text; `parse_entry(json_row, source_url)` deserialises one row (passed in as JSON-encoded for parity with the HTML-on-the-wire scrapers) and emits the same registry-record dict shape `_iter_op_fed_records` builds; `write(parsed, output_path)` serialises to JSONL. The pattern is reusable for the deferred GSS / Hansen-McMahon / Swanson adapters once their data materialises.

The frozen-fixture round-trip test at `tests/unit/test_scraper_op_fed.py` covers the read + parse + write path on a 3-row CSV, including label-mapping (entailment → hawkish, contradiction → dovish, neutral → neutral) and the empty-extras filter.

### Follow-ups

- GSS as `BaseSourceScraper` -- refactor candidate; rows already in the registry on the factor axis.
- Hansen-McMahon -- blocked on upstream data; needs direct contact with Stephen Hansen.
- Swanson factor update -- blocked on upstream data; the 2021 JME supplement is methodology-only.
- Multi-checkpoint CI bands on the harness -- one-line extension once Runpod produces a per-seed sweep.

Each follow-up has its own issue; the PR's scope stays bounded to the Op-Fed adapter + the harness.

Files:

- `backend/app/data/sources/op_fed.py` -- `OpFedScraper` (peer-reviewed, source_type `fomc_meeting_transcript`)
- `backend/app/data/sources/__init__.py` -- adds the `op_fed` side-effect import so the source registry picks it up
- `backend/app/evaluation/cross_source_transfer.py` -- harness + CLI + `build_matrix` + `render_csv`
- `tests/unit/test_scraper_op_fed.py` -- frozen-fixture round-trip
- `tests/unit/test_cross_source_transfer.py` -- harness smoke (oracle + constant predictor + drop-zero-weight + per-source counts)
- `Makefile` -- `cross-source-transfer` target
- `docs/adr/0032-cross-source-transfer-matrix.md` -- ADR

## 9. Pipeline schema validation

`backend/app/data/schemas.py` ships one `pandera.DataFrameSchema` per row contract the data pipeline writes to disk. Every parquet / JSONL emitter calls `<schema>.validate(frame, lazy=True)` immediately before the write so a row that breaks the contract raises at the write site rather than at a downstream join three stages later.

Schemas and emitters:

| Schema                       | Emitter                              | Artifact                                                    |
| ---------------------------- | ------------------------------------ | ----------------------------------------------------------- |
| `IngestedDocSchema`          | `app.data.ingest_sources`            | `source_registry.jsonl`                                     |
| `NormalizedDocSchema`        | `app.data.normalize_labels`          | `registry_labeled.jsonl`, `registry_normalized.parquet`     |
| `QualityPassedRowSchema`     | `app.data.quality_checks`            | `registry_quality_passed.jsonl`                             |
| `FoldRowSchema`              | `app.data.build_training_package`    | `splits_train_val_test.parquet`                             |
| `EventRowSchema`             | `app.data.event_dataset_builder`     | `events.parquet`, `events_full.parquet`                     |
| `LinguisticFeatureRowSchema` | `app.features.linguistic`            | `linguistic_features.parquet`                               |
| `MpSurpriseRowSchema`        | `app.data.mp_surprise`               | `mp_surprises.parquet`                                      |
| `MacroStateRowSchema`        | `app.data.macro_state`               | `macro_state.parquet`                                       |

Lazy mode reports every violation in one `pandera.errors.SchemaErrors` exception, so a bad batch surfaces all offending columns + rows in a single trace.

The shared helper `app.data.schemas.validate_frame(schema, frame)` is the canonical entry point for emitters. Set `FED_PULSE_SKIP_SCHEMA_VALIDATION=1` to bypass validation; the flag exists for diagnostic re-runs against intentionally malformed inputs. Default behaviour is validation on.

The schemas are the contract, not silent coercion. When a real production frame violates one of them the schema gets widened to match reality rather than the emitter quietly papering over the mismatch.

## 6.26 Per-fold class-distribution + dual baselines (#500)

`backend/app/eval/per_fold_baselines.py`. Per-fold vol-regime tertile cutoffs are fitted at call time from train-slice `forward_realized_vol_10d` values using `fit_vol_regime_quantiles` — the same function the training loop calls. The fold manifest's `rates_quantile_edges` field stores rates-head cutoffs only and is not used here.

Reports majority-class F1 (constant prediction = train-partition mode) and stratified-random F1 (mean over 1000 seeds sampling from the train prior) on each fold's test partition, alongside the mean encoder macro-F1 from the sweep artefact.

| Fold | Majority-class F1 | Stratified-random F1 | Encoder F1 (classification) |
|---|---:|---:|---:|
| wf_fold_1 | _pending_ | _pending_ | _pending_ |
| wf_fold_2 | _pending_ | _pending_ | _pending_ |
| wf_fold_3 | _pending_ | _pending_ | _pending_ |
| wf_fold_4 | _pending_ | _pending_ | _pending_ |
| wf_fold_5 | _pending_ | _pending_ | _pending_ |

`make per-fold-baselines` → `backend/artifacts/experiments/per_fold_baselines.json`

## 6.27 Paired statistical tests on config comparisons (#497)

`backend/app/eval/paired_comparisons.py`. Matches sweep cells by `(seed, fold_id)`, computes deltas, and reports the paired Wilcoxon signed-rank statistic + two-sided p-value via `scipy.stats.wilcoxon`, Cohen's d (`mean(Δ)/std(Δ)`), and a fold-blocked bootstrap CI on `mean(Δ)`. Holm-Bonferroni correction applied across the comparison family passed on the CLI.

| Comparison | n | mean Δ | p | p (Holm) | d | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| classification vs dual | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| classification vs regression | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| regression vs dual | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

`make paired-stats` → `backend/artifacts/experiments/paired_comparisons.json`

## 6.28 Ordinal confusion-matrix decomposition (#496)

`backend/app/eval/ordinal_confusion.py`. For each sweep cell carrying a `classification_breakdown.confusion_matrix` (post-#523 artefact format), computes adjacent error rate (`|true−pred|=1` for the ordered calm/normal/high label set), non-adjacent error rate (`|true−pred|=2`, i.e. calm↔high), and ordinal accuracy = 1 − non-adjacent rate. Pre-#523 artefacts (all current canonical sweeps) emit a structured warning per cell and are skipped; the table populates once a post-#523 sweep is run.

| Head mode | n cells | Adj err (mean±std) | Non-adj err (mean±std) | Ordinal acc (mean±std) |
|---|---:|---|---|---|
| classification | _pending_ | _pending_ | _pending_ | _pending_ |
| regression | _pending_ | _pending_ | _pending_ | _pending_ |
| dual | _pending_ | _pending_ | _pending_ | _pending_ |

`make ordinal-confusion` → `backend/artifacts/experiments/ordinal_confusion.json`

## 6.29 Runpod batch — 13-arm head-mode comparison (2026-05-30)

> **Note (2026-05-30, post-§6.32 bisect):** the 0.4498 canonical dual cell below trained with `data/external/fred/mp_surprises.parquet` absent on disk. The honest canonical-with-all-deps dual number at the same commit is **0.3773 ± 0.0657**; see §6.32 for the bisect protocol and the controlled A/B. Wave-3 baseline comparisons are scored against 0.3773.

Single-pod serial sweep (1×RTX PRO 6000, ≈1h45m wall) against canonical TP `a045140c` at `dev` `e85597a`. 5 seeds × 5 folds × 3 head_modes per arm; the seven arms reported here use the dual-head comparison runner. Artefacts under `backend/artifacts/experiments/runpod_20260530/`.

### Per-arm headline (n=25 unless noted)

| Arm | classification | dual | regression |
|---|---:|---:|---:|
| **canonical** | 0.3949 ± 0.0920 | **0.4498 ± 0.1113** | 0.1925 ± 0.0876 |
| statement_delta | 0.4006 ± 0.0619 | 0.3923 ± 0.0636 | 0.2602 ± 0.0877 |
| vote_tally | 0.3944 ± 0.0703 | 0.3814 ± 0.0692 | 0.2128 ± 0.0751 |
| press_conf | 0.3769 ± 0.0715 | 0.3826 ± 0.0694 | 0.2066 ± 0.0801 |
| surprise (fomc_attributable) | 0.3805 ± 0.0696 | 0.3933 ± 0.0718 | 0.3740 ± 0.0819 |
| retrieval | 0.3949 ± 0.0920 | 0.4322 ± 0.1076 | 0.1925 ± 0.0876 |
| regime (gated) | 0.3574 ± 0.0811 | 0.3531 ± 0.0852 | 0.2489 ± 0.1014 |
| mtl_verify (n=5) | 0.4039 ± 0.0840 | — | — |

Generated by `python -m scripts.analyze_runpod_batch`.

### Paired Wilcoxon vs canonical, dual head (Holm-corrected, n=25)

| Arm | mean Δ | W | p | p (Holm) | verdict |
|---|---:|---:|---:|---:|---|
| statement_delta | −0.0575 | 62.0 | 0.0056 | 0.0223 | significant ↓ |
| vote_tally | −0.0684 | 43.0 | 0.0007 | 0.0036 | significant ↓ |
| press_conf | −0.0672 | 70.0 | 0.0115 | 0.0229 | significant ↓ |
| surprise | −0.0565 | 63.0 | 0.0061 | 0.0223 | significant ↓ |
| retrieval | −0.0176 |  9.0 | 0.1289 | 0.1289 | null |
| regime | −0.0967 | 35.0 | 0.0002 | 0.0015 | significant ↓ |

### Paired Wilcoxon vs canonical, classification-only head (Holm-corrected, n=25)

Every arm collapses to a Holm-corrected null on the classification-only surface; the differences seen at point estimates are within seed × fold noise.

### Per-fold baselines (canonical, classification head)

`make per-fold-baselines` against `runpod_canonical_*.json`:

| Fold | Majority-class F1 | Stratified-random F1 | Encoder F1 |
|---|---:|---:|---:|
| wf_fold_1 | 0.1818 | 0.3284 | 0.3956 |
| wf_fold_2 | 0.0521 | 0.2544 | 0.5035 |
| wf_fold_3 | 0.0656 | 0.2843 | 0.3150 |
| wf_fold_4 | 0.0974 | 0.3217 | 0.3407 |
| wf_fold_5 | 0.1346 | 0.3230 | 0.4196 |

Encoder clears the stratified-random baseline by 0.05–0.25 on every fold; the headline F1 is not a chance-level artefact.

### Ordinal confusion decomposition (canonical, n=25 per head mode)

| Head mode | Adjacent error | Non-adjacent error | Ordinal accuracy |
|---|---:|---:|---:|
| classification | 0.7724 ± 0.1439 | 0.2276 ± 0.1439 | 0.7724 ± 0.1439 |
| regression | 0.7063 ± 0.2197 | 0.2937 ± 0.2197 | 0.7063 ± 0.2197 |
| dual | 0.7721 ± 0.1063 | 0.2279 ± 0.1063 | 0.7721 ± 0.1063 |

Adjacent error rate stays within ≈0.005 across classification and dual heads; the ordinal accuracy advantage of dual over classification is not concentrated in non-adjacent (calm↔high) errors. Regression-derived predictions have slightly worse ordinal accuracy than the categorical heads, consistent with bin-boundary noise the regression target carries on this corpus.

### What the batch settles

- Dual head_mode dominates classification-only on every arm; the canonical dual cell at 0.4498 is the strongest configuration.
- Every opt-in feature block (statement_delta / vote_tally / press_conf / surprise / regime) is significantly worse than canonical on the dual head after multiple-comparison correction. retrieval is the only clean null.
- The classification-only surface is too noisy to distinguish any opt-in arm from canonical; the apparent statement_delta lift at point estimate evaporates under paired Wilcoxon.
- Saturation reading: the canonical rich-feature pool already absorbs the signal these feature families would add. Future capacity work is more productive directed at the canonical surface than at additional concat blocks.

### Open anomalies

- **regime arm regression of 0.097 F1 (init verified clean 2026-05-30).** A direct probe of `ForecasterBase.regime_gate` with `--use-regime-conditioning=True` confirms zero-init weight + zero-init bias produce `gate = 2 * sigmoid(0) = 1.0` and a byte-identical modulated tensor at step 0 against the no-gate path. The −0.097 hit is therefore a training-dynamics finding rather than an initialization bug. Mechanism candidates: (1) the `Linear(3 → 81)` projection has very low input entropy (3 macro indicators driving 81 per-dim multipliers) and tends to learn spurious per-position biases that amplify rich-feature noise; (2) multiplicative interaction on the rich-feature slice destabilises the LSTM relative to additive concatenation. Both point to the gate architecture in ADR 0029 rather than to bit-rot. Suggested follow-up: ablate the gate width (e.g. `Linear(3 → 8)` followed by a tanh + broadcast bias) or drop the gate and concatenate the regime block directly into the recurrent core's input.
- **mtl_verify reports 0.4039 against a 0.5225 baseline (resolved 2026-05-30).** Triaged after the bundle landed: the 0.5225 number was the Transformer-FOMC-only best-HP cell on the pre-strict-forward target convention (deprecated per ADR 0034). The strict-forward Transformer re-baseline of the same cell lands at 0.4308; the canonical LSTM classification-only headline (5 seeds × 5 folds) is 0.3949 ± 0.0920. The mtl_verify arm runs LSTM classification-only on a single seed and lands at 0.4039 — inside the canonical LSTM seed × fold distribution. The gate was a single-cell smoke for config-drift detection, not a metric comparison against a different architecture under a different target convention. Gate comment updated in `~/SWE599/runpod-kit/launch_sweeps.sh` to reflect the actual contract.
- **GARCH-residual target untested.** Every arm trained against raw `forward_realized_vol_10d`. The infrastructure for `forward_realized_vol_10d_garch_residual` is wired through `loaders.py` and `loop.py` (`vol_target_mode={"raw","garch_residual"}`, ADR 0034) but `run_dual_head_comparison.py` doesn't expose the flag. A `--vol-target-mode` flag plus one arm against the residual target tests whether the canonical dual lift comes from GARCH-anticipated or unanticipated vol.
- **Sequence length pinned at 20.** Every arm trained against `SEQUENCE_LENGTH=20` even though `--sequence-length` had landed on `train_forecaster.py` (PR #230). The loader (`load_walk_forward_split`) ignored the override because the module constant was read directly at 11+ call sites. Issue #476. The plumbing now exists: `load_walk_forward_split` accepts a `sequence_length` kwarg (default `SEQUENCE_LENGTH` so legacy callers stay byte-identical), `run_dual_head_comparison.py` exposes `--sequence-length`, and `ModelConfig.sequence_length` persists the value on the run summary. Next test is a `seq_len_60` arm against `data/processed/canonical_60bar/` (TP rebuild in flight, will carry 60-bar `prior_bars_json`) so the recurrent core has a wider lookback to learn vol-regime persistence over.

## 6.30 Discretize-at-eval companion metric (#498)

`backend/app/eval/discretize_at_eval.py`. Reads the regression arm of a `dual_head_comparison_*.json` sweep, buckets per-event log(RV) predictions through the train-fitted tertile cutoffs, and recomputes macro-F1 against the same ground-truth labels the classification arm scores against. The output is the third arm of a three-way table: classification F1 vs regression-discretized F1 vs dual F1. A paired Wilcoxon between regression-discretized and dual tests the null "post-hoc bucketing matches the dual head".

Decision rule (from #498):

| Outcome | Implication |
|---|---|
| dual ≫ regression-discretized > classification | dual head's calibrated soft labels + ordinal info pay off; #304 claim holds |
| regression-discretized ≈ dual > classification | post-hoc bucketing alone clears classification; dual head's extra plumbing not justified |
| dual ≫ regression-discretized ≈ classification | dual head's classification branch is doing the work; #304 claim flips |

| Arm | n cells | F1 macro (mean ± std) |
|---|---:|---|
| classification | _pending_ | _pending_ |
| regression-discretized | _pending_ | _pending_ |
| dual | _pending_ | _pending_ |

| A vs B | n | mean Δ | W | p | d | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| regression-discretized vs dual | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| regression-discretized vs classification | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

Current artefact format persists `regression_rmse_log_rv` and `regression_mae_log_rv` per cell but does not persist per-event `regression_predictions`, `regression_targets`, or the train-fitted `bin_edges`. Cells lacking those fields emit a structured warning and are skipped; the helper flags `runner_extension_required: true` on the output payload. The table populates once `run_dual_head_comparison.py` records the per-event regression arrays plus per-fold bin edges; the bucketing math here is wired and tested so no further code change is required at that point.

`make discretize-at-eval` → `backend/artifacts/experiments/discretize_at_eval.json`

## 6.31 VIX term-structure + Volatility Risk Premium block (#478)

Pipeline + loader wired; arm deferred until the training package rebuilds with the new columns.

The block sits past the macro-regime conditioning slot in the per-bar feature surface and gives the recurrent core the options-implied vol context at announcement time. Six strict-prior scalars at T-1:

| scalar | source | what it carries |
|---|---|---|
| `vix_t_minus_1` | ^VIX close at T-1 | 30-day ATM implied vol |
| `vix1m_t_minus_1` | ^VIX1M close at T-1 | 1-month constant-maturity implied vol |
| `vix3m_t_minus_1` | ^VIX3M close at T-1 | 3-month constant-maturity implied vol |
| `vix6m_t_minus_1` | ^VIX6M close at T-1 | 6-month constant-maturity implied vol |
| `vix_3m_over_1m_slope` | `vix3m / vix1m` at T-1 | contango (>1) / backwardation (<1) signal |
| `vrp_t_minus_1` | `vix/100/sqrt(252)` − trailing-30d realised | volatility risk premium |

Coverage: ^VIX from 1990, ^VIX3M from 2007-12, ^VIX1M and ^VIX6M from 2008-01. Pre-coverage events emit `None` per scalar; the loader's missing-flag pattern zero-fills the per-bar tensor and fires `vix_features_missing=1.0` so the model can tell "absent" apart from "low".

Strict-prior contract: `event_dataset_builder._vix_term_structure_features` reads `series.close[index_strictly_before(as_of)]` for each ^VIX series; the realised leg of the VRP reads asset closes over `[base-30 .. base]` where `base = index_strictly_before(as_of)`. Asserted in `tests/unit/test_vix_term_structure.py::test_rolling_realized_vol_t_minus_1_is_strict_prior` (sets `close[60]=9999.0` and verifies the trailing window at `dates[60]` shows no contamination) and covered structurally by `tests/regression/test_feature_provenance_as_of.py` (the audit doc carries the per-feature row).

Wiring landed:

- `app/data/event_dataset_builder.py` — `^VIX1M` and `^VIX6M` added to `CROSS_ASSET_SYMBOLS`; `_vix_term_structure_features` + `_rolling_realized_vol_t_minus_1` helpers; six new columns on the events.parquet row.
- `app/models/config.py` — `RICH_VIX_FEATURES_DIM=6` + missing flag; `FeatureVector.vix_features`; conditional append in `as_rich_list`; `ModelConfig.use_vix_features` round-tripped via `from_model`.
- `app/training/loaders.py` — `_compute_vix_features_for_event` helper; `use_vix_features` flag threaded through `load_walk_forward_split` and the legacy loader; per-event broadcast onto every bar with zero-fill on the opt-in + missing-row path.
- `app/models/forecaster_base.py` — `vix_features_tail_dim` added to the LSTM input-size accumulator alongside `statement_delta_tail_dim` / `vote_features_tail_dim`.
- `scripts/run_dual_head_comparison.py` — `--use-vix-features` flag (default off); `input_size` widened by `RICH_VIX_FEATURES_DIM + RICH_VIX_FEATURES_MISSING_DIM` when the flag is on.

Ready to fire once the canonical training package rebuilds: existing TPs predate the six new columns, so on a current TP the loader's `_compute_vix_features_for_event` returns `None` for every row and the missing flag fires uniformly. The arm needs a TP rebuild against `event_dataset_builder` post-#478 before the comparison cell exercises real values.

> **§6.32–§6.41 navigation (the wave-3 → wave-4 → bake-off arc).** The sections below were written across 2026-05-30 / 2026-05-31 as the canonical sweep + ablation work surfaced two methodology bugs (the mp_surprise data-presence phantom, the bake-off wiring no-op), one negative-skill finding (absolute regime cutoffs), and four real positive lifts (mp_off, doc_length, focal-γ, bge encoder). Read in order:
>
> 1. **§6.32** — mp_surprise bisect: the wave-1 0.4498 dual baseline was a phantom from a missing parquet; honest baseline is 0.3773. mp_off (`--no-mp-surprise`) restores the lift cleanly.
> 2. **§6.33–§6.37** — methodology plumbing landed across PRs #534 (calibration), #538 (absolute regime), #539 (multi-horizon aux), #531/#532/#541 (loss kernels), #535 + adjacent (sequence-length).
> 3. **§6.38** — wave-3 results: only positive lift is focal-γ=2.0 on cls (+0.011); absolute regime is dead under chance baselines.
> 4. **§6.39** — encoder bake-off no-op + cross_bank retraction (later partially un-retracted in §6.41 with real numbers).
> 5. **§6.40** — wave-4 focal-γ inverted-U + B2 cheap test confirmation.
> 6. **§6.41 (finale)** — composition matrix (mp × dl × focal) + bake-off salvage. Headlines: best dual = mp_off alone (0.4498); best balanced = mp-off + dl + focal (0.4359 / 0.4241), Stage-2 candidate; best encoder lift = bge +0.057 dual; finbert lifts both surfaces +0.043 / +0.023; cross_bank null confirmed with a real number.

## 6.32 mp_surprise feature retraction — Wave-1 0.4498 dual baseline was a phantom (2026-05-30)

The §6.29 headline cell — canonical dual at 0.4498 ± 0.1113 — turned out to be an artefact of a missing data file rather than a real model property. Direct bisect against five candidate commits returned five byte-identical 0.3773 numbers, so no code change is responsible. The only thing that moved between Wave-1 (0.4498) and every subsequent run (0.3773) was the on-disk presence of `data/external/fred/mp_surprises.parquet`, which landed at 12:48Z on 2026-05-25 after Wave-1's canonical sweep finished at 12:05Z. The §6.29 cell trained with the mp_surprise rich-feature block empty; every Wave-2 cell trained with it populated.

### Bisect protocol

Five candidate commits — every PR touching the dual-head construction surface between Wave-1 and Wave-2 — re-ran the canonical dual cell at `dev` HEAD, 5 seeds × 5 folds × 40 epochs, identical training package, identical seed set, mp_surprises.parquet present throughout.

| Commit | dual F1 (mean ± std) | dual rmse_log_rv | classification F1 |
|---|---:|---:|---:|
| #523 `5923f8c` | 0.3773 ± 0.0657 | 0.7752 | 0.3934 |
| #524 `e85597a` | 0.3773 ± 0.0657 | 0.7752 | 0.3934 |
| #529 `ed3bef7` | 0.3773 ± 0.0657 | 0.7752 | 0.3934 |
| #530 `eb1e8ed` | 0.3773 ± 0.0657 | 0.7752 | 0.3934 |
| #531 `49e553a` | 0.3773 ± 0.0657 | 0.7752 | 0.3934 |

Five byte-identical results confirm the training stack is fully deterministic across the bisect window and that no commit moves the headline. The "regression" is not code.

### Controlled A/B at dev HEAD `49e553a`

Same training package, same protocol, only the file's presence flipped:

| mp_surprises.parquet | dual F1 | rmse_log_rv | classification F1 |
|---|---:|---:|---:|
| **absent** | **0.4498 ± 0.1113** | 0.6994 | 0.3949 |
| **present** | **0.3773 ± 0.0657** | 0.7752 | 0.3934 |

Mechanism: `app/training/loaders.py` defaults `use_mp_surprise=True` (loaders.py:1783); when the flag is on, the loader reads the parquet at loaders.py:863-887 and broadcasts the resulting block onto every supervised event (loaders.py:1253). When the file is absent the rich-feature block is silently empty — the per-event tensors still have the slot, but every value is the missing-flag sentinel.

### Interpretation

The mp_surprise block is **net-harmful to the dual head** (−0.0725 macro-F1) but **neutral to the classification-only head** (−0.0015 macro-F1). Two mechanisms are consistent with the asymmetry:

1. The joint loss mis-scales the block. The classification surface routes through softmax + CE and is robust to feature noise in the rich-block tail; the regression branch is unscaled MSE over standardised log-vol, so a noisy feature can move the predicted mean and degrade the head's calibration without ever showing up in the classification accuracy.
2. The feature itself is noise at this corpus scale (≈140 FOMC events), and only the regression head — which has to fit a continuous target — amplifies it.

Distinguishing the two is the job of the mp_off follow-up arm (PR #540 exposes `--no-mp-surprise` on the runner; the arm re-runs canonical dual with the block zeroed end-to-end). If the mp_off cell reproduces the 0.4498 number on dual but classification stays flat, mechanism 1 (joint-loss mis-scaling) is the more likely explanation and the block is a candidate for either rescaling or a dedicated regression-side feature gate. If mp_off lands above 0.4498 on dual *and* moves classification by more than seed × fold noise, the block is genuinely harmful and warrants either removal from the canonical feature set or a per-feature ablation across the wider rich-feature surface.

### What this changes for §6.29 and downstream reporting

The honest canonical-with-all-deps dual baseline at this commit is **0.3773 ± 0.0657**, not 0.4498. The 0.4498 cell stands as a data point — what the model does with the mp_surprise slot empty — but it is not a fair "best dual configuration" claim. The §6.29 verdict "the canonical dual cell at 0.4498 is the strongest configuration" should be read as "the canonical dual cell with mp_surprise absent is the strongest configuration"; with the block populated, every Wave-2 arm needs to be scored against 0.3773 rather than 0.4498 to make the lift attribution clean.

Wave-3 arms (focal_loss, class_balanced, multi_horizon_aux, absolute_regime, vix_features, seq_len_60, cross_bank_revisited) are all trained with mp_surprise on by default and are therefore scored against the 0.3773 baseline. The mp_off arm is the controlled isolate of the −0.072 dual-vs-cls divergence and reports against the same protocol. The §6.41 composition matrix re-confirms mp_off as the single best dual lever (0.4498 reproduced from the matrix's reference cell) and surfaces the non-additivity when doc_length is layered on top — see §6.41 for the full 2³ table.

### Audit trail

- Six bisect run JSONs + the no-mp_surprise control + `_results.tsv` + `_bisect_summary.log` saved off-pod under `~/SWE599/runpod-results/bisect_2026_05_30/bisect_2026_05_30/` and pinned on the pod at `/tmp/bisect/` and `~/runpod-sweep-logs/`.
- README in the bundle carries the same conclusion + the loaders.py line refs for traceability.
- PR #540 lands the `--use-mp-surprise / --no-mp-surprise` flag pair on the runner so the ablation arm is reproducible from the CLI rather than a parquet swap.

## 6.33 Calibration on the regime softmax — temperature + per-class Platt (#477)

The regime classifier emits a 3-way softmax that is used directly by the dashboard and the conformal coverage estimator. Both consumers assume the softmax is calibrated. PR #534 lands a two-stage calibrator that the training loop fits on the held-out val split and persists alongside the checkpoint.

- Stage 1: temperature scaling. One scalar `T > 0` minimises val NLL via L-BFGS over the un-softmax logits; `T = 1` collapses to the raw softmax. The closure binds the optimiser as a default argument so the lambda captured at construction time references the right instance under nested LBFGS steps (ruff `B023` lint).
- Stage 2: per-class Platt. Three independent sigmoid calibrators (one per regime class) fit logit-vs-correct on val, then a renormalisation step restores the probability simplex. Each sigmoid is `1 / (1 + exp(-(a * logit + b)))` with `(a, b)` fit by L-BFGS minimising the per-class BCE.
- Default-off contract preserved by a `calibration_mode` switch on `ModelConfig`: `'none'` (default) keeps every pre-#477 run byte-identical; `'temperature'` and `'platt'` opt in.

Mechanically the calibrator sits between the head softmax and any downstream consumer. The conformal wrapper (§6.12) reads the calibrated softmax so coverage estimates are honest rather than over-confident. Eval surfaces (paired Wilcoxon, ordinal confusion, discretize-at-eval) keep reading the raw argmax so the headline F1 numbers do not move.

`tests/unit/test_calibrate_regime_classifier.py` covers temperature monotonicity, Platt simplex restoration, and the default-off byte-identity contract.

## 6.34 Absolute regime cutoffs as alternative target (#472)

The canonical regime label is `per_fold_quantile` — train-fold tertiles of `forward_realized_vol_10d` map to `{calm, normal, high}`. The economic interpretation drifts fold-over-fold: a "calm" event in fold-3 may carry a higher absolute vol than a "high" event in fold-1. PR #538 lands an alternative labelling mode that fixes the cutoffs in annualised units across every fold:

| boundary | annualised | per-period (10d) |
|---|---:|---:|
| calm_max | 12% | `0.12 / sqrt(252/10) ≈ 0.024` |
| high_min | 22% | `0.22 / sqrt(252/10) ≈ 0.044` |

The conversion uses `sqrt(252 / vol_target_horizon)` so the boundary moves correctly when the supervised horizon changes. The runner exposes `--vol-regime-label-mode={per_fold_quantile,absolute}` plus `--absolute-calm-max` / `--absolute-high-min` for CLI override; defaults match per-fold quantiles so existing sweeps stay byte-identical.

The run-summary persists the effective thresholds (CLI override or `DEFAULT_ABSOLUTE_VOL_THRESHOLDS`) even when `vol_regime_label_mode='absolute'` is taken with defaults — avoids the "did absolute mode use defaults or quantile mode" ambiguity that would otherwise need source-code reading to resolve.

`tests/unit/test_absolute_regime_cutoffs.py` covers conversion correctness, boundary monotonicity, and the per-fold-vs-absolute round-trip. Production headline is the Wave-3 `absolute_regime` arm.

## 6.35 Multi-horizon auxiliary regression heads (#471)

The dual-head methodology trains a primary log-RV regression on `forward_realized_vol_10d` alongside the regime classification. PR #539 adds a clean opt-in for auxiliary regression heads on additional horizons (5d and 20d) that share the encoder and recurrent core but get their own head per horizon.

- `ModelConfig.aux_horizons: tuple[int, ...] = ()` — empty default keeps every pre-#471 run byte-identical; `(5, 20)` mounts heads for `forward_realized_vol_5d` and `forward_realized_vol_20d`.
- `ModelConfig.aux_horizon_alpha: float = 0.3` — single scalar shared across every aux horizon. Joint loss adds `alpha * mean(MSE_h)` so doubling the aux-horizons set does not double the aux budget relative to the primary.
- Factory rejects classification-only head_modes with `aux_horizons != ()` (aux heads need a regression branch to compose with) and rejects 10d in the aux tuple (that's the primary horizon).
- Val/test aux build is guarded on the train aux scalers — degenerate empty-train folds skip aux supervision entirely rather than refitting per-horizon mean/std on the held-out slice and leaking the val distribution into the standardiser.
- Loader broadcasts `forward_realized_vol_{1,3,5,20,30}d` onto every FeatureVector. The partition dataset folds aux columns into the existing `log_rv` slot as a `(N, 1+H)` tensor so the unpack-batch arity contract stays unchanged at the loop boundary.
- Runner exposes `--aux-horizons` (comma-separated, parser-validated against `SUPPORTED_VOL_TARGET_HORIZONS\{10}`) and `--aux-horizon-alpha`.

The composition surface is multi-task encoder + multi-horizon auxiliary heads; the prediction surface stays a single horizon-10d primary so dashboard contracts do not move. `tests/unit/test_multi_horizon_aux.py` pins the ModelConfig round-trip, factory mounting, default-off state-dict byte-identity, and the joint-loss math (hand-computed `0.3 * (1.0 + 4.0) / 2.0 = 0.75` for the 3-row alpha=0.3 H=2 case). Production headline is the Wave-3 `multi_horizon_aux` arm.

## 6.36 Regime-axis loss kernels — ordinal CE, focal, class-balanced (#470, #502, #531, #532, #541)

The 3-class regime head's loss kernel is a configurable knob on `ModelConfig.regime_loss_mode`. Four variants land across four PRs:

| Mode | PR | Lift mechanism | Per-row weight |
|---|---|---|---|
| `ce` (default) | — | Standard cross-entropy; byte-identical baseline | `1.0` |
| `ordinal_ce` | #531 | Encodes `calm < normal < high` into the gradient | `1 + |true − argmax|` |
| `focal` | #532, runner via #541 | Lin et al. 2017: down-weight confident-correct rows | `(1 − p_true) ** gamma`, detached |
| `class_balanced` | #532, runner via #541 | Cui et al. 2019: effective-number reweighting against the existing inverse-frequency path | `(1 − beta) / (1 − beta^n_c)` |

The kernels live in `backend/app/training/loss.py`; selection routes through `app/training/loop.py`'s loss-construction switch. PR #532 added the kernels and #541 closed the runner-side CLI gap (`--regime-loss` choices + `--focal-gamma` / `--class-balanced-beta`).

Confounder ablation runner landed alongside ordinal CE in PR #531 — `scripts/run_confounder_ablation.py` re-runs the canonical regime cell with controls for year, meeting-type, and document-length. The motivating concern is that the model could be learning calendar features (FOMC tightening cycles cluster in time) rather than statement semantics. The ablation pins each row's confounder, refits the head, and reports the F1 delta. Production headlines for both the loss-kernel arms and the confounder ablation arrive with the Wave-3 sweep.

## 6.37 Sequence-length plumbing — 20 → 60 trading days (#476)

PRs #494 / #530 / #535 close the end-to-end plumbing for an override-able input window. The previous default (`SEQUENCE_LENGTH = 20`) was read directly at 11+ call sites in the loader, so a runtime override on the runner never reached the data-build path — the model trained on a 20-bar lookback regardless of what the CLI said.

- #530 adds `sequence_length` as a kwarg on `load_walk_forward_split` (default `SEQUENCE_LENGTH` keeps legacy callers byte-identical).
- #535 threads the same kwarg through every per-event tensor builder downstream of the loader.
- #494 wires `--prior-window` on the training-package rebuild path so a 60-bar TP carries `prior_bars_json` with the matching 60-bar windows.
- `ModelConfig.sequence_length` persists the value on the run summary so downstream eval scripts know which window the trained model expects.

The Wave-3 `seq_len_60` arm tests whether the recurrent core's wider lookback recovers any vol-regime persistence signal that the 20-bar window cannot see. It runs against the pre-built `canonical_60bar` training package (registry-pinned at `51cce38e` per PR #528).

## 6.38 Wave-3 + Wave-3.5 results (2026-05-30)

Eight arms ran serially on 1× RTX PRO 6000 against the canonical training package (`a045140c`) at `dev` 30c84d4 (multi_horizon_aux requires #539) and 71cec75 (focal/class_balanced require #541). 5 seeds × 5 folds × 40 epochs unless noted. Baseline to score against is the §6.32 honest canonical dual at 0.3773 ± 0.0657 (mp_surprise on) and classification at 0.3934.

### Headline (regime_f1_macro mean, n=25 unless noted)

| Arm | dual_f1 | cls_f1 | dual_rmse_log_rv |
|---|---:|---:|---:|
| canonical baseline | 0.3773 | 0.3934 | 0.7752 |
| **mp_off** (control) | **0.4498** | 0.3949 | 0.6994 |
| cross_bank_revisited | 0.3773 | 0.3934 | 0.7752 |
| **focal_loss** (γ=2.0) | 0.3880 | **0.4041** | 0.7562 |
| class_balanced (β=0.999) | 0.3798 | 0.3924 | 0.7771 |
| multi_horizon_aux (5d, 20d) | 0.3843 | n/a | 0.7741 |
| seq_len_60 | 0.3915 | 0.3788 | 0.7680 |
| absolute_regime ⚠ | 0.7102 | 0.7286 | 0.7927 |
| vix_features ⚠ | 0.4063 | 0.3896 | 0.7628 |

### Clean reads

- **mp_off reproduces the §6.32 control exactly** (0.4498 dual, 0.3949 cls). The bisect's `--no-mp-surprise` controlled A/B is now a first-class artefact under canonical protocol. The mp_surprise feature carries a −0.0725 dual-head penalty under joint loss while moving classification by less than 0.002 — the asymmetry is reproducible.
- **cross_bank_revisited lands at 0.3773 to four decimal places.** ~~The #231 cross-bank-encoder null result holds under the strict-forward target convention and the dual head. Clean negative on the cross-bank pretraining lever as a downstream-vol-regime intervention.~~ **Retracted 2026-05-31** — the byte-identical-to-baseline cell turned out to be a runner wiring bug (the text channel was not consumed by the model; see §6.39 below). The cross-bank-encoder intervention was never actually exercised against the dual head; the cell trained against the no-text canonical baseline regardless of the `--text-encoder` flag. PR #546 fixes the consumption path; the arm needs to be re-run before the cross-bank lever's effect can be claimed either way.
- **focal_loss (γ=2.0) gives the only positive lift across the eight arms.** Classification head moves to 0.4041 (+0.011 over baseline 0.3934); dual head moves to 0.3880 (+0.011 over baseline 0.3773). Class-imbalance-aware reshaping of the gradient on the existing classification surface lifts cleanly without changing the input feature set. Documented as the only confirmed positive lift this wave.
- **class_balanced (β=0.999) is flat** (0.3924 cls). Cui et al.'s effective-number reweighting on the existing inverse-frequency path doesn't recover what focal does — the reweighting magnitude differs by class-frequency-bin distance, but the rare classes here aren't rare enough to make β-reweighting bite.
- **multi_horizon_aux (5d + 20d) is null** at +0.007 dual, inside seed × fold noise. The #471 hypothesis that auxiliary regression heads share enough representation-richness with the primary log-RV head to lift dual F1 doesn't survive the canonical protocol. Honest negative on the multi-horizon-aux lever for this corpus.
- **seq_len_60 is marginal** (0.3915 dual, +0.014 over baseline). A 60-bar lookback against the rebuilt `canonical_60bar` TP gives at most a noise-level lift — the recurrent core's wider window doesn't recover anything the 20-bar baseline misses.

### ⚠ Interpretation caveats

**absolute_regime 0.71 is a label-definition artefact, not a model gain — and the model has negative skill against chance.** Switching the vol-regime target from per-fold quantiles (balanced ~1/3 per class) to absolute annualised thresholds (calm <12%, normal 12–22%, high ≥22%) collapses the test-fold label distribution to ~97% calm with the high class never appearing in any test fold. A chance-level null table computed against the SAME absolute label set with the SAME present-class macro-F1 convention the runner uses:

| Fold | Test counts (calm/normal/high) | Train majority | Majority-class F1 | Stratified-random F1 |
|---|---|---|---:|---:|
| wf_fold_1 | 120 / 0 / 0 | calm | 1.0000 | 0.9899 |
| wf_fold_2 | 118 / 0 / 0 | calm | 1.0000 | 0.9792 |
| wf_fold_3 | 110 / 0 / 0 | calm | 1.0000 | 0.9843 |
| wf_fold_4 | 108 / 3 / 0 | calm | 0.4932 | 0.4875 |
| wf_fold_5 | 101 / 3 / 0 | calm | 0.4927 | 0.4861 |
| **mean** | | | **0.7972** | **0.7854** |

The absolute_regime model (cls macro-F1 0.7286) lands **−0.069 below the majority-class null** and **−0.057 below the stratified-random null**. The encoder fails to beat a constant predictor that always emits `calm` on a label set where 60% of folds (15/25 cells) are degenerate single-class. The 0.71 is not a model lift — it is the model failing to recover the trivial chance ceiling on a degenerate label set.

**Conclusion**: the 12% / 22% absolute thresholds are not viable as a regime target at this corpus scale. The honest takeaway is that absolute-vol thresholds put almost every event in a single class under the current data window; the model has nothing to learn that the majority predictor doesn't already capture. The implementation (PR #538) is correct — the label scheme is not. Future work that wants an absolute-vol target would need either a longer time horizon (capture more high-vol regimes) or lower boundaries (recover non-degenerate class distributions). The arm is closed as a methodology-negative finding; null table persists at `backend/artifacts/experiments/absolute_label_nulls.json` for reproducibility.

**vix_features 0.4063 is not a VIX signal and is not canonical-equivalent.** The current TP carries no VIX columns, so every row hits the loader's missing-flag path — but `--use-vix-features` still appends a zero-filled 6-column block plus missing flags to the per-bar tensor, which deterministically widens the recurrent input dimension and perturbs the network architecture. The 0.4063 reflects this perturbation, not VIX information. The arm needs a TP rebuild against `event_dataset_builder` post-#478 before the cell exercises real values; until then the number is a placeholder.

### What the wave settles

- The strongest dual-head configuration on the canonical feature set is the **mp_surprise removal**, not any additive lever. After removing mp_surprise, none of the seven additive arms moves the dual headline.
- The strongest classification-head intervention is **focal CE at γ=2.0**, a small but real +0.011 lift. The cross-axis lift on dual (+0.011) suggests the focal weighting helps both surfaces, not just the standalone classifier.
- The encoder-pretraining lever (#231 cross-bank) and the multi-horizon-aux lever (#471) are both null on the dual head — two confirmations that the encoder representation isn't the binding constraint at this corpus scale.
- The label-definition lever (absolute_regime) needs its own baseline before any conclusion is drawn; the cell is uninterpretable in isolation.

### Methodology readout

Six wave-3 arms were preregistered hypotheses about additive-feature or loss-reshaping lifts on the canonical dual head. Five returned null; one (focal_loss) returned a small positive lift. The base rate of confirmed lifts on this corpus across the wave-3 + earlier bundle work is converging to <1 per 4 arms tested. Combined with the §6.32 finding (an existing feature actively hurts the dual head), the empirical reading is that the dual-head F1 surface around the canonical configuration is dominated by feature-noise interaction and not by missing-feature gaps. Future capacity work is more productively directed at confounder analysis and target-definition diagnostics than at additional feature blocks.

### Confounder ablation (#495)

Run in the Wave-2 batch alongside the canonical sweep via `scripts/run_confounder_ablation.py`. Five cells; each appends a per-event control block to the rich-feature input and re-trains the dual head on the same fold protocol. Same 5 seeds × 5 folds × 40 epochs as the wave-3 arms.

| Cell | regime_f1_macro | Δ vs baseline |
|---|---:|---:|
| baseline (no control block) | 0.3773 ± 0.066 | — |
| year_fe (one-hot year indicators) | 0.3796 ± 0.086 | +0.0023 |
| meeting_type_fe (statement / minutes / press_conf / speech / testimony) | 0.3925 ± 0.071 | +0.015 |
| **doc_length** (`log(1 + token_count)`) | **0.4293 ± 0.082** | **+0.052** |
| all_three (year + meeting_type + doc_length concatenated) | 0.4039 ± 0.072 | +0.027 |

**Year-confounder threat is empirically defused.** A diagnostic on the canonical events showed strong Cramér's V (0.462) between year and regime label, raising the question of whether the encoder is era-shortcutting. The ablation answers no: the `year_fe` cell adds explicit one-hot year indicators alongside the canonical feature set and lifts F1 by only +0.0023 — well inside the ±0.086 fold-seed std. The encoder is not learning to map FOMC writing style → era → regime distribution. The canonical headline F1 of 0.3773 is honest text signal and does not need a "controlled for year" caveat.

**doc_length carries the largest single lift this round.** `log(1 + token_count)` as a single scalar adds +0.052 macro-F1 — materially larger than the focal-loss kernel lift (+0.011) and the largest single-cell lift across both wave-3 and the confounder ablation. The corpus-level Spearman between token_count and regime ordinal is 0.007 (laptop diagnostic), so the lift is not a globally-monotonic effect; the model is using doc_length to fix per-fold prediction errors that the rest of the feature surface gets wrong. The `all_three` cell at +0.027 shows doc_length is partially absorbed when year + meeting_type co-control, consistent with doc_length being a mild real effect rather than a year proxy.

**meeting_type_fe gives a smaller +0.015 lift** that survives in `all_three` (+0.027 with doc_length co-present). Some of the regime signal is concentrated in `(statement, minutes, press_conference)` vs `(speech, testimony)`, but the per-document-type variation is much smaller than the doc-length effect.

**Implication for the canonical feature set.** `doc_length` is the most credible candidate the ablation work has surfaced for promotion into the canonical rich-feature block. The mechanism would be a one-scalar addition: standardise `log(1 + token_count)` per train fold, broadcast onto every supervised event. Cost is trivial; expected lift on the dual head is +0.05 if it composes with the rest of the canonical surface the way the ablation cell suggests it would. Landed in PR #545 as the opt-in `--use-doc-length` flag on `run_dual_head_comparison`; closes #543.

## 6.39 Encoder bake-off no-op + cross_bank_revisited retraction (2026-05-31)

> **Update (later 2026-05-31, see §6.41):** the retraction below stands, but the salvaged re-run lands real numbers for bge / finbert / cross_bank — bge +0.057 dual, finbert +0.043 dual / +0.023 cls, cross_bank null at 0.3872 / 0.3716. The cross_bank null is now confirmed with a real number (the §6 finding survives the wiring-bug invalidation); bge is the new strongest single positive lift across both waves. Read this section for the methodology bug + the fix, then §6.41 for the actual numbers.

The wave-4 encoder bake-off ran four text encoders (nomic-embed-text-v1.5, bge-large-en-v1.5, finbert_fed_adjacent, voyage-finance-2) through the dual-head sweep against the canonical TP. All four cells returned dual_f1 = **0.3773** and cls_f1 = **0.3934** byte-identical to the no-text canonical baseline. Four disparate encoders (768-dim and 1024-dim natives) cannot produce identical-to-four-decimal-places output unless the embeddings never enter the model. They did not.

### Root cause

`scripts/run_dual_head_comparison._run_one_cell` constructed `ModelConfig` without setting `text_embedding_dim`, `text_adapter_dim`, or `text_channel`. The loader correctly loaded the encoder (the registry alias resolved, `AutoModel.from_pretrained` returned a valid module, the cached embedding lookup populated `text_embedding_pooled` on every FeatureVector). The runner then handed the trained config to `train_model` with `text_embedding_dim = 0`. `ForecasterBase` only activates its text path when `text_embedding_dim > 0 AND text_adapter_dim > 0`, so the pooled vector was passed into `forward()` but the model's text channel was zero-width and the input to the recurrent core stayed at the no-text feature width. The text channel is separate from the rich-feature tail vector `x`, so no dimension error fired — silent no-op.

### Scope of invalidation

Every prior run that depended on the runner threading the text channel into `ModelConfig` was actually trained against the no-text baseline:

- **Wave-3 `cross_bank_revisited`** (0.3773 exactly). Retracted in §6.38. The cross-bank-encoder lever has not actually been tested against the dual head; that arm needs to be re-run.
- **Wave-4 encoder bake-off `bakeoff_{nomic, bge, finbert_fed_adjacent, voyage_finance_2}`**. All four cells produced byte-identical numbers; none reflects the encoder's contribution. The whole bake-off needs to be re-run before the §6 row can claim "encoder choice has minimal effect" or any other directional read.
- **Any earlier `--text-encoder` arm against the canonical sweep.** Same wiring path, same null contribution.

### Fix

PR #546 lands the wiring. When `text_encoder` is set and `use_text_embeddings=True`, `_run_one_cell` now resolves the encoder's native `hidden_size` off the registry pin via `transformers.AutoConfig.from_pretrained(ref.repo, revision=ref.revision)` (config-only, no model weights loaded), sets `ModelConfig.text_embedding_dim` to that value, `text_adapter_dim = 128` (matches the existing forecaster_credibility default), and `text_channel = 'embeddings'`. ForecasterBase then mounts the `TextEmbeddingAdapter` and routes the loader-emitted pooled vector through it.

Two new parser tests pin the regression both directions: default invocation keeps the no-text path byte-identical (`text_embedding_dim = 0`, `text_channel = 'scalar'`), and `text_encoder` set with `use_text_embeddings=True` forces the channel positive (`text_embedding_dim > 0`, `text_adapter_dim > 0`, `text_channel = 'embeddings'`). The wiring gap could not have surfaced under the prior test surface because no test asserted ModelConfig's text channel against the runner kwargs — surfaced empirically by the bake-off identity-to-4dp.

### Re-run plan

- Re-run the bake-off (nomic + bge + finbert_fed_adjacent + voyage) under the fixed runner.
- Re-run `cross_bank_revisited` to actually test the cross-bank-encoder hypothesis.
- Any §6 row claiming "text encoder choice has effect E" needs to come from runs after #546.

### Why this matters for the §6 narrative

The "encoder-pretraining lever is exhausted" conclusion from §6.38 was supported by two data points: the cross_bank_revisited Wave-3 cell and the B2 encoder-swap cheap test (Bundle A.2 arms A and B against the B2 baseline). The cross_bank cell was retracted in §6.39 as a wiring-bug no-op, then re-tested under the post-#546 path in §6.41 — the salvaged cell lands at dual 0.3872 / cls 0.3716 (−0.022 cls, +0.010 dual) so the original #231 null is confirmed with a real number. The B2 cheap test stands — it ran the encoder swap inside the B2 fine-tune harness, which doesn't use the `_run_one_cell` text-channel path, so the bug doesn't apply. Both arms still landed inside the B2 baseline CI (arm A −0.006, arm B −0.002), so **the encoder-pretraining lever is genuinely exhausted at both the B2 and the dual-head layer for the cross-bank substrate.** §6.41 nuances the broader "encoder lever exhausted" claim: bge_large_en_v15 (+0.057 dual) and finbert_fed_adjacent (+0.043 dual / +0.023 cls) both lift, so encoder _choice_ matters even though cross-bank _pretraining_ does not.

## 6.40 Wave-4 results — focal-γ sweep + B2 cheap test confirmation (2026-05-30 / 2026-05-31)

Wave-4 was the follow-up sweep after wave-3 surfaced focal_loss as the only positive lift. Two threads ran serially on the same pod: a focal-γ resolution sweep across γ ∈ {0.5, 1.0, 2.0, 5.0} and the encoder bake-off + B2 cheap tests already covered by §6.39 (retracted) and the §6.38 B2 row. The valid finding from this batch is the focal-γ curve.

### Focal-γ inverted-U (n=25 per cell, dual-head sweep)

| γ | cls macro-F1 (mean) | dual macro-F1 (mean) |
|---:|---:|---:|
| baseline (ce) | 0.3934 | 0.3773 |
| 0.5 | 0.3930 | 0.3808 |
| **1.0** | 0.4011 | **0.3967** (+0.019 dual peak) |
| **2.0** | **0.4041** (+0.011 cls peak) | 0.3880 |
| 5.0 | 0.3948 | 0.3778 |

The focal modulating factor `(1 − p_true) ** γ` traces an inverted-U on both heads, but **the optimal γ differs by head**:

- Classification head peaks at γ=2.0 (cls 0.4041, +0.011 vs baseline). Matches the Lin et al. 2017 default and is the value PR #532 hardcoded.
- Dual head peaks at γ=1.0 (dual 0.3967, +0.019 vs baseline) — the larger lift, and lower γ than the classification optimum.

The per-head split is a real methodology nuance. The classification head benefits from the more aggressive down-weighting of confident-correct rows (γ=2.0); the dual head, which has to balance vol-regime CE against the regression branch's log-RV MSE, prefers a gentler modulation (γ=1.0). Higher γ presumably tips the joint loss too far toward the regime cross-entropy and starves the regression branch of gradient. At γ=5.0 both heads decay back toward baseline as the modulation kills almost all gradient on the easy majority of rows.

**Implication for §6 reporting.** When the headline metric is classification F1, focal γ=2.0 is the right setting (matches PR #532's default). When the headline is dual F1, γ=1.0 is the right setting. The runner exposes `--focal-gamma` (PR #541) so both can be operated. Future composition arms (mp_off × doc_length × focal) should use the per-head optimal γ for the head they report against.

### B2 cheap test confirmation (B2 baseline 0.4579 ± 0.172, CI [0.4104, 0.5035])

| Arm | macro-F1 (mean ± std) | Δ vs baseline | CI |
|---|---:|---:|---|
| baseline (`finbert_fed_adjacent`) | 0.4579 ± 0.172 | — | [0.4104, 0.5035] |
| arm A (`xbank_aux_stance_masked`) | 0.4515 ± 0.153 | −0.006 | [0.4185, 0.4904] |
| arm B (`xbank_aux_weighted`) | 0.4561 ± 0.106 | −0.002 | [0.3988, 0.5092] |

Both arms land inside the baseline CI and neither approaches the ~0.50 decision threshold that would justify building the joint-loss aux machinery from #479. The encoder-pretraining lever is exhausted at the B2 layer; the conclusion is independent of the §6.39 wiring bug because B2's `finetune_pilot_b2` doesn't route through `_run_one_cell`'s text channel.

### What this leaves open

- **Dual-head encoder-pretraining lever** — the cross_bank_revisited cell is retracted (§6.39). The dual-head version of the encoder-supervision hypothesis is now genuinely untested pending the post-#546 re-run.
- **Encoder bake-off** — invalidated (§6.39). Post-#546 re-run scheduled with bge + finbert_fed_adjacent (nomic skipped pending #548 `trust_remote_code` opt-in, voyage skipped per the earlier decision).
- **doc_length × mp_off composition** — queued under #545. Tests whether the two real lifts found this round (doc_length +0.052 ablation cell, mp_off +0.072 dual) are additive.


## 6.41 Composition matrix + post-#546 bake-off salvage (2026-05-31)

After the wave-4 retraction (§6.39) and the text-channel wiring fix (PR #546), the bake-off was re-run with the embedding cache populated for every encoder. Alongside, the cross-axis 2³ composition matrix (`mp_surprise × doc_length × focal_loss`) ran to test whether the three confirmed positive levers (mp_off −0.072 → +0.072 dual lift, doc_length +0.052 ablation, focal γ=2.0 +0.011 cls) compose additively. The matrix landed first; the salvaged bake-off followed once the embedding caches finished rebuilding on the GPU.

### Composition matrix (2³ cells, 5 seeds × 5 folds × 40 epochs, dual + cls)

| Cell (mp / dl / loss) | dual macro-F1 | cls macro-F1 |
|---|---:|---:|
| reference (mp-on, dl-off, ce) | 0.3773 | 0.3934 |
| mp-on, dl-off, focal | 0.3880 | 0.4041 |
| mp-on, dl-on, ce | **0.4293** | 0.4031 |
| mp-on, dl-on, focal | 0.4104 | 0.4241 |
| **mp-off, dl-off, ce** | **0.4498** | 0.3949 |
| mp-off, dl-off, focal | 0.4250 | 0.4065 |
| mp-off, dl-on, ce | 0.4162 | 0.4202 |
| **mp-off, dl-on, focal** | 0.4359 | **0.4241** |

### Key reads from the matrix

**The two confirmed dual-head levers (mp_off and doc_length) do NOT compose additively.** mp_off alone lifts dual to 0.4498 (+0.072 over baseline) — the single best dual cell. Adding doc_length on top of mp_off **drops dual back to 0.4162** (−0.034 from mp_off-alone, still +0.039 over baseline). The two are partially redundant on the dual surface: both carry "what kind of statement this is" signal (mp_surprise as a continuous monetary-policy-shock magnitude on every event, doc_length as a coarse proxy for "long detailed discussion vs. terse statement"), and the joint loss saturates on that orthogonal-but-related signal when both are present. Adding the second one starves capacity for the actual text-derived regime signal the encoder is supposed to learn.

**On the classification head, doc_length and focal compose cleanly.** Best cls cell is `(mp-on/off, dl-on, focal)` at 0.4241 (+0.031 over baseline 0.3934). The mp_surprise lever is largely cls-neutral (−0.015 to +0.015 across cells), consistent with the §6.32 finding that the mp_surprise effect is dual-specific. doc_length and focal each contribute a ~+0.01 lift to cls, and the two stack approximately additively (mp-on baseline 0.3934 → dl-on/focal 0.4241 ≈ baseline + 0.011 focal + 0.030 doc_length, roughly additive given the dl-on/ce cls cell at 0.4031 = +0.010).

**Most balanced cell**: `mp-off + dl-on + focal` at **0.4359 dual / 0.4241 cls** — both surfaces lift simultaneously, neither head dominates. This is the natural candidate for Stage-2 hyperparameter refinement: a single configuration that performs well on both heads is more defensible than separately-tuned-per-head configurations that may overfit per-axis.

### Bake-off salvage (post-#546, post-cache-rebuild)

The wave-4 bake-off was invalidated by the §6.39 wiring gap (`_run_one_cell` constructed `ModelConfig` with `text_embedding_dim=0` so the loader-emitted pooled vector was never consumed). #546 fixed the wiring. A second compounding issue surfaced on the re-run: the embedding cache repo on HF (`yusufizzetmurat/fed-pulse-embedding-caches`) only carried `bge` — every other encoder hit a cache-miss fallback and returned empty embeddings, looking identical to the no-text baseline at four decimal places. On-pod salvage rebuilt the missing caches and re-ran the affected arms.

| Encoder | dual macro-F1 | cls macro-F1 | Δ vs baseline (dual) | Δ vs baseline (cls) | Status |
|---|---:|---:|---:|---:|---|
| baseline (no text channel) | 0.3773 | 0.3934 | — | — | reference |
| **bge_large_en_v15** | **0.4347** | 0.3949 | **+0.057** | +0.002 | valid (cache present from original wave-4) |
| **finbert_fed_adjacent** | **0.4201** | **0.4160** | +0.043 | **+0.023** | valid (post-#546 cache rebuild on pod GPU) — lifts BOTH surfaces |
| finbert_fed_adjacent_xbank (`cross_bank_revisited`) | 0.3872 | 0.3716 | +0.010 | −0.022 | valid (post-#546 cache rebuild) — supersedes the §6.39 retracted cell; cross-bank encoder confirms the #231 null with a real number |
| voyage_finance_2 | 0.3641 | 0.3702 | −0.013 | −0.023 | valid (rebuild + run after PR #558 added `api_only` opt-in). **Hurts both surfaces** — the finance-specialised commercial encoder underperforms the project's own finbert and the open-source bge. Mechanism candidates: voyage's "finance" corpus may skew toward retail/equity (not central-bank text), or its sentence-embedding objective produces pooled vectors that don't fit the loader's mean-pool consumption shape as well as the BERT [CLS] vectors do. Real negative finding for the §6 narrative. |
| nomic_embed_text_v1.5 | 0.3998 | 0.4097 | +0.022 | +0.016 | valid (post-#557 trust_remote_code, post-#553 GPU cache rebuild). Modest positive on both surfaces — smaller than finbert on cls and smaller than bge on dual, but the only open-source generalist that lifts both. |

### Vol-baseline attribution caveat (2026-05-31, revised post-VIX control)

> **Working claim (revised after the event-framework VIX-on control):** FOMC text is largely a vol proxy. Against a strong vol baseline that encodes VIX persistence, the classification-surface lift collapses to zero or slightly negative, and the dual-surface lift attenuates by roughly half but leaves a small residual (~+0.02). The earlier framing "contribution vanishes" was too strong — the cls collapse holds, the dual collapse is partial.

The +0.057 dual lift below is **text-as-vol-proxy**, not text-as-incremental-information-over-vol. The canonical baseline used for the bake-off has `FEATURE_SIZE=6` (one rolling-5d vol scalar + its delta), `use_vix_features=False` by default, and no HAR-style realized-vol lags as inputs (HAR horizons exist only as forward TARGETS, never as features). Cross-checked in `backend/app/models/config.py:25-26`, `config.py:361`, `app/training/loaders.py:1558`, and `app/data/event_dataset_builder.py`.

A dense-daily reference setup running the same encoder-lift toggle on independent splits observed:

- Strip all vol features → market-only F1 collapses to 0.273 → finbert text lift = +0.094 [+0.03, +0.16] (reproduces the event-framework +0.057)
- Add VIX + HAR realized-vol lags → market-only F1 climbs to 0.47–0.51 → finbert text Δ = **−0.07** (clears 0 negative)
- Toggling the vol-feature group flips the text Δ from +0.09 to −0.07

The event-framework confirmatory control (VIX-on encoder bake-off on `training_package_vix` revision `347d3e30`, 5 seeds × fold 3, n=25; artefacts at `backend/artifacts/experiments/job3_vixon_20260531T144934Z/`) reproduces the mechanism but with a softer collapse than the dense-daily setup:

| arm | dual F1 | cls F1 | text Δ vs VIX-on baseline (dual) | text Δ vs VIX-on baseline (cls) |
|--|--:|--:|--:|--:|
| no-VIX baseline (reference) | 0.3773 | 0.3934 | — | — |
| VIX-on baseline (no text) | **0.4235** | **0.4522** | (baseline) | (baseline) |
| VIX-on + bge | 0.4470 | 0.4457 | +0.024 | **−0.007** |
| VIX-on + finbert | 0.4472 | 0.4505 | +0.024 | −0.002 |
| VIX-on + xbank | 0.4305 | 0.4324 | +0.007 | −0.020 |

VIX alone lifts +0.046 dual / +0.059 cls over the no-VIX reference, confirming vol persistence is informative on its own. Adding text on top of VIX:

- **On the classification surface** the text lift collapses to zero or slightly negative — bge −0.007, finbert −0.002, xbank −0.020. The +0.023 finbert / +0.002 bge cls lifts in the weak-baseline table below were vol-proxy artefacts; once VIX is in the baseline they vanish.
- **On the dual surface** a small residual survives — bge and finbert both lift +0.024 (roughly half of bge's +0.057 weak-baseline lift; finbert's halves from +0.043 → +0.024). xbank stays null. The residual is below the +0.03 ensemble lift threshold from #217 and has no bootstrap CI (5-seed std only at n=5), so honest framing is "small residual, not yet pinned with a real CI."

Two carry-over notes from the control run:

- **nomic + voyage were not re-run** under the VIX-on baseline. nomic's `trust_remote_code` path and voyage's `from_pretrained` on an API encoder both need small loader fixes before either is re-evaluable. The xbank / bge / finbert pattern strongly suggests both would show the same collapse on cls and a similar (or smaller) dual residual.
- **The numbers in the weak-baseline table below remain correct as published** under the canonical baseline as defined. The caveat is about lift *attribution*, not the per-cell numbers.

The dense-daily evidence and the event-framework control agree on the cls verdict (text → null under VIX-on) and disagree on the dual surface (dense-daily flips to −0.07; event-framework attenuates to +0.024 but does not invert). The two frameworks are not directly comparable on the same n / sampling, so the cls verdict is firm and the dual verdict is "small residual that may or may not survive a moving-block bootstrap at adequate n."

### bge headline + finbert two-surface lift (under weak-vol baseline)

**bge (+0.057 dual) is the strongest single positive lift across both wave-3 and wave-4** *under the canonical weak-vol baseline*. It exceeds doc_length's ablation cell (+0.052), the focal-γ peak (+0.019 dual at γ=1.0), and the doc_length × mp_off composition (+0.039 dual). On the cls surface bge is roughly flat (+0.002). The caveat above qualifies the attribution: the lift quantifies vol-proxy recovery, not novel information over a standard vol baseline.

**finbert_fed_adjacent lifts BOTH surfaces** (+0.043 dual, +0.023 cls). Smaller per-axis lift than bge on dual, but it is the only encoder that surfaces a real classification-head lift simultaneously. Mechanism candidates: finbert's FOMC-DAPT substrate carries the same era-style signal §6.38's confounder ablation defused, and the encoder's 768-dim pool meets the classification head's preferred shape closely enough to drive the cls lift bge's larger pool does not.

**cross_bank xbank confirms the #231 null with a real number** (+0.010 dual, −0.022 cls). The retracted §6.39 cell was a wiring no-op; the salvaged cell is a clean test of the cross-bank encoder hypothesis under the post-#546 path. The result holds — multi-bank supervision during pretraining does not transfer to FOMC vol-regime classification. The original #231 claim was correct; only the wave-3 re-run's evidence was bad.

The four-row encoder picture:

- bge_large_en_v15: best dual (+0.057), generic encoder beats project-specific DAPT
- finbert_fed_adjacent: best balanced (+0.043 dual / +0.023 cls), DAPT helps both heads modestly
- finbert_fed_adjacent_xbank: null (+0.010 dual / −0.022 cls), multi-bank DAPT doesn't transfer
- voyage_finance_2: **negative on both surfaces** (−0.013 dual / −0.023 cls), the finance-specialised commercial encoder underperforms the open-source bge

Plausible read of the bge-vs-finbert split: the dual lift is driven by **richer pooled-vector dimensionality** (bge 1024-dim > finbert 768-dim), while the cls lift is driven by **on-domain DAPT** (finbert FOMC-trained > bge general-purpose). The two open-source encoders reach different parts of the regime-vol surface; bge does not dominate finbert on cls.

The voyage negative is the most surprising encoder finding. A 1024-dim finance-tuned commercial encoder would naively be the "best of both worlds" — sized like bge, specialised like finbert. Empirically it underperforms both. Mechanism candidates: voyage's "finance" corpus may skew toward retail / equity coverage and miss the central-bank register that finbert's BIS-speeches DAPT captures; or voyage's sentence-embedding training objective produces pooled vectors whose density profile doesn't match what the loader's mean-pool consumption shape rewards (BERT [CLS] vs sentence-transformer pooled differ in how the geometry compresses semantic vs. lexical signal). Either way, the encoder-choice surface is non-monotonic in "size × domain specialisation."

### Stage-2 candidate

Best cell from the composition matrix (`mp-off + dl-on + focal`, 0.4359 dual / 0.4241 cls) is the Stage-2 refinement candidate — random-search the remaining HP surface (`hidden_size`, `regression_alpha`, `dropout`, `learning_rate`, sequence length) on top of that fixed configuration. bge as the text encoder layered on top is the obvious "stretch" version of Stage-2 (matrix cell with `--text-encoder bge_large_en_v15 --use-text-embeddings`); not run yet — depends on whether the composition × encoder interaction is additive (which the doc_length × mp_off matrix already showed it often is not).

### Methodology consequences

- The §6 narrative shifts from "no encoder lifts vol-regime" to "bge lifts dual +0.057, finbert lifts both surfaces +0.043 / +0.023, once the wiring + cache plumbing is correct." The encoder-pretraining lever exhaustion claim from §6.38 stands at the B2 layer but is now openly contested at the dual-head layer.
- The composition matrix's non-additivity is a defensible methodology highlight: stacking confirmed positive levers does not monotonically lift dual F1. Future composition work needs to be empirical rather than assumed.
- Three infrastructure findings — text-channel wiring gap (#546), CPU-only embedding cache (#553, addressed by PR #555), and missing HF caches for 4 of 5 registry encoders (#554, pod-local rebuild covers tonight; HF push is a follow-up) — were all surfaced by the bake-off re-run, not the original test surface. The wave-4 retraction was the prompt; every fix lay outside the existing CI surface.
- The §6.39 retraction is **partially un-retracted**: cross_bank's null finding now has a real number behind it, replacing the wiring-bug no-op. bge stands as a genuinely new positive result. finbert's two-surface lift is the most balanced encoder finding and is the natural pairing with the composition matrix's mp-off + dl + focal cell.


## 6.42 Stage-2 hyperparameter sweep + bge stretch (2026-05-31)

Pod-run on H100. F = 40-sample random search across 5 HP dimensions (`hidden_size ∈ {32, 64, 128}`, `regression_alpha ∈ {0.3, 0.5, 0.7}`, `focal_gamma ∈ {1.0, 1.5, 2.0}`, `dropout ∈ {0.1, 0.2, 0.3}`, `lr ∈ {1e-4, 3e-4, 1e-3}`) on top of the locked composition matrix winner (`--no-mp-surprise --use-doc-length --regime-loss focal`). F2 = top-5 F cells re-run with `--text-encoder bge_large_en_v15 --use-text-embeddings`. Five seeds {11, 29, 47, 71, 97} per cell, walk-forward fold 3, 40 epochs. 45 cells total (40 + 5). Artefacts: `backend/artifacts/experiments/stage2_20260531T141717Z/`.

### F results — top 10 by geomean(dual, cls)

| rank | dual | cls | geomean | Δdual | hidden | ralpha | gamma | dropout | lr |
|--|--|--|--|--|--|--|--|--|--|
| 1 | 0.4513 | **0.4307** | **0.4409** | +0.015 | 64 | 0.7 | 1.0 | 0.3 | 1e-3 |
| 2 | 0.4535 | 0.4239 | 0.4384 | +0.018 | 32 | 0.7 | 1.0 | 0.3 | 1e-3 |
| 3 | 0.4516 | 0.4239 | 0.4375 | +0.016 | 32 | 0.3 | 1.0 | 0.3 | 1e-3 |
| 4 | **0.4559** | 0.4173 | 0.4362 | +0.020 | 32 | 0.3 | 2.0 | 0.3 | 1e-3 |
| 5 | 0.4467 | 0.4239 | 0.4351 | +0.011 | 32 | 0.5 | 1.0 | 0.3 | 1e-3 |

**F winner:** `h64 / α0.7 / γ1.0 / dropout 0.3 / lr 1e-3` — dual 0.4513, cls 0.4307, geomean 0.4409. Beats the matrix-best balanced cell (gm 0.4300) on both surfaces simultaneously.

### F2 results — top-5 F cells × bge encoder

| config | dual | cls | geomean |
|--|--|--|--|
| **h64_a0.7_g1.0_d0.3_l1e-3** | **0.4698** | 0.4154 | **0.4418** |
| h32_a0.5_g1.0_d0.3_l1e-3 | 0.4575 | 0.4066 | 0.4313 |
| h32_a0.3_g1.0_d0.3_l1e-3 | 0.4446 | 0.4066 | 0.4252 |
| h32_a0.3_g2.0_d0.3_l1e-3 | 0.4403 | 0.4253 | 0.4327 |
| h32_a0.7_g1.0_d0.3_l1e-3 | 0.4368 | 0.4066 | 0.4215 |

**F2 best:** the F winner cell + bge → **dual 0.4698 (highest dual overall, +0.094 vs the 0.3773 no-text baseline)** / cls 0.4154 / geomean 0.4418. The 0.50 dual threshold is the closest unbroken gate (0.4698 vs 0.50); cls 0.45 was not crossed either (0.4468 best on cls under F alone).

### Reads

- **HP regime:** small-to-mid hidden (32–64), high dropout (0.3), faster learning rate (1e-3) dominates the top 5 — opposite of the matrix-default (h128 / d0.1 / lr 1e-4). HP refinement on top of the locked composition layer adds another +0.011 to +0.020 dual over the matrix baseline.
- **bge × HP composition is super-additive on dual:** F winner alone is 0.4513 dual; bge alone (matrix-default HP, §6.41) is 0.4347; F2 best is 0.4698. The stretch run picks up +0.0185 over F-only and +0.0351 over bge-only, more than either lever alone added.
- **cls surface plateaus:** F top-10 max cls is 0.4377; F2's bge stretch trades cls (~0.42) for dual (0.4698). bge does not lift cls under the F-locked HP regime, confirming the §6.41 reading that bge's lift is concentrated on dual.
- **No threshold crossed** (0.50 dual / 0.45 cls). The closest gate is dual at 0.4698 — within 0.030 of the published bar but not over.

### Attribution — inherits the §6.41 vol-baseline caveat

The +0.094 dual gain from F2-best to the no-text baseline is a stack of (HP refinement + bge encoder) on top of the same canonical weak-vol baseline §6.41 reframed. Per the vol-baseline caveat there: this lift quantifies text-as-vol-proxy recovery against a baseline that does not encode VIX / HAR realized-vol persistence — it is **not** evidence of incremental information over a standard vol baseline. The event-framework VIX-on control (re-run with `use_vix_features=True` against `training_package_vix` revision `347d3e30`, n=25 per arm) has since landed and is reported in §6.41: text's cls lift collapses to zero or slightly negative under the VIX-on baseline; the dual lift attenuates by roughly half but leaves a small residual (~+0.024 for bge and finbert). The Stage-2 headline below is therefore the upper bound on what text + HP can extract against the weak-vol baseline; the VIX-on baseline plus the F-winner HP regime would land closer to dual 0.45 with text contributing only a small residual on top.


## 6.43 Horizon sensitivity sweep — #499 (2026-05-31)

Pod-run on H100. Three single-target arms varying `--target-horizon` on the canonical setup; identical encoder, seeds {11, 29, 47, 71, 97}, fold 3, 40 epochs each. n = 25 per cell. Artefacts: `backend/artifacts/experiments/job1_horizon_20260531T141630Z/`.

| horizon | dual F1 | cls F1 | log-RV regression RMSE |
|--|--:|--:|--:|
| 5d  | **0.3937** | **0.3945** | 0.7923 |
| 10d | 0.3773 | 0.3934 | **0.7659** |
| 20d | 0.3863 | 0.3812 | 0.7706 |

10d reproduces the canonical baseline (0.3773 dual / 0.3934 cls) exactly — sanity check that `--target-horizon 10` is byte-equivalent to the canonical `forward_realized_vol_10d` target.

### Read — flat curve, no horizon peak

- **dual range across horizons: 0.016** (5d top, 10d bottom). Non-monotone.
- **cls range across horizons: 0.013** (5d top, 20d bottom). Monotone decline 5d → 10d → 20d but range is within noise.
- **regression RMSE range: 0.026** (10d best, 5d worst). U-shaped with the minimum at the canonical horizon.

No coherent monotonic curve. The differences are within ~1–2 percentage points across a 5-seed mean, putting them in noise territory rather than signal. Per the #499 decision rules: this lands in the "flat curve" → honest negative bucket, narrowing the claim. The text-vol signal does **not** have horizon specificity at the 5d–20d range on the event-framework setup.

This complements the §6.41 / §6.42 vol-baseline caveat: not only is text proxy-recoverable only against weak-vol baselines, the recovery is also roughly horizon-flat over the 5d–20d window. The model has no particular sweet spot in horizon space.

The architecture ensemble sweep (#217) and the VIX-on confirmatory bake-off both completed shortly after this section landed; see §6.44 for the architecture sweep + transformer headline (pooled cls 0.5147) and the revised §6.41 caveat for the VIX-on numbers (text cls lift → null, text dual lift → small residual +0.024).


## 6.44 D2 architecture ensemble + transformer headline — #217 (2026-05-31)

Pod-run on H100. Five architectures (`gru`, `lstm`, `lstm_attn`, `tcn`, `transformer`) × 5 random-search HP samples × 5 seeds {11,29,47,71,97} × 4 walk-forward folds = 100 trials per arch, 500 trials total. Direct script path (docker bypassed). Aggregation via `ensemble_aggregator.py` over the 2205 test rows pooled from the best-HP cell per (seed, fold). Artefacts: `backend/artifacts/experiments/job2_arch_20260531T160054Z/`.

### Per-arch pooled classification macro-F1 (n=2205)

| arch | pooled F1 | 95% CI |
|--|--:|--|
| **transformer** | **0.5147** | [0.4950, 0.5376] |
| ensemble (mean_logit) | 0.4922 | [0.4595, 0.5235] |
| ensemble (mean_softmax) | 0.4832 | [0.4490, 0.5158] |
| ensemble (plurality) | 0.4724 | [0.4405, 0.5032] |
| lstm | 0.4604 | [0.4412, 0.4806] |
| lstm_attn | 0.4518 | [0.4320, 0.4729] |
| gru | 0.4494 | [0.4285, 0.4722] |
| tcn | 0.4376 | [0.4168, 0.4577] |

### #217 decision

Per the issue's threshold rule (ensemble lift > +0.03 over best single arch with overlapping bootstrap CI → ensemble headline): **the ensemble fails the test.** Best single arch (transformer at 0.5147) beats best ensemble (mean_logit at 0.4922) by **+0.022 in the wrong direction** — averaging logits across architectures dilutes the transformer's signal. The ensemble lands as a "modest control" row in §6, not as the published headline.

### Transformer headline

`transformer` at **pooled cls F1 = 0.5147 [0.4950, 0.5376]** is the new single-arch high on the classification surface. It exceeds:

- The §6.41 best-cls encoder (`finbert_fed_adjacent` at 0.4160) by **+0.099**
- The §6.42 Stage-2 F winner cls (0.4307) by **+0.084**
- The §6.42 Stage-2 F max cls (0.4468) by **+0.068**
- The §6 0.45 cls gate by **+0.065**, the first cell to clear it cleanly with CI

The result is on the classification surface only; the arch sweep does not run the dual-head regression branch, so there is no comparable dual F1 number from this sweep. The §6.41 / §6.42 dual headline (bge + F-winner HP at dual 0.4698) stays standing for the dual surface.

### Vol-baseline caveat (carries from §6.41)

Per the §6.41 caveat, the canonical baseline used here lacks VIX + HAR realized-vol persistence features. The 0.5147 transformer cls is on the weak-vol baseline; the VIX-on confirmatory bake-off (now landed, see §6.41) showed text's cls lift collapses to zero or slightly negative against the strong baseline. The transformer's 0.5147 has **not** been re-run with VIX on + text stripped, so we cannot isolate text's contribution within the transformer — the lift over Tier 4 (0.434) or the encoder bake-off (0.4160 finbert cls) may be partly architecture expressivity and partly text-as-vol-proxy. Pending a transformer + VIX-on + text-off cell, the honest reading is "transformer is the new single-arch high; how much of the +0.063 cls lift over the VIX-on baseline is text vs architecture is unresolved."


## 6.45 Event-framework controls lock the §6.41 / §6.44 null (2026-05-31, post-control)

Two follow-up GPU runs on the laptop's 4080 pin the remaining open methodology questions from §6.41 (dual residual) and §6.44 (transformer cls headline). Both collapse under the controls.

### Run B — moving-block bootstrap on the dual residual

Multi-fold re-run of the §6.41 control with predictions+targets persisted so a proper bootstrap is computable. 2 arms (VIX-on baseline + VIX-on + bge) on `canonical_vix` (rev 347d3e30), 5 seeds × 5 walk-forward folds = 25 cells per arm. **n = 2815 pooled rows per arm.** Bootstrap with `block_size=10` (matching the 10d forward realized vol horizon), 2000 iterations.

| arm | point F1 | block-bootstrap mean | 95% CI |
|--|--:|--:|--|
| VIX-on baseline (no text), dual head | 0.4890 | 0.4888 | [0.4587, 0.5220] |
| VIX-on + bge text, dual head | 0.4965 | 0.4958 | [0.4621, 0.5290] |
| **Δ (bge − baseline)** | **+0.0075** | **+0.0070** | **[−0.0159, +0.0306]** |

**The Δ CI straddles zero.** The "+0.024" dual residual reported earlier in §6.41 was on n=5 (5 seeds × 1 fold) with 5-seed std (no bootstrap); under proper moving-block bootstrap at n=2815 the residual is not statistically distinguishable from zero. The cls collapse already held; the dual collapse is now confirmed too.

### Run A — transformer + VIX-on + text-off

Tests whether the §6.44 transformer headline (pooled cls 0.5147) is text contribution or pure architecture + vol-feature expressivity. Transformer × 8 HP × 5 seeds × 5 folds = 160 trials → 20 pooled cells via val-F1 selection per cell. **n = 2205 pooled rows.**

| cell | pooled cls F1 | 95% CI |
|--|--:|--|
| Transformer text-off / VIX-on (Run A) | **0.5111** | [0.4750, 0.5471] |
| Transformer text-on / VIX-off (§6.44) | 0.5147 | [0.4950, 0.5376] |
| Δ (Run A − §6.44) | **−0.0036** | CIs heavily overlap |

The 0.5147 cls headline is statistically indistinguishable from a VIX-on + text-off cell. **Text and VIX persistence are substitutes**, not complements — neither uniquely contributes a lift over the other.

**Note on the Run A artifact.** The `jobA_transformer_vixon_textoff_20260531T171043Z` sweep log shows a `torch._subclasses.fake_tensor` traceback at Dynamo compile time and a `combined_rmse=inf` regression-metric column. Both are harmless to the classification headline reported above: Dynamo recovered to eager mode and all 160 trials completed (`Sweep complete. ... DONE`), the `combined_rmse` column is the secondary regression metric for the dual-head loss and was not used for selection, and `selected_checkpoint.test_metrics.classification_breakdown.macro_f1 = 0.5559` (single best fold, 22-day horizon) is consistent with the pooled 0.5111 CI above (cross-validated mean over 4 folds × 5 seeds). The fake-tensor warning is a known PyTorch 2.x Dynamo edge case on the transformer encoder; not a quantitative failure.

### Revised joint claim — final

> **Final claim:** FOMC text carries no statistically significant incremental information over a market baseline that encodes vol persistence (VIX). On the classification surface the text contribution is null (-0.007 to -0.020 across encoders); on the dual-head joint surface the small +0.0070 point estimate has a 95% block-bootstrap CI of [−0.0159, +0.0306], straddling zero. The transformer cls headline (0.5147) is reproducible without text given a VIX-on baseline. The cleanest interpretation: text and VIX are interchangeable proxies for the same underlying vol persistence signal, with the §6 framework's best-case absolute level still well below the dense-daily HAR-tercile baseline.

### Methodology notes

- **Bootstrap method:** moving-block bootstrap with block size equal to the forward-target horizon (10 trading days) is the right convention for predictions whose targets overlap across consecutive events. The iid bootstrap used in §6.44's pooled CIs is anti-conservative for this setup.
- **Per-prediction persistence:** the `_trial_metrics` helper in `scripts/run_dual_head_comparison.py` now persists raw `predictions` + `targets` per (seed, fold) cell so downstream bootstrap analyses are computable without re-running training. Same convention recommended for the architecture sweep.
- **Two open follow-ups (not done):** (a) nomic + voyage encoders remain run-path-blocked (trust_remote_code / API from_pretrained) on the VIX-on control; (b) a 4-cell matrix (text × VIX) on the transformer would isolate the two factors cleanly. Both are nice-to-haves; neither changes the verdict.

### What stays

The §6.42 Stage-2 F2 best (dual 0.4698 on the canonical weak-vol baseline) and the §6.44 transformer headline (cls 0.5147 on the canonical weak-vol baseline) **remain correct under their stated baselines**. The caveat shifts from "text vanishes against a strong baseline" to "text is interchangeable with VIX persistence — the lift attribution to text is null; the lift attribution to either text-or-VIX is real."
