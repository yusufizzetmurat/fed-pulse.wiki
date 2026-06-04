# Models and Methods

Models, encoders, and feature blocks that ship in the project, with the empirical claims that survived re-baselining. Retired roads are cited at the end.

---

## 1. Result

Text does **not** predict at forecast resolution. The earlier "rich market features dominate; text is a small substitutable lift" reading (§8, Tier 3 row) is withdrawn under the null re-confirmation across multiple independent tests. HAR + market features drive the forecasters. FOMC text serves as a description layer (multi-axis stance, semantic diff, per-sentence XAI, historical analogs) and does not feed the price or vol forecast.

### HAR-tercile is the strongest classifier

Three-class forward-RV regime (Low / Medium / High) from HAR's continuous forecast bucketed into terciles. Pooled walk-forward macro-F1 (n = 1999):

| Horizon | HAR-tercile | Market-only | Fused text + market |
| --- | ---: | ---: | ---: |
| 1-day | **0.687** | 0.608 | 0.592 |
| 1-week | **0.685** | 0.684 | 0.675 |
| 1-month | **0.654** | 0.620 | 0.582 |

Random floor 0.333, majority floor 0.18. HAR-tercile beats both market-only and text-plus-market fusion at every horizon.

### Text is a measured drag at the headline horizon

Block-bootstrap 95% CI on the text-vs-market incremental contribution at h = 1, across four independent encoders:

| Encoder | 95% CI on text contribution |
| --- | --- |
| `finbert_fed_adjacent` | `[−0.020, −0.007]` |
| `bge-large` | `[−0.026, −0.012]` |
| `e5-large` | `[−0.021, −0.009]` |
| `gte-large` | `[−0.023, −0.010]` |

Every encoder CI excludes zero on the negative side. A small positive flicker for `finbert_fed_adjacent` at h = 22 (`[+0.009, +0.050]`) fails encoder-invariance, sits barely positive on two encoders, straddles zero on the other two, and dissolves under the calendar-fair baseline.

### Three independent confirmations of the null

- Daily n = 1999 corpus (block-bootstrap CI table above).
- LoRA end-to-end fine-tune on FOMC text: McNemar p = 0.92 vs market baseline (failure to reject equivalence; detail in [Retired roads](#9-retired-roads)).
- Intraday n = 167 frame where text actively hurts (settled in the late-fusion rebuild).

### The forecasting edge is HAR + the QLIKE-DLq ensemble

QLIKE-loss numbers beat HAR ~10% on each horizon. Conformal 80% / 90% bands; empirical 90% coverage 85-92%. Volume head ships in the same shape (HAR baseline + market features). Text features are not in either model's input.

The product surface keeps this separation explicit. Forecast cards carry measured macro-F1 / QLIKE / R² chips. Text panels carry none and never imply they feed the price or vol forecast.

---

## 2. Forecaster architectures

### 2.1 Registered backbones

Eight backbones are dispatched through `app.models.factory.build_forecaster(config)` (`backend/app/models/factory.py`, list in `backend/app/models/config.py::FORECASTER_ARCHITECTURES`). All share the input contract `(batch, seq_len, in_dim)` and emit `(batch, output_size)`.

| Architecture | Core | Notes |
| --- | --- | --- |
| `lstm` | `nn.LSTM` | Default recurrent core. |
| `lstm_attn` | `nn.LSTM` + `RecurrentSequenceAttention` | Additive-attention pool replaces `output[:, -1, :]`. |
| `gru` | `nn.GRU` | Same hyperparameters as the LSTM core. |
| `tcn` | `TemporalConvNet` (2 dilated convs, residual) | Causal padding via right-crop. |
| `transformer` | `SmallTransformer` (2 layers, 4 heads, sinusoidal PE) | `hidden_size % num_heads == 0` enforced. |
| `dlinear` | DLinear (trend + seasonal decomposition) | Pinned to `SEQUENCE_LENGTH = 20`. |
| `informer` | ProbSparse self-attention + transformer-style FFN, 2 encoder layers | Zhou et al., AAAI 2021. `d_model=64`, `n_heads=4`, `factor=5`. |
| `tft` | Per-timestep Variable-Selection Network over features + GRN gating + 4-head self-attention | Lim et al., 2021. Excluded from the canonical sweep per ADR 0020 (generic classifier head strips the native quantile-output + VSN inductive bias). |

The `flat_mlp` variant (research-only, issue #327 Arm B) drops the sequence wrap and mean-pools the market window across the sequence axis. Fair comparator for the LSTM-on-broadcast baseline.

### 2.2 Architecture sweep results

100 cells (5 encoders × 5 walk-forward folds × 5 seeds) at the canonical training package `tp_v2_sprint1_2026_05_15_sentiment_market_core_v1.0`. Random-search HP subset (M = 50, seed 42).

Best single-architecture pooled classification macro-F1 (n = 2205), from the #217 D2 ensemble sweep (`backend/artifacts/experiments/job2_arch_20260531T160054Z/`):

| Architecture | Pooled F1 | 95% CI |
| --- | ---: | --- |
| **`transformer`** | **0.5147** | [0.4950, 0.5376] |
| ensemble (mean_logit) | 0.4922 | [0.4595, 0.5235] |
| ensemble (mean_softmax) | 0.4832 | [0.4490, 0.5158] |
| `lstm` | 0.4604 | [0.4412, 0.4806] |
| `lstm_attn` | 0.4518 | [0.4320, 0.4729] |
| `gru` | 0.4494 | [0.4285, 0.4722] |
| `tcn` | 0.4376 | [0.4168, 0.4577] |

Ensemble lift across architectures fails the #217 threshold (> +0.03 over best single arch with overlapping CI). The transformer single-arch headline stays canonical on the classification surface.

### 2.3 QLIKE-DLq ensemble (per asset)

Conformal bands + asset-specific calibration:

- Per-asset cells: `^GSPC`, `^NDX`, `^DJI`.
- Conformal 80% / 90% bands with split-conformal Lei-Wasserman finite-sample correction (`backend/app/evaluation/conformal.py`).
- Empirical 90% coverage 85-92% across folds.
- Beats HAR baseline by ~10% QLIKE on each horizon (1d / 1w / 1m).

### 2.4 HAR-tercile classifier

Per-fold quantile cutoffs fitted on the train slice via `app.data.quantile_labels.compute_bin_edges`. Macro-F1 at h = 1 = **0.687** pooled across folds (table at [§1](#1-result)).

---

## 3. Text encoders

### 3.1 Encoder bake-off

Headline NLP table on the in-domain stance classifier surface (post-fix re-run on 2026-06-02, execution `execution_20260602T091722Z`, run write-up in `docs/research/nlp-baseline-bakeoff-2026-06-02-rerun.md`):

- ZiweiChen FinBERT-FOMC: macro-F1 **0.5082 ± 0.0062**
- ProsusAI FinBERT: macro-F1 **0.4967 ± 0.0069**

Earlier v3 numbers (pre-#591/#594 stance-classifier serving fix, 2026-05-15 bake-off, 5 encoders × 4 folds × 5 seeds with block-bootstrap CIs):

| Rank | Encoder | macro-F1 [95% CI] |
| ---: | --- | --- |
| 1 | `finbert` | 0.637 [0.620, 0.654] |
| 2 | `fomc_roberta` | 0.632 [0.616, 0.648] |
| 3 | `finbert_fed_adjacent` | 0.627 [0.612, 0.641] |
| 4 | `bert_base_fed_adjacent` | 0.622 [0.593, 0.642] |
| 5 | `bert_base_uncased` | 0.618 [0.598, 0.638] |

Per-class: neutral dominates (~0.71+); dovish is weakest (~0.56-0.60). Class imbalance is a corpus property, not an encoder property. Top encoders CI-overlapped across both runs. `fomc_roberta` carries a data-contamination flag against TDW that must travel with the number.

### 3.2 Survivors under block-bootstrap

On the downstream regime-vol target with the post-#546 text-channel wiring fix (cache-rebuilt encoders run against the canonical training package):

| Encoder | dual F1 | cls F1 | Δ dual vs no-text | Δ cls vs no-text | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline (no text channel) | 0.3773 | 0.3934 | — | — | reference |
| `bge_large_en_v15` | 0.4347 | 0.3949 | **+0.057** | +0.002 | strongest single dual lift |
| `finbert_fed_adjacent` | 0.4201 | 0.4160 | **+0.043** | **+0.023** | only encoder lifting both surfaces |
| `finbert_fed_adjacent_xbank` | 0.3872 | 0.3716 | +0.010 | −0.022 | confirms #231 cross-bank null with a real number |
| `voyage_finance_2` | 0.3641 | 0.3702 | −0.013 | −0.023 | negative on both surfaces |
| `nomic_embed_text_v1.5` | 0.3998 | 0.4097 | +0.022 | +0.016 | modest positive on both surfaces |

**Vol-baseline caveat.** The canonical baseline used for this bake-off has `FEATURE_SIZE = 6` (one rolling-5d vol scalar + delta), `use_vix_features=False` by default, and no HAR-style realized-vol lags as inputs. Under the event-framework VIX-on confirmatory bake-off (5 seeds × 5 folds, `training_package_vix` rev `347d3e30`, moving-block bootstrap at n = 2815, block_size = 10):

| Arm | dual F1 | cls F1 | text Δ vs VIX-on baseline (dual) | text Δ (cls) |
| --- | ---: | ---: | ---: | ---: |
| no-VIX baseline | 0.3773 | 0.3934 | — | — |
| VIX-on baseline (no text) | 0.4235 | 0.4522 | (baseline) | (baseline) |
| VIX-on + bge | 0.4470 | 0.4457 | +0.024 | −0.007 |
| VIX-on + finbert | 0.4472 | 0.4505 | +0.024 | −0.002 |
| VIX-on + xbank | 0.4305 | 0.4324 | +0.007 | −0.020 |

Moving-block bootstrap on the dual residual: `+0.0070 [−0.0159, +0.0306]`, straddling zero. Cls collapse holds; dual residual is not statistically distinguishable from zero. Text and VIX persistence are interchangeable proxies; neither uniquely contributes.

### 3.3 The xbank-DAPT canonical encoder

`finbert_fed_adjacent_xbank_dapt` is the canonical retrieval-role encoder pinned at revision `20260525T185524Z_s11`:

- Substrate `bis_xbank`: 150k pairs (~142k BIS speeches + ~7.5k cross-bank reformatted as consecutive-sentence pairs).
- Recipe: ProsusAI/finbert → 2 epochs MLM+NSP, batch = 32, lr = 2e-5, block = 256, seed = 11.
- Wall-clock: 39 min 26 s on a 4080.
- Loss curve: 6.08 (step 200) → 2.27 (final). `train_loss` epoch-averaged 2.679.
- Checkpoint: `data/artifacts/continued_pretraining/finbert_fed_adjacent_xbank_dapt_20260525T185524Z_s11/checkpoint`.

The encoder is the foundation for the retrieval head (#294/#329) and the trajectory model (#296), not the headline regime classifier, where it gave a null on the vol-regime target (`finbert_fed_adjacent_xbank_dapt` macro-F1 **0.4183 ± 0.053**, −0.036 vs baseline). The substitute-not-complement reading from #231 (`finbert_fed_adjacent_xbank_aux_weighted` 0.4297 [0.414, 0.447], `finbert_fed_adjacent_xbank_aux_stance_masked` 0.4066 [0.391, 0.424]) holds at both the supervised-fine-tune layer (Bundle A.2) and the unsupervised-pretrain layer (Bundle A.4). No configuration inside the cross-bank corpus lifts vol-regime macro-F1 over the FOMC-only encoder.

---

## 4. Multi-axis text classifier

### 4.1 Architecture

`backend/app/models/text_multi_axis_classifier.py` wraps `AutoModel.from_pretrained(finbert_fed_adjacent)` and pools the `[CLS]` token from the last hidden state into a shared `MultiTaskHead` with three output branches:

| Axis | Output type | Coverage in `events.parquet` |
| --- | --- | --- |
| stance | 3-class (hawkish / dovish / neutral) | 100% (5461 rows) |
| certainty | 3-class (certain / uncertain / neutral) | 116 rows (gtfintechlab cross-bank only) |
| time | 4-class (forward / current / past / N/A) | populated on the cross-bank pool |

Factor and topic axes are retired per ADR 0018. Factor has 0% coverage in the canonical training package (the `gss_factor` source rows are not joined into `events.parquet`). The topic axis collapsed to a constant "macro" predictor because the only label in the supervised pool is `economic_indicator` from the CPI / NFP macro-event augmentation. The inference service gates the factor card on persisted training-pool coverage. `MultiAxisBlock.factor` stays `Optional` (since #78) so the wire contract is unchanged.

### 4.2 Loss + training

`backend/app/training/loss.py::MultiTaskLoss` takes four `(logits, targets, mask)` tuples per axis and applies per-axis weighted + masked cross-entropy. Rows whose mask is 0 contribute zero to that axis's loss. Default lambdas:

```
λ_stance = 1.0
λ_factor = 0.3
λ_certainty = 0.3
λ_topic = 0.3
```

The stance term keeps its full weight; auxiliary terms enter at 30% so they regularise rather than dominate. Per-axis inverse-frequency class weights fit on the train slice handle the 92% neutral / 60% balance imbalances.

### 4.3 Training data + first-run numbers

Reproduce with:

```
docker compose --profile gpu run --rm backend-gpu \
  python -m app.data.train_text_multi_axis_classifier \
    --training-package-id tp_v3_macro_aug_2026_05_23_sentiment_market_core_v1.1_epv1_v1.0 \
    --encoder-alias finbert_fed_adjacent \
    --epochs 4 --seed 97 --batch-size 16 --learning-rate 2e-5
```

~4 min on a single GPU, 5461 supervised rows split 85/15 train/val. Val accuracies (epochs 0-3):

| Epoch | Train loss | Val loss | Stance acc | Certainty acc | Topic acc |
| ----: | ---------: | -------: | ---------: | ------------: | --------: |
| 0 | 0.567 | 0.437 | 0.957 | 0.842 | 1.000 |
| 1 | 0.206 | 0.065 | 0.993 | 1.000 | 1.000 |
| 2 | 0.046 | 0.006 | 1.000 | 1.000 | 1.000 |
| 3 | 0.018 | 0.001 | 1.000 | 1.000 | 1.000 |

The 1.000 val accuracies on certainty and topic reflect the small val slice plus sparse-axis class imbalance. Stance is the only axis with meaningful 3-way discrimination, and the 92% neutral prior dominates there too.

Multi-task joint training on the forecaster backbone with the same loss landed as a documented null on the regime headline (stance-only baseline 0.4308; joint multi-task at λ_aux = 0.3 each = 0.4371; CIs overlap and std grew ~70%). The wiring stays in the codebase because the per-axis `/analyze` cards consume it. It is not pitched as a regime-headline lever.

---

## 5. Trajectory model

The trajectory head emits the next-stance probability given a history of past FOMC statements. Both LSTM and Transformer variants are supported via the `backend/app/trajectory/` package.

### 5.1 Pinned bundle revision

The canonical Transformer arm runs at 2 layers × 32 d_model × 4 attention heads against ~250 historical FOMC statements. The 768-d DAPT encoder embedding gives the cell ~50.6k parameters with the default cap.

Per ADR 0022 and PR #332:

- `assert_parameter_count_within_cap(model, cap=DEFAULT_PARAMETER_COUNT_CAP)` enforces the cap before training; default `cap = 75 000`.
- The historical 4×64 default (~250k params) is rejected by the cap. Running it requires `--no-param-cap` and a downstream sweep demonstrating the ≥ 5pp directional-accuracy lift threshold.
- `small_lstm_baseline` is capped at ≤ 5k parameters via `assert_param_count_within_cap(cap=DEFAULT_LSTM_PARAM_CAP)`.

### 5.2 Naive baselines on the canonical fold protocol

`backend/app/trajectory/baselines.py` publishes three predictors:

| Baseline | Definition |
| --- | --- |
| `previous_stance(history)` | echoes the last observed stance label |
| `rolling_majority(history, n=3)` | modal label over the last three real meetings, tie-broken by recency |
| `small_lstm_baseline(history)` | 1-layer × 16-hidden LSTM on stance-only sequences, ≤ 5k params |

`compare_against_transformer` writes the `lift_check` block into `metrics.json`. `TrajectoryResponse` carries `lift_vs_baseline: bool`, `delta_dir_acc: float | None`, `baseline_used: str | None`. The lift verdict is `True` iff the Transformer beats the strongest baseline by ≥ 5pp directional accuracy.

---

## 6. Retrieval / historical analogs

### 6.1 Encoder + index

- Encoder: `finbert_fed_adjacent_xbank_dapt` (the canonical retrieval-role encoder pinned at `20260525T185524Z_s11`).
- Index format: cosine top-K against pre-computed embeddings (`backend/app/retrieval/index.py`). `query(..., as_of_date=event_date)` enforces strict-prior matches at the index level.
- Self-match suppression by `text_hash` runs unconditionally inside the runtime singleton.

### 6.2 Top-K and similarity floor

K = 3 mirrors the analog-panel display top-K. The trainer summarises the same set of analog matches a human reviewer sees on the UI. Similarity floor = 0.40, matching the panel's `MIN_SIMILARITY` constant (ADR 0028). Both numbers live as constants in `app.retrieval`; the panel-side defaults are the single source of truth.

### 6.3 Pair-policy options (#329)

`backend/app/retrieval/train.py` accepts `--pair-policy {same_meeting, shared_axis}`:

- `same_meeting` (default, pre-#329 builder, preserved byte-identical).
- `shared_axis`: anchors are statements; positives are statements from a different meeting sharing at least one of `axis_stance` / `axis_factor` / `axis_topic`. First-axis-wins makes `positive_kind` deterministic across reruns. Same-day matches filtered at the builder layer.

Promotion contract: a new retrieval encoder is promoted to `role: retrieval` in `registry.yaml` only if recall@k beats the FinBERT-FedAdjacent cosine baseline at k = 1, k = 3, AND k = 5.

### 6.4 UI-only post-event vol bucket

The retrieval panel surfaces a coarse post-event vol bucket per analog hit at the UI layer only. It is NOT in the forecaster's input. Per the leakage audit, admitting an analog's post-event outcome would let the model read a lossy copy of its own target through the cosine-similarity gate. The `analog_features` block (`backend/app/training/retrieval_features.py`) writes 5 contextual scalars + 1 missing flag to the forecaster input (`analog_max_similarity`, `analog_mean_similarity`, `analog_similarity_dispersion`, `analog_count_above_floor`, `analog_max_stance_score`). All contextual, none derived from the analog's post-event move.

---

## 7. Credibility features

`backend/app/features/credibility.py` emits a 4-vector per event, joined onto the events parquet by `event_date` and threaded into the forecaster via `ModelConfig.credibility_features=True`.

| Field | Definition |
| --- | --- |
| `drift_score` | Cosine drift between the current statement and a rolling window of prior statements (vtasca FOMC archive embeddings via the encoder cache). |
| `realized_vs_stated_gap` | Pearson correlation of FOMC stance scalar against the effective fed-funds rate. |
| `market_implied_gap` | Scaled SEP − DGS5 / 4 clipped to `[-1, 1]`. The 5y constant-maturity yield against the Committee's longer-run SEP median. |
| `months_since_reversal` | Months since the most recent policy direction reversal (counted off `ff_target_prior` from `mp_surprises.parquet`). |

Aggregated by `compute_credibility_vector()`. When `credibility_features=True`, the 4-dim vector concatenates after the embedding adapter and broadcasts across the sequence. Default-off path is byte-identical and locked by `tests/unit/test_forecaster_credibility_features.py`. Live serving wires through `compute_credibility_for_inference(event_date)` so `/analyze` receives real four-axis numbers with the same contract the training-time loader follows. Zero-fallback fires only when the FRED cache or embeddings are missing.

---

## 8. Out-of-distribution detection

The `/analyze` sentiment block carries an OOD signal so a caller can tell when the input text sits inside the distribution the sentiment classifier was trained on (FOMC and Fed-adjacent text) versus when it lies outside (random news, recipes, code, gibberish). On out-of-distribution input the head still emits a label, but the label is no longer meaningful and the forecast cards downstream should be read with caution.

The response fields are `ood_energy`, `ood_threshold`, and `is_in_distribution`. They populate when a calibration manifest is on disk next to the sentiment checkpoint at `data/artifacts/phase3/pilot_finetune_20260505T142652Z/hf_checkpoints/`; absent that file they read `null` and the UI suppresses the chip.

### 8.1 Why energy-based OOD was insufficient on this head

The first detector shipped used the free-energy score from Liu et al. (NeurIPS 2020), `E(x) = -T · logsumexp(logits / T)`. Energy reads classifier logit sharpness: confidently-classified inputs have low energy, uncertain inputs have high energy. The threshold is calibrated to the 95th percentile of training-set energies. The implementation lives in `backend/app/evaluation/ood.py` and is generated by `scripts/calibrate_ood.py`.

The detector did not separate FOMC from non-FOMC on this fine-tune. FinBERT-FOMC is a confidently miscalibrated head: on any input it can attend to, it labels the result `neutral 1.0` with maximum sharpness, including for unambiguously off-domain inputs. A 5,000-row local calibration produced threshold −1.52; the same recipe input scored −3.16 and read in-distribution. Energy could only catch inputs that genuinely confused the classifier into spreading mass across classes, which is the rarer failure mode on this head.

### 8.2 Mahalanobis-distance detector

The detector that does work on this failure mode measures distance in the encoder's CLS embedding space rather than in the classifier's logit space. The reference is Lee, Lee, Lee, and Shin (NeurIPS 2018), "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks." It is the standard baseline for OOD on confidently miscalibrated fine-tuned classifiers.

Construction:

1. Per class `c ∈ {hawkish, dovish, neutral}` (plus the integer-coded label rows the registry still carries), fit a mean `μ_c` over the training-set CLS embeddings.
2. Fit a single tied covariance `Σ` across the full training set, pooled within-class. Add a small ridge before inversion (`α = 0.01` by default; `Σ_shrunk = (1 − α) Σ + α · tr(Σ)/d · I`) for numerical stability against the 768-dim FinBERT embedding on a 5,000-row corpus.
3. For a new input `x` with CLS embedding `z(x)`, score

   `d(x) = min_c (z(x) − μ_c)ᵀ Σ⁻¹ (z(x) − μ_c)`

   The min over classes asks "is `x` near any known class centroid"; off-domain inputs are far from every cluster simultaneously.
4. Calibrate the threshold at the 95th percentile of training-set distances.

The implementation lives in `backend/app/evaluation/ood_mahalanobis.py` and the manifest is generated by `scripts/calibrate_ood_mahalanobis.py`. The serving path in `backend/app/services/text_encoder.py::classify_text` prefers the Mahalanobis manifest when both detectors have a calibration on disk and falls back to energy otherwise.

The persisted manifest carries:

- `class_means`: `[n_classes, d]` matrix of per-class CLS centroids
- `cov_inverse`: `[d, d]` matrix of `Σ⁻¹` (tied, shrunk)
- `threshold`: the calibrated 95th-percentile distance
- `training_corpus_size`, `training_distance_mean / std / min / max`, `percentile`, `shrinkage`, `calibrated_at_utc`

### 8.3 Reference calibration

GPU calibration on RTX 4080 SUPER, 5,000 rows from `data/raw/phase2/source_registry.jsonl`, 768-dim FinBERT-FOMC CLS embedding, shrinkage `α = 0.01`:

| Quantity | Value |
| --- | ---: |
| Embedding dim | 768 |
| Training corpus size | 5,000 |
| Training distance mean | 887.32 |
| Training distance std | 389.95 |
| Training distance min / max | 82.58 / 2,650.13 |
| Threshold (95th percentile) | 1,542.20 |
| Calibration runtime | 52 s |

Smoke verification on three inputs:

| Input | Distance | Verdict |
| --- | ---: | --- |
| FOMC statement (Committee judges that the risks…) | 830.33 | in-distribution |
| Recipe (chocolate-chip cookies) | 2,309.87 | out-of-distribution |
| Random gibberish (Quantum cucumber teleports…) | 2,487.93 | out-of-distribution |

Energy-based OOD scored both off-domain inputs at −3.16 and −3.18, well inside the in-distribution band (threshold −1.52). The Mahalanobis distance is the signal that actually separates them.

---

## 9. Ablation summary

One row per family. Columns: brief description, headline result, block-bootstrap CI where available, verdict, pointer to detail. Pooled across the official 5 seeds × 5 walk-forward folds against `tp_v3_macro_aug_2026_05_25_fwd_strict_sentiment_market_core_v1.1_epv1_v1.0` unless noted.

| Family | Description | Headline | 95% CI | Verdict | Detail |
| --- | --- | --- | --- | --- | --- |
| Rich features (Tier 2 block) | credibility + linguistic + MP-surprise + multi-axis joined per event | macro-F1 0.4178 (Tier 2) vs 0.2647 (Tier 1 market-only) | [0.376, 0.457] | **positive** (+0.153 over market-only) | post-correction tier table |
| Text fusion (Tier 3) | Tier 2 + pooled text embeddings from `finbert_fed_adjacent` | macro-F1 0.4553 | [0.413, 0.487] | **positive** small (+0.038 over Tier 2) under weak-vol baseline; null under VIX-on baseline | post-correction tier table |
| Intraday pivot | Round 6 intraday-window reaction-magnitude target | gated, not triggered | — | **withdrawn** | exit criterion did not fire (Path B reached 0.5225 deprecated / 0.4538 strict-forward); intraday data acquisition not pursued |
| Gated InfoNCE | Symmetric InfoNCE alignment loss + per-row sigmoid gate over modality projections | best λ-cell vs same-HP concat: +0.014 dual at h = 128 weak HP cell, −0.041 at h = 256 strong HP cell | — | **null** | weak-HP lift did not replicate at strong HP; PR #277 |
| Surprise drift (mp_off) | `--no-mp-surprise` ablation; remove the MP-surprise rich block | dual F1 0.4498 (+0.072 over canonical with mp_surprise on) | n=25 5-seed × 5-fold | **negative** (the block itself hurts dual head) | wave-1 baseline bisect; controlled A/B at dev HEAD `49e553a` |
| Doc-length confounder | Add `log(1 + token_count)` as a per-event scalar | macro-F1 0.4293 (+0.052 over baseline) | ± 0.082 | **positive** (largest single-cell ablation lift) | confounder ablation #495 |
| Year confounder | One-hot year indicators alongside canonical feature set | macro-F1 0.3796 (+0.0023 over baseline) | ± 0.086 | **null** (year-confounder threat empirically defused) | confounder ablation #495 |
| Meeting-type confounder | One-hot statement / minutes / press_conf / speech / testimony | macro-F1 0.3925 (+0.015) | ± 0.071 | **null** (within noise) | confounder ablation #495 |
| Absolute regime cutoffs | Replace per-fold quantiles with 12% / 22% annualised thresholds | cls F1 0.7286, but majority-class null = 0.7972 and stratified-random null = 0.7854 on the same labels | — | **negative skill** (model is below trivial baselines on a degenerate label set) | ADR 0034 — 60% of folds are single-class under absolute cutoffs; label scheme not viable at this corpus scale |
| Intraday n = 167 frame | Powered intraday late-fusion rebuild | text actively hurts | — | **negative** | settled in the late-fusion rebuild; third independent confirmation of the §1 null |
| Composition matrix (mp × dl × focal) | 2³ cells across `mp_surprise × doc_length × focal_loss` | best dual: `mp-off + dl-off + ce` (0.4498); best balanced: `mp-off + dl-on + focal` (0.4359 / 0.4241) | — | **partially additive**: mp_off and doc_length share signal on dual; cls lift is roughly additive across dl + focal | composition matrix (#545, post-#546) |

### 8.1 Per-family rich-feature ablation (#334)

Eight cells decomposing the Tier 2 block by family + three cumulative cells. Pooled across 5 seeds × 5 walk-forward folds. The runner is GPU-bound; the table populates as the JSON lands at `backend/artifacts/experiments/per_family_ablation.json`.

| Cell | Zeroed families | Pooled macro-F1 |
| --- | --- | --- |
| baseline | — (all rich on, LLM on) | _pending GPU sweep_ |
| `zero_linguistic` | 15-dim linguistic block | _pending_ |
| `zero_credibility` | 4-dim credibility | _pending_ |
| `zero_mp_surprise` | 4-dim MP-surprise | _pending_ |
| `zero_multi_axis` | 6-dim multi-axis stance | _pending_ |
| `zero_realised_vol` | realised-vol horizons (20d / 60d) | _pending_ |
| `zero_cross_asset` | VIX / DXY / TNX / Gold / VIX3M / IRX + 2 slopes | _pending_ |
| `zero_llm_features` | LLM-categorical (35-dim + missing flag) | _pending_ |

A small Δ on `zero_X` means family X is substitutable with the rest of the rich block. A large Δ means family X carries unique signal nothing else replaces. The cumulative chain quantifies how much of the 15pp Tier 1 → Tier 2 lift survives with rich-feature inputs stacked off while the NLP encoder channel stays mounted.

### 8.2 HAR + market features (forecasting heads)

Re-cited from §1:

| Cell | macro-F1 | Verdict |
| --- | ---: | --- |
| HAR-tercile (h = 1) | 0.687 | **positive** (current strongest classifier) |
| HAR-tercile (h = 5) | 0.685 | positive |
| HAR-tercile (h = 22) | 0.654 | positive |
| Market-only (h = 1) | 0.608 | positive baseline |
| Fused text + market (h = 1) | 0.592 | **negative** (text drags) |

---

## 10. Retired roads

Each line is a pointer, not a retelling.

- **LLM-as-judge pseudo-labelling.** Teacher (FinBERT-FOMC seed 71) failed the audit gate at precision 0.30 (gate = 0.90). Chunk-aggregated teacher (#120) + judge-only confirmation produced an unaudited 91-row pseudo set. Retired in the 2026-05-12 pivot. No pseudo-labelled rows entered any published training package. The judge-only `confidence_and_judge` gating policy stays available in `app.data.llm_judge` for future re-runs against an expanded human-gold pass.
- **Variant C (LLM embeddings as forecaster text feature, #41).** 6-cell ablation (`A on/off × C on/off`, with `B+C` structurally excluded because they share the LSTM input slot). Smoke run produced a single Variant C cell at combined_rmse 0.0700; the multi-document text signal proved data-starved at corpus scale (same diagnosis as Variant B). The architectural plumbing landed in PR #69 (`embedding_adapter.py`, `text_channel: Literal["scalar", "embeddings"]`) and stayed in-tree as the foundation for the later text-channel work. The LLM-embedding-as-feature lever itself is retired in favour of the fine-tuned encoder bake-off (§3).
- **Pseudo-labelling at scale.** Retired in the 2026-05-12 pivot. The §3 levers (Fed-adjacent sources, domain-adaptive continued pretraining) continued. Teacher-only pseudo-labelling of the unlabelled scraped pool did not.
- **Topic axis.** No upstream corpus had usable topic labels. The training pool's only `topic` value was `economic_indicator` (CPI / NFP from the macro-event augmentation), so the topic head trained as a constant predictor. Retired per ADR 0018; the inference gate omits the topic card under low coverage.
- **Factor axis.** Text cannot predict the GSS regression target at this data scale. Coverage on the canonical training package is 0% (`gss_factor` source rows not joined into `events.parquet`); the factor branch trained on the masked-out path and emitted near-random tanh-bounded values at inference. Retired per ADR 0018; the inference service gates the factor card on `training_args.factor_coverage` (the singleton omits the card below 0.01).
- **Multi-task joint training as a regime-headline lever.** Joint vs stance-only is a documented null (point estimate +0.0063, CI overlapping, std grew ~70%, three of four folds gained but `wf_fold_1` dropped 0.057). The wiring stays in the codebase because the per-axis `/analyze` cards consume it. Lambda-tuning and two-stage warm-up are descoped.
- **LLM-as-features catalogue (B1, #212).** 10 structured per-document features extracted with a frontier instruction-following LLM at $8 total spend across 713 documents. Lift was +0.020 macro-F1 over the rich-feature baseline (Tier 5), within 1 SD of trial spread and substitutable with NLP embeddings (Tier 4 NLP + LLM = 0.402, within noise of Tier 3 NLP-only = 0.408 and Tier 5 LLM-only = 0.397). The convergence finding (two independent paths reach the same hawkish-vs-dovish axis) stayed in the report; the LLM-features axis does not stack with NLP.
- **2-class direction target (A6, #211).** Tested as a diagnostic on whether the 3-class regime was the bottleneck. Result reversed the framing: the 3-class regime is the easier target (macro-F1 0.434, +0.10 above 3-class chance); the 2-class direction sits at majority-class baseline. Canonical literature reproduction (Hansen-Lunde 2005, Engle-Rangel 2008): at moderate data scales, text-derived vol regime forecasting is tractable while text-derived directional return forecasting is not.

---

## 11. Metrics conventions

- **Forecasting:** combined RMSE, close RMSE, volatility RMSE, MAPE, directional accuracy, calibration error on 80% bands. Conformal manifests persist to `<checkpoint_stem>.conformal.json` (see `backend/app/evaluation/conformal.py`).
- **Classification:** macro-F1, weighted-F1, accuracy, per-class P/R/F1. Class-conditional coverage + set-size distribution under APS (`backend/app/evaluation/conformal.py::compute_class_conditional_coverage`).
- **Runtime:** p50, p95 latency; adaptation time; peak memory where available.
- **Bootstrap:** block-bootstrap CIs via `backend/app/evaluation/bootstrap.py::block_bootstrap_ci`, `block_size = 20`, `n_resamples = 1000`, coverage 95%. Moving-block bootstrap with block size equal to the forward-target horizon (10 trading days) is the right convention for predictions whose targets overlap across consecutive events.
- **Faceting:** each metric table is faceted by regime (pre-2020, 2020 shock, 2022 hikes) per `08_Test_and_Verification_Plan.md §4.4`.

---

## 12. Pipeline schema validation

`backend/app/data/schemas.py` ships one `pandera.DataFrameSchema` per row contract the data pipeline writes to disk. Every parquet / JSONL emitter calls `<schema>.validate(frame, lazy=True)` immediately before the write so a row that breaks the contract raises at the write site rather than at a downstream join.

| Schema | Emitter | Artifact |
| --- | --- | --- |
| `IngestedDocSchema` | `app.data.ingest_sources` | `source_registry.jsonl` |
| `NormalizedDocSchema` | `app.data.normalize_labels` | `registry_labeled.jsonl`, `registry_normalized.parquet` |
| `QualityPassedRowSchema` | `app.data.quality_checks` | `registry_quality_passed.jsonl` |
| `FoldRowSchema` | `app.data.build_training_package` | `splits_train_val_test.parquet` |
| `EventRowSchema` | `app.data.event_dataset_builder` | `events.parquet`, `events_full.parquet` |
| `LinguisticFeatureRowSchema` | `app.features.linguistic` | `linguistic_features.parquet` |
| `MpSurpriseRowSchema` | `app.data.mp_surprise` | `mp_surprises.parquet` |
| `MacroStateRowSchema` | `app.data.macro_state` | `macro_state.parquet` |

Lazy mode reports every violation in one `pandera.errors.SchemaErrors` exception. The shared helper `app.data.schemas.validate_frame(schema, frame)` is the canonical entry point. Set `FED_PULSE_SKIP_SCHEMA_VALIDATION=1` to bypass for diagnostic re-runs.

---

## 13. Cross-CB language transfer (reference)

Zero-shot evaluation of the FOMC-fine-tuned `finbert` (5 seed checkpoints from the `wf_fold_4` batch, head-reset and val-stopped) on the gtfintechlab cross-bank corpora:

| Bank | n | macro-F1 [95% CI] | Δ vs FOMC in-domain (0.637) |
| --- | ---: | --- | ---: |
| Bank of England | 941 | **0.694** [0.685, 0.705] | **+0.057** |
| Bank of Canada | 984 | 0.650 [0.633, 0.660] | +0.013 |
| Reserve Bank of Australia | 988 | 0.652 [0.643, 0.659] | +0.015 |
| ECB | 976 | 0.636 [0.629, 0.643] | −0.001 |
| Bank of Japan | 954 | **0.559** [0.554, 0.564] | **−0.078** |

The Fed-trained classifier transfers cleanly to Western English-speaking central banks (ECB, BoC, RBA within ±1.5 macro-F1 points). BoE exceeds in-domain because the BoE corpus has cleaner three-class boundaries than TDW labels do. BoJ is the weak link (−7.8 macro-F1). The English-language translation register of BoJ communications uses more nominal verbs and less hawk / dove vocabulary; the FOMC-trained classifier is not language-universal.

Aggregator artefact: `data/artifacts/cross_bank/20260515T204025Z/transfer_matrix.{json,csv,md}`.

---

## 14. Structured linguistic features (reference)

`backend/app/features/linguistic.py` emits a 15-dim interpretable linguistic feature vector per FOMC document, joined onto event rows by `text_hash`. Pairs hand-crafted Fed-NLP densities with a fixed-seed LDA topic decomposition.

Feature columns in `linguistic_features.parquet`:

| Column | Meaning |
| --- | --- |
| `text_hash` | Join key onto `registry_normalized.parquet` / `events.parquet` |
| `topic_share_inflation` | LDA share for the inflation-aligned topic |
| `topic_share_employment` | LDA share for the slot pinned to labor-market seeds |
| `topic_share_financial_stability` | LDA share for the financial-conditions topic |
| `topic_share_growth` | LDA share for the activity / spending topic |
| `topic_share_balance_sheet` | LDA share for the slot pinned to balance-sheet seeds |
| `topic_share_misc_1..3` | Remaining 3 LDA topics |
| `hedge_density` | Hedge tokens per 1000 whitespace tokens |
| `comparison_density` | Comparison-to-prior phrases per 1000 whitespace tokens |
| `forward_density` | Forward-looking phrases per 1000 whitespace tokens |
| `concrete_ratio` | (# numbers + dates + currency markers) / # words |
| `hawk_dove_asymmetry` | `(#hawk − #dove) / (#hawk + #dove + 1)` bounded in `[−1, 1]` |
| `log_token_count` | `log1p(whitespace_token_count)` |
| `pivot_distance` | Token-set Jaccard distance between the current FOMC statement and the previous same-kind statement |

The 8 topic shares sum to 1 per row; the densities are independent. Three topic slots (`inflation`, `growth`, `financial_stability`) map cleanly against their seed vocabularies. `balance_sheet` and `employment` are imperfect matches (overlap with general FOMC framing). The three misc topics carry coherent themes (Board admin / participant-voice / pandemic-era policy) and are kept in the output.

Determinism: LDA fit with `random_state=11`, `max_iter=50`, batch learning, fixed `CountVectorizer` cutoffs. Same input corpus produces bit-identical `linguistic_features.parquet` bytes across re-runs.

**Footnote on "L-M baseline" vs the in-house linguistic features.** The `--arm lm_lexicon` cell substitutes the canonical FinBERT-Fed-Adjacent pooled vector with the full Loughran-McDonald 2011 Master Dictionary (`backend/app/data/loughran_mcdonald.py`, `LM_LEXICON_SHA = "lm_master_2025"`). The `zero_linguistic` cell ablates the in-house 15-dim block emitted by `backend/app/features/linguistic.py`. The two share the "L-M" abbreviation in informal conversation but never overlap on data.

---

## 15. References

- ADR 0007 — pivot from regression to classification
- ADR 0010 — legacy LSTM continuous-time baseline scope
- ADR 0014 — strict-forward target convention switch
- ADR 0015 — dual-head canonical objective
- ADR 0017 — text-path architecture decision (`broadcast_static` retained over `flat_mlp`)
- ADR 0018 — multi-task null framing + factor-axis disposition
- ADR 0019 — encoder role separation (classifier vs retrieval)
- ADR 0020 — TFT excluded from canonical architecture sweep
- ADR 0021 — retrieval supervision pair policy
- ADR 0022 — trajectory parameter-count cap (2 × 32 + 5pp lift override)
- ADR 0026 — XAI attribution across panels (IG over per-panel scalar targets)
- ADR 0027 — FOMC-attributable rates target (Kuttner-style projection)
- ADR 0028 — retrieval-augmented input features (K = 3, similarity floor 0.40)
- ADR 0029 — macro-regime conditioning + zero-init gate
- ADR 0030 — SEP dot-plot feature
- ADR 0031 — B2 end-to-end fine-tune harness
- ADR 0032 — cross-source transfer matrix
- ADR 0034 — vol-target mode (raw / garch_residual) + absolute regime cutoffs verdict
- `docs/benchmark-policy.md` — versioning, splits, leakage rules, label set, aggregation rules
- `docs/data-and-training-contracts.md` — label normalisation, source taxonomy, audit-gate contract
- `docs/feature-provenance-audit.md` — per-feature strict-prior classification
- `docs/research/nlp-baseline-bakeoff-2026-06-02-rerun.md` — post-#591/#594 stance-classifier re-run write-up
- `09_Risk_Register.md` R-13 (TDW data-contamination), R-14 (post-2022 coverage), R-17 (wf_fold_4 regime coverage), R-18 (SNR ceiling)
