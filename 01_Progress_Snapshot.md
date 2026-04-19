# Progress Snapshot: 2026-04-19

Reference commit: `e559ca4` on `main`. Latest merges: PR #18 (HF token + accelerate) and the fine-tune pilot work.

## What works end-to-end

- FastAPI backend on port 8000 exposing a health probe, a document lister, the `/analyze` inference endpoint, and a train-job status endpoint.
- Sentiment service pinned to a public FinBERT fine-tuned on FOMC minutes. Chunks long inputs at 480 tokens with 400 stride and averages chunk scores.
- Market data service uses `yfinance` with a 7-day holiday fallback and a 5-day rolling volatility window. Realised-forward retrieval is available for overlay mode.
- Two-layer LSTM forecaster over a six-feature per-day vector (sentiment, scaled close, rolling volatility, close change, volatility change, elapsed time). Central 80% confidence bands that widen with the forecast step index. Softplus on the volatility channel.
- Three runtime modes on `/analyze`: `fast` (30-day history, warm checkpoint), `quick_train` (bounded in-request adaptation that does not persist), `real_train` (asynchronous 252-day bootstrap, polled via the train-job endpoint).
- Next.js 14 dashboard with sentiment card, prediction cards, dual close and volatility charts, realised-forward overlay, and error-metric badges (MAPE, RMSE) when the document date is historical.
- Docker dev loop via `make dev-cpu` / `make dev-gpu`. GPU profile reserves an NVIDIA device.
- Data pipeline chained as ingestion → label normalisation → quality validation → training-package builder → baseline-spec generator. Near-duplicate threshold 0.97 by default.
- Phase-3 evaluation harness runs three public classifiers (BERT-base, FinBERT, FinBERT-FOMC) and two sanity baselines (majority-class, random-class) across the five official seeds `{11, 29, 47, 71, 97}`. Harness sets PyTorch, NumPy, and Python seeds before every model load, so results are reproducible per seed.
- Phase-3 fine-tune pilots: both FinBERT and FinBERT-FOMC fine-tuned on the fold-2 train split (2\,116 rows), seed 11, three epochs. Macro-F1 = 0.603 and 0.593 respectively on the 167-row fold-2 test slice, clearing every sanity baseline. Two different checkpoints in the same neighbourhood after a short fine-tune indicates the lift is about training on the data, not the specific encoder.
- HF token support in the NLP harness via the `HF_TOKEN` environment variable (or the older `HUGGINGFACE_HUB_TOKEN` alias).

## Half-done

- Fine-tune pilot is single-seed, single-fold, single-checkpoint. Phase 4 extends it to all five seeds, all three encoders, and adds an LLM zero-shot baseline plus an embedding-model comparator.
- Only folds 2 and 4 carry labelled test rows. Folds 1, 3, and 5 are empty on the test surface, so Phase-3 evaluation currently uses a 167-row fold-2 slice. Closing the coverage gap is tracked for Phase 5.
- Forecaster holdout evaluation (close RMSE, volatility RMSE, directional accuracy, empirical 80%-band coverage) is not yet run. Deliverable for Phase 5.

## Missing vs. the project vision

- Attention layer with elapsed-time exponential decay on chunk-level text embeddings. Phase 4, primary deliverable.
- Forecaster alternatives beyond LSTM (GRU, TCN, small Transformer). Phase 5.
- LLM zero-shot sentiment benchmark. Phase 4.
- Embedding-model comparator (e.g. sentence-transformers). Phase 4.
- Pseudo-labelling for the scraped FOMC corpus. Phase 6. The labelled corpus is the binding constraint on Phase-3 and Phase-4 results.
- Corpus expansion beyond meeting minutes and statements. Phase 6, second lever. Targets Fed chair and governor speeches, Congressional testimony, press-conference transcripts, regional-bank research, and Beige Book content.
- Optional: domain-adaptive continued pretraining on Financial PhraseBank and similar labelled financial sentiment corpora. Phase 6, methods-level lever, mirroring the Araci FinBERT recipe.
- Attention-weight heatmap on the dashboard. Phase 5.
- Phillips-curve auxiliary task. Flagged optional; not built.

## Phase-3 result summary

On the 167-row fold-2 test slice (165 / 70 / 70 class balance reduced to 91 / 36 / 40 after the fold-2 cut):

| Row | macro-F1 | accuracy | notes |
| --- | --- | --- | --- |
| Majority-class | 0.235 | 0.545 | Always predicts hawkish. |
| Random-class | 0.318 ± 0.033 | 0.340 ± 0.037 | Uniform over three classes, five seeds. |
| BERT-base (zero-shot, seeded head) | 0.151 ± 0.037 | 0.240 | Hawkish F1 = 0 on every seed. |
| FinBERT (zero-shot) | 0.279 | 0.269 | Below the random-class baseline. |
| FinBERT-FOMC (zero-shot) | 0.239 | 0.216 | Below the random-class baseline. |
| FinBERT (pilot fine-tune) | 0.603 | 0.665 | Single seed, single fold. Clears every sanity row. |
| FinBERT-FOMC (pilot fine-tune) | 0.593 | 0.647 | Single seed, single fold. Clears every sanity row. |

Headline: zero-shot public encoders do not clear the random-class floor on this corpus. Fine-tuning does.

## Upcoming milestones

- Progress report (2026-04-19) based on this snapshot.
- First complete project draft for reviewer on 2026-05-03.
- Final submission 2026-05-17.

## Risks that are active right now

- Four phases remain (Phase 4 attention + NLP expansion, Phase 5 model expansion + robustness, Phase 6 corpus expansion, Phase 7 finalization) against a 2026-05-17 deadline. Triage order inside Phase 4: fine-tune full batch first (highest marginal value), then attention + decay, then LLM zero-shot, then embedding comparator.
- Label-coverage gap in folds 1, 3, and 5. If Phase 5 does not relax the fold layout, the attention-decay ablation will live on the same 167-row slice the pilot uses, which caps the statistical weight of the ablation.
- Phase 6 depends on the Phase-4 fine-tune winner being calibrated enough to be a safe teacher for pseudo-labelling. If it is not, pseudo-labelling gets cut and corpus expansion falls back to Fed-adjacent sources only.
- The forecaster holdout evaluation is still planned, not measured. Without it, the project forecasting story rests on the in-request adaptation latency alone.

## Next three actions

1. Extend the fine-tune pilot to all three encoders on fold 2 seed 11, then broaden to the other four seeds.
2. Land the attention-with-elapsed-time-decay prototype on a feature branch, evaluated on the same fold-2 slice as the pilot, with the LSTM baseline as control.
3. Draft the LLM zero-shot harness reading the same normalised registry the Phase-3 runner consumes, producing a comparable metrics schema.
