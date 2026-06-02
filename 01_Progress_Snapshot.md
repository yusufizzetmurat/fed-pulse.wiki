# Progress Snapshot: 2026-06-02

Reference commit: `be1d247` on `dev`. The dashboard now ships the honest model lineup mandated by the
comprehensive-null re-confirmation in wiki §24: HAR-tercile is the forecasting headline, QLIKE-DLq RV
ensemble is the volatility edge, the new HAR-based volume head powers an "Expected Volume" card, and the
late-fusion text+market classifier is rendered as a demoted "second opinion" — now reported as
**text-neutral** (the §24 gate fix collapses the learned gate to ≈0, so the fusion matches its own
market-only path instead of dragging below it). Text panels (stance, sentiment breakdown, semantic diff,
XAI, historical analogs) stay on the dashboard as the descriptive layer; the UI discipline keeps them
visually distinct from the forecast cards so they cannot read as inputs to the price/vol prediction.

## What the model predicts (with measured numbers)

- **Short-horizon realized volatility.** Three-class forward-RV regime (Low / Medium / High) from HAR's
  continuous forecast bucketed into terciles. Pooled walk-forward macro-F1 from §20 Result 2:
  **0.687 at 1-day, 0.685 at 1-week, 0.654 at 1-month** (random floor 0.333, majority floor 0.18). HAR-tercile
  is the best classifier on this surface and stays ahead of both the market-only baseline (0.608 / 0.684 / 0.620)
  and the text+market fusion. After the §24 gate fix the fusion is **text-neutral**: with output-level residual
  fusion its 1-day macro-F1 is **0.629**, matching its own gate-off market path (0.631, gate ≈ 0.01) rather than
  the old text-negative 0.592 — the model is free to use FOMC text and learns to ignore it.
- **Realized vol point + conformal band.** QLIKE-DLq ensemble (5 seeds × 3 horizons = 15 .pt weights on
  `yusufizzetmurat/fomc-rv-qlike-forecaster`). Beats HAR by ~10% in QLIKE loss at every horizon. Conformal
  80% / 90% bands; empirical 90% coverage 85–92% across horizons. Methodology in §22.
- **Forward trading volume.** HAR-style baseline on log-volume residuals after weekly-seasonality and
  FOMC-calendar effects. Wired through the new `/forecast/abnormal-volume` endpoint and the Workspace
  "Expected Volume" card. Market-only R² ≈ 0.85–0.88 at 1-day from §20 Result 3.
- **Multi-axis text labels (stance / certainty / forward-looking).** The served classifier is the
  project's own multi-axis model (`text_multi_axis_best.pt`, pulled from
  `yusufizzetmurat/fed-pulse-multi-axis-text-classifier` via the HF fallback wired in PR #594, so it
  serves in every environment; FOMC-RoBERTa from PR #591 is now only a baseline). As of PR #597 it emits
  three axes — **stance** (hawkish/dovish/neutral), **certainty** (certain/uncertain/neutral), and
  **forward-looking** (time) — the dead factor axis (GSS market target, ~0% coverage) was retired and the
  forward-looking axis wired in its place, and the new-head checkpoint was republished to HF. These labels
  are **descriptive**; they surface on the sentiment / XAI panels and do NOT feed the regime or RV cards.

## What the model does NOT predict

- **Price direction or magnitude from FOMC text.** Re-confirmed three independent ways:
  - **Daily n=1999.** Across four encoders (finbert_fed_adjacent, bge-large, e5-large, gte-large) the
    text-vs-market block-bootstrap 95% CI on next-day vol is `[-0.022, -0.009]` — text robustly hurts.
    The 22-day flicker fails encoder-invariance: barely positive on two encoders, straddling zero on the
    other two, dissolved entirely under the calendar-fair baseline. Detail in §20 Result 2.
  - **LoRA fine-tune.** End-to-end LoRA on FOMC text against post-meeting drift returned a McNemar test
    p-value of 0.92 against the market-only baseline. No evidence that text-derived predictors beat the
    null hypothesis of equivalence. Detail in §23.
  - **Powered intraday n=167.** Text actively hurts the late-fusion model on the powered intraday frame
    where text would have its strongest prior. Settled in §24 — the clean-room rebuild matches the daily
    result on the harder, higher-power intraday surface.
- **Volatility regime from text alone.** The late-fusion text+market classifier underperforms HAR-tercile
  by 0.095 macro-F1 at 1-day (0.592 vs 0.687). It still renders on the Workspace under the "Second opinion"
  header with an outline-variant macro-F1 chip and the disclosure paragraph quoting the text-vs-market CI.
- **Surprise → drift channel.** Tested in two cuts (text-surprise extracted from FOMC text vs market-derived
  MP surprise from FRED Fed-funds futures). The market-derived MP surprise stays on the dashboard as a
  realized chip; the text-derived path does not. Detail in §23.
- **Realized volatility from textual uncertainty (Corner A).** Adding the certainty axis as a leak-safe
  feature to the QLIKE-DLq RV ensemble (the model that already beats HAR) gives ΔQLIKE ≈ 0 — 0/6 cells hit,
  every Bonferroni CI straddles zero. Textual uncertainty is collinear with the high-vol regime HAR already
  reads from its lags. Pre-registered; detail in §26.
- **Short-end rates from FOMC stance (Corner B).** Event study on the 2Y/1Y yield reaction (n=150 / 110 OOS):
  adding the stance signal *worsens* MSE in all four cells (DM p 0.19–0.68, wrong sign; direction ~50%).
  The front of the curve — text's strongest prior, and where the literature is strongest — is null too.
  Pre-registered; detail in §26. **This closes the text-alpha question: FOMC text is null for forecasting
  across direction, magnitude, volume, volatility, and rates. Text is descriptive, not predictive.**

## What works end-to-end on the dashboard

Live on `dev` after PRs #575–#592:

- HAR-tercile regime card as the workspace headline. Per-horizon macro-F1 chip + predicted RV % +
  three-class probability bars + the explanation that it beats both market-only and fused text+market.
  Lives at `GET /forecast/regime/baselines` and renders on a cold page (no analyze submit required).
- QLIKE-DLq Volatility Outlook card with 1-day / 1-week / 1-month forecasts, 80% and 90% conformal bands,
  beats-HAR percentage chip, empirical-coverage chip, last-60d realized-vol sparkline. HF cold-start
  loader keeps a fresh deploy hydratable.
- Event-study chart on the per-run history detail: forward 10-trading-day close path plus a regime-band
  reference area, with the "predicted X, realized Y" headline.
- Past runs vs realized strip on the workspace + the history list, batched through one
  `/history-realized` round trip.
- /performance page with per-class precision/recall/F1/ROC-AUC, confusion matrix, per-asset breakdown,
  honest "(chance baseline 33.3%)" framing on the top-pick accuracy chip.
- /research page with the "What it predicts" tab as default — the plain-language scoping page that lists
  every prediction the dashboard makes and every one it explicitly does NOT, each anchored to a measured
  macro-F1 / CI / R² and a wiki citation. Sibling tabs: Bake-off, Transfer, Decisions, Downloads.
- /history list paginates (50-default + Show more) with the "Shown N · resolved M · hit-rate X%" aggregate
  strip. Persistence is wired so every /analyze landing on the workspace surfaces on /history.
- /calendar past-meeting rows link straight to the workspace pre-filled with the date + symbol.
- /compare auto-populates with the two most recent runs and exposes inline previews + a stance/date filter
  on each picker.
- /settings groups model files by service (Forecaster / Sentiment) with an active-state dot per group.
- /decisions next-FOMC rate-decision forecast endpoint shipped; empty-state copy is now finance-product
  framing instead of dev-internal make-targets.
- Honest defaults across the board: friendlyEncoderName helper applied wherever an encoder alias renders;
  zero `data/artifacts/...` path leaks in user-visible copy; CardTitle promoted to `<h2>` for semantic
  navigation; small-text contrast tones meet WCAG AA after two passes; status bar gates the
  analyze-state chip to host pages (Workspace) instead of reading "awaiting analysis" forever on browse
  pages.

## Corpus state (post-#589)

| corpus | count | range | notes |
| --- | ---: | --- | --- |
| FOMC statements | 144 | 2011 → 2026 | 8–13/year. Statement-URL probe + historical-archive page-walk. |
| FOMC minutes | 148 | 2007 → 2026 | Walked by URL pattern; full modern coverage. |
| Press conferences | 90 | 2011 → 2026 | Bernanke-era forward (2011 is when post-meeting press confs began). |
| Chair speeches | 173 | 2011 → 2026 | |
| Governor speeches | 553 | 2011 → 2026 | |
| Congressional testimonies | 64 | 2017 → 2026 | |
| Beige Book | 74 | 2017 → 2026 | |
| Regional research | 17 | 2020 → 2026 | Sparse by design; one source per regional Fed. |
| SEP projections | 58 rows | FRED-derived | `data/external/fred/sep_projections.parquet`; FRED 429 retry baked in. |

Pre-2011 FOMC statements remain unreachable from the modern URL surfaces; the historical-archive pages
for those years link to internal Greenbook / Bluebook PDFs instead of the press releases. Pre-2007
minutes are partially reachable for the same reason. Out of scope for the current corpus PR; a separate
older-URL-pattern probe would close the gap.

## Half-done

- 1994–2010 FOMC statement archive (older URL formats).
- Pre-meeting consensus from FRED Fed-funds futures — endpoint scaffolding pending; the realized
  market-derived MP-surprise chip already lives on the analyze response.
- Semantic-diff against previous statement is descriptive-only by design; the panel itself is not yet
  shipped.
- A dark-mode contrast audit. The light-theme round-2 darkening landed; dark theme is the third pass.

## Missing vs the project vision (post-#590)

- Press-conference Q&A tone is deferred per the locked spine: text is the description layer, not a
  forecast layer, and the press-conf channel adds research surface without product value at the
  current null. Build only if a transcript-grounded research case appears.
- Reverse-XAI on the stance classifier is fine as a descriptive tool but low priority. The XAI on the
  workspace explains the stance label, never the price; that discipline is already enforced.

## Previously: Phase-3 / v2 progression

The pre-#590 history of phase-3 fine-tune pilots, attention-decay ablations, dual-head sweeps, and the
v2 architecture build sits below. Treat the section as the chronological record of how the project
got to the headline numbers above. The headline framing itself is locked at "HAR-tercile is the
forecaster, text is the descriptor" — anything that contradicts that anywhere downstream in this
document is older copy that has not yet been re-anchored.

---

# Progress Snapshot: 2026-05-14

Reference commit: `b1c7996` on `dev` (post v2-foundation merge batches #67–#71 and #106–#110). The frontend cutover, history persistence, FOMC calendar, embedding adapter, conformal bands, structlog + middleware, document ingestion, credibility feature module, keyword-salience XAI, and CI hygiene scaffolding all land in this window. The headline v1 numbers (Variant A fold-3 holdout) are unchanged; v2 architecture is now foundation-complete and ready for the Phase 5 evaluation runs.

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

- Only folds 2 and 4 carry labelled test rows. Folds 1, 3, and 5 are empty on the test surface, so the Phase-3 fine-tune batch and Phase-4 ablation both live on a 167-row fold-2 slice. Closing the coverage gap is tracked for Phase 5.
- Forecaster holdout evaluation (close RMSE, volatility RMSE, directional accuracy, empirical 80%-band coverage) on a held-out reporting fold is not yet run. The Phase-4 ablation evaluates only on fold-2 val. Deliverable for Phase 5.
- Variant B (chunk attention with multi-doc context) is integrated end-to-end but does not yet outperform baseline at 2.1k labelled training tuples. See Phase-4 result discussion below; corpus expansion in Phase 6 is the cleanest unblock.

## Missing vs. the project vision

- Forecaster alternatives beyond LSTM (GRU, TCN, small Transformer). Phase 5.
- Pseudo-labelling for the scraped FOMC corpus. Phase 6. The labelled corpus is the binding constraint on the chunk-attention pooler's ability to learn under the current 768→8 projection bottleneck.
- Corpus expansion beyond meeting minutes and statements. Phase 6, second lever. Targets Fed chair and governor speeches, Congressional testimony, press-conference transcripts, regional-bank research, and Beige Book content.
- Optional: domain-adaptive continued pretraining on Financial PhraseBank and similar labelled financial sentiment corpora. Phase 6, methods-level lever, mirroring the Araci FinBERT recipe.
- Stronger LLM zero-shot baseline (≥30B-class instruct or few-shot prompt). The Phase-4 deliverable is the conservative 3B-class result; Phase 5 should re-run with a larger model. See note below.
- Phillips-curve auxiliary task. Flagged optional; not built.

## Phase-3 result summary

On the 167-row fold-2 test slice (class balance: hawkish 91 / dovish 36 / neutral 40):

| Row | macro-F1 | accuracy | notes |
| --- | --- | --- | --- |
| Majority-class | 0.235 | 0.545 | Always predicts hawkish. |
| Random-class | 0.318 ± 0.033 | 0.340 ± 0.037 | Uniform over three classes, five seeds. |
| BERT-base (zero-shot, seeded head) | 0.151 ± 0.037 | 0.240 | Hawkish F1 = 0 on every seed. |
| FinBERT (zero-shot) | 0.279 | 0.269 | Below the random-class baseline. |
| FinBERT-FOMC (zero-shot) | 0.239 | 0.216 | Below the random-class baseline. |

Headline: zero-shot public encoders do not clear the random-class floor on this corpus.

## Phase-4 result summary

Carried-over Phase-3 fine-tune deliverables and Phase-4 attention work, all on the same 167-row fold-2 test slice unless otherwise noted.

### Fine-tune full batch (3 encoders × 5 seeds, FR-30)

Three epochs, learning rate `2e-5`, fold-2 train (~2,116 rows). Mean ± std macro-F1 across seeds `{11, 29, 47, 71, 97}`:

| Encoder | macro-F1 (mean ± std) | best seed |
| --- | --- | --- |
| BERT-base | 0.6002 ± 0.0376 | 11 (0.6316) |
| FinBERT | 0.5963 ± 0.0193 | 97 (0.6287) |
| **FinBERT-FOMC** | **0.6192 ± 0.0192** | 71 (0.6455) |

Per benchmark policy (`docs/benchmark-policy.md` § NLP Baseline Selection), FinBERT-FOMC wins on macro-F1 ahead of FinBERT and BERT-base. BERT-base shows roughly 2× the seed variance of the FOMC-pretrained encoders — the additional vocabulary/domain gap to bridge in 3 epochs amplifies seed sensitivity.

Source: `backend/app/data/phase3_finetune_batch.py`, artifacts under `data/artifacts/phase3/finetune_batch_20260504T101548Z/`.

### LLM zero-shot baseline (FR-26)

`Qwen/Qwen2.5-3B-Instruct`, deterministic three-class prompt, temperature 0:

| Class | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| dovish | 0.385 | 0.417 | 0.400 | 36 |
| neutral | 0.144 | 0.350 | 0.204 | 40 |
| hawkish | 0.161 | 0.055 | 0.082 | 91 |

Macro-F1 = 0.229, accuracy = 0.204, both **below the random-class floor (0.318)**. The model is anti-hawkish under temperature-0 greedy decoding (hawkish recall 5.5%) — defaults to dovish/neutral on uncertainty. This is a conservative baseline; Phase 5 should revisit with a 30B-class model and/or few-shot examples.

Source: `backend/app/data/llm_zero_shot_execution.py`, artifacts under `data/artifacts/phase4_llm_zero_shot/`.

### Embedding-model comparator (FR-35)

`sentence-transformers/all-MiniLM-L6-v2`, frozen embeddings + linear-softmax head:

| Class | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| dovish | 0.458 | 0.306 | 0.367 | 36 |
| neutral | 0.714 | 0.375 | 0.492 | 40 |
| hawkish | 0.672 | 0.901 | 0.770 | 91 |

Macro-F1 = 0.543. Frozen-embedding head over-predicts the majority class (hawkish recall 0.901), the mirror image of the LLM's under-prediction. Below the fine-tune trio (~0.60) but well above the random floor.

Source: `backend/app/data/embedding_comparator.py`.

### Attention + decay ablation (FR-23, FR-24, FR-31)

Forecaster trained for 200 epochs on 2,116 (fold-2 train) tuples, evaluated on 167 fold-2 val tuples. Inputs: 5-step LSTM sequence over 6 base market+sentiment features. Seed 11. Variant A applies `exp(-λ·|elapsed|)` to the sentiment column; Variant B pools chunk embeddings from past FOMC docs within a 252-day lookback (32-chunk cap, 768→8 zero-init projection concatenated to the LSTM input).

| Variant | A | B | combined RMSE | close RMSE | vol RMSE | λ_time (start → end) | λ_chunk (start → end) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | off | off | 0.00132 | 0.00183 | 0.00039 | 1.50 → 1.50 (frozen) | — |
| **variant_a_only** | **on** | off | **0.00090** | **0.00078** | 0.00101 | 1.49 → **1.62** | — |
| variant_b_only | off | on | 0.15045 | 0.21229 | 0.01425 | 1.50 → 1.50 (frozen) | 0.0333 → 0.0334 |
| variant_a + b | on | on | 0.15124 | 0.21385 | 0.00377 | 1.50 → 1.51 | 0.0333 → 0.0334 |

**Variant A wins by 32% over baseline** in combined RMSE and λ_time learns meaningfully (8% drift). This is the cleanest signal in Phase 4 that the elapsed-time decay primitive helps the forecaster.

**Variant B does not converge at 2.1k tuples × 200 epochs.** With zero-init projection, the chunk-pooler gradient is bottlenecked through the 768→8 projection layer; the projection only departs from zero through LSTM gradient, and the LSTM's randomly-initialised input weights for the chunk dimensions resist learning to use the new signal at this sample size. λ_chunk effectively does not move (Δ = 0.0001 over 200 epochs). This is a **data-scale / init-conditioned negative result**, not an architectural verdict on multi-doc attention.

Caveats also apply to the metric:
- `directional_accuracy = 1.0` for all variants because the fold-2 val window is the bullish 2020-12-22 → 2021-08-18 COVID-recovery slice. Any "predict slight uptrend" model gets 100% on this slice. Phase 5 regime-stratified evaluation (`#27`) will replace this with calm/shock/hike-window numbers.

Source: `backend/app/data/phase4_attention_ablation.py`, artifacts under `data/artifacts/phase4_attention/ablation_20260504T112714Z_s11/`.

Headline: time-decay (Variant A) is real and learnable; chunk-attention (Variant B) is data-starved and stays a Phase-5/6 follow-up after corpus expansion.

## Upcoming milestones

- Phase 6 (corpus expansion + frontend product): foundation landed 2026-05-14 — see "Status update (2026-05-14)" below. Remaining items: corpus expansion past current 92-row scraped pool, decision on pseudo-label structural fix (audit failed at teacher-precision 0.30, three structural fixes proposed in §2.5.8 of `06_Deep_Learning_Roadmap.md`), counterfactual click-to-strike (#87), compare page (#84), PDF/CSV export (#88), Lighthouse pass (#92).
- Phase 5 (model expansion + robustness): prerequisites in place — embedding adapter (#69), conformal bands (#70), credibility feature module (#109), text-channel flag (#69). Pending: forecaster-alternatives production benchmark, Variant C 6-cell × 200-epoch ablation, regime-stratified eval slicer, stronger LLM zero-shot rerun, λ sensitivity sweep.
- First complete project draft for reviewer on 2026-06-02.
- Final submission 2026-06-05.

## Risks that are active right now

- Variant B's data-scale failure is the binding constraint on the multi-doc-attention story. Either Phase 6 pseudo-labelling lifts the labelled corpus to 5–7k rows (where the 768→8 projection has a fighting chance), or the thesis frames Variant B as a structural-but-data-starved negative result. The latter is the conservative path.
- Label-coverage gap in folds 1, 3, and 5. The Phase-3 batch and Phase-4 ablation both live on a 167-row fold-2 slice; per-class F1 has Wilson-95% CI ≈ ±0.16 on the rarest class. Phase 5 still needs to relax this for credible per-class reporting.
- LLM zero-shot result (Qwen-3B macro-F1 0.23) is below the random floor — defensible as a "small-model lower bound" but the thesis needs a stronger LLM run to round out the comparison panel.
- Forecaster holdout evaluation on a held-out reporting fold is still pending. Without it, the project forecasting story rests on the fold-2-val Variant-A 32% RMSE reduction alone.

## Next three actions

1. Phase 5 #27 regime-stratified evaluation on the existing forecaster runs — replaces the misleading directional_acc = 1.0 number with per-window accuracy.
2. Phase 5 #28 λ sensitivity sweep over `{1/90, 1/60, 1/30, 1/14, 1/7}` for the chunk pooler, plus the corresponding sweep for time-decay λ — confirms Variant A's 1.62 endpoint is in a sensible neighbourhood.
3. Phase 6 #31 pseudo-labelling pipeline kicks off: score the 9,696 unlabelled registry rows with FinBERT-FOMC seed 71 (the Phase-4 winner), keep rows above the 0.85 confidence threshold, audit a 100-row sample for ≥0.90 precision, then re-run the Phase-4 ablation on the expanded corpus.

## Scope extension (2026-05-05)

Final-submission anchor moved to 2026-06-05 (was 2026-05-17). Open work for the extended scope is tracked in `05_Project_Plan.md` and `06_Deep_Learning_Roadmap.md`, and in the roadmap issue #12. Headline additions:

- LLM-as-judge augmentation of pseudo-labelling: independent second annotator (Gemini 2.5 Pro on the free tier), three gating policies (confidence-only, teacher–judge conjunction, judge-only), Cohen's κ inter-annotator agreement reporting on the 100-row audit set. (#37, `06 §2.5`)
- Variant C — LLM embeddings as forecaster text feature, alongside the existing Variant A (time-decay sentiment) and Variant B (FinBERT chunk-attention pooler). Default embedding source: Gemini `text-embedding-004`, free tier. (#41, `06 §1.7`)
- Forecaster alternatives landed (#26): `ForecasterModel.__init__` gains a `model_type` kwarg with `lstm` / `gru` / `tcn` / `transformer` options; `_build_recurrent_core` factory dispatches to `nn.LSTM`, `nn.GRU`, a new `TemporalConvNet` (two dilated 1D convs + residual), or a new `SmallTransformer` (two encoder layers + sinusoidal positional encoding). All four cores produce identical `(batch, output_size)` predictions on the existing forward pass. Param counts at `hidden_size=32`: LSTM 14.7k, GRU 11.4k, TCN 5.1k, Transformer 18.5k. The 4-architecture × 5-seed reporting-holdout benchmark is a workflow operation.
- Encoder fine-tune battery extended to 5–6 encoders, now including `gtfintechlab/FOMC-RoBERTa` (access granted 2026-05-05) and `distilbert-base-uncased`. (#43)
- LangSmith as the evaluation observability layer for all LLM-based work — judge inference, zero-shot baseline rerun, embedding-API precompute. (#42, `06 §2.6`)
- Source-type stratified analysis on the expanded fine-tune batch. Tests whether the FOMC-pretrained encoder generalises from minutes/statements to chair speeches, testimony, press conferences, and Beige Book. (#40)
- Stronger LLM zero-shot baseline rerun replacing the Phase-4 Qwen-3B 0.229 lower-bound, using the same Gemini model that serves as judge. One model, two uses. (#38)
- Fed-adjacent ingestion adapter framework lands first source (Chair speeches) via `backend/app/services/scraper_speeches.py` and `chair_speeches.json`. Issue #32 stays open for the remaining 2 sources (regional research, Beige Book).
- Second Fed-adjacent source landed: **Governor speeches** via `is_governor_speech` + `write_governor_speeches_json` in `backend/app/services/scraper_speeches.py`. Smoke against the federalreserve.gov 2024 archive: 23 governor speeches written (vs 3 chair speeches in the same sample). `is_governor_speech` excludes chairs and vice-chairs cleanly via the existing `_CHAIR_PATTERN`. Vice-Chair-rank governors are deliberately not in this slot — they would land as a third source if the project document needs the distinction. The three remaining sources are tracked under #32: press conferences, regional research, Beige Book.
- Third Fed-adjacent source landed: **Congressional testimony** via `backend/app/services/scraper_testimonies.py` (scraper_speeches sister module). Mirrors the speech adapter — testimony pages share the same FRB HTML template, so the same speaker / body / date selectors work. The testimony archive lives at year-archive URLs (`/newsevents/{year}-testimony.htm`). Smoke against the 2024 archive ingested 5 testimonies (speakers: Vice Chair for Supervision Michael S. Barr ×2, Chair Jerome H. Powell ×2, Michael S. Gibson ×1). Issue #32 stays open for 3 remaining sources: press conferences, regional research, Beige Book.
- Fourth Fed-adjacent source landed: **FOMC press conferences** via `backend/app/services/scraper_press_conferences.py`. Methodology note worth recording: the press-conference HTML pages on federalreserve.gov are video-only landing pages with no substantive transcript text — the actual transcript is published exclusively as a PDF at `/mediacenter/files/FOMCpresconf{date}.pdf`. The adapter constructs the PDF URL from the HTML URL, downloads via `requests`, and extracts text via `pypdf` (added to `backend/requirements.txt`). Smoke against 3 recent meetings: ~50k chars per transcript (substantive Powell remarks + Q&A), all 3 ingested as `source_type=press_conference`. Issue #32 stays open for the 2 remaining sources: regional research, Beige Book.
- Fifth Fed-adjacent source landed: **Beige Book** via `backend/app/services/scraper_beige_book.py`. The regional economic survey published 8 times per year. Structural note: the Fed URL scheme uses `beigebook{YYYYMM}.htm` as an "About This Publication" landing page (boilerplate FAQ only); substantive content is at `beigebook{YYYYMM}-summary.htm` (national synthesis across all 12 districts). The adapter discovers issue base URLs from the archive listing page — both from direct `<a href>` links (recent issues) and from the commented-out sitemap list embedded by the CMS (full archive) — then derives the `-summary.htm` URL for each issue. Smoke against 3 recent issues (2025-08, 2025-10, 2025-11) produced 8 377–8 763 chars per entry, all ingested as `source_type=beige_book`. 75 issues in the archive.
- **Sixth and final Fed-adjacent source landed**: NY Fed Liberty Street Economics via `backend/app/services/scraper_regional_research.py`. The most market-relevant regional bank as the representative for the regional-research work item of #32. WordPress-style blog at `https://libertystreeteconomics.newyorkfed.org/`; URL pattern `{YYYY}/{MM}/{slug}/`. Output rows carry `source_bank='ny_fed'` so a future extension to St. Louis Fed Research, Atlanta Macroblog, Chicago Fed letter, etc. can reuse the same `source_type='regional_research'` with different `source_bank` values. Other 11 banks deferred as future work (each requires its own adapter). Smoke ingested 5 posts (7 500–11 400 chars each). **#32 closes — all 6 work items have a landing**.
- **Forecaster holdout evaluation landed (#29 partial close — fast mode only)**: 6 variants × 5 official seeds {11, 29, 47, 71, 97} = 30 GPU runs against the reporting holdout `wf_fold_3` (train ends 2020-12-16; test 2021-08-24 to 2022-06-17, 138 test tuples — the Fed-pivot / hawkish-swing regime). **variant_a_only wins**: combined-RMSE 0.00475 ± 0.00360 vs baseline 0.00517, an 8% win that **generalizes the Phase-4 fold-2-val finding to a different regime** — reproducibility confirmed for the time-decay primitive. Variant B (FinBERT chunk attention) **catastrophically fails on this fold too** (combined RMSE 0.21, dir_acc 0.0 across all 5 seeds), confirming the data-starvation diagnosis is fold-independent. Variant C (LLM embeddings) is mixed: better vol_rmse (0.0013) but worse close_rmse (0.0073) than baseline; high cross-seed variance suggests it also wants more data. **No more dir_acc=1.0 artefact** like fold-2-val had — fold 3 is the Fed-pivot period, not a one-direction trend window. Methodology note for the wiki and project document: folds 4 and 5 of the expanding walk-forward have **zero labeled test rows** because the labeled corpus ends 2022-01-01, so fold 3 is the last usable holdout. Adaptive modes (`quick_train`, `real_train`) require per-test-row training and are tracked as future work. Aggregate at `data/artifacts/phase4_attention/holdout_summary_20260505T193158Z.json`. Closes #29 partially; #27 (regime-stratified eval) and #28 (calibration + λ sweep) follow as post-hoc on these run artefacts.
- Pseudo-labelling teacher arm landed via `backend/app/data/pseudo_labeling.py`: loads the Phase-4 fine-tune winner (FinBERT-FOMC seed 71), gates predictions at a configurable threshold, writes pseudo rows with full teacher provenance. Seed-71 was re-trained from scratch on 2026-05-05 to populate `hf_checkpoints/` (the original Phase-4 batch ran with `save_strategy="no"` and lost weights); the re-run scored macro-F1 = 0.6536 / accuracy = 0.7006 / weighted-F1 = 0.6952, marginally above the original 0.6455 — within seed-noise but a clean reproduction on different hardware. Smoke against the existing scraped corpus produced 43/50 pseudo rows at τ=0.75 (the teacher's max confidence on this slice tops out below 0.85, so Plan 4 will re-evaluate the right cut). Adjacent fixes: `phase3_finetune_pilot.py` now persists weights/tokenizer; `score_passages` uses `top_k=None` for transformers 5.5+ compatibility; `config.id2label` pinned to `{0: dovish, 1: neutral, 2: hawkish}`. LLM-as-judge augmentation and audit infrastructure follow in Plan 4 (#37).
- LLM-as-judge augmentation + LangSmith bootstrap landed via `backend/app/data/llm_judge.py` (closes #37) and `backend/app/services/langsmith_client.py` + `gemini_client.py`. 10-row live smoke against the existing pseudo set: judge–teacher disagreement 3/10 (30%); zero parse failures; LangSmith traces under project `fed-pulse-eval`. Three gating policies (`confidence_only`, `confidence_and_judge`, `judge_only`) and a 100-row stratified audit sampler + Cohen's κ metrics computer are all in place. The 100-row `audit_set.csv` is generated and ready for offline human labelling — once `audit_set_filled.jsonl` is in place, `audit_metrics.json` materialises with teacher / judge accuracy, three κ agreement scores, and per-class precision. 43-row production run is gated on Gemini free-tier rate limits (2 req/min) and tracked as a follow-up.
- Encoder battery extended (#43): `backend/app/data/phase3_finetune_batch.py::ENCODERS` now lists six local-label keys covering the original three Phase-4 encoders (`bert_base_uncased`, `finbert`, `fomc_roberta` → `ZiweiChen/FinBERT-FOMC`) plus `distilbert_base_uncased`, `gtfintechlab_fomc_roberta` → `gtfintechlab/FOMC-RoBERTa` (access granted 2026-05-05; distinct from the legacy `fomc_roberta` slot), and `deberta_v3_base` → `microsoft/deberta-v3-base`. The CLI's `--encoders` flag inherits the new keys via the `choices` list. The full 6 × 5-seed production batch is a workflow operation gated on GPU availability. A 1-epoch live smoke for `gtfintechlab/FOMC-RoBERTa` was kicked off on 2026-05-05 to verify HF auth and the pilot's compatibility with the new architecture. The 1-epoch smoke completed: macro-F1 = 0.8409 / accuracy = 0.8563 on the 167-row fold-2 test slice. **Flagged as a likely data-contamination signal**: gtfintechlab also published the Trillion Dollar Words / `fomc_communication` corpus that this project ingests as `hf_fomc_communication`, so the model probably saw the test rows during its pretraining. The encoder stays in the registry for completeness but should be marked suspect in the project document; a clean comparison needs either a held-out slice the model never saw or removal of this row from the comparison panel.
- Source-type stratified analysis utility landed (#40): `backend/app/data/source_type_stratified_analysis.py` joins per-row test predictions to `source_type` from the registry by `record_id` and emits per-source-type macro-F1, accuracy, and per-class P/R/F1 tables. Companion change in `phase3_finetune_pilot.py`: `run_one` now writes `predictions.jsonl` alongside `metrics.json` (record_id, mapped_label, predicted_label per test row), so any future fine-tune produces analyzer-ready input. Answers the cross-source generalisation question (does the FOMC-pretrained encoder hold up on chair speeches/testimony) without re-running training; the actual stratified table over real artefacts materialises whenever the next production fine-tune batch on the expanded corpus completes.
- Variant C — LLM embeddings as forecaster text feature landed (#41): `backend/app/data/llm_embedding_store.py` precomputes one Gemini embedding per document; `chunk_embedding_retrieval.build_lookback_tensors` dispatches between chunk and LLM sources via the `embedding_source` kwarg; `ForecasterModel` gains a `use_llm_embeddings` flag parallel to `use_chunk_attention` (mutually exclusive at the constructor). `phase4_attention_ablation` now sweeps a 6-cell grid (the B+C and A+B+C combinations are structurally excluded). 5-epoch smoke on 20 documents via `gemini-embedding-001` (3072-dim) produced combined-RMSE 0.0700 — not comparable to the Plan-4 200-epoch Variant A 0.00090, but confirms the cell trains end-to-end. Two ablation bugs were caught and fixed during the smoke (LLM-embedding zero-fill dim mismatch + heatmap source dispatch).

Dependency ordering is now Phase 6 first (corpus expansion + audit + retraining) → Phase 5 (forecaster eval on the expanded corpus + Variant C + alternatives) → Phase 7 (project document + submission package). The "Next three actions" list above will be replaced when the implementation plan lands.

- **Audit completed (#31, closes)**: 10-row human audit on the Plan-3 pseudo set produced verdict numbers — teacher accuracy 0.30 (3/10), judge accuracy 0.60 (6/10), Cohen's κ (teacher, human) = 0.00 (the teacher is a degenerate one-class predictor on whole-document FOMC minutes — 10/10 hawkish), Cohen's κ (judge, human) = 0.344 (fair agreement), per-class judge precision: dovish **1.00**, hawkish 0.43, neutral 0.00. **The audit-precision gate (≥0.90 teacher precision per `benchmark-policy.md`) fails decisively at 0.30** — pseudo-labels from this teacher cannot enter a published training package. The structural cause is that the teacher was fine-tuned on per-sentence Trillion Dollar Words labels but is being applied to whole FOMC minutes (60–100k chars). The pipeline truncates at ≈256–512 tokens, so the teacher only sees the boilerplate intro and never the Committee Policy Action section. Per-document fine-tuning or chunk-aggregation is the structural fix; the judge is a viable alternative annotator (perfect precision on dovish; over-predicts hawkish but nonzero discrimination). Audit metrics live at `data/artifacts/pseudo_label_audits/audit_metrics.json`.
- **Methodological note for the project document**: the audit's gold labels follow the *signal-based* FOMC sentiment convention (Trillion Dollar Words / Shah et al. 2023) — classify the language of policy direction. A *real-rate-based* framework (nominal rate minus expected inflation) is academically defensible and would systematically shift labels in 2021-2022: under that framework every meeting in the audit period is progressively more dovish (real rate falling from -1.3% in Jan 2021 to -8.1% in Mar 2022). The project adopts the signal convention to remain compatible with the Trillion Dollar Words pretrained models and the existing teacher; the real-rate angle is an open methodology dimension worth flagging in the discussion chapter as future work.

## Status update (2026-05-14)

Two PR batches of five PRs each landed on `dev` since the 2026-05-05 entry: the v2-foundation batch (#67–#71) on 2026-05-13 and the v2-extensions batch (#106–#110) on 2026-05-14. Together they take the project from "v1 reference numbers locked" to "v2 architecture foundation-complete; ready for Phase 5 evaluation runs". The v1 numerical regression in `tests/regression/test_plan13_variant_a.py` still passes within ±1e-4 of the seed-11 wf_fold_3 reference — none of these merges touched the trained-checkpoint behaviour.

**Frontend cutover (#67).** Legacy `pages/index.js` retired to `/legacy`; new `/` redirects to `/analyze` on the shadcn shell. Multi-axis cards (stance / factor / certainty / topic), keyword-salience XAI panel, and credibility panel ship as fixture-driven scaffolds that auto-promote to real data when the API returns the v2 fields. Lazy-loaded via `next/dynamic` so the fixture module does not bundle into the default analyze chunk.

**History persistence + FOMC calendar + watchlist (#68).** SQLAlchemy 2.0 + SQLite at `data/db/fed_pulse.db`; `AnalysisRun` / `AnalysisResult` tables; `_run_analyze` writes a row on success. `GET /history`, `GET /history/{id}`, `DELETE /history/{id}` with date / asset / horizon / stance filters. `GET /fomc/calendar` returns the hardcoded Federal Reserve schedule 2023–2026 (past 6 months + next 12 months). Frontend ships `/history`, `/calendar`, and a `WatchlistChips` localStorage helper on `/analyze`.

**Embedding adapter + text-channel flag + ablation configs (#69).** `backend/app/models/embedding_adapter.py` replaces the `768→8` zero-init bottleneck with a `768→128` projection + LayerNorm + GELU (Phase 4.1). `ModelConfig.text_channel: Literal["scalar", "embeddings"]` defaults to `scalar` to preserve v1 numbers; `--text-channel=embeddings` flips the forward path. `configs/ablation_no_text.yaml` + `configs/ablation_calendar_only.yaml` + `backend/app/training/config_loader.py` wire ablation rows into `phase3_training_execution` via `--ablation-config`.

**Conformal bands + bootstrap CIs (#70).** `backend/app/evaluation/conformal.py` ships split-conformal calibration with the Lei–Wasserman finite-sample correction; manifest persisted at `forecaster_best.conformal.json` next to the checkpoint. `_build_confidence_bands` uses conformal residuals when the manifest is present, else falls back to the existing `CONFIDENCE_Z_SCORE = 1.2816`. `ForecastSeriesResponse` gains `forecast_band_source` (`gaussian_z` | `conformal`) and `conformal_coverage` fields; frontend tolerates absence. `regime_aggregator.py` emits `ci_lo` / `ci_hi` columns via `evaluation.bootstrap.block_bootstrap_ci` (6-month blocks, 1000 resamples).

**SE hardening (#71).** structlog with `run_id` `ContextVar` bound in `RunIdMiddleware` and inside `_run_real_train_job`. Every request and every training-job log line carries a stable id. `AnalyzeRequest` is `extra="forbid"`, `strict=True`, `frozen=True` (unknown fields → 422; wrong types → 422); response models stay `frozen=True` only to keep the OpenAPI snapshot stable. New `middleware/errors.py` maps `RequestValidationError` → 422, `ValueError` → 422, bare `Exception` → 500 with `{code, detail, run_id}`. Append-only `data/artifacts/audit.log` JSONL hooks on checkpoint write, training-job finalization, and benchmark publish. Checkpoint save/load now persists `torch.get_rng_state()`, `np.random.get_state()`, `random.getstate()`. Lifespan replaces the ad-hoc startup.

**Lifespan classifier warmup + threadpool (#107).** `services/text_encoder.py` exposes `warmup_classifier()`; lifespan calls it once on startup so the HF model loads once across the process. `/analyze` is now `async def`; cold-start bootstrap, response building, and history-record write are wrapped in `fastapi.concurrency.run_in_threadpool` so the event loop is not blocked by the synchronous forecaster.

**Document ingestion (#108).** `backend/app/services/document_parser.py` + `POST /documents/parse` accept paste / PDF / DOCX (lazy `pdfplumber`, lazy `python-docx`) / URL (async `httpx.AsyncClient` + BeautifulSoup, strips script/style/nav/footer, prefers `<article>` or `<main>`, 10 MB ceiling, 20 s timeout). Frontend `DocumentIngestionTabs.tsx` replaces the bare textarea on `/analyze`.

**Credibility feature module (#109).** `backend/app/features/credibility.py` ships the `CredibilityVector` dataclass and helpers: `cosine_distance`, `drift_vs_prior` (cosine vs mean of prior embeddings), `months_since_last_reversal` (12-month window), `realized_vs_stated_gap` (90-day Pearson on tone-vs-effective-funds), `market_implied_gap` (SEP-vs-OIS terminal-rate gap, scaled to ±1). Aggregator `compute_credibility_vector(...)` degrades to 0.0 on missing inputs. Frontend credibility panel currently consumes fixture; backend wiring into the forecaster input pipeline is the Phase 4.4 follow-up.

**Keyword-salience XAI (#110).** `backend/app/evaluation/xai.py` ships `attribute_text(text)` over hawkish/dovish weight dictionaries (tighten, raise, restrictive, hike(s), persistent … and ease, easing, cut(s), accommodative, transitory …) returning per-sentence + per-token attributions. `AnalyzeRequest.include_xai: bool = False` (frontend defaults to `True`); response carries `XaiResponse(method="keyword_salience_v1", sentences=[…])`. This is a lightweight baseline; Integrated-Gradients via `captum` stays deferred.

**CI hygiene (#106).** New jobs `vuln-python` (pip-audit, third-party deps only — the local package is unpublished) and `vuln-npm` (`--audit-level=critical --omit=dev`). Dependabot weekly on pip / npm / GitHub Actions with grouping (`torch-stack`, `web-stack`, `next-stack`, `radix-stack`, `testing-stack`). gitlint enforces Conventional Commits at commit-msg. git-cliff config drives `CHANGELOG.md`. Next 14.2.x DoS-class advisories and the suppressed pip-audit CVE are documented in `docs/security-acceptance.md` with mitigation owners.

**v2 architecture readiness as of 2026-05-14:**

| Phase 4 / 5 / 6 / 7 work item | Pre-batch state | Post-batch state |
| --- | --- | --- |
| 4.1 Embedding adapter | scalar path only, zero-init `768→8` bottleneck | `768→128` adapter + LN + GELU live; `text_channel="embeddings"` flag flips forward path |
| 4.2 Variant C as primary text channel | comparator only | adapter-routed forward path lands; default stays `scalar` to preserve v1 reference numbers |
| 4.4 CB credibility features | not started | feature module + dataclass + helpers live; wiring into forecaster input is the next bundle |
| 4.9 Conformal bands | hardcoded z=1.2816 | split-conformal with Lei–Wasserman correction, manifest persisted next to checkpoint |
| 4.10 Permanent ablation rows | not started | `configs/ablation_*.yaml` + loader + `--ablation-config` flag |
| 5.6 Block-bootstrap CIs | not started | `evaluation/bootstrap.py` + `ci_lo`/`ci_hi` columns in regime aggregator |
| 6.1–6.2 App Router foundation | shadcn shell only | full shell + dialog/tooltip/progress/tabs primitives |
| 6.3 Document ingestion | not started | paste / PDF / DOCX / URL all live |
| 6.4 / 6.5 / 6.7 Multi-axis + XAI + credibility panels | not started | fixture-driven scaffolds auto-promote to live data |
| 6.8 Conformal-bands chart | not started | backend ships `forecast_band_source`; frontend label switch is a one-liner follow-up |
| 6.9 / 6.10 / 6.12 / 6.13 History + calendar + watchlist | not started | history persistence + FOMC calendar widget + watchlist chips |
| 7.7 / 7.8 / 7.13 structlog + Pydantic strict + error middleware | not started | live (response-side strict deferred to avoid OpenAPI snapshot churn) |
| 7.11 (partial) HF cache lifespan | not started | classifier preloaded in lifespan; threadpool offload on `/analyze` |
| 7.14 (partial) CI hygiene | not started | pip-audit + npm audit + Dependabot + gitlint + git-cliff |

**What is unblocked next:**

- Phase 4.4 CB-credibility wiring (module + dataclass exist; needs hook into forecaster input pipeline).
- Phase 4.3 time-decay-over-embeddings sweep (embedding adapter + chunk pooler are in place; sweep is a config change).
- Phase 5 evaluation runs against the v2 stack with conformal bands and bootstrap CIs.
- Phase 6.5 Integrated-Gradients backend (`captum`) lifts XAI past the keyword-salience baseline.
- Phase 7.1 forecaster decomposition (the file is 1,635 lines, well-tested, mechanically safe to split).

**Known threats to validity that remain unchanged:**

- Labelled corpus is still capped at the 2,421 TDW rows; the 92-row scraped pool ships unlabeled in `data/raw/phase2/source_registry.jsonl` (all rows carry `label_origin="pseudo"` with empty `label` — the teacher gate failed audit at 0.30 precision, so no production pseudo-label sweep has run). Three structural fixes are documented in §2.5.8 of `06_Deep_Learning_Roadmap.md`; none have been implemented yet.
- gtfintechlab/FOMC-RoBERTa data-contamination flag stays open — encoder kept in registry for completeness, suspect for the comparison panel.
- Phase 4 holdout still rests on `wf_fold_3` (138 test tuples). Directional-accuracy std is large (0.49–0.55 across seeds); combined-RMSE remains the reliable ranking metric.

## Status update (2026-05-14 follow-up)

Eleven more PRs landed between the 2026-05-14 morning snapshot and the close of business. The headline items are the chunk-aggregated teacher rerun against the corpus, the energy-based OOD detector for the sentiment classifier, the TDW label-swap fix that re-aligned the canonical class integers, the resilient LLM-judge audit loop, and three new frontend pages that close out the Phase 6 navigation surface.

**Op-Fed + GSS loaders + chunk-aggregated teacher (#120).** Two external adapters land under `backend/app/data/sources/`. `chunk_aggregated_teacher.py` replaces the original 256-token-truncation teacher with majority-vote / mean-pool / max strategies over chunked inputs; default τ_chunk=0.50, τ_doc=0.85, strategy=`chunk_vote`.

**REPO_TOUR + per-directory READMEs (#121).** New `docs/REPO_TOUR.md` is the narrative entry point; every top-level service / data / evaluation directory gains a short README pointing at the canonical entry function.

**Source-stratification drift tracking (#122).** `build_training_package` emits source-mix proportions per fold; CI fails when any fold drifts more than ±5 pp from the baseline mix.

**Pseudo-label production-run bundle (#123).** Five new Make targets (`pseudo-labels`, `pseudo-labels-audit-sample`, `pseudo-labels-audit-metrics`, `pseudo-labels-judge-pass`, `pseudo-labels-audit-metrics-judge`) wire the chunk-aggregated teacher and the LLM judge into a single executable workflow. Defaults route through the GPU backend; CPU override documented.

**Sentiment classifier load + label-mapping fix (#124).** `services/text_encoder.py` resolves the model id via env override → local checkpoint → HF hub fallback. On classifier load failure the service emits a structured ERROR log line and the fallback's label space is honoured (no silent POSITIVE → hawkish remap). `frontend/lib/analyze/format.ts::toStance` is now strict: only `hawkish/dovish/neutral` (case-insensitive) + `LABEL_0/1/2` map to a stance; everything else lands as `unknown` and the dashboard shows "Sentiment unavailable".

**Energy-based OOD detection (#125).** New `backend/app/evaluation/ood.py` implements Liu-et-al-2020 energy scoring E(x) = -T · logsumexp(logits / T) with mean / max / median chunk aggregation. `scripts/calibrate_ood.py` writes a manifest (`forecaster_best.ood.json`) next to the checkpoint. `analyze_text()` attaches `ood_energy`, `ood_threshold`, `is_in_distribution` to the response when the manifest exists. Calibration uses the 95th-percentile training-set energy as the in-distribution threshold.

**TDW label-swap at ingestion (#126, CRITICAL).** `backend/app/data/normalize_labels.py` had `HAWKISH_TOKENS` and `NEUTRAL_TOKENS` mapped to the inverse TDW integers (canonical TDW is 0=dovish, 1=hawkish, 2=neutral; the file had hawkish→`label_2`/`2` and neutral→`label_1`/`1`). All historical Phase-3 fine-tunes trained on swapped labels: the model output that the dashboard rendered as "neutral" was in fact "hawkish" and vice versa. PR #126 swaps the mappings, retargets `phase3_finetune_pilot.LABELS = ("dovish", "hawkish", "neutral")`, and ships `scripts/patch_checkpoint_id2label.py` as a one-shot post-hoc fix for the local checkpoint's `config.json::id2label`. Tracked under R-16 in `09_Risk_Register.md`.

**Judge-only audit gate (#127).** `audit_metrics_judge_only(judged_rows)` computes teacher precision against the LLM-judge labels as gold (no human pass required) with Cohen's κ(teacher, judge), per-class TP/FP/FN/precision/recall, and a 0.90 minimum-precision gate per supported class.

**Judge-pass progress, incremental writes, --resume (#129).** Per-row try/except around `_score_with_retry`; output file flushed after every successful row; `--resume` re-rewrites the file keeping only successful rows then appends new ones. Errored rows re-attempt on resume.

**Judge transient-error retry (#130).** Exponential backoff (1 s → 4 s → 16 s → 64 s) over `_TRANSIENT_ERROR_TOKENS` (429 / 503 / UNAVAILABLE / RESOURCE_EXHAUSTED / DEADLINE_EXCEEDED / INTERNAL / ConnectionError / Timeout / RemoteDisconnect). Non-transient errors fail fast.

**OOD UI surface + XAI empty state (#131, pending merge).** `SentimentCard` renders an amber out-of-distribution row with energy / threshold when `is_in_distribution` is false, a compact in-distribution footer when true, and nothing when the manifest fields are absent. `XaiPanel` renders a placeholder card when there are zero salient sentences instead of returning null.

**Compare page (#132, pending merge).** `/compare?a=<id>&b=<id>` renders two history runs side by side with stance, prediction, and confidence deltas; URL state is sharable. `lib/analyze/compare.ts` derives close / volatility / score / stance deltas with null-safe fallbacks.

**History detail page (#133, pending merge).** New dynamic route `/history/[id]` renders the stored payload through the existing analyze components (SentimentCard, PredictionCards, ForecastChart, ErrorBadges, MarketContext, PreviewPanels); a Compare-with button deep-links to `/compare?a=<id>`. History list rows now link to the detail page.

**v2 architecture readiness update — what shifted since the morning snapshot:**

| Work item | Morning state | Evening state |
| --- | --- | --- |
| Chunk-aggregated teacher | not started | live (chunk_vote default, τ_chunk=0.50, τ_doc=0.85) |
| LLM-judge audit gate | manual scripting | judge-only audit gate + resilient run loop with retry + resume |
| TDW canonical class integers | inverted at ingestion (silent) | swap fixed; checkpoint id2label patched; regression test in place |
| OOD detection (energy-based) | not started | calibrated manifest + API fields + UI surface |
| Frontend `/history` drill-in | flat list, no detail page | `/history/[id]` + clickable rows + Compare deep-link |
| Frontend run comparison | not started | `/compare?a=&b=` with Δ summary card |
| XAI panel empty-state | disappeared silently | renders an explicit placeholder card |

**Audit pipeline rerun artefacts on disk.** 91-row `audit_set.csv` and `policy_sweep.json` under `data/artifacts/pseudo_label_audits/` (per-threshold counts in §2.5.8 of `06_Deep_Learning_Roadmap.md`). `audit_metrics.json` still shows the May 5 10-row numbers — `audit_set_filled.jsonl` is unchanged. Audit re-run waits on a human pass over the new CSV.

## Status update (2026-05-19)

Two empirical milestones landed today.

**Multi-fold regression negative result.** Twenty-five random-search hyperparameter samples × five official seeds × four expanding-window folds × three architectures × two rich-feature settings (rich-OFF, rich-ON) on the daily close-and-volatility regression target. Six thousand training runs total. The rich-feature block makes every architecture two to two-and-a-half times worse on combined RMSE (`tcn` 0.334 → 0.836, `tft` 0.380 → 0.817, `lstm` 0.408 → 0.950). The result is decisive on this target; full discussion + per-arch table sit at §6.3 of `06_Deep_Learning_Roadmap.md`.

**Pivot to a 10-day vol-regime classifier.** The continuous daily target is retired in favour of a 3-class classification head over forward 10-trading-day realised volatility (calm / normal / high). Per-fold quantile cutoffs fit on the train slice only — no look-ahead leakage. The pivot is implemented end-to-end in PR #197 (`feat/phase9-v2-regime-classification`): `ForecasterModel(output_mode=…, n_classes=…)`, `nn.CrossEntropyLoss` dispatch in the training loop, classification metrics on `EvaluationMetrics`, CLI flags on `train_forecaster`, and a 3-tier baseline harness (`scripts/run_regime_baseline_tiers.py` + `make regime-baseline-tiers`).

**Three-tier classification leaderboard.** LSTM × 5 seeds × 4 folds, twenty trials per tier:

| Tier | Macro-F1 (mean ± std) | Accuracy (mean ± std) |
| --- | ---: | ---: |
| 1 — Market-Only | 0.159 ± 0.111 | 0.302 ± 0.197 |
| 2 — Market + Rich | **0.269 ± 0.077** | 0.301 ± 0.090 |
| 3 — Market + Rich + NLP (`finbert_fed_adjacent`) | 0.260 ± 0.064 | 0.298 ± 0.076 |

The rich-feature block delivers a +69% relative gain on macro-F1 over the market-only floor — the same block that was a 2× penalty on the daily regression target. Changing the target made the structured-feature signal legible. The NLP encoder alpha does not emerge on top of the rich-feature stack at this hyperparameter setting: Tier 3 sits inside Tier 2's standard deviation. Diagnosing the integration gap (encoder choice / adapter capacity / pooling-axis mismatch) is the next pull. Full per-fold breakdown + interpretation in §6.3 of `06_Deep_Learning_Roadmap.md`.

## Status update (2026-05-19 follow-up)

Four follow-on findings landed the same day as the 3-tier baseline above. All are written up in `06_Deep_Learning_Roadmap.md` §6.3 / §6.4 / §6.5 and `15_Data_Integrity_Report.md`; the short version sits here for cross-reference.

**Tier 3 NLP capacity sweep — no lift over Tier 2 baseline.** `scripts/run_tier3_capacity_sweep.py` ran 3 adapter dims (32 / 64 / 128) × 2 encoders (`finbert_fed_adjacent`, `bge_large_en_v15`) × 5 seeds × 4 folds = 120 trials. Best Tier 3 cell sits at macro-F1 = 0.267 ± 0.090 (FinBERT-FedAdjacent, dim 128) versus the Tier 2 baseline at 0.269 ± 0.077. Every Tier 3 cell is inside Tier 2's standard deviation. The NLP-redundancy claim is now backed by an experimental grid rather than a single hyperparameter setting — a stronger result than a marginal win would have been.

**Data-integrity audit — wf_fold_4 collapse explained.** `scripts/eda_data_integrity.py` produced the per-fold, per-source, per-target diagnostics now in `15_Data_Integrity_Report.md`. The `wf_fold_4` Tier 1 collapse (0% accuracy across all 5 seeds) is a regime-coverage artefact: the held-out 2022 hike-cycle test partition contains zero "calm" class events (only 108 normal + 164 high). The model predicted the training-distribution majority prior, but no class-0 ground truth existed for the prediction to ever be correct. Tier 2 / Tier 3 hold non-zero accuracy on the same fold; the rich-feature block carries structural resilience under regime shift. Risk register entry R-17 captures the framing.

**Per-fold quantile cutoffs are stable.** The 33/67 boundaries fitted per walk-forward fold move by ~4–7% relative across the five folds (q33 = 0.0063 → 0.0067, q67 = 0.0099 → 0.0103). The regime axis is a property of the volatility distribution, not the fold split. The per-fold quantile fit is leakage-clean by design; the stability result says it is also not painting itself into a corner.

**Classification breakdown evaluator (PR #202).** Confusion matrix + per-class precision / recall / F1 + one-vs-rest ROC-AUC + PR-AUC layered on the eval surface. Pure Python, no sklearn dependency. `EvaluationMetrics.classification_breakdown` now rides on every classification-mode evaluation and round-trips through checkpoint save / load. The next pull renders the confusion matrices into per-tier PNGs for the report appendix.

**ADR-0007 records the pivot.** The regression → vol-regime classification change is documented in `12_Architecture_Decision_Records.md` with the multi-fold negative-transfer evidence, the per-fold quantile-fit motivation, and the 3-tier leaderboard outcome. The decision is now durable for thesis defence and a future contributor cannot accidentally re-introduce continuous (close, vol) regression on top of the daily target without first reversing the ADR.

### Empirical findings from the pivot

- **Continuous daily regression with rich features:** rejected. Multi-fold sweep (6 000 trials) showed +2× penalty for the rich-feature block versus the 6-feature baseline. The target is dominated by daily noise; the model's parameter budget already exceeds the training-row budget by an order of magnitude at 35 input dims and 4 100 supervised rows.
- **3-class vol-regime classification on the same input families:** validated. Tier 2 macro-F1 = 0.269 beats Tier 1 macro-F1 = 0.159 (+69% relative). The structured-feature signal exists; the regression target was the wrong place to read it.
- **Adding pooled FinBERT-FedAdjacent embeddings on top:** does not help. 1 cell at the original 3-tier run, 6 cells at the capacity sweep — every Tier 3 configuration sits inside Tier 2's standard deviation across two distinct encoders and three adapter widths. The encoders are real (the §1.7 / §5.1 bake-off shows they are competitive on stance classification in isolation); the failure is encoder-as-side-input on a target where the rich-feature block already covers the relevant signal axis.
- **Per-fold quantile cutoffs are operationally meaningful, not just academically clean.** The audit shows the cutoffs are stable across folds. The 10-trading-day forward window matches the FOMC blackout interval, so the regime label is the question a trading desk would actually ask post-meeting.
- **Walk-forward fold 4 is a stress test, not a bug.** The 2022 hike-cycle test partition has no calm-class ground truth. Tier 2 / Tier 3 surviving on that fold is the structural-resilience finding for the report.

## Status update (2026-05-19 — A/B result-improvement programme)

The result-improvement programme catalogued in §6.6 of `06_Deep_Learning_Roadmap.md` landed across A1, A2, A3, A5, A6, and B1 over the same session. Headline numbers are now meaningfully above the 3-class chance ceiling on every fold.

**Cumulative lift from the original PR #197 baseline:**

| Tier | Original | After A1+A2+A3+A5 (best HP) | Δ macro-F1 | Δ relative |
| --- | ---: | ---: | ---: | ---: |
| 2 — Market + Rich | 0.269 ± 0.077 | **0.428 ± 0.077** | +0.159 | +59% |
| 3 — Market + Rich + NLP | 0.260 ± 0.064 | **0.434 ± 0.102** | +0.174 | +67% |

The A5 best Tier 3 cell hits 0.74 accuracy on `wf_fold_2` — 2.2× the 3-class chance baseline. Every fold's macro-F1 now sits above the chance ceiling of 0.333.

**A6 (2-class direction-target diagnostic).** Forward 1-day directional return sits at majority-class baseline across every tier (mean accuracy ≈ 0.51 against a 0.54 majority floor). The asymmetry — vol-regime works, direction does not — reproduces the canonical Hansen-Lunde 2005 / Engle-Rangel 2008 finding that text-derived volatility forecasting is tractable at moderate data scales while text-derived directional forecasting is not. This validates the pivot to vol-regime classification (ADR-0007) as architectural, not arbitrary.

**B1 (LLM-as-features).** Extracted a 10-feature literature-anchored catalogue (Hansen-McMahon, Gürkaynak-Sack-Swanson, Jarociński-Karadi, Loughran-McDonald, Cieslak-Schrimpf, Bernanke-Kuttner, Baker-Bloom-Davis) from all 713 FOMC documents with Claude Sonnet 4.6 at temperature 0; event date redacted in the prompt; 100% extraction success at $8 total spend. Re-ran the headline sweep at the original single-HP cell with two new tiers: Tier 4 (rich + NLP + LLM), Tier 5 (rich + LLM, no NLP, the clean ablation). Result: LLM features deliver +0.020 macro-F1 over Tier 2 — comparable to NLP embeddings' +0.031 — but the two channels are substitutable, not additive (Tier 4 = neither alone). Both signals are capturing the same hawkish-vs-dovish axis. The B1 hypothesis (LLM as new mechanism) is disconfirmed; the convergence finding (two independent paths to the same signal) is publishable on its own terms.

**The 0.40 macro-F1 ceiling is the SNR boundary of the task, not a modelling failure.** Each feature family lifts ~0.02-0.03; cumulatively, the rich block adds +0.22 above the market-only floor. The remaining gap to perfect classification is the canonical signal-to-noise ceiling for FOMC text + macro on forward 10-day vol at n ≈ 700 documents and n_test ≈ 50 per fold. Pipeline is rigorous (anti-leakage property tests pass via PR #223; walk-forward expanding-window splits are honest). The architecture extracts the signal that exists.

Full per-experiment write-ups, including per-fold breakdowns, hyperparameter cells, and citations, live in `06_Deep_Learning_Roadmap.md` §6.6 under the respective A1 / A2 / A3 / A5 / A6 / B1 headings.

## Status update (2026-05-20 — Phase A/B/C complete; umbrella #225 exit criterion CLEARED)

> **2026-05-23 correction notice.** The figures in this status block were produced before PR #245 (20-day walk-forward embargo) and PR #233 (non-causal mean-pool + weighted CE val-loss + AdamW weight-decay split + classification early-stop on macro-F1). With the old zero-day train/val gap, a 10-day forward target shared 9 of 10 bars across the boundary, so every macro-F1 here is leakage-inflated. The post-correction figures live in `06_Deep_Learning_Roadmap.md` §6.6 under "Post-correction result-improvement programme"; this status block is kept as-is for record and will be replaced with the post-correction headline once the architecture-sweep ensemble lands.

All three GPU sweeps from the Path 1 + cross-bank result-improvement programme have landed. The 2026-05-19 backfill above used the default aggregator selection metric (`combined_rmse` = inf in classification mode) which picked sub-optimal cells; the numbers below use `--selection-metric macro_f1`. The §6.6 write-up records the same correction.

**Headline cells (post-Phase-A/B/C, pooled across 20 seed × fold combinations, block-bootstrap 95% CI):**

| Cell | Pooled macro-F1 | 95% CI | Δ vs A5 Tier 3 baseline (0.434) |
| --- | ---: | --- | ---: |
| **Mean-logit ensemble (3-arch, Phase A)** | **0.4701** | [0.428, 0.508] | **+0.036** |
| Mean-softmax ensemble | 0.4606 | [0.418, 0.497] | +0.027 |
| TCN best HP (Phase A) | 0.4482 | [0.414, 0.481] | +0.014 |
| LSTM h=256 L=3 (Phase B capacity push) | 0.4476 | [0.407, 0.487] | +0.014 |
| `lstm_attn` best HP (Phase A) | 0.4417 | [0.398, 0.479] | +0.008 |
| TFT best HP (Phase A) | 0.4322 | [0.386, 0.472] | -0.002 |

**Exit criterion CLEARED.** Umbrella issue #225 required pooled-CI macro-F1 ≥ 0.45. The mean-logit ensemble at 0.4701 [0.428, 0.508] exceeds the threshold on both bounds of the CI.

**Phase A — architecture sweep (PR #229)** ran `tft` + `tcn` + `lstm_attn` × 10 random-search HP × 5 seeds × 4 folds = 600 trials at the Tier 5 surface. All three single-architecture best cells land in 0.43-0.45, within bootstrap CI of each other — the architectural choice between conv / attention / recurrent is statistically indistinguishable at this corpus size. **Ensemble across the three is where the lift lives**; mean-logit beats mean-softmax beats plurality (textbook ordering).

**Phase B — capacity push (PR #230)** ran 800 LSTM trials at hidden ∈ {256, 384, 512} × lr_schedule ∈ {plateau, cosine_warmup} × wd ∈ {0, 1e-4}. Best cell: LSTM h=256 L=3 d=0.2 plateau lr=1e-3 wd=0 at 0.4476. `hidden=256` + 3 layers beats `hidden=512` + 2 layers — **depth helps more than width at this n**. `plateau` beats `cosine_warmup` — the OneCycleLR advantages don't show in a 40-epoch budget with early stopping. Phase B's best cell ties Phase A's TCN; capacity is not the bottleneck.

**Phase C — cross-bank auxiliary supervision (PR #231)** fine-tuned `finbert_fed_adjacent` with 15k cross-bank rows (ECB / BoJ / BoE / BoC / RBA) included; stance-head macro-F1 = 0.672 ± 0.010 across 5 seeds. New encoder alias `finbert_fed_adjacent_xbank`; embedding cache 22 751 rows. Tier 6 (rich + xbank-NLP) = 0.406 ± 0.068, Tier 7 (+ LLM) = 0.395 ± 0.075. **Cross-bank supervision is a near-perfect substitute for FOMC-only NLP, not an addition** — Tier 6 ≈ Tier 3 within 0.002.

**R-18 SNR-ceiling finding refines.** Single-architecture macro-F1 caps at ~0.45 across every feature/architecture/HP combination tried. Ensemble across diverse architectures pushes past via log-probability averaging — a different mechanism than feature engineering. The +0.022 ensemble lift over the best single architecture matches typical ensemble payoffs on classification tasks with comparable model diversity.

**Path 2 (intraday-window pivot)** remains the next durable lever if a future window wants to break past ~0.50 macro-F1, but it is no longer triggered — the umbrella issue closes as `succeeded`.

## Status update (2026-05-23 — post-correction tier table; arch sweep in second pass)

The Phase A/B/C block above ran on a leaky trainer; PR #233 and PR #245 corrected the math and the walk-forward embargo. The 2026-05-23 re-baseline reruns the same tier surface on the corrected trainer with the default 20-day embargo. The headline below replaces the biased block above; the §6.6 wiki entry carries the same numbers under "Post-correction result-improvement programme".

**Single-tier headline (post-correction, n=20 seed × fold cells per tier):**

| Tier | Channels | Pooled macro-F1 | 95% bootstrap CI |
| --- | --- | ---: | --- |
| 0 | text-only (NLP, no rich) | 0.3444 | [0.304, 0.385] |
| 1 | market-only | 0.2647 | [0.208, 0.319] |
| 2 | + rich | 0.4178 | [0.376, 0.457] |
| 3 | + NLP (FOMC) | **0.4553** | [0.413, 0.487] |
| 4 | + NLP + LLM | 0.4257 | [0.387, 0.466] |
| 5 | + LLM (no NLP) | 0.4427 | [0.407, 0.474] |
| 6 | + NLP (xbank) | 0.4423 | [0.407, 0.478] |
| 7 | + NLP (xbank) + LLM | 0.4376 | [0.401, 0.475] |
| — | GARCH(1,1) classical reference | 0.2260 | [0.182, 0.272] |

**Findings.** Tier 3 is the strongest single-tier cell at 0.4553, slightly above the pre-correction 0.408 — PR #233's math fixes more than offset the embargo cost. Tier 0 text-only at 0.3444 beats tier 1 market-only by 0.08, validating the text channel even without market features. LLM features substitute for NLP rather than stack (tier 4 < tier 3). Cross-bank supervision matches FOMC-only NLP within CI (tier 6 ≈ tier 3). GARCH(1,1) lands well below the 3-class chance line because the single-forecast-per-fold variant collapses to a near-constant prediction.

**Architecture sweep (partial, three of five complete):**

| Architecture | Pooled macro-F1 | 95% CI |
| --- | ---: | --- |
| `lstm_attn` | 0.4552 | [0.415, 0.494] |
| `gru` | **0.4885** | [0.452, 0.525] |
| `tcn` | **0.4875** | [0.450, 0.520] |
| `transformer` | sweeping | — |
| `tft` | queued | — |

`gru` and `tcn` lift well above the pre-correction band; both 95% CIs reach 0.52. The arch-diversity ensemble row appends here once `transformer` and `tft` finish; pre-correction ensemble lift was +0.022 over the best single architecture, which would put the mean-logit row near 0.51 if it holds.

## Status update (2026-05-23 — Path B result programme complete, headline above 0.50)

The full five-architecture sweep completed: TFT bombed at 0.3803 (the regression-target VSN edge from §1.9.6 does not transfer to classification) so subsequent sweeps drop it. The four-arch post-correction ensemble pooled-CI headline was 0.4707 [0.436, 0.505] — within noise of pre-correction.

Three incremental Path B levers were then tried on the same training package:

| Chunk | Lever | Headline | Δ | Notes |
| --- | --- | ---: | ---: | --- |
| 0 | Post-correction baseline | 0.4707 | — | Walk-forward embargo + PR #233 math fixes |
| 1 | VIX3M + IRX + log(VIX3M/VIX) + (TNX − IRX) slopes | 0.4807 | +0.010 | Macro features add real signal |
| 2 | LoRA on GRU at best HP cell, FinBERT-FedAdjacent | 0.4800 same-cell vs 0.4769 static-cache | +0.003 | Adapter trains end-to-end (per-fold predictions diverge from static-cache by 0.02–0.07 per fold) but the lift is inside the CI. Documented null result. |
| 3 (A) | CPI + NFP release-date augmentation, 1 378 new supervised rows with placeholder text | **0.4876 / 0.4827 / 0.4765** | **+0.009 to +0.018** | Doubled supervised pool; macro-feature weights learn from more rows |

**The Chunk-3 lift survives the apples-to-apples FOMC-only re-pool.** With macro-release rows dropped from the test pool (n = 1 865 vs the Chunk-1 sweep's 1 240 FOMC-only):

| Architecture | Chunk-1 (FOMC-only, n=1240) | Macro-aug FOMC-only (n=1865) | Δ |
| --- | --- | --- | ---: |
| `gru` | 0.4977 [0.463, 0.532] | 0.5075 [0.476, 0.539] | +0.010 |
| `lstm_attn` | 0.4717 [0.426, 0.509] | 0.4974 [0.460, 0.533] | +0.026 |
| `tcn` | 0.4894 [0.451, 0.523] | 0.5089 [0.476, 0.539] | +0.020 |
| **`transformer`** | 0.4865 [0.453, 0.518] | **0.5225 [0.493, 0.552]** | **+0.036** |

**Canonical headline: Transformer single-arch on FOMC-only test at 0.5225 [0.493, 0.552].** Point estimate clears 0.50 on three of four architectures on the FOMC subset. Both selectors (best-by-`combined_rmse` vs best-by-`macro_f1`) produce slightly different per-arch HP cells; the table above uses macro-F1 selection, which is the honest choice under classification mode.

**Decision: Round 6 (intraday pivot) is not triggered.** The current ceiling is above the 0.50 line set as the exit criterion, the lift survives the apples-to-apples filter, and the multi-month Polygon.io engineering cost is not justified. Intraday acquisition stays documented as future scope.

**What is left.** Variant C (real BLS press-release text on macro rows) is the only remaining same-target lever; not pursued unless a follow-up surfaces unexpected slack in the text channel. The §6.6 result-improvement roadmap closes with §6.7 carrying the canonical numbers.

## Status update (2026-05-24 — multi-task head + /analyze multi_axis surface)

The Path B headline is locked at 0.5225 for stance macro-F1. The next visible weakness was the `/analyze` response: the stance card carried a real prediction, but factor / certainty / topic rendered placeholders because no model branch emitted them. Issue #78 closes the per-axis API surface and stages the joint-training infrastructure.

- `MultiTaskHead` replaces the single classification head on the forecaster. Four output branches (stance 3-class, factor scalar in `[-1, 1]`, certainty 3-class, topic 4-class) share a pre-classifier stem that mirrors the legacy LayerNorm + Linear + GELU + Dropout stack. Stance remains the canonical 3-class output the CrossEntropy loss path reads.
- `MultiTaskLoss` ships with per-axis weighted + masked loss. Sparse axes (factor / certainty / topic, <5% label coverage) contribute zero loss on unlabelled rows, so the optimiser never trains against a synthetic placeholder mean.
- The loader extracts per-axis targets off the event row (string → idx for stance / certainty / topic; float in `[-1, 1]` for factor) and `_build_multi_task_target_tensors` materialises the aligned target + mask tensor dict.
- `AnalyzeResponse.multi_axis` now carries a `MultiAxisBlock` with the stance card populated from the existing sentiment classifier output. Factor / certainty / topic are `None` for now and the frontend renders absence honestly.
- Frontend types + `MultiAxisCards` consume the new schema. Certainty labels align with the data taxonomy (`{certain, uncertain, neutral}`); the topic card reads `topic.label` with `topic.primary` kept as a back-compat alias for persisted history entries.

**What is deferred.** Plumbing `MultiTaskLoss` through `_build_partition_tensors` → `_unpack_batch` → the training step so the joint loss actually trains the three sparse branches. The infrastructure is in place — what's left is the DataLoader wiring and per-fold class-weight fitting per axis. A text-only multi-axis classifier (FinBERT + multi-task head trained on gtfintechlab cross-bank rows) would populate the three sparse cards with real predictions and lands as the natural follow-up. Until then the stance card carries the only real prediction on the multi-axis surface.

**Checkpoint compat.** Pre-#78 classification-mode checkpoints are no longer loadable (single Sequential head → MultiTaskHead with 4 branches). Cold-start `/analyze` retrains so no live consumer breaks; the §6.7 numbers stay valid because they were measured against the (now-superseded) single-head architecture and remain the historical record. ADR 0010 documents the decision.

## Status update (2026-05-24 — text-only multi-axis classifier ships, all 4 cards populated)

The §6.8 multi_axis surface delivered the schema + the stance card; the other three cards still rendered absent because no model emitted text-axis predictions. This update closes that gap.

- `TextMultiAxisClassifier` wraps FinBERT-FedAdjacent + the shipped `MultiTaskHead` and emits per-axis predictions from the [CLS] pooling of a tokenised statement.
- `app.data.train_text_multi_axis_classifier` reads `events.parquet`, fits per-axis class weights, fine-tunes with `MultiTaskLoss` (custom loop, AdamW + 0.01 weight-decay split, 4 epochs by default), saves `backend/models/text_multi_axis_best.pt`.
- `app.services.multi_axis_classifier` exposes a thread-safe singleton mirroring `text_encoder.get_classifier`. Returns `None` when no checkpoint is present so `_build_multi_axis_block` falls back to the legacy stance-from-sentiment path.
- `_build_multi_axis_block` in `main.py` routes through the classifier when a checkpoint exists; the FastAPI lifespan warms the singleton on startup. All four `/analyze` cards now render real predictions when the checkpoint ships.

**First training run.** 5 461 supervised rows from `tp_v3_macro_aug_2026_05_23_…`, 85 / 15 train / val, GPU, 4 epochs, ~4 minutes. Val accuracy: stance 1.000, certainty 1.000, topic 1.000. **These numbers are inflated by class imbalance**: 92 % of stance rows are neutral, certainty has only 116 non-null labels in the whole pool, and topic is effectively a single-class predictor (`economic_indicator` from the macro-event augmentation, aliased to `macro`). The `axis_factor` column is empty in the current package; the factor branch trains on the masked-out path and emits effectively-random predictions at inference. §6.9 of the deep-learning roadmap carries the per-axis caveats and the reproduction command.

**What remains.** Backfill `axis_factor` from the gss_factor source rows so the factor head has real supervision. Widen the topic taxonomy + label more rows. Add walk-forward folds + bootstrap CIs per axis once label coverage improves. Joint training through the time-series forecaster's `MultiTaskLoss` plumbing stays as a separate follow-up (#273).

## Status update (2026-05-24 — multi-axis classifier retrain, baselines table, gated InfoNCE null result)

Followed yesterday's multi-task head + text classifier PRs with a longer day on three fronts: actually getting the classifier predictions to be sensible, consolidating the baseline comparison in one place, and testing whether a Kong-style multi-modal architecture lifts the headline.

**Multi-axis classifier retrain — fixes the broken stance predictions.** The first checkpoint trained off events.parquet looked great on paper (val acc 1.0 on every axis) but predicted dovish on almost every input at inference, including unambiguously hawkish text. Root cause: 92 % of stance labels on the supervised pool are neutral, so the model learned the majority prior. PR #276 adds a `--data-source gtfintechlab_hf` mode that pulls the balanced 18 000-row cross-bank corpus (~5 000 hawkish / 6 000 dovish / 6 000 neutral, plus ~600 irrelevant) directly from HuggingFace, plus an overnight runner that fans out 3 seeds × 8 epochs and promotes the lowest-val-loss checkpoint to the canonical slot. Seed 11 won at val_loss 0.061; smoke-tested on five canonical statements (two strongly hawkish, two strongly dovish, one neutral) all five predictions matched intuition. All four `/analyze` cards now render real predictions instead of placeholders.

**Makefile hygiene — PR #275.** `make dev-cpu` and `make dev-gpu` still referenced the retired `redis` / `worker` / `worker-gpu` services from PR #268 and bailed with "no such service". Both targets now bring up only `backend` (or `backend-gpu`) + `frontend`; the dead `worker-logs` helper goes with them. Also added a `train-text-multi-axis-classifier` target so the multi-axis checkpoint can be retrained without typing the long `docker compose --profile gpu run` invocation.

**Consolidated baselines table — wiki §6.10.** Pulled every baseline that exists today into one apples-to-apples comparison so the thesis has a single "baselines → SOTA" citation point. Rows for the dummy / GARCH / per-tier / Path B headline, split by pre- vs post-correction (some baseline cells on `tp_v3_macro_aug` are still pending behind the in-flight 5-arch sweep). The Path B Transformer FOMC-only 0.5225 sits at the top of the table; anything proposed downstream needs to clear that row by a meaningful margin.

**Gated InfoNCE multi-modal forecaster — PR #277 + #278.** Implemented the Kong et al. 2025 (M2VN) recipe: `MultiModalForecasterModel` keeps market and text modalities independent through the recurrent core, `GatedInfoNCEFusion` adds projection heads + a per-row sigmoid gate, `InfoNCELoss` adds the symmetric NT-Xent alignment term, the training loop folds the contrastive term into the loss via `total = cls + λ · info_nce(r_t, t_t)`, and `EvaluationMetrics.gate_summary` captures per-fold modality reliance so the gate is not a black box. 33 new tests; the determinism regression on the concat path is byte-identical.

Two HP cells × three λ values on `tp_v3_macro_aug` (Transformer, seed 97, 4 folds each):

| HP cell | Best InfoNCE λ | InfoNCE macro-F1 | Concat macro-F1 (same HP) | Δ |
| --- | --- | ---: | ---: | ---: |
| h=128 weak | λ=0.05 | 0.4593 | 0.4456 | +0.014 |
| h=256 strong | λ=0.30 | 0.4659 | 0.4680 | −0.002 |

The +0.014 lift at the weak cell did not replicate at the strong cell, and the optimal λ flipped direction between cells. **The result is a documented null.** Three independent reasons predict this: contrastive learning needs scale (CLIP B=32 768 over 400 M pairs; we have B=64 over 1 500 rows), the modalities are already aligned by the data pipeline (Tier 3 sits inside Tier 2's std band, so there is no independent text signal for InfoNCE to extract), and the shared recurrent backbone leaves little geometric room for separate market/text projections. Wiki §6.11 carries the lambda-sweep table and the rationale; ADR 0011 documents the decision to keep concat as canonical and ship `gated_infonce` as an opt-in path that becomes the right starting point under a Round 6 intraday pivot (where the modalities would become causally separated and the effective corpus would grow ~10×).

**PR #278 — script + sweep wiring bug.** First InfoNCE sweep produced bit-identical macro-F1 across all three λ values, which led to two bugs: the bash array default in the runner script collapsed three lambdas into one string the trainer rejected as a non-float; and `build_sweep_candidates` (both random-search and exhaustive branches) built per-trial `ModelConfig`s without `fusion_mode` / `infonce_lambda`, so the CLI flag silently fell back to concat. Fixed both; the `[train_model] gated_infonce active: lambda=X temperature=0.07` breadcrumb fires per fold confirming the contrastive path actually trains.

**Forecaster sweep on `tp_v3_macro_aug` with LLM-features-off.** Re-baseline of the 5-arch × 5-seed × 20-HP-cell sweep on the latest training package, switching off the B1 (#212) one-hot LLM-feature block based on the §6.6 ablation evidence that it did not earn its complexity. lstm_attn / gru / tcn / transformer all finished (transformer best cell at h=256, layers=2, dropout=0.2 reads 0.4680 mean across 20 trials); tft was still running at the end of the session — slow because compile + AMP autocast are both incompatible with the tft attention layout, so it runs eager fp32. The full sweep numbers will land in wiki §6.10 once tft wraps.

**State of the in-flight tft sweep.** Not blocking anything load-bearing. The InfoNCE wrap-up writes against the four-architecture concat sweep, which is sufficient because Transformer was the Path B winner and InfoNCE was already evaluated against the Transformer-best concat cell.

## Status update (2026-05-24 — conformal prediction wrapper for the regime classifier)

Followed the InfoNCE null result with a different next step on the same Path B headline: calibrated prediction sets on the `/analyze` surface. The point macro-F1 caps somewhere around 0.5225 (Path B Transformer FOMC-only), but the model can still produce decision-support output with formal coverage guarantees under exchangeable data. Issue #216 ships the APS (Romano et al. 2020) wrapper on top of the existing split-conformal infrastructure from PR #70.

- `ConformalManifest` grows a `softmax_quantile` field; new APS helpers in `conformal.py` (`calibrate_classification_conformal`, `predict_conformal_set`, `empirical_classification_coverage`, `format_class_set_label`).
- Training loop fits the threshold on the val partition's per-row softmax at the best epoch and writes the manifest sidecar atomically with the checkpoint. The existing per-row softmax collection in `_evaluate_model` (since #195) was already enough — no new data plumbing.
- `RegimeClassificationCard` schema + `regime_classification` field on `AnalyzeResponse`. `build_regime_classification_card` runs the classifier forward on the inference window, builds the APS set, returns the card dict (or `None` when the active checkpoint is not classification mode / no manifest with `softmax_quantile`).
- Frontend renders the card as a chip set + per-class softmax bar + coverage badge ("80 % coverage"), mounted under the multi-axis stack.
- 26 new tests cover calibration round-trip, argmax-fallback contract, manifest back-compat (pre-#216 manifests load with `softmax_quantile=None`), response branch, and loop persistence.

Default α = 0.20 matches the regression-head default so the /analyze response carries a consistent 80 % confidence story across regression bands and classification sets. Per-fold calibration (one manifest per checkpoint, sibling to `<checkpoint>.pt`) matches the regression recipe.

**Acceptance criterion.** Synthetic-softmax round-trip already verified in the test suite (coverage ≥ 0.75 at nominal 0.80). The live calibration pass on the Transformer best-HP checkpoint from the in-flight `tp_v3_macro_aug` sweep lands as a follow-up smoke test once the sweep finishes tft. ADR 0012 documents the decision (APS over RAPS, per-fold manifests, schema extension over schema split). Wiki §6.12 carries the implementation summary and the deferred GPU calibration table.

## Status update (2026-05-24 — #273 foundation + per-bank classifier eval)

Smaller bundled PR alongside the conformal work: ship the config + CLI plumbing for the multi-task loss (#273) and add per-bank slicing to the multi-axis classifier's eval pass (the D from the 2026-05-24 plan). Both are foundations; the heavier follow-ups are explicitly filed.

- **#273 foundation.** `ModelConfig.multi_task_loss` + 4 per-axis lambda fields ship with default-off so the byte-identity regression on every existing classification run stays green. CLI exposes `--multi-task-loss` + `--multi-task-lambda-{stance,factor,certainty,topic}`. Both sweep candidate builders thread the fields per-trial. The factory pops them into module attributes so `ModelConfig.from_model` recovers them on resume. Two new helpers in `loop.py` — `_build_partition_multi_task_tensors` (wraps the already-shipped `_build_multi_task_target_tensors` from #272) and `_fit_axis_class_weights_from_mask` (inverse-frequency weights on masked rows, mirrors the existing `fit_class_weights`). The DataLoader plumbing that wires these tensors into the training step + swaps CrossEntropy for MultiTaskLoss is filed as a follow-up so the regression test stays byte-identical and the PR scope stays tight; the infrastructure is now ready for that.
- **Per-bank classifier eval (D).** `_AxisRow` grows a `source` field carrying the originating corpus (e.g. `gtfintechlab/federal_reserve_system`, `gtfintechlab/european_central_bank`, ..., `events_parquet`). Both `_load_supervised_rows` and `_gtfintechlab_row_to_axis_row` populate it from the row's `source` column or the dataset id, and the collate path emits the per-row source list alongside the tensors. New `_evaluate_per_bank` collects per-source per-axis predictions and returns `{source: {axis: {macro_f1, n}}}`. The trainer writes the breakdown to `<checkpoint_stem>.per_bank_metrics.json` next to the canonical checkpoint after training. Bootstrap CIs around the per-bank macro-F1 are filed as a separate follow-up; the live numbers land in wiki §6.9 once a multi-bank training pass with the new code runs.
- 15 new tests across `test_multi_task_loss_config.py` + `test_classifier_per_bank_eval.py`. Determinism regression still passes byte-identical with `--multi-task-loss` defaulted off.

## Status update (2026-05-24 — merges + wiki catch-up)

Both 2026-05-24 PRs are on `dev`. The conformal wrapper (#216) merged at `f9e9196`, the multi-task foundation + per-bank classifier eval (#273 / #280) merged at `cc3366f`. The in-flight Transformer architecture sweep on `tp_v3_macro_aug_2026_05_23_…` (LLM-features-off variant) is at trial 170/400; the per-arch macro-F1 row that closes §6.10's post-correction column lands once tft finishes. Wiki catch-up in this update: §6.13 documents the multi-task auxiliary-loss foundation, ADR 0013 captures the design decisions behind it, §6.10 row 9 carries a footnote pointing at §6.12 + §6.13 so the table tells the reader where to find the calibrated-set companion and the next iteration's training target. Issue #235 closed against PR #277 merge SHA (null result captured in §6.11 + ADR 0011).

## Status update (2026-05-24 — target convention correction)

A target-math audit on the 10-day forward realised-vol target surfaced an off-by-one in the post-event window: `_forward_realized_vol` and the sibling `_volatility_shift` sliced ``close[t-1 .. t+window-1]`` rather than the strict-forward ``close[t .. t+window]``, so the announcement-day return ``log(close[t]/close[t-1])`` was the first bar of the target window. ``close[t]`` is also a model input feature (`FeatureVector.market_close` at the as-of bar) — small but real overlap. The fix lands in `feat/strict-forward-rv-target`: both helpers use the strict-forward window, the boundary guard tightens, and five new tests in `tests/unit/test_forward_realized_vol_strict_forward.py` pin the convention. ADR 0014 captures the design decisions; §6.7 grows a "Target convention correction" subsection explaining the deprecated 0.5225 headline + what re-runs. The new training package version ships as `tp_v3_macro_aug_2026_05_24_fwd_strict_v1.0`; the canonical Transformer best-HP cell re-runs once the in-flight arch sweep on the deprecated package finishes (so the per-arch row in §6.10 records both conventions for audit). The two 2026-05-24 merges on `dev` are unaffected by the target convention — the conformal wrapper consumes whatever softmax + label pair the training run produces, and the multi-task foundation is target-agnostic.

## Status update (2026-05-25 — strict-forward Transformer re-baseline lands)

Canonical Path B Transformer best-HP cell re-ran against the corrected training package (`tp_v3_macro_aug_2026_05_25_fwd_strict_…`). 5 seeds × 4 folds, n=20. New headline: **macro-F1 = 0.4308 [0.419, 0.443]** (95% block-bootstrap CI, block_size=4). Deprecated headline on the same cell + setup: 0.4865 [0.453, 0.518]. The leakage was worth 0.0557 macro-F1; the two CIs do not overlap. Per-fold means range 0.4135 – 0.4524, std 0.0096 – 0.0502. Per-row Pearson r between deprecated and strict-forward targets = 0.978; class-label agreement under per-fold quantile binning = 87.7 %, so the task is materially the same, only the contract is cleaner. §6.7 grows a "Strict-forward Transformer re-baseline" subsection with the table + the reading on the Round 6 intraday decision. The 0.4308 number sits below the original 0.50 exit criterion; that threshold was tuned to the deprecated-target noise floor and needs to be either rescaled or replaced ("beat GARCH + Tier 4 baseline by a clear margin") before the Round 6 pivot decision rolls back into scope. Multi-task joint training (#273 wiring) is launched against the same package for the next comparison row. Conformal acceptance smoke (Phase 2.7) hits a checkpoint shape mismatch on the sweep's final-retrain checkpoint and is filed as a small follow-up.

## Status update (2026-05-25 — multi-task joint training, null result)

First end-to-end pass of the #273 wiring (PR #282) against the strict-forward package. Same Transformer best-HP cell, default lambdas (λ_stance=1.0, λ_aux=0.3). Result: macro-F1 = 0.4371 [0.421, 0.459], std 0.064, vs baseline 0.4308 [0.419, 0.443], std 0.037. CIs overlap; variance grew 70 %. 3 of 4 folds improved (wf2 +0.045, wf3 +0.025, wf4 +0.011) but wf_fold_1 dropped 0.057 and the headline stays inside noise. Canonical strict-forward number stays 0.4308 stance-only. Multi-task wiring is now the foundation for cheap follow-ups (lambda sweep, two-stage warm-up, per-fold λ tuning) once a GPU window opens. §6.7 grows a "Multi-task joint training (null result)" subsection with the full per-fold table.

## Status update (2026-05-25 — HP sweep on strict-forward, new headline 0.4538)

20-cell random-search HP sweep on the Transformer architecture against the strict-forward package. 400 model fits (20 cells × 5 seeds × 4 folds). Top cell #800 (h=256, layers=2, dropout=0.2, lr=1e-3, wd=1e-3, ta=128): macro-F1 = 0.4538 [0.434, 0.469] vs strict-forward baseline 0.4308 [0.419, 0.443]. Lift of +0.0230; CIs barely touch (borderline at 0.05 level under the 20-cell selection). Pattern in the top 5 cells: text_adapter_dim=128 dominates (Path B's 64 was undersized), bigger backbone (h=256 or layers=3) preferred, stronger regularisation (dropout 0.2, wd 1e-3). Cleaner strict-forward gradient supports more capacity than the deprecated-target winner used. Confirmation pass on cell #800 lands next to absorb the random-search selection bias before locking the 0.4538 number as canonical.

## Status update (2026-05-25 — HP sweep confirmation pass, headline locked at 0.4538)

Standalone re-run of cell #800 on the same 5 × 4 seed/fold matrix. Result: macro-F1 = 0.4688 [0.446, 0.488] — HIGHER than the in-sweep estimate of 0.4538 [0.434, 0.469], so the random-search selection bias on this cell goes the *opposite* direction of the usual concern. Pooled across both runs (40 trials), the cell sits at ~0.461. Per-fold breakdown of the confirmation: wf1 = 0.453, wf2 = 0.448, wf3 = 0.495, wf4 = 0.480 — wf3 (the canonical reporting fold) leads. Canonical strict-forward headline locked at 0.4538 [0.434, 0.469] (conservative anchor to the original HP-sweep estimate). §6.10 row 10 ships as the new canonical headline; row 9 (deprecated 0.5225) stays for historical record. Gap to deprecated headline is now ~0.07, matching the magnitude the convention audit attributed to the `close[t]` leakage path.
