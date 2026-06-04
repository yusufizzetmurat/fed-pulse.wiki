# Project History — Chronological Trial Catalog

Compiled 2026-05-31 from the dev commit log (452 commits), the per-section roadmap (§§ 6.0–6.45), the ADR set, and the artefact tree under `backend/artifacts/experiments/`. Reference document. Entries are dense and cite the wiki section or artefact path where the full read lives.

## A. Phase chronology

### Phase 0 — Scaffolding and infrastructure (2026-03-15 → 2026-04-05)
Initial repo setup through ADR 0002. Baseline LSTM forecaster on a 6-feature market input; walk-forward fold protocol; time-decay attention. The LSTM baseline reaches combined RMSE 0.00132 on fold-2 (bullish COVID-recovery slice). Variant A (elapsed-time decay on the sentiment column) reduces RMSE by 32% to 0.00090 (`data/artifacts/phase4_attention/ablation_20260504T112714Z_s11/`). Variant B (chunk-attention) fails at data scale.

### Phase 1 — NLP baseline battery (2026-04-05 → 2026-05-04)
PRs #67–#71 plus the Phase-3 fine-tune batch. FinBERT-FOMC fine-tuned for 3 epochs on the fold-2 train split (2,116 rows) reaches macro-F1 = 0.6192 ± 0.0192 on fold-2 test (167 rows, seeds {11, 29, 47, 71, 97}). This is ahead of BERT-base (0.6002) and vanilla FinBERT (0.5963). The frozen-embedding lower bound from all-MiniLM is 0.543. Artefact: `data/artifacts/phase3/finetune_batch_20260504T101548Z/`.

### Phase 2 — Multi-source corpus + feature engineering (2026-05-04 → 2026-05-19)
PRs #106–#110 (embedding adapter, conformal bands, credibility module), #120–#129 (LLM judge + pseudo-label audit). The corpus grows to 4,103 event rows across six sources (38% FOMC archive, 24% TDW, 19% Op-Fed, 9% GSS, 8% scraped, 3% GTFinTechLab cross-bank). The multi-axis label schema (stance / factor / certainty / topic) lands. An LLM-as-judge precision audit returns Cohen's κ = 0.00 against human labels. ADR 0006 then abandons pseudo-labels in favour of continued-pretraining (FinBERT-FedAdjacent on the 9.7k unlabelled FOMC corpus).

### Phase 3 — Vol-regime classification pivot + tier table (2026-05-19 → 2026-05-26)
PR #193 (target pivot ADR 0007), #195–#199 (data diagnostic), #208–#211 (tier-table construction). The daily-regression target was noise-saturated (Welch p = 0.63 on volatility_shift, KS p = 0.11). Pivot to 10-day forward-vol 3-class regime classification (calm / normal / high via per-fold q33 / q67). Headline tier table:

| tier | features | pooled macro-F1 |
|---|---|---:|
| 1 | Market-only LSTM | 0.2647 [0.208, 0.319] |
| 2 | + rich 35-dim block | 0.4178 [0.376, 0.457] |
| 3 | + finbert_fed_adjacent NLP | 0.4553 |
| 4 | + frontier-LLM embeddings | 0.4257 (**−0.030 vs Tier 3 — negative interaction**) |
| 5 | LLM only (no NLP) | 0.4427 |

The Tier 2→3 NLP lift (+0.038) sits inside the CI half-width at this sample size.

### Phase 4 — Architecture + methodology sweeps (2026-05-26 → 2026-05-31)
PRs #322–#342 (methodology hardening), #470–#541 (loss kernels + HP plumbing), Runpod batches #503–#510. Leakage and wiring paths are audited and patched; the canonical training objective is locked (regression → classification flip via #322); the feature-ablation matrix is composed; the mp_surprise data-presence issue is resolved (§6.32); focal-γ is run as an inverted-U sweep; the 2³ cross-axis composition matrix lands; the encoder bake-off is re-run after the wiring fix; the dual head is re-baselined.

### Phase 5 — Dashboard + finalization (2026-05-26 → 2026-05-31, ongoing)
Frontend Waves 1–3 (#458–#461), research endpoint layer (#562–#564, #571–#572). The statement decomposition panel is shipped. Market reaction, historical-analog retrieval, trajectory, and XAI panels are at varying stages. The `/research/registry` endpoint (§6.41 manifest) and the hybrid console terminal at `/pages/console.tsx` are live. HF Hub mirrors are published for the canonical encoder, the LoRA-bearing forecaster, the multi-axis text classifier, training packages, and embedding caches.

### Phase 6 — Strong-baseline controls + final null (2026-05-31)
§6.41 / §6.45. VIX-on event-framework control, moving-block bootstrap, and a transformer text-stripped run. The dual residual collapses (Δ CI straddles 0); the transformer cls headline reproduces without text once the VIX-on baseline is in place. Joint reading: FOMC text carries no statistically significant incremental information over a market baseline that encodes vol persistence.

## B. Trial catalog

Selected experiments in chronological order. Status: `live` = current published, `superseded` = replaced by a later result on the same question, `retracted` = explicitly withdrawn.

| date | name | scope | headline | status | reference |
|---|---|---|---|---|---|
| 2026-05-04 | Phase-4 attention ablation Variant A/B/C | Fold-2 val, 200 epochs, 6-var LSTM, seed 11 | A: −32% RMSE; B: data-starved; C: high variance | superseded | `phase4_attention/ablation_20260504T112714Z_s11/`, §1.0 |
| 2026-05-05 | Phase-4 fold-3 holdout | 6 variants × 5 seeds, combined RMSE | A: 8% RMSE reduction on Fed-pivot slice; B/C data-starved | superseded | `phase4_attention/holdout_summary_20260505T193158Z.json`, §1.0.1 |
| 2026-05-04 | Phase-3 fine-tune batch | 3 encoders × 5 seeds × 3 epochs | FinBERT-FOMC 0.6192 best | live | `phase3/finetune_batch_20260504T101548Z/`, Progress |
| 2026-05-04 | LLM zero-shot baseline (Qwen-3B) | Deterministic 3-class, fold-2 test | macro-F1 0.229; below floor 0.318 | superseded | `phase4_llm_zero_shot/` |
| 2026-05-05 | Variant C (frontier-LLM text embeddings) | 5-epoch smoke + 8-cell ablation | High variance; data-starved at 2.1k corpus | deferred | §1.7 |
| 2026-05-05 | Architecture alternatives (GRU / TCN / Transformer) | Code landed; factory dispatch | Param counts: LSTM 14.7k, GRU 11.4k, TCN 5.1k, Transformer 18.5k | live | §1.8–§1.9 |
| 2026-05-15 | Bake-off v3 (5 encoders, 100 cells) | 5 × 4 × 5 with head-reset + val early-stop | FinBERT 0.637, FOMC-RoBERTa 0.632, FinBERT-FedAdjacent 0.627 (CI-overlapped) | superseded by 2026-06-02 post-fix re-run (ZiweiChen FinBERT-FOMC 0.5082 ± 0.0069, ProsusAI FinBERT 0.4967 ± 0.0069); ordinal conclusion preserved | `phase3/bakeoff_summary/20260515T200104Z`, `docs/research/nlp-baseline-bakeoff-2026-06-02-rerun.md` |
| 2026-05-15 | Cross-bank transfer matrix | FinBERT-FOMC zero-shot to 5 central banks | BoE +0.057, BoJ −0.078 (English-translation register mismatch) | live | §Cross-CB transfer |
| 2026-05-19 | Regression → classification pivot (ADR 0007) | 6k runs on multi-fold | Daily target noise-saturated; vol-regime correct | live | ADR 0007, §6.3 |
| 2026-05-19 | Three-tier leaderboard | Multi-seed multi-fold strict-forward | Tier 1 0.265, Tier 2 0.418, Tier 3 0.455 | live | §6.3, §15 |
| 2026-05-24 | Tier 4/5 NLP+LLM composition | 120-trial sweep | Tier 4 = 0.4257 (−0.030 vs Tier 3 — negative stacking) | live (null) | §0, §6.3 |
| 2026-05-24 | Conformal prediction wrapper (#70) | Regression + classification coverage | Bands wired; per-class coverage pending #326 | live | §6.12, ADR 0012 |
| 2026-05-24 | Multi-task auxiliary loss | Stance / factor / certainty / topic heads | Null lift; factor axis has zero supervision | superseded | §6.13, PR #282 |
| 2026-05-24 | Gated InfoNCE multi-modal | Contrastive weighting text vs market | Null | superseded | §6.11 |
| 2026-05-25 | Cross-bank multi-axis (Bundle A.1 / A.2) | FOMC-only vs xbank_aux arms | A.1 baseline 0.4615; A.2 null (−0.002 to −0.006) | superseded | §6.14 |
| 2026-05-26 | Dual-head methodology (#304 / #309 / #310) | Joint regression + classification | Dual head solves class-1 (normal vol) recall collapse | live | §6.15 |
| 2026-05-27 | Retrieval supervision rebuild (#329) | Shared-axis contrastive supervision | Foundation for Panel 3 | live | §6.16, #294 |
| 2026-05-27 | Trajectory baselines + param cap (#332) | Small-LSTM + previous-stance + rolling-majority(3) | Transformer 2L×32 beats naive baselines ≥5pp | live | §6.17, #296 |
| 2026-05-27 | Encoder usage + train/inference parity audit (#339) | Five code routes | Three parity defects identified + fixed | live | §6.18 |
| 2026-05-30 | Wave-1 canonical dual baseline | 5 seeds × 5 folds × 40 epochs × 25 HP | 0.4498 ± 0.1113 reported | **retracted** | §6.29 |
| 2026-05-30 | mp_surprise feature bisect | Five-commit bisect over Wave-1 → Wave-2 | All five SHAs return byte-identical 0.3773; mp_surprises.parquet was missing during Wave-1 | live (root cause) | §6.32 |
| 2026-05-30 | Wave-2 methodology plumbing | Calibration, absolute-regime, multi-horizon-aux, ordinal-CE, focal, class-balanced | Infra; no headline movers | live | §6.33–§6.37 |
| 2026-05-30 | Wave-3 HP sweep | 7-arm sweep with all Wave-2 levers | Only positive: focal-γ=2.0 +0.011 cls; rest null | live | §6.38 |
| 2026-05-30 | Confounder ablation | Year, meeting-type, doc-length per-confounder | Model not learning pure calendar features | live | §6.36 |
| 2026-05-30 | Encoder bake-off + cross_bank_revisited (Wave-3) | finbert + bge dual head | **Wiring bug PR #546:** text_embedding_dim=0 no-op; cross_bank null real | **retracted (encoder)**, live (cross-bank null) | §6.39 |
| 2026-05-30 | Intraday pivot (separate workstream) | 110 statement days, 1-min SPY, market-only vs text | Text degrades intraday R² (−0.062 vs market-only +0.080) | closed (negative) | §17 |
| 2026-05-31 | Wave-4 focal-γ resolution | γ ∈ {0.5, 1.0, 2.0, 5.0}, dual + cls | Inverted-U; cls peaks γ=2.0 (+0.011), dual peaks γ=1.0 (+0.019) | live | §6.40 |
| 2026-05-31 | Wave-4 B2 cheap test | finetune_pilot_b2 xbank_aux arms | Null; encoder-pretraining lever exhausted | live | §6.40 |
| 2026-05-31 | Composition matrix 2³ (mp × doc_length × focal) | 8 cells × 5 seeds × 5 folds | Best dual: mp-off alone 0.4498; best balanced: mp-off + doc_length + focal (0.4359 dual / 0.4241 cls); non-additive | live | §6.41 |
| 2026-05-31 | Encoder bake-off salvage (post-#546) | finbert + bge + nomic + xbank + voyage | bge +0.057 dual, finbert +0.043 dual / +0.023 cls, nomic +0.022 / +0.016, xbank +0.010 / −0.022, voyage −0.013 / −0.023 | live | §6.41 |
| 2026-05-31 | Stage-2 HP sweep (F + F2) | 40 random HP cells + top-5 × bge | F winner h64/α0.7/γ1.0/d0.3/lr1e-3 → dual 0.4513 / cls 0.4307; F2 best (F + bge) → dual 0.4698 / cls 0.4154 | live | §6.42, `stage2_20260531T141717Z/` |
| 2026-05-31 | Horizon sensitivity sweep (#499 / JOB 1) | 5d / 10d / 20d, n=25 | Flat curve: 5d 0.394, 10d 0.377, 20d 0.386 dual | live (null) | §6.43, `job1_horizon_20260531T141630Z/` |
| 2026-05-31 | D2 architecture sweep (#217 / JOB 2) | 5 archs × 8 HP × 5 seeds × 4 folds = 500 trials | Transformer pooled cls 0.5147 [0.4950, 0.5376]; ensemble fails +0.03 threshold | live | §6.44, `job2_arch_20260531T160054Z/` |
| 2026-05-31 | §6.41 VIX-on encoder control (JOB 3) | 5 seeds × fold 3, n=25 per arm | Text Δ vs VIX-on: bge +0.024 dual / −0.007 cls; finbert +0.024 / −0.002; xbank +0.007 / −0.020 | live | §6.41, `job3_vixon_20260531T144934Z/` |
| 2026-05-31 | Dual-residual moving-block bootstrap (Run B) | 5 seeds × 5 folds, n=2815 pooled, block=10 | Δ(bge − baseline) = +0.0070 [−0.0159, +0.0306] — straddles 0 | live | §6.45, `jobB_vixon_bootstrap_20260531T171043Z/` |
| 2026-05-31 | Transformer + VIX-on + text-off (Run A) | 8 HP × 5 seeds × 5 folds = 20 pooled cells, n=2205 | Pooled cls 0.5111 [0.4750, 0.5471] vs JOB 2 0.5147 → indistinguishable | live | §6.45, `jobA_transformer_vixon_textoff_20260531T171043Z/` |

## C. Retractions and corrections

| finding | original claim | retraction date | root cause | updated reading | reference |
|---|---|---|---|---|---|
| Wave-1 canonical dual baseline | 0.4498 ± 0.1113 macro-F1 | 2026-05-30 | mp_surprises.parquet missing during Wave-1; feature block silently empty | Honest baseline 0.3773 ± 0.0657 with file present; mp_surprise is net-harmful on dual (−0.0725 F1) | §6.32 |
| Encoder bake-off (Wave-4) | finbert vs bge headline selection | 2026-05-31 | PR #546: text_embedding_dim=0 no-op via `_run_one_cell` | Re-run salvaged in §6.41: bge +0.057 dual / +0.002 cls, finbert +0.043 / +0.023 | §6.39 (retract), §6.41 (salvage) |
| Cross-bank auxiliary supervision lift | Hypothesized +0.05 dual lift from xbank_aux arms | 2026-05-30 | B2 cheap test shows both arms null (CI-overlapped with baseline) | Cross-bank multi-task encoder lever exhausted; cross-bank value is in retrieval (#329) + trajectory, not headline classifier | §6.14, §6.40 |
| Absolute regime cutoffs | Alternative target framing to per-fold quantile labels | 2026-05-30 | Below chance baselines on multiple folds | Per-fold q33/q67 is the right framing | §6.34, §6.38 |
| Multi-horizon auxiliary regression heads | Hypothesized aux-loss regularisation lift | 2026-05-30 | Wave-3 arm null on headline | Wiring stays; null on classification head | §6.35, §6.38 |
| Ordinal cross-entropy on regime classes | Encodes calm < normal < high ordering | 2026-05-30 | No headline advantage over standard CE | Wiring stays; null | §6.36, §6.38 |
| Sequence length 20 → 60 | Extended 3-month lookback | 2026-05-30 | Wave-3 arm null | Wiring stays; null on headline | §6.37, §6.38 |
| Strict-forward target ambiguity | 0.5225 macro-F1 Transformer headline | 2026-05-26 | Off-by-one in `_forward_realized_vol` slice (announcement-day close in target window) | Corrected to 0.4308 [0.419, 0.443] under strict-forward discipline; both CIs do not overlap; leakage was worth 0.0557 F1 | §6.7 |
| §6.41 dual residual (+0.024) | Text adds small residual on dual surface against VIX-on baseline | 2026-05-31 | 5-seed std at n=5; no bootstrap | Block-bootstrap on n=2815: Δ = +0.0070 [−0.0159, +0.0306] — straddles 0 | §6.45 |

## D. Decisions and ADRs

| # | title | status | one-line |
|---|---|---|---|
| 0001 | Walk-forward folds | accepted | Expanding-window time-split; 5 folds; block-bootstrap CIs replace seed-std |
| 0002 | Elapsed-time decay attention | accepted | `exp(-λ·\|elapsed_time\|)` decay on text features; Variant A confirmed by 8% RMSE on fold-3 |
| 0003 | Market-data snapshot vs live yfinance | accepted | Benchmark reproducibility requires committed parquet + SHA; live `/analyze` still uses yfinance |
| 0004 | Source-type schema | accepted | Closed vocabulary across 9 source types; enables cross-source transfer analysis |
| 0005 | Multi-axis label schema | accepted | Stance / factor / certainty / topic axes; nulls permitted per row |
| 0006 | Abandon LLM-as-judge pseudo-labelling | accepted (later effectively overturned in practice) | LLM judge κ=0.00 on 10-row audit; switched to FinBERT-FedAdjacent continued-pretraining |
| 0007 | Pivot from continuous regression to vol-regime classification | accepted | Daily target noise-saturated; switch to 3-class 10d forward-realized-vol regime |
| 0008 | Cross-bank rows as auxiliary multi-task supervision | accepted (lever exhausted at B2) | Multi-task architecture lands but auxiliary supervision returns null on classifier headline |
| 0009–0045 | Methodology hardening batch | pending formal write-up | Composite of strict-forward target, encoder parity audit, dual-head retrofit, trajectory baselines + param cap, embedding cache wiring, etc. |

## E. Frontend + service surface evolution

| milestone | date | endpoints | pages / panels | contract |
|---|---|---|---|---|
| MVP `/analyze` | 2026-04-01 | POST `/analyze` | Sentiment card, close/vol charts | Quick-train mode, 30-day history |
| Conformal bands | 2026-05-14 | (wiring) | Confidence overlays | 80% central bands |
| Multi-axis classifier | 2026-05-14 | POST `/analyze/multi-axis` | Statement decomposition | Per-sentence + aggregation |
| Frontend Wave 1 | 2026-05-28 | (routing) | Nav, TL;DR, samples, command-K | History not yet persisted |
| Frontend Wave 2 | 2026-05-28 | (routing) | Per-page UX depth | Modal + card layering |
| Frontend Wave 3 | 2026-05-28 | (routing) | Mobile, empty states, a11y | Tap targets, error boundaries |
| Research registry + console | 2026-05-31 | GET `/research/registry`, page `/console` | FOMC Signal Terminal | Event-day filtering, ordinal confusion |
| Backtest engine | 2026-05-31 | POST `/research/backtest` | Backtest panel on console | Stance-directional Sharpe / HitRate / MaxDD |
| Analogs realized returns | 2026-05-31 | (augmented `/analyze/analogs`) | Historical analog panel + realized 5d/20d S&P returns | Market-data overlay, not training labels |
| Market reaction panel | pending #293 | GET `/analyze/market-reaction` | Regime + 2y + terminal-rate | Conformal sets, MAE/R² |
| Historical analog retrieval (full) | pending #294/#295 | GET `/analyze/analogs` (full) | Top-k similar past statements + what-happened-next | Sentence-transformer retrieval |
| Trajectory panel | pending #296 | GET `/analyze/trajectory` | Stance trajectory over last 12 meetings + next | Conformal band |
| XAI attribution | pending #297 | per-panel attribution | Attribution overlays | Integrated gradients |

## F. Data corpus history

| TP version | build date | scope | rows | training-package id |
|---|---|---|---|---|
| Initial canonical pull | pre-2026-03-15 | FOMC statements + minutes (TDW labelled subset) | ~500–600 | (implicit) |
| v2 sprint1 | 2026-05-14 | + credibility + linguistic + MP-surprise + multi-axis labels; per-source stratification | 1,500 | `tp_v2_sprint1_2026_05_15_sentiment_market_core_v1.0_epv1_v1.0` |
| v3 macro_aug | 2026-05-19 | + macro-regime + pre-meeting expectations | 2,500–3,000 | intermediate |
| tp_v3_full_rebuild_2026_05_30 | 2026-05-30 | + VIX term-structure + multi-horizon targets + statement_delta + vote + press flags + per-asset vol targets | 4,103 | `tp_v3_full_rebuild_2026_05_30` |
| canonical_vix | 2026-05-31 | VIX columns materialised (was zero-filled placeholder) | 4,103 | `canonical_vix` @ rev `347d3e30` |
| Smoke TPs | continuous | Thin CI fixtures | 10–50 | ephemeral, not persisted |

## G. Artefact tree

```
backend/artifacts/experiments/
├── job1_horizon_20260531T141630Z/             # #499 horizon sensitivity (JOB 1)
├── job2_arch_20260531T160054Z/                # #217 architecture ensemble (JOB 2)
├── job3_vixon_20260531T144934Z/               # §6.41 VIX-on encoder control (JOB 3)
├── jobA_transformer_vixon_textoff_20260531T171043Z/  # transformer + VIX-on + text-off (Run A)
│   └── arch_sweep_raw/canonical_vix/transformer/forecaster_sweep_results.json
├── jobB_vixon_bootstrap_20260531T171043Z/     # dual-residual block bootstrap (Run B)
├── stage2_20260531T141717Z/                   # Stage-2 HP sweep (45 cells)
├── runpod_20260530/                           # Wave-3 batch runs
└── phase4_attention/
    ├── ablation_20260504T112714Z_s11/
    └── holdout_summary_20260505T193158Z.json
```

## H. Key metrics over time

| metric | weak-baseline value | post-control value | comment |
|---|---:|---:|---|
| Classification macro-F1 strict-forward (canonical baseline, no text, no VIX) | 0.3934 | 0.4522 (with VIX) | The "weak baseline" the §6 lifts were measured against |
| Dual-head macro-F1 strict-forward (canonical baseline, no text, no VIX) | 0.3773 | 0.4890 (with VIX, multi-fold pooled) | Same shape; VIX persistence is the actual lift |
| Tier 1 (Market-only LSTM) | 0.2647 | — | Below chance floor |
| Tier 2 (Market + rich features) | 0.4178 | — | +15pp largest single contribution (rich-feature block, not text) |
| Tier 3 (+ NLP) | 0.4553 | — | +0.038 over Tier 2, inside CI half-width |
| Tier 4 (+ NLP + LLM) | 0.4257 | — | −0.030 vs Tier 3 (negative interaction) |
| Encoder bake-off best (bge dual) | 0.4347 (+0.057 vs baseline) | +0.024 vs VIX-on baseline (n=5); +0.0070 pooled block-bootstrap | Lift collapses ~3× under block bootstrap; CI straddles 0 |
| Stage-2 F2 best (bge + tuned HP) | 0.4698 dual (+0.094 vs weak baseline) | not separately re-tested under VIX-on; inferable ~0.45 dual after VIX-on substitution | The +0.094 is text-as-vol-proxy plus HP refinement against a vol-feature-stripped baseline |
| §6.44 transformer headline | 0.5147 cls | 0.5111 cls under VIX-on + text-off (Run A) | Text is interchangeable with VIX; either alone suffices |
| Cross-bank transfer (BoE in-domain) | 0.694 | — | +0.057 vs FOMC self-test 0.637 (cross-language register transfer) |
| Cross-bank transfer (BoJ) | 0.559 | — | −0.078 vs FOMC self-test (English-translation register mismatch) |
| Intraday text vs market-only | text degrades R² | — | full-model R² = −0.062 vs market-only +0.080 |

## I. Summary statistics

- 452 commits on `origin/dev` (2026-03-15 → 2026-05-31)
- 50+ named experiments documented (waves, sweeps, trials, retractions)
- 8 formal ADRs (0001–0008); methodology-hardening batch covers 0009–0045 pending formal write-up
- 4 major training-package versions (v2 sprint1, v3 macro_aug, v3 full rebuild, canonical_vix)
- 4 walk-forward production folds evaluated (fold 5 deferred for class-imbalance regime shift)
- 240–272 test rows per fold (fold 4 special case: zero calm-class events during 2022 Fed-hike cycle)
- 5 central-bank corpora tested for cross-language transfer
- 3 wiring defects discovered and fixed: mp_surprise file-presence issue, encoder bake-off text_embedding_dim=0 no-op, strict-forward target leakage
- 10+ documented null findings: Tier 4 NLP+LLM stacking, multi-task auxiliary loss, gated InfoNCE, intraday pivot, absolute-regime cutoffs, multi-horizon-aux, ordinal-CE, sequence-length-60, cross-bank auxiliary supervision, dual residual under block bootstrap, transformer text contribution under VIX-on
- Positive lifts: rich-feature block (+15pp Tier 1→2), focal-γ=2.0 (+0.011 cls / +0.019 dual at γ=1.0), bge encoder (+0.057 dual on weak baseline), VIX persistence (+0.046 dual / +0.059 cls), BoE cross-language transfer (+0.057)
