# Text-as-Forecast: the Comprehensive Null

## Summary

Across roughly eight independent designs, FOMC and Fed-system text adds no
incremental forecasting value over a strong market baseline. The null was
re-tested with progressively stronger architectures (point-feature gated
fusion, contrastive alignment, late-fusion LSTM, clean-room reimplementation,
LoRA fine-tuning) and progressively varied targets (intraday equity direction
and magnitude, daily realized vol at h=1/3/5/10/22, vol regime classification,
abnormal volume, jump-variation share, downside semivariance, cross-asset
realized correlation, dollar-index RV, short-end Treasury yield reactions, and
forecast-error calibration). PRs and research notes span 2026-04 through
2026-06-02 (intraday pivot ADR 0045, the dense-forecasting branch, the
late-fusion rebuild, Corners A/B/C/D/E, the reverse-direction tests, and the
stance-instrument validity test). FOMC text remains useful for multi-axis
stance, semantic diff, per-sentence XAI, and retrieval of historical analogs;
it does not move the forecast cards.

## The setup that allowed clean tests

What makes each of these tests informative, rather than another underpowered
"text didn't help" footnote, is the discipline that frames them. Every test
uses walk-forward folds with horizon-length embargo, train-only fitting of
PCA / encoders / scalers, and a HAR-or-AR baseline (not random walk, not
mean). Block-bootstrap confidence intervals with block length equal to the
forecast horizon prevent overlapping windows from inflating significance.
The later corners (A, B, C, D, E and the reverse-direction tests) were
pre-registered before any result was inspected, with Bonferroni correction
over the cell count fixed in advance. Power was documented: at n=262 FOMC
test days the text-vs-HAR contribution is powered to detect a marginal R² of
0.018 at rv_3 and 0.052 at rv_5, both well above the observed null deltas.
The text-side feature is leak-safe (as-of forward-fill, never same-day for
intraday targets that close before the text is public). The market baseline
already carries FOMC-calendar features (trading-days since/until the
last/next statement), so any residual text contribution isolates content,
not FOMC-day detection.

## Results by channel

### Equity direction (intraday window)

The result-improvement track plateaued near the signal-to-noise ceiling of
the forward-10-day realized-vol regime target (strict-forward Transformer
re-baseline ≈ 0.43 macro-F1). Cieslak–Schrimpf (2019), Lucca–Moench (2015),
and Boguth–Grégoire–Martineau (2019) argue that FOMC text moves the intraday
~30-minute announcement window, not 10-day-forward vol. Round 6 / Path 2
swapped the target accordingly: predict the SPX reaction in the window
around the 2:00pm ET statement release.

- **Data.** 1-minute SPY (SPX proxy) bars for the 13:30–15:00 ET slice of
  every FOMC statement day. Backfilled first from Polygon (Starter tier,
  5-year history → 41 events, 2021–2026), then from Alpha Vantage (deep
  history → 110 events, 2013-01-30…2026-04-29, the era of consistent 2:00pm
  releases where the 14:00 boundary is valid). Full 91-bar windows, no gaps.
- **Targets, two windows.** Immediate 14:00→14:30 and delayed 14:30→15:00.
  Direction = sign(return) (2-class); magnitude = |return| (regression).
- **Features.** Pre-announcement market modality is the 13:30→14:00 bar
  sequence (log-return, cumulative return, volume z-score), with a hard
  leakage guard. No target-window bar enters the features. Text modality is
  the mean-pooled `finbert_fed_adjacent` CLS embedding of the statement.
- **Model.** The existing `MultiModalForecasterModel` (gated-InfoNCE fusion),
  trained as a 2-class classifier (direction) and as a regressor (magnitude).
  Determinism seed 11.
- **Evaluation.** 4 expanding walk-forward folds; pooled out-of-fold
  directional accuracy (vs majority-class) and out-of-sample R² / RMSE /
  Spearman (vs a mean-magnitude baseline), each with a 90% bootstrap CI,
  against a market-only ablation (text zeroed).

Direction (n=110):

| window | full | market-only | majority | 90% CI |
| --- | ---: | ---: | ---: | --- |
| immediate | 0.545 | 0.500 | 0.500 | [0.455, 0.636] |
| delayed | 0.534 | 0.523 | 0.568 | [0.455, 0.625] |

Magnitude (n=110):

| window | full R² | market-only R² | full Spearman |
| --- | ---: | ---: | ---: |
| immediate | −0.062 ([−0.123, −0.014]) | +0.080 | −0.116 |
| delayed | −0.029 | −0.129 | −0.022 |

An n=41 de-risk on the immediate direction window had looked promising
(0.656) but did not survive the scale-up. At n=110 the per-fold pattern
reversed and accuracy collapsed to chance, confirming the earlier figure as
small-sample overfitting.

FOMC text does not predict the intraday reaction in either direction or
magnitude beyond a market-only baseline. On the immediate magnitude window,
adding text degrades the forecast (market-only R²=+0.080 → full −0.062).
The one positive figure is not about text. Market-only immediate-magnitude
R²=+0.080 (Spearman 0.256) reflects volatility clustering. Pre-announcement
price action weakly predicts reaction size, a known ARCH-type market effect
independent of FOMC communication. Cause is structural: the event design
squeezes the problem into ~110 examples of a noisy target, FOMC statement
text is near-templated meeting-to-meeting, so whole-document mean-pooled
embeddings carry little discriminative variance, and the reaction responds
to the surprise (text minus expectation), which raw text level does not
encode.

Closed as a documented negative result; not wired into serving. The
architecture decision record lives at `docs/adr/0045-intraday-pivot-direction-derisk.md`
on the `intraday-pivot` branch.

### Equity direction + magnitude (daily / dense reframe)

Every prior framing squeezed the problem into ~110–2,400 discrete FOMC
events. The dense setup forecasts every trading day on the existing daily
market history (`_market_cache`: GSPC 1975→2026, VIX, rates), with
FOMC-ness as a feature rather than the sampling unit. Targets are realized
vol at h=1/3/5/10 days and 3-day abnormal volume (regression, log-vol).
Baselines are HAR-RV (vol) and AR (volume). 9,096 walk-forward days (1990+),
embargoed, seed 11.

Marginal value of text over the market baseline was tested on FOMC-day rows
(per-fold PCA of the FinBERT `finbert_fed_adjacent` embedding plus a
statement-delta scalar; ridge on the baseline residual; 262 FOMC-day test
rows, 1990+).

- Full text block: Δ R² negative on every target (CIs clear 0); the 16-dim
  block overfits.
- Delta-only (cleanest): Δ collapses to ≈0 on vol (CIs straddle 0); volume
  −0.13 [−0.29, −0.02]. The single "surprise" scalar significantly hurts the
  most-favourable channel.
- Text standalone (vs the mean): text cannot beat the mean on FOMC-day
  vol/volume (R² ≤ ~0 everywhere; rv_5's +0.077 sits within noise).

The market-feature baseline already predicts the FOMC-day volume spike
(R²=0.34); text adds nothing about its size.

A correct pipeline should find vol predictable and returns unpredictable. If
returns leaked, so would vol.

| test | R² | reading |
| --- | ---: | --- |
| +control: vol (rv_5) via HAR | +0.480 | vol predictable, matches HAR literature |
| −control: next-1d return (momentum) | +0.003 | returns unpredictable, no leakage |
| −control: next-5d return | +0.004 | efficient markets, as expected |
| trap: next close *level* (random walk) | +1.000 | predicting price levels is a random-walk artifact, zero skill |

The ~0 return R² is decisive: a leaky pipeline would show returns
predictable too.

Encoder-invariance of the text null. Standalone R² (text vs the mean) on
FOMC-day rows, three encoders:

| encoder | rv_1 | rv_3 | rv_5 | rv_10 | av |
| --- | ---: | ---: | ---: | ---: | ---: |
| finbert_fed_adjacent | −0.43 | −0.32 | +0.08 | −0.58 | −0.19 |
| finbert_fed_adjacent_xbank | −0.85 | −2.77 | −0.45 | −2.64 | −3.54 |
| ProsusAI/finbert | −3.77 | −0.37 | −1.61 | −2.25 | −0.99 |

No encoder, in any mode (full PCA-16 / delta-only / standalone), beats the
mean on any target. The more domain-tuned `xbank` is more negative; its
embeddings carry no vol/volume signal, so the ridge overfits noise harder.
The sign is the finding, the magnitude is overfit. The bottleneck is the
target, not the representation.

Multi-horizon flicker fails encoder-invariance. The 4-encoder
text-vs-market block CI on RV magnitude shows text degrading next-day vol
across all four encoders. The 22-day positive is encoder-dependent and
fragile (barely positive on FinBERT and gte, straddling zero on bge and
e5-large), the conservative direction.

Block-bootstrap CIs + Diebold–Mariano on the text-vs-HAR contribution.
n=262 FOMC test days pooled across 5 walk-forward folds; 10,000 moving-block
bootstrap iterations with block length equal to the forecast horizon, blocks
sampled within fold so the resampling never synthesises a cross-fold seam.
DM is one-sided H1 *text loss < HAR loss* with a Newey-West HAC lag of `h−1`
and the Harvey-Leybourne-Newbold small-sample correction.

| horizon | R² HAR-only | R² HAR+text | Δ R² (text − HAR) | 95% CI on Δ (block) | 95% CI on Δ (iid) | DM p |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| rv_1 | +0.224 | +0.209 | −0.015 | [−0.071, +0.035] | [−0.072, +0.035] | 0.71 |
| rv_3 | +0.425 | +0.433 | +0.007 | [−0.004, +0.021] | [−0.007, +0.021] | 0.073 |
| rv_5 | +0.553 | +0.530 | −0.023 | [−0.072, +0.010] | [−0.072, +0.011] | 0.87 |

All three Δ CIs straddle zero under both resampling schemes. The DM test is
nowhere near significant in either direction. The block correction tightens
rv_3 by about 10% and is a no-op at rv_1 and rv_5. The HAR-only baseline at
rv_5 sits at 0.553 [+0.468, +0.622]: the 0.56 headline R² on the dense daily
panel belongs to HAR, not to the text-augmented model.

Documented power on the null. Standard error of Δ(R²) derived two ways
(bootstrap distribution and Newey-West HAC with Bartlett kernel) agree
within 1% across all three horizons. MDE = (z_α + z_β) × SE = 2.487 × SE.

| horizon | SE on Δ(R²) | MDE @ 80% power |
| --- | ---: | ---: |
| rv_1 | 0.027 | 0.068 |
| rv_3 | 0.007 | 0.018 |
| rv_5 | 0.021 | 0.052 |

The observed deltas at every horizon sit well inside their respective null
bands. Marginal R² gains above ~0.05 at the 5-day horizon are ruled out at
80% power.

LoRA McNemar. Fine-tuning the full encoder end-to-end with no PCA
bottleneck, on the daily direction target, came back flat null: full
direction accuracy 0.545 vs market 0.544, McNemar p=0.92.

Powered intraday n=167 rebuild reaches the same verdict. The intraday event
frame was extended back to 2006 by backfilling the pre-2013 FOMC statement
days (intraday SPY, wide window; the announcement is anchored at the known
release time per era, 2:00pm from 2013, 2:15pm before, with a tight 12:30
volume-spike override for the 2011-12 press-conference meetings), roughly
doubling it to n=167. At that power the fused (text+market) model is no
better than market-only at any PCA dimension, and at k=12 worse (McNemar
p=0.008).

Reconciliation with the event-based +0.04 macro-F1. The event-based
analysis reported a small text lift on 3-class vol-regime classification
(FinBERT encoder +0.04, but "within 1 SD at n=20, not statistically
convincing," and "LLM features ≈ NLP, substitutable not additive"). The
difference is baseline strength, shown by toggling the vol-feature group on
identical dense data (lstm_attn, FOMC events, finbert):

| dense market baseline | market-only F1 | finbert +text Δ (regime cls) |
| --- | ---: | ---: |
| strong (VIX + HAR realized-vol lags) | 0.468 | −0.073 |
| weak (no VIX, no vol lags) | **0.273** | **+0.094 [+0.03, +0.16]** |

Strip the vol features and the baseline collapses to 0.273; finbert text
then lifts classification +0.094, reproducing the event-based result.
Re-add VIX + HAR and it reverses to −0.07. The +0.057 measures
text-as-vol-proxy, not text-as-incremental-information-over-vol.

### Gated fusion + contrastive alignment (six targets)

Page-18-era objections were "wrong corpus / wrong loss / wrong architecture
/ wrong target / wrong encoder." The gated-fusion + contrastive setup
closes each:

- Corpus (18× larger): 2,000 typed documents scraped from federalreserve.gov,
  2006–2026: 1,312 speeches, 276 testimony, 172 statements, 148 minutes, 92
  press-conference transcripts. Contrastive learning needs many pairs; this
  is the regime where it is viable.
- Architecture: a gated fusion model with a learned scalar gate
  `fused = market + g·text`, floored so that on days with no fresh
  communication the gate is forced to zero and the model collapses to the
  pure market path.
- Loss: InfoNCE alignment for regression targets, and supervised contrastive
  (SupCon) for the classification target. SupCon is the label-aware
  objective that pulls same-regime statements together rather than pushing
  them apart, addressing the false-negative problem that vanilla InfoNCE has
  at this corpus scale.
- Targets (six): forward realized-variance magnitude, 3-class vol-regime
  (macro-F1), abnormal volume, jump-variation share, downside semivariance,
  cross-asset realized correlation.
- Encoders (four): domain `finbert_fed_adjacent` (768-d) plus general
  `bge-large-en-v1.5`, `e5-large-v2`, `gte-large` (1024-d).

The forecast target is the dense intraday realized-measure series (5-minute
SPY bars to daily measures; 5,385 days 2005–2026). Each trading day carries
HAR-style backward lags of the target measure, a cross-market block (VIX
implied variance, variance-risk premium, Treasury level/slope), FOMC-calendar
features, and the embedding of the most-recent fresh communication with a
presence mask. The neural model residual-stacks on a per-fold HAR OLS (so
its floor is HAR), trains with early stopping on a time-ordered validation
split, walks forward over 5 folds with a horizon-length embargo. Text
contribution is measured as `fused − market-only`, where market-only is the
same trained model with the gate forced off.

Result 1: realized-variance magnitude. Text-vs-market block CI:

| horizon | finbert_fed | bge-large | e5-large | gte-large |
| --- | --- | --- | --- | --- |
| 1-day  | [−0.020, −0.007] | [−0.026, −0.012] | [−0.021, −0.009] | [−0.023, −0.010] |
| 5-day  | [−0.006, +0.015] | [−0.030, +0.001] | [−0.032, −0.005] | [−0.019, +0.009] |
| 22-day | [+0.009, +0.050] | [−0.007, +0.047] | [−0.025, +0.037] | [+0.003, +0.053] |

Text degrades next-day vol across all four encoders. HAR's realized-vol
momentum already captures it. The 22-day flicker fails robustness: barely
positive on two encoders, straddling zero on the other two. Strong vol
forecastability is real (mkt R² ≈ 0.75 at 1-day) but driven by the market
features, not text. The block bootstrap and the calendar-fair baseline plus
multi-seed analysis dissolve even the FinBERT 22-day flicker.

Result 2: vol regime classification. 3-class forward-RV-tercile regime,
macro-F1 (random floor 0.33, majority 0.18):

| horizon | majority | **HAR-tercile** | market-only | fused | text-vs-mkt (block) |
| --- | --- | --- | --- | --- | --- |
| 1-day  | 0.18 | **0.687** | 0.608 | 0.592 | [−0.022, −0.009] |
| 5-day  | 0.18 | **0.685** | 0.684 | 0.675 | [−0.018, +0.001] |
| 22-day | 0.18 | **0.654** | 0.620 | 0.582 | [−0.057, −0.016] |

The best regime classifier is HAR's continuous forecast bucketed into
terciles. Text degrades the fusion model at every horizon.

Result 3: volume, downside, jumps. Abnormal volume carries the strongest
positive prior; the attention/information-content channel should survive
the "already priced" argument. It is highly forecastable (mkt R² ≈
0.85–0.88), but from persistence and market state, not text. Text-vs-mkt
block CI is negative at 1-day ([−0.023, −0.012] finbert) and null at longer
horizons, both encoders, even with the FOMC-calendar-fair baseline.
Downside semivariance (mkt R² ≈ 0.55–0.70): text hurts at 1-day, null
beyond.

Jump-variation share: a weak-baseline artifact. The jump table looks like
a 22-day text win (text-vs-mkt block CI finbert [+0.033, +0.080], bge
[+0.021, +0.045]). The absolute numbers expose it: HAR R² on jumps ≈ 0
(jumps are unpredictable), market-only R² is negative (−0.05 to −0.10,
worse than the mean), and the fused jump R² is still negative (−0.034 /
−0.017). Text only makes a worse-than-mean model slightly less bad. A
relative win against a broken baseline is not a finding.

Result 4: surprise-control and second moments. The sharpest critique of a
text null is that alpha lives in the surprise. The genuine market-derived
surprise was constructed (FRED: pre/post-announcement constant-maturity
curve + target-band change to Swanson-PCA path factor + Cieslak–Vissing-Jorgensen
fed-info factor; 132 meetings 2010–2026; Treasury-CMT proxying the
futures curve per the standard design) and added to the market baseline
(leak-safe as-of join). The surprise does not improve the daily forward-vol
forecast (it slightly hurts), and text adds nothing beyond market+surprise,
including on the FOMC-window slice (days-since-statement ≤ 3, where both
text and the surprise are fresh: text-vs-market −0.01 to −0.02).

Second moments: cross-asset realized correlation. Trailing-22-day
SPX–Treasury (yield-change) and SPX–dollar realized correlation, forecast
at h = 1/5/22. Correlation is highly forecastable (HAR 0.66–0.97), and
against it text hurts (SPX–Treasury, h22 block CI [−0.054, −0.025]) or is
null (SPX–dollar, h22 [−0.023, +0.008]).

| extension | target | trusted-horizon text-vs-market (block) | reading |
| --- | --- | --- | --- |
| surprise-control | RV, FOMC-window | −0.01 to −0.02 | text adds nothing beyond market+surprise |
| second moment | SPX–Treasury corr (h22) | [−0.054, −0.025] | text hurts |
| second moment | SPX–dollar corr (h22) | [−0.023, +0.008] | null |

Result 5: architecture invariance. The event-track's late-fusion sequence
LSTM was replicated on dense data, with a text projection fused at the
origin and a dual head (RV regression + 3-class regime). Regression
text-vs-market block CI [−0.079, −0.046] / [−0.070, −0.008] / [−0.240,
−0.075] at h = 1/5/22; the dual classification surface (h22 regime
macro-F1: market-only 0.558, fused 0.430) gives text-vs-market [−0.164,
−0.092]. The event-track's +0.024 dual residual does not replicate; under
a proper moving-block bootstrap (block = 10, n = 2,815) it shrinks to
+0.007 [−0.016, +0.031], straddling zero.

Multi-seed robustness. 5 seeds on RV magnitude with the calendar-fair
baseline: text-vs-market straddles zero or is negative at every horizon and
every seed; no positive survives.

| seed | 1-day | 5-day | 22-day |
| --- | --- | --- | --- |
| 11 | [−0.022, −0.011] | [−0.026, −0.003] | [−0.007, +0.017] |
| 22 | [−0.007, +0.002] | [−0.011, +0.010] | [−0.003, +0.024] |
| 33 | [−0.004, +0.007] | [−0.014, +0.003] | [−0.010, +0.005] |
| 44 | [−0.012, −0.002] | [−0.010, +0.005] | [−0.022, −0.000] |
| 55 | [−0.015, −0.003] | [−0.004, +0.016] | [−0.023, −0.003] |

Regime-stratified (RV magnitude, text-vs-market R² within market eras):

| era | n | 1-day | 5-day | 22-day |
| --- | --- | --- | --- | --- |
| pre-2020 | 2,877 | −0.017 | −0.002 | +0.027 |
| covid 2020 | 253 | −0.016 | −0.034 | −0.011 |
| 2021+ (hikes) | 1,335 | −0.017 | −0.033 | −0.036 |

Text hurts the 1-day forecast in every era (≈ −0.017 throughout). The lone
positive (pre-2020 22-day, +0.027) is confined to that era and reverses
afterward.

Gate readout. The served vol-regime classifier was initially text-negative
(fused 0.592 < gate-off market 0.608 at 1-day; fused−market CI strictly
below zero). The cause was an open gate overfitting text noise, not the
data. The structural fix (output-level residual fusion, supervised market
head, gate L1 with closed init: `supcon_weight=0`, `gate_l1_weight=0.1`,
`gate_init_bias=−3`) is canonical in `fed_comms_regime` / `gated_fusion`.

| arm | 1-day fused | gate-off market | gate | read |
| --- | ---: | ---: | ---: | --- |
| anchor (old SupCon fusion) | 0.592 | 0.608 | 0.48–0.66 | text-negative (CI < 0) |
| **neutral residual (canonical)** | **0.629** | **0.631** | **≈0.01** | **text-neutral (CI includes 0)** |

The aggregate scalar is a mask-weighted mean over two strata. On days with
no fresh communication within a 5-trading-day window the gate is forced to
exactly zero by an explicit mask multiply in
`backend/app/data/gated_fusion.py:91` (`gate = gate * mask`), the
architecture's text-neutrality floor, not a learning artifact. On the
remaining ~81% of days the gate carries gradient and signal and learns a
non-zero per-row value. Probing the canonical seed-11 checkpoint across all
5 walk-forward folds:

| horizon | stratum | n | mean(g) | std | p50 | p90 | p99 | max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h=1 | fresh-comms | 3623 | 0.0131 | 0.034 | 0.0017 | 0.034 | 0.13 | 0.54 |
| h=1 | no-fresh-comms | 842 | 0.0000 | 0.000 | 0 | 0 | 0 | 0 |
| h=1 | all days | 4465 | 0.0107 | 0.031 | 0.0012 | 0.030 | 0.12 | 0.54 |
| h=5 | fresh-comms | 3623 | 0.0391 | 0.126 | 0.0042 | 0.060 | **0.75** | **0.96** |
| h=5 | no-fresh-comms | 842 | 0.0000 | 0.000 | 0 | 0 | 0 | 0 |
| h=5 | all days | 4465 | 0.0317 | 0.115 | 0.0034 | 0.032 | 0.71 | 0.96 |

The h=5 fresh-comms tail opens past 0.75 on the 99th-percentile FOMC row
and reaches 0.96 at max. On text-present rows the architecture admits text
materially when the supervised loss agrees. The aggregate ≈0.01 is the mask
weighting, not a gradient-starved collapse.

Five mechanisms explain the null:

1. Sub-second market efficiency. Algorithmic systems parse the statement
   within milliseconds using the same FinBERT-class tooling, so by the time
   end-of-day prices are observed, any text-extractable alpha is already in
   the price.
2. Redundancy with HAR. Vol regimes are sticky and persistent. Text content
   correlates with the regime, so it is largely redundant with what HAR
   already knows from recent realized vol.
3. Surprise, not content. Alpha lives in the delta of hawkishness versus
   priced-in expectations, not absolute hawkishness. The model reads the
   text but not the consensus the market has already discounted.
4. Signal density. A ~250-word statement carries perhaps ~30
   information-bearing words. The encoder weights all 250, and ~240
   historical statements is too few to learn which words matter.
5. Horizon mismatch. Text-driven price action concentrates in the ~30-minute
   window after release; the 1/5/22-day forecasting horizons are far too
   long.

### Clean-room rebuild (independent reimplementation)

A direct re-test of the text-forecasting null, rebuilt from scratch
independent of the suspect code, with each phase targeting one of four
fault classes (implementation/data bug, wrong encoder, misaligned event
windows, training/architecture defect, over-aggressive leak controls).

Rebuild components:

- SEP ingestion (new data). FOMC Summary of Economic Projections (dot-plot,
  central-tendency, range for the funds-rate path, GDP, unemployment, PCE,
  core-PCE), scraped from the Fed projection tables, 52 quarterly meetings
  2013–2026, as dense relative-horizon features (h0/h1/LR). Released at 2pm
  with the statement, so event-frame-safe.
- Event frame (n=109). FOMC statement announcement-window reaction rebuilt
  from raw 1-minute SPY bars + the typed corpus, fully audited (no
  cross-day contamination, complete anchors). Immediate (14:00→14:30) and
  delayed (14:30→15:00) windows; pre-announcement features.
- Daily companion frame (n=1999). One leak-safe row per typed Fed
  communication (statements, minutes, speeches, press conferences,
  testimony), 2006–2026, with a next-day reaction target (text public by
  close(t0); predict t0→t1). High-power frame to settle the question where
  n=109 cannot.
- Asserting embedder. FinBERT-fed embeddings with a hard gate that refuses
  any non-expected model (repo name + `model_type` + dimension), so a
  silent fallback cannot contaminate the vectors. Whole-document encoding
  (chunk + pool), not first-512-token truncation.
- Late-fusion model and experiment. Separate text and market branches
  fused late, two heads (direction / magnitude). Walk-forward with
  embargo, seed-averaged, market-only / text-only / full configurations,
  moving-block bootstrap and a paired McNemar test on the text lift, plus
  a with/without leak-control (text-on-market residualization) ablation.

Bugs the rebuild found and fixed:

1. Reaction-window bar-convention bug. Intraday bars are labelled by
   interval start, so the bar stamped 14:00 is the first post-announcement
   minute (verified: on the 2024-09 surprise cut the entire jump sits
   inside it, on 15× volume). The old close-based marks excluded the
   announcement minute, the largest one, from the reaction target while
   leaking it into the "pre-announcement" feature. The rebuild marks at
   bar opens, capturing the full reaction.
2. Silent encoder fallback. The default sentiment repo 404s, so any
   environment without the local checkpoint silently degraded to a generic
   sentiment model, contaminating cached embeddings with no error. Fixed in
   the mainline (a strict guard + an assertion on the embedding-build paths).
3. Ghost-artifact provenance. The event table the prior null was computed
   against had no builder on the mainline; its provenance was not
   reproducible. The rebuild reconstructs it from raw inputs.
4. Cross-fold leak in the fine-tune harness. The LoRA test initially
   stacked adapters on a shared encoder across folds, leaking fine-tuning
   between folds; caught and fixed before reading any result.

| Test | Result | Read |
| --- | --- | --- |
| Frozen embeddings, PCA k=12 | McNemar p = 0.0075 | looked significant |
| Frozen, k=8 / k=24 | p = 0.57 / 0.40 | **fragile, only k=12 works** |
| Per-doc-type (speeches, n=1087) | p = 0.066 | borderline, not significant |
| **LoRA fine-tune, no PCA bottleneck** | full 0.545 vs market 0.544, **McNemar p = 0.92** | **flat null** |
| Magnitude (both frames) | text lift CI straddles 0 | null |
| Event/intraday frame, extended to n=167 | full ≤ market-only at every k (k=8/12/24); McNemar against text | **null, settled** |

The daily direction "signal" was significant at exactly one PCA dimension
(k=12) and vanished at k=8 and k=24. One of three configurations landing
under 0.05 is a multiple-comparisons artifact, not a robust effect. The
decisive test, LoRA fine-tuning the full encoder end-to-end with no PCA
bottleneck, came back flat null (p=0.92). Magnitude is null on both
frames; market volatility-clustering dominates reaction size.

The prior null was reached through a pipeline with four real defects; the
corrected pipeline reaches the same null. Text adds no direction or
magnitude signal, on the event frame or the broad daily corpus, with
frozen or fine-tuned encoders. An intermediate result looked significant
(daily direction, p≈0.02). It did not survive the robustness sweep or the
fine-tune decider. A single hyperparameter setting clearing p<0.05, taken
in isolation, is the irreproducible finding rigorous checks exist to catch.

### Realised vol from textual uncertainty (Corner A)

Volatility is forecastable (clustering) and carries a risk premium that is
not arbitraged like a directional bet. The one positive DL result on this
project is here (QLIKE-DLq beats HAR on RV). The multi-axis labels expose
a certainty axis (textual hedging): "the Fed sounded uncertain → wider
realized vol" is a second-moment claim.

- Design: add one leak-safe column, `u = P(uncertain) − P(certain)`
  (multi-axis certainty axis, as-of forward-filled), to the validated
  QLIKE-DLq RV ensemble. Paired walk-forward, 300 epochs × 5 seeds × 5
  folds, horizons 1/5/22, cells = {full, post-FOMC}, Bonferroni over 6.
- Harness validated: the baseline reproduced the beat-HAR edge at every
  horizon (h1 QLIKE 0.197 vs 0.223; h5 0.198 vs 0.219; h22 0.327 vs 0.360).
- Increment is null: ΔQLIKE ∈ [−0.009, +0.001] across all 6 cells; 0/6
  hits; every Bonferroni CI straddles zero; deltas mostly slightly negative.
- Why: textual uncertainty is collinear with the high-vol regime HAR
  already reads through its own lags and realized measures (rs±, bv, rq,
  parkinson). Once the model knows realized vol is elevated, "the statement
  sounded uncertain" adds no incremental information.

Pre-registration lives at `docs/research/corner-a-*.md`.

### Short-end rates from FOMC stance (Corner B)

The Fed mechanically controls the short rate and steers the 1Y–2Y through
forward guidance; the text is the policy signal for the front of the
curve. The drift study found a weak, multiplicity-uncorrected 2Y lead;
this is the disciplined head-on test.

- Design: event study, n=150 statements / 110 OOS. Predict the 1-day and
  5-day reaction of the 2Y and 1Y Treasury yield from a pre-meeting OLS
  baseline (yield momentum, level, realized yield vol) with vs without
  stance `s = P(hawk) − P(dove)` (std 0.58, full dovish↔hawkish swing).
  Walk-forward by event; Diebold–Mariano on squared-error diff; Bonferroni
  over 4 cells.
- Increment is null: adding stance makes the forecast worse in all 4 cells
  (ΔMSE < 0); DM p ∈ [0.19, 0.68], wrong sign; directional accuracy ~50%
  (coin flip) with and without text. The OLS baseline itself loses to
  "predict zero" in 3/4 cells. Short-end reactions are
  near-unforecastable, and stance adds nothing.
- Power: strong feature variation plus 110 OOS events make the null
  informative, not weak.

Pre-registration lives at `docs/research/corner-b-*.md`.

### Follow-up corners and edge pushes (C, D, reverse direction, stance validity)

Corner C asks whether textual uncertainty predicts when the RV forecast is
unreliable (calibration). Not the vol level, but the magnitude of the
forecast's own error. Add `u = P(unc) − P(cert)` to a baseline predicting
`|residual|` of the fixed QLIKE-DLq forecast; paired walk-forward, DM,
Bonferroni over 3 horizons, plus a conditional-coverage check. One horizon
passed, h1 only (DM p=0.003, ΔMSE +0.26%, constant band under-covers
slightly more on high-`u` days), the first formally-passing pre-registered
text result in the project. It is tiny and horizon-fragile: h5 is flat
with its coverage gap running backwards, h22 is null, and the h1 effect
is economically negligible. A 1-day calibration flicker, not an edge.

Corner D closes the original (but never-tested) FX target. DXY daily `r²`
RV proxy, n≈12.9k days, text (stance + certainty) added to the QLIKE-DLq
HAR ensemble. Null: text worsens the forecast at all three horizons
(Bonferroni CIs at/below zero). FX, the most Fed-sensitive asset, behaves
exactly like SPX.

Corner E is a confirmatory replication of the C-h1 calibration flicker on
DXY. Because C-h1 was the one cell that hit, it was treated as a discovery
and tested (not tuned) on an independent asset (DXY residuals, which C
never saw), as a single fixed pre-registered test. It did not replicate;
the effect reverses sign on both the error-magnitude MSE (+0.0004 on SPX →
−0.0079 on DXY) and the conditional coverage (high-`u` under-covered on
SPX → over-covered on DXY). A sign reversal, not mere non-significance,
confirms C-h1 was a sample-specific multiplicity artifact.

Reverse direction (market-driven retrieval). Text→market is null across
the project. The reverse has a real economic prior (the Fed reaction
function), so pre-meeting market state was tested as a predictor of FOMC
statement stance.

- First pass (n=76, features dense only 2016+): primary MSE-vs-persistence
  null (DM p=0.335); a secondary directional hit (sign of the stance
  shift, acc 0.667, p=0.033) looked promising but failed Bonferroni.
  Flagged as an underpowered lead and not chased.
- Powered confirmation (rate-expectation features rebuilt from FRED back
  to 2010 → n=117, 87 OOS; directional channel promoted to primary;
  independent pre-2016 replication slice): the lead collapsed. Directional
  acc 0.477 (below chance, p=0.705), fresh pre-2016 slice 0.364, market
  model worse than a drift baseline. The 0.667 was a small-sample artifact.

The reverse direction is closed. FOMC text ↔ markets carries no
exploitable predictive signal in either direction. Pre-registration plus
the independent slice caught the false positive, mirroring Corner C→E.
Pre-registration lives at `reverse-market-predicts-fed-preregistration.md`
and `reverse-directional-followup-preregistration.md`.

Edge push on the one real forecasting edge. The QLIKE-DLq RV edge is a
5-seed ensemble of the same MLP, with zero architectural diversity. The
already-built leverage-LSTM (σ-LSTM) was added as a diverse member across
three count-controlled arms (MLP-5 / MLP-8 / MLP-5 + σLSTM-3), 300
epochs, Bonferroni over 3 horizons.

| horizon | HAR | MLP-5 | Hetero-8 | C−A 96.7% CI |
|---|---:|---:|---:|---|
| h1  | 0.224 | 0.198 | 0.198 | [−0.001, +0.002] |
| h5  | 0.220 | 0.198 | 0.197 | [−0.000, +0.003] |
| h22 | 0.357 | 0.319 | 0.314 | [−0.005, +0.013] |

Point estimates nominally favour diversity (largest at h22 ≈1.5%), but
every Bonferroni CI includes 0 and the count-matched control also
straddles 0. σ-LSTM members decorrelate but are individually weaker, so
they add no significant lift. The edge is reproduced but not widenable by
this lever. Production MLP-5 stands.
(`qlike-heterogeneous-ensemble-preregistration.md`.)

What the text layer can do: stance instrument validity. Text-as-prediction
is closed; text-as-description is not. The stance score
`s = P(hawk) − P(dove)` was validated against the objective funds-rate
move (FRED `DFEDTARU` step per meeting; never in training, sidestepping
the clean-label impasse). n=122 (93 hold / 20 hike / 9 cut), 2011-01-26
to 2026-04-29, production xbank-DAPT multi-axis classifier.

| test | value | read |
|---|---|---|
| **Spearman ρ(s, Δff)** | **+0.357**, perm-p 0.0002, CI [0.142, 0.534] | **valid**, low-moderate |
| AUC hike-vs-cut | **0.794** [0.606, 0.933] | strong at the extremes |
| mean s: cut / hold / hike | **−0.287 / −0.655 / +0.385** | the tell |
| within-holds forward lead | +0.151 | weak signalling inside holds |

The stance instrument is valid but asymmetric: a hike detector. Hikes
separate from cuts well, and the hike end clears neutral cleanly (mean s
+0.385). The dovish-end ordering is inverted: cuts read more hawkish than
holds (mean s −0.287 vs −0.655), so the instrument cannot serve as a
fine-grained cut-vs-hold discriminator. This is the first validated
positive for the descriptive text layer, with stated limits.

Per-meeting confusion (cut / hold / hike). Thresholds come from the
base-rate quantiles of `s` over the 122 meetings:

| true ↓ / pred → | cut | hold | hike | support |
| --- | ---: | ---: | ---: | ---: |
| cut | 0 | 7 | 2 | 9 |
| hold | 9 | 80 | 4 | 93 |
| hike | 0 | 6 | 14 | 20 |

Per-class F1: cut **0.000** (every cut is mis-routed, mostly to hold),
hold **0.860**, hike **0.700**. Macro-F1 **0.520**. The cut row is the
binding constraint with support 9; even when the mean falls on the
correct side within the cut/hold pair, no single threshold places an
individual cut on the cut side. The validated descriptive scope is
hike-vs-not-hike (the hike row is 14/20 clean), not a hawk-dove
thermometer on the dovish side. Artifact:
`data/artifacts/stance_instrument_validity/result.json`.
(`stance-instrument-validity-preregistration.md`.)

## Reconciliation with the published literature

Several recent papers report FOMC/central-bank-sentiment gains with
Diebold–Mariano significance (Kim–Noh–Choi 2026 hybrid transformer;
Sakdibhornssup 2025 FinBERT-LSTM vs ARIMAX; an NLP CPI-nowcasting Ridge
study 2025; Hilscher–Nabors–Raviv 2024 / Kostyra 2024 on yields). The null
here is not in conflict with those results once five factors are
controlled:

1. Baseline strength. These tests measure the incremental lift over a
   strong baseline (HAR + realized measures; the already-winning QLIKE
   ensemble; yield momentum; full market history). The cited papers beat
   weak baselines: Random Walk, AR(1), ARIMAX, "single data source /
   traditional time series." Against a weak baseline any informative
   feature helps, often because the text proxies market/macro state the
   weak baseline lacks. The baselines here already contain that state, so
   the text adds nothing on top.
2. Target. The cleanest published wins are on macro nowcasting (CPI
   surprises) and bond yields vs RW, not equity prices. The yields claim
   was tested directly (Corner B, the strongest-prior channel) with a
   strong design and came back null. The published yield gains are small
   RMSFE improvements over RW that a regime/level proxy can produce.
3. News ≠ FOMC text. Two of the papers use continuous news sentiment
   (high-frequency, broad, always-updating), not 8-meetings/year FOMC
   statements. That is a richer, different signal. The null established
   here is specifically about FOMC text. Continuous news sentiment on
   direction is a genuinely untested cell, a different project rather
   than a contradiction.
4. Multiplicity and publication bias. A single DM `p<0.05` on one chosen
   horizon/period/config is the artifact a Bonferroni-corrected,
   multi-cell, pre-registered design filters. The late-fusion rebuild
   produced one such "significant" cell (daily direction at `pca_k=12`,
   p=0.0075) that vanished at k=8 (p=0.57) and k=24 (p=0.40). Published
   alone, that single cell would read as "FinBERT beats baseline, DM
   p<0.01." Multiplicity caught it.
5. Leak discipline. Walk-forward + embargo + train-only fitting of every
   transform. Many pipelines align sentiment to same-day returns or use
   encoders trained over the test period; subtle look-ahead inflates
   apparent skill.

The literature's gains run against weak baselines, on different targets,
often with broader news data, and without multiplicity or pre-registration
discipline. Where the literature is strongest (yields), the head-on test
was null. The one residual gap, continuous news sentiment for equity
direction, is a different data programme rather than a refutation of the
FOMC-text null established here.

## What the text layer ships as

The null is specific to forecasting market behaviour from FOMC and Fed-system
text. The same corpus and embeddings power the parts of the product that
do not require beating HAR: multi-axis reads of a statement
(stance/certainty/time), the semantic diff against the previous statement,
per-sentence XAI attribution, retrieval of historical analogs with their
realised outcomes, and credibility/multi-axis features that render on the
dashboard's description panels. The forecast cards come from the market
model (the QLIKE-DLq RV ensemble at the front of the line, HAR as the
durable baseline); the description panels come from text. The validated
descriptive scope of the stance instrument is hike-vs-not-hike, with the
dovish-side limit flagged on the panel itself.
