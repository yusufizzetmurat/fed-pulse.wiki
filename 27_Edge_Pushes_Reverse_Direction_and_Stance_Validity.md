# Edge pushes, the reverse direction, and what the text layer *can* do

**Status: research findings, documented (2026-06-02).** A round of pre-registered
experiments that (1) tried to *widen* the one real forecasting edge, (2) tested
the **reverse** of the project's central question, and (3) finally validated the
text instrument against an objective anchor. Every experiment fixed its
hypothesis, baseline, metric, multiplicity, and decision rule *before* looking;
all artifacts are mirrored to the `fed-pulse-training-package` HF dataset under
`research/`.

## 0. Late-fusion regime fusion — promoted to text-*neutral*

The served regime "second opinion" was text-*negative* (fused 0.592 < gate-off
market 0.608 — an open gate overfitting harmful text). Fixed structurally
(output-level residual fusion + supervised market head + gate L1/closed init):
the gate collapses to ≈0.01 and the fusion lands at market parity (0.629 vs 0.631,
CI includes 0) — **text-neutral**: the model is free to use text and learns to
ignore it. Promoted to the canonical config; a deployable checkpoint is on the
private `fed-pulse-regime-fusion` HF repo. Full detail in §24 epilogue.

## 1. Can the QLIKE-RV edge be *widened*? — NULL

The one genuine edge (QLIKE-DLq beats HAR on realized vol, §22) is a 5-seed
ensemble of the *same* MLP — zero architectural diversity. We added the
already-built leverage-LSTM (σ-LSTM) as diverse members and tested three
count-controlled arms (MLP-5 / MLP-8 / MLP-5 + σLSTM-3), 300 epochs, Bonferroni
over 3 horizons.

| horizon | HAR | MLP-5 | Hetero-8 | C−A 96.7% CI |
|---|---:|---:|---:|---|
| h1  | 0.224 | 0.198 | 0.198 | [−0.001, +0.002] |
| h5  | 0.220 | 0.198 | 0.197 | [−0.000, +0.003] |
| h22 | 0.357 | 0.319 | 0.314 | [−0.005, +0.013] |

**NULL.** Point estimates nominally favour diversity (largest at h22 ≈1.5%) but
every Bonferroni CI includes 0, and the count-matched control also straddles 0 —
the σ-LSTM members decorrelate but are individually weaker, so they add no
significant lift. The edge is **reproduced but not widenable** by this lever.
Production MLP-5 stands. (`qlike-heterogeneous-ensemble-preregistration.md`)

## 2. The reverse direction: does the *market* predict the *Fed*? — NULL

The whole project showed text→market is null. The reverse has a real economic
prior (the Fed reaction function), so we tested whether pre-meeting market state
predicts the FOMC statement's stance.

- **First pass** (n=76, features dense only 2016+): primary MSE-vs-persistence
  null (DM p=0.335); a *secondary directional* hit (sign of the stance shift,
  acc 0.667, p=0.033) looked promising but failed Bonferroni — flagged as an
  underpowered lead, **not chased**.
- **Powered confirmation** (rebuilt rate-expectation features from FRED back to
  2010 → n=117, 87 OOS; directional channel promoted to *primary*; independent
  pre-2016 replication slice): the lead **collapsed** — directional acc **0.477
  (below chance, p=0.705)**, fresh pre-2016 slice **0.364**, market model *worse*
  than a drift baseline. The 0.667 was a small-sample artifact.

**NULL — the reverse direction is closed.** FOMC text ↔ markets carries no
exploitable predictive signal in **either** direction. The pre-registration +
independent slice caught the false positive, mirroring Corner C→E.
(`reverse-market-predicts-fed-preregistration.md`,
`reverse-directional-followup-preregistration.md`)

## 3. What the text layer *can* do — the stance instrument is a valid "hike detector"

Text-as-prediction is closed; text-as-*description* is not. We validated the
stance score `s = P(hawk) − P(dove)` against the **objective** funds-rate move
(FRED `DFEDTARU` step per meeting — never in training, sidestepping the
clean-label impasse). n=130 (101 hold / 20 hike / 9 cut).

| test | value | read |
|---|---|---|
| **Spearman ρ(s, Δff)** | **+0.283**, perm-p 0.0006, CI [0.08, 0.46] | **valid**, but weak |
| AUC hike-vs-cut | **0.80** [0.62, 0.94] | strong at the extremes |
| mean s: cut / hold / hike | **−0.84 / −0.82 / +0.03** | the tell |
| within-holds forward lead | +0.05 | no signalling inside holds |

**The stance instrument is VALID but weak and asymmetric — essentially a hike
detector.** It separates hikes from cuts well but **cannot distinguish a hold
from a cut** (mean s −0.82 vs −0.84) and is dovish-skewed (even hikes barely
clear neutral). The first validated *positive* for the descriptive text layer,
with honest limits. **Sharpening leads:** (1) the dovish end (hold-vs-cut) is
where the head is blind — a class-balanced re-label/retrain there adds the most;
(2) the absolute scale is mis-centred — recalibrate, or display stance as a
rolling relative percentile (which is the part that carries signal).
(`stance-instrument-validity-preregistration.md`)

## Synthesis

- **FOMC text ↔ markets: null in both directions.** Text does not predict markets
  (corners A–E, intraday, late-fusion); markets do not predict the statement's
  stance beyond the Fed's inertia.
- **The only forecasting edge is QLIKE-DLq on RV** (no text) — real, reproduced,
  **not widenable** by architectural diversity, and (separately) **not yet
  delivered live** (serving zeros the realized-measure features → ≈HAR at the
  request path; an engineering fix, tracked outside this page).
- **The text layer is a valid descriptive instrument** for flagging
  hiking-hawkish statements — with measured limits on the dovish side. That is the
  honest, defensible scope of the FOMC-text contribution.
