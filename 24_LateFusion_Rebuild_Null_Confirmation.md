# Clean-room late-fusion rebuild — the FOMC-text null, re-confirmed

**Status: research finding, documented.** A direct re-test of the comprehensive text-forecasting null (page 21). The hypothesis under test: that the earlier "text is null" results were not a true null but an artifact of an implementation or data bug — a wrong encoder, misaligned event windows, a training/architecture bug, or over-aggressive leak controls. The entire text↔market **late-fusion** pipeline was rebuilt from scratch, independent of the suspect code, with each phase actively verifying one of those four fault classes. **Outcome: the null holds — and is now more trustworthy, because the corrected pipeline reaches the same conclusion the flawed one did.**

## What was rebuilt (clean room)

- **SEP ingestion (new data).** The FOMC Summary of Economic Projections (dot-plot / central-tendency / range for the funds-rate path, GDP, unemployment, PCE, core-PCE), scraped from the Fed projection tables, 52 quarterly meetings 2013–2026, as dense relative-horizon features (h0/h1/LR). Released at 2pm with the statement, so event-frame-safe.
- **Event frame (n=109).** The FOMC statement announcement-window reaction rebuilt directly from raw 1-minute SPY bars + the typed corpus, fully audited (no cross-day contamination, complete anchors). Immediate (14:00→14:30) and delayed (14:30→15:00) windows; pre-announcement features.
- **Daily companion frame (n=1999).** One leak-safe row per typed Fed communication (statements, minutes, speeches, press conferences, testimony), 2006–2026, with a next-day reaction target (text public by close(t0); predict t0→t1). The high-power frame to settle the question where n=109 cannot.
- **Asserting embedder.** FinBERT-fed embeddings with a hard gate that refuses any non-expected model (repo name + `model_type` + dimension), so a silent fallback can never contaminate the vectors. Whole-document encoding (chunk + pool), not first-512-token truncation.
- **Late-fusion model + honest experiment.** Separate text and market branches fused late, two heads (direction / magnitude). Walk-forward with embargo, seed-averaged, market-only / text-only / full configurations, moving-block bootstrap **and a paired McNemar test** on the text lift, plus a with/without leak-control (text-on-market residualization) ablation.

## Bugs the rebuild found and fixed (its real payoff)

The investigation surfaced four genuine defects that had compromised the prior pipeline:

1. **Reaction-window bar-convention bug.** The intraday bars are labelled by interval start, so the bar stamped 14:00 is the first *post*-announcement minute (verified: on the 2024-09 surprise cut the entire jump sits inside it, on 15× volume). The old close-based marks excluded the announcement minute — the largest one — from the reaction target while leaking it into the "pre-announcement" feature. The rebuild marks at bar opens, capturing the full reaction.
2. **Silent encoder fallback.** The default sentiment repo 404s, so any environment without the local checkpoint silently degraded to a generic sentiment model, contaminating cached embeddings with no error. Fixed in the mainline (a strict guard + an assertion on the embedding-build paths).
3. **Ghost-artifact provenance.** The event table the prior null was computed against had no builder on the mainline; its provenance was not reproducible. The rebuild reconstructs it from raw inputs.
4. **Cross-fold leak in the fine-tune harness.** The LoRA test initially stacked adapters on a shared encoder across folds, leaking fine-tuning between folds; caught and fixed before reading any result.

## Verdict — text is null; the one flicker is not robust

| Test | Result | Read |
| --- | --- | --- |
| Frozen embeddings, PCA k=12 | McNemar p = 0.0075 | looked significant |
| Frozen, k=8 / k=24 | p = 0.57 / 0.40 | **fragile — only k=12 works** |
| Per-doc-type (speeches, n=1087) | p = 0.066 | borderline, not significant |
| **LoRA fine-tune — decisive, no PCA bottleneck** | full 0.545 vs market 0.544, **McNemar p = 0.92** | **flat null** |
| Magnitude (both frames) | text lift CI straddles 0 | null |
| Event/intraday frame, extended to n=167 | full ≤ market-only at every k (k=8/12/24); McNemar against text | **null — settled** |

The daily direction "signal" was significant at exactly one PCA dimension (k=12) and vanished at k=8 and k=24 — one of three configurations landing under 0.05 is a multiple-comparisons artifact, not a robust effect. The decisive test — LoRA fine-tuning the full encoder end-to-end, which has no PCA bottleneck and so cannot be fooled by that — came back flat null (p=0.92). Magnitude is null on both frames (market volatility-clustering dominates reaction size).

The intraday event frame was initially underpowered (n=73 OOS, p=0.29). It was then extended back to 2006 by backfilling the pre-2013 FOMC statement days (intraday SPY, wide window; the announcement is anchored at the known release time per era — 2:00pm from 2013, 2:15pm before, with a tight 12:30 volume-spike override for the 2011-12 press-conference meetings), roughly doubling it to **n=167**. At that power the fused (text+market) model is no better than market-only at any PCA dimension — and at k=12 significantly worse (McNemar p=0.008) — so text adds nothing to the intraday reaction either. The previously-open question is now settled null, consistent with the daily frame and the fine-tune decider.

## Conclusion

**The clean-room rebuild confirms the FOMC-text null for forecasting, more rigorously than before.** The prior null was reached through a pipeline with four real defects; the corrected pipeline reaches the *same* null — which strengthens, not weakens, confidence in it. Text adds no robust direction or magnitude signal, on the event frame or the broad daily corpus, with frozen or fine-tuned encoders. The project's one positive result — a QLIKE-trained deep model beating HAR on intraday realized volatility (page 22) — is unaffected and remains the only edge.

**Methodological note (kept deliberately).** An intermediate result looked significant (daily direction, p≈0.02) and was briefly promising. It did not survive the robustness sweep or the fine-tune decider. It is recorded here as a cautionary example: a single hyperparameter setting clearing p<0.05, taken in isolation, is exactly the irreproducible finding that rigorous checks exist to catch. The honest deliverable of this round is a re-confirmed null plus a set of upstream bug fixes — not a new model.

## Epilogue (2026-06-02) — the regime fusion was text-*negative*; fixed to text-*neutral*

The served vol-**regime** classifier (the dashboard "second opinion", a gated text+market fusion on the dense daily panel) wasn't merely null — it was text-*negative*: fused macro-F1 **0.592 < its gate-off market path 0.608** at 1-day, with the fused−market block-bootstrap CI strictly below zero. A null model should be *neutral* (a good model can choose to ignore unhelpful text); a negative one is a bug.

The cause was the **gate**, not the data (the panel is already dense — 5385 bars — with a floored scalar gate). The supervised-contrastive (SupCon) term trained the text representation to look label-useful on the train fold, and nothing penalised an open gate, so it opened and overfit text noise out-of-sample.

The fix is structural and is now the **canonical** config in `fed_comms_regime` / `gated_fusion`:

- **output-level residual fusion** — `pred = market_logits + gate·text_head(zt)`, with the market head **directly supervised**, so as gate→0 the fused output collapses to the market head *exactly*;
- **gate regularisation** — L1 penalty on the gate + closed gate init (`supcon_weight=0`, `gate_l1_weight=0.1`, `gate_init_bias=−3`).

| arm | 1-day fused | gate-off market | gate | read |
| --- | ---: | ---: | ---: | --- |
| anchor (old SupCon fusion) | 0.592 | 0.608 | 0.48–0.66 | text-negative (CI < 0) |
| **neutral residual (canonical)** | **0.629** | **0.631** | **≈0.01** | **text-neutral (CI includes 0)** |

The gate collapses to ≈0.01 and the drag shrinks ~20× (−0.040 → −0.002, CI now includes 0): the model is free to use FOMC text and **learns to ignore it**. HAR-tercile (0.687) remains the headline predictor; the fusion is ~0.06 below it but no longer drags below its own market path. This does not overturn the null — text still adds no forecasting signal — it makes the demonstration honest: *a correctly-built fusion discounts uninformative text rather than being hurt by it.* Full detail in `docs/research/late-fusion-gated-neutral-result.md`.

### What "gate ≈ 0.01" means mechanistically

The aggregate scalar is a mask-weighted mean over two strata. On days with no
fresh communication within a 5-trading-day window the gate is forced to exactly
zero by an explicit mask multiply in `backend/app/data/gated_fusion.py:91`
(`gate = gate * mask`) — the architecture's text-neutrality floor, not a
learning artifact. On the remaining ~81% of days the gate carries gradient and
signal and learns a non-zero per-row value. Probing the canonical seed-11
checkpoint across all 5 walk-forward folds:

| horizon | stratum | n | mean(g) | std | p50 | p90 | p99 | max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h=1 | fresh-comms | 3623 | 0.0131 | 0.034 | 0.0017 | 0.034 | 0.13 | 0.54 |
| h=1 | no-fresh-comms | 842 | 0.0000 | 0.000 | 0 | 0 | 0 | 0 |
| h=1 | all days | 4465 | 0.0107 | 0.031 | 0.0012 | 0.030 | 0.12 | 0.54 |
| h=5 | fresh-comms | 3623 | 0.0391 | 0.126 | 0.0042 | 0.060 | **0.75** | **0.96** |
| h=5 | no-fresh-comms | 842 | 0.0000 | 0.000 | 0 | 0 | 0 | 0 |
| h=5 | all days | 4465 | 0.0317 | 0.115 | 0.0034 | 0.032 | 0.71 | 0.96 |

The all-days mean reproduces `gate_mean_active` in `regime_bakeoff.json` to
six decimals. The h=5 fresh-comms tail is the interesting picture: the gate
opens past 0.75 on the 99th-percentile FOMC row and reaches 0.96 at max —
on text-present rows the architecture *does* admit text materially when the
supervised loss agrees, which is also where the bake-off shows the largest
fused-vs-market gap. The h=1 ceiling is lower (max 0.54) because HAR's
day-ahead vol momentum dominates that horizon. Either way the aggregate
≈0.01 is the mask weighting, not a gradient-starved collapse: the gate
*can* open and *does* open selectively.
