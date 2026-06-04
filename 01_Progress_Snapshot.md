# Progress Snapshot: 2026-06-04

Reference commit: `dev` after PRs #660 / #661 / #662 / #663 / #665. Live deployment:
[https://fedpulse.yusufizzetmurat.com/](https://fedpulse.yusufizzetmurat.com/).

This page is the canonical "where things stand" snapshot. Trial-by-trial history lives in wiki
pages 17 – 27; this page only summarises the present state.

## Headline

The forecasting layer is carried by HAR and a QLIKE-DLq realised-volatility ensemble. FOMC text
is null for forecasting across every channel measured (direction, magnitude, volume, vol regime,
short-end rates). Text drives the descriptive surface (stance / certainty / forward-looking, XAI
salience, semantic diff, credibility) and the dashboard renders text panels as descriptors rather
than as inputs to the forecast cards.

### Forecasting numbers (pooled walk-forward, 95% block-bootstrap CIs where reported)

| Surface | Model | 1-day | 1-week | 1-month | Source |
| --- | --- | ---: | ---: | ---: | --- |
| Vol-regime macro-F1 (3-class) | HAR-tercile | 0.687 | 0.685 | 0.654 | §20 Result 2 |
| Vol-regime macro-F1 (3-class) | Market-only | 0.608 | 0.684 | 0.620 | §20 Result 2 |
| Vol-regime macro-F1 (3-class) | Text+market fusion (gate-fixed) | 0.629 | — | — | §24 |
| Vol-regime macro-F1 (3-class) | Text+market fusion, gate-off path | 0.631 | — | — | §24 |
| QLIKE loss vs HAR (RV point) | QLIKE-DLq ensemble | ≈ −10% | ≈ −10% | ≈ −10% | §22 |
| Conformal 90% band coverage | QLIKE-DLq ensemble | 85 – 92% empirical | §22 |
| Forward log-volume R² | HAR-style baseline | 0.85 – 0.88 | — | — | §20 Result 3 |

Random floor on the 3-class regime task is 0.333; majority floor is 0.18. After the §24 gate fix
the learned gate on the text+market fusion collapses to ≈0.01 and the fusion matches its own
market-only path; text is free to contribute but the trained model ignores it.

### Text-vs-market block-bootstrap CIs (n = 1999 daily; §20 Result 2)

Four encoders tested (`finbert_fed_adjacent`, `bge-large`, `e5-large`, `gte-large`). 95% CI on the
next-day vol gap is `[-0.022, -0.009]`; the daily fusion measurably underperforms market-only on
every encoder. The 22-day flicker fails encoder-invariance and dissolves under the calendar-fair
baseline. The LoRA fine-tune on FOMC text against post-meeting drift returns a McNemar p-value of
0.92 vs the market-only baseline (§23). The powered intraday n=167 rebuild reaches the same
verdict (§24).

### Text-derived auxiliary surfaces

| Surface | Verdict | Source |
| --- | --- | --- |
| Realised volatility from textual uncertainty (Corner A) | ΔQLIKE ≈ 0, 0/6 cells hit, Bonferroni CIs straddle zero | §26 |
| Short-end rates from FOMC stance (Corner B), 2Y / 1Y | Adding stance worsens MSE in all four cells; DM p 0.19 – 0.68 | §26 |
| MP-surprise (text-derived) → drift channel | Null; market-derived MP surprise from FRED Fed-funds futures is the chip that ships | §23 |

Across the surfaces tested (direction, magnitude, volume, volatility, rates) the FOMC-text signal
does not improve forecasts at the available data scale. The text feeds the descriptive layer of
the dashboard; the forecast cards run on market features alone.

## Model registry

Eight forecaster architectures registered in `app.models.factory`: `lstm`, `lstm_attn`, `gru`,
`tcn`, `transformer`, `dlinear`, `informer`, `tft`. Input feature vector is 77-dimensional and
combines:

- Credibility 4-vector (drift, months-since-reversal, realised-vs-stated gap, market-implied gap)
- MP-surprise 4-vector (FRED Fed-funds futures)
- Multi-axis stance 6-vector + scalar `axis_stance`
- Realised-vol horizons
- Cross-asset close levels
- Linguistic features
- LLM-extracted categorical features

Headline target is the 3-class vol-regime classifier on `forward_realized_vol_10d` with per-fold
quantile cutoffs fit on the train slice only. The QLIKE-DLq ensemble (5 seeds × 3 horizons = 15
`.pt` weights on `yusufizzetmurat/fomc-rv-qlike-forecaster`) carries the RV-point surface with
conformal 80% / 90% bands. HAR-tercile remains the strongest single classifier on the regime
surface and beats every text+market fusion.

## Multi-axis text classifier

The served classifier is `text_multi_axis_best.pt`, pulled from
`yusufizzetmurat/fed-pulse-multi-axis-text-classifier` via the HF fallback wired in PR #594.
Three axes ship: **stance** (hawkish / dovish / neutral), **certainty** (certain / uncertain /
neutral), **forward-looking** (time). The dead factor axis (GSS market target, ~0% coverage) was
retired in PR #597 and the forward-looking axis wired in its place. FOMC-RoBERTa (PR #591) stays
as a baseline only. These labels are descriptive; they render on the sentiment, multi-axis, and
XAI panels and do not feed the regime card or the RV ensemble.

## Frontend (what ships at https://fedpulse.yusufizzetmurat.com/)

Eight pages. Per-fold replay-mode pinned checkpoints and conformal bands ship with the workspace.

| Page | Surface |
| --- | --- |
| `/` workspace | Text ingestion (paste / PDF / DOCX / URL), HAR-tercile regime card, QLIKE-DLq Volatility Outlook with 1d / 1w / 1m forecasts and 80% / 90% conformal bands, Expected Volume card from the HAR log-volume head, sentiment + multi-axis cards, XAI panel, credibility panel, semantic-diff panel, market context, run persistence to `/history` |
| `/decisions` | Next-FOMC rate-decision forecast endpoint |
| `/cross-bank` | Cross-bank inline stance bar (PR #663) |
| `/history` | Paginated 50-default + Show more, "Shown N · resolved M · hit-rate X%" strip, links into `/history/[id]` detail pages |
| `/calendar` | Federal Reserve schedule 2023 – 2026, past-meeting rows deep-link to workspace pre-filled |
| `/performance` | Per-class precision / recall / F1 / ROC-AUC, confusion matrix, per-asset breakdown, chance-baseline reference rows |
| `/research` (Labs) | "What it predicts" default tab listing every prediction the dashboard makes + every one it does not, each anchored to a measured macro-F1 / CI / R² and a wiki citation. Sibling tabs: Bake-off, Transfer, Decisions, Downloads. |
| `/settings` | Model files grouped by service (Forecaster / Sentiment) with active-state dot per group |

Additional surfaces that share routes: `/compare?a=&b=` (two-run side-by-side with Δ summary),
`/history/[id]` detail pages with the event-study chart (forward 10-trading-day close path + regime
band reference area). The dashboard discipline is that text panels stay visually distinct from the
forecast cards so they cannot read as inputs to the price / vol prediction.

## What ships in code but is not yet deployed

- Pre-meeting consensus from FRED Fed-funds futures: endpoint scaffolding pending. The realised
  market-derived MP-surprise chip lives on the `/analyze` response already.
- 1994 – 2010 FOMC statement archive: older URL formats remain unreachable from the modern surfaces.
  Out of scope for the current corpus PR.
- Dark-mode contrast audit: the light-theme round-2 darkening landed; dark theme is a third pass.

## What is explicitly not in scope

- Press-conference Q&A tone as a forecast layer. Text is descriptive at the measured null; the
  press-conf channel would add research surface without product value.
- Reverse-XAI on the stance classifier as a price-driver. XAI on the workspace explains the stance
  label, never the price.
- Continuous (close, volatility) regression on the daily target. Rejected in ADR-0007 after the
  6000-trial multi-fold sweep showed +2× penalty for the rich-feature block on the regression
  target; the same block delivers +69% on the 3-class vol-regime target.

## Corpus state (post-#589)

| Corpus | Count | Range | Notes |
| --- | ---: | --- | --- |
| FOMC statements | 144 | 2011 → 2026 | 8 – 13/year. Statement-URL probe + historical-archive page-walk. |
| FOMC minutes | 148 | 2007 → 2026 | Walked by URL pattern; full modern coverage. |
| Press conferences | 90 | 2011 → 2026 | Bernanke-era forward (2011 is when post-meeting press confs began). |
| Chair speeches | 173 | 2011 → 2026 | |
| Governor speeches | 553 | 2011 → 2026 | |
| Congressional testimonies | 64 | 2017 → 2026 | |
| Beige Book | 74 | 2017 → 2026 | |
| Regional research | 17 | 2020 → 2026 | Sparse by design; one source per regional Fed. |
| SEP projections | 58 rows | FRED-derived | `data/external/fred/sep_projections.parquet` with FRED 429 retry. |

Pre-2011 FOMC statements remain unreachable from the modern URL surfaces; the historical-archive
pages for those years link to internal Greenbook / Bluebook PDFs instead of the press releases.
Pre-2007 minutes are partially reachable for the same reason.

## Test coverage

~1102 passing tests across unit, property, contract, and regression suites. Determinism
regression on the concat-fusion path stays byte-identical across the listed PRs.

## History

The detailed trial-by-trial history (Phase 3 fine-tune pilots, attention + decay ablation,
pseudo-labelling audit, TDW label-swap fix, pivot from continuous regression to vol-regime
classification, post-correction re-baseline under strict-forward target, ensemble + LoRA + macro
augmentation rounds, multi-task head, gated InfoNCE null result, conformal-set wrapper, per-bank
classifier eval, cross-bank substrate, QLIKE-DLq multi-asset roll-out) sits in pages 17 – 27 of
this wiki. Cross-references:

- `06_Models_and_Methods.md` §6.3 – §6.13 — per-experiment writeups
- `12_Architecture_Decision_Records.md` ADR-0007 (regression → classification pivot), ADR-0010
  (multi-task head), ADR-0011 (gated InfoNCE as opt-in), ADR-0012 (APS conformal sets), ADR-0013
  (multi-task loss foundation), ADR-0014 (strict-forward target convention)
- `09_Risk_Register.md` R-16 (TDW label swap), R-17 (wf_fold_4 regime-coverage artefact), R-18
  (SNR ceiling on macro-F1)
- `15_Data_Integrity_Report.md` — per-fold, per-source, per-target diagnostics
- `22_QLIKE_DLq_RV_Ensemble.md`, `24_Comprehensive_Null_Reconfirmation.md`,
  `26_Corner_A_B_Pre_Registered_Tests.md` — canonical readings for the headline numbers above

Numerical anchors that matter for the audit trail:

- Pre-correction Path B canonical: Transformer FOMC-only macro-F1 **0.5225 [0.493, 0.552]** under
  the deprecated 10-day target with the `close[t]` overlap (ADR-0014 retired this contract).
- Post-correction canonical: Transformer best-HP cell on the strict-forward target
  **0.4538 [0.434, 0.469]** (in-sweep), **0.4688 [0.446, 0.488]** (confirmation re-run, n=20),
  pooled across both runs ≈ 0.461. The 0.0557 gap to the deprecated headline matches the
  attributed leakage path.
- The 0.4538 strict-forward number sits below the original 0.50 exit criterion. That threshold
  was tuned to the deprecated-target noise floor; the operational comparison is against HAR-tercile
  (the canonical baseline) on the same surface.
