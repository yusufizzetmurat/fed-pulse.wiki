# Finalization Roadmap

Anchor date: 2026-06-05 (final submission). Today when this page is current: 2026-05-25. All dates are UTC.

This page is the master document for everything that needs to ship between today and submission. It supersedes the open scope listed in `05_Project_Plan.md` §3 onward; that page stays as historical context for the earlier phases.

The premise of the roadmap: the 10-day vol-regime classifier is locked at macro-F1 = 0.4538 [0.434, 0.469] under the strict-forward target convention (see §6.7 row 10) and is sitting close to the documented SNR ceiling on that target. Pushing further on the same target hits diminishing returns. The empirical reading is what §0 / §6.3 / §6.19 say plainly: the rich market features carry ~15pp of lift on top of the legacy 6-feature market path, and the FOMC text channels (NLP + LLM) add a small but real ~4pp on top of that — with negative interaction when both are stacked. The remaining runway is better spent expanding the dashboard surface so the submission deliverable is a multi-head, multi-panel research artefact backed by one shared encoder — quantifying the small-but-real text lift, the historical-analog retrieval surface, and the trajectory model — rather than a single classifier whose ceiling we keep poking.

---

## 1. North star

Build a shared FOMC-text encoder via cross-central-bank pretraining and apply it to multiple downstream tasks — statement decomposition, market reaction forecasting (regime + rates), historical analog retrieval, and policy-trajectory sequence modelling — comparing LSTM and Transformer architectures, evaluating each under walk-forward + conformal calibration, and surfaced as panels in a unified dashboard that is deployable on any machine via a container + an HF token.

This is one sentence and it has to do a lot of work. Every issue below maps to a clause in it. The "deployable on any machine" clause is non-negotiable: a research repo that only runs on the author's machine does not clear the product bar regardless of how strong the methodology is.

**Methodology hardening (2026-05-26 batch).** A post-analysis pass surfaced nineteen issues spanning target construction, headline reporting, leak-path auditing, conformal calibration class-conditioning, retrieval supervision, encoder canonicalisation, architectural winnowing, reserved-holdout discipline, reproducibility-numerical contract, encoder train/inference parity, train/inference contract enforcement, and inference observability. The issues land as #322 – #324 + #326 – #339 + #341 – #342 (with #325 closed as a network-retry duplicate and #340 a parallel backend-deps PR) and slot into the existing waves (§4) and tiers (§11). Six are MUST tier — the canonical training-objective flip (#322), the honest headline (#323), the per-feature provenance audit (#324), the class-conditional conformal coverage (#326), the encoder usage + train/inference parity audit (#339), and the train/inference contract enforcement (#341) — because each addresses a structural defect that can be challenged on review of the published numbers or the deployed surface. The complete batch with bundling, tier framing, and PR bundling appears alongside the original roadmap children in §5 / §6 / §11 / §13.

---

## 2. What is already locked

The infrastructure these panels share is in place. The roadmap below only adds new heads, new endpoints, and new panels — it does not rewrite anything.

- Walk-forward + 20-day embargo + block-bootstrap CI protocol — `docs/benchmark-policy.md`
- Multi-task encoder + per-axis loss + per-bank evaluation — PRs in §6.13
- Strict-forward target convention — §6.7 "Target convention correction", `tests/unit/test_forward_realized_vol_strict_forward.py`
- Conformal prediction wrapper (regression + marginal classification coverage) — §6.12, ADR 0012. Class-conditional coverage is not yet locked and is tracked as a MUST gap under #326.
- Multi-axis text classifier (stance / factor / certainty / topic) — already mounted on `/analyze`. The `factor` head currently trains on an empty supervision pool and emits effectively-random predictions; disposition tracked under #328.
- Cross-bank pretraining against `samchain/BIS_speeches_97_23_MLM` — running in a concurrent workstream against the FinBERT-FedAdjacent base. The resulting `finbert_fed_adjacent_xbank_dapt` checkpoint is pinned as the canonical encoder, but Bundle A.2 / A.4 surfaced a null on the headline target — the canonical-encoder choice is justified by the retrieval task (#329) and the trajectory model, not by the headline. Encoder-role split tracked under #330.

---

## 3. The four panels

### Panel 1 — Statement decomposition (already shipped)

Multi-axis text classifier. Per-statement labels for stance, factor, certainty, and topic. Visual polish and design-system unification tracked under [#201](https://github.com/yusufizzetmurat/fed-pulse/issues/201).

### Methodology hardening note for Panel 2

The dual-head retrofit framing in this section is now subsumed by #322 (regression-canonical training objective). Under #322 the regression head on `log(RV)` becomes the canonical training objective and 3-class classification demotes to a UI-side bucketing of the regression output. The three-way comparison (classification-only / regression-only / dual) shipped in #304 remains the empirical artefact that motivates the flip; the methodology paragraph below is preserved as the historical framing of the dual-head experiment.

### Panel 2 — Market reaction forecast (new)

**Current canonical framing (post-#322).** Three side-by-side forecasts on a shared encoder, all regression-primary:

- Forward 10-day realised volatility on `log(RV)` — regression head with UI-side bucketing into calm / normal / high (replaces the deprecated classification-canonical path)
- 2y Treasury yield change at 5 days — regression head
- Terminal-rate change at 5 days — regression head

**Historical framing (pre-#322), preserved for context.** The original Panel-2 framing led with the regime classifier as canonical and treated the dual-head regression as a #304 retrofit. The paragraphs below preserve that framing so the empirical motivation for #304 stays citable; the canonical-objective flip is documented at #322 and the surface-level changes (UI, conformal canonical, encoder choice) ride under #338, #326, and #330 respectively.

The 2y and terminal rate heads are added because the rates complex carries a higher SNR for FOMC-driven movement than equity vol: the text communicates expected policy path and the front of the curve prices it directly. The mechanism is one step shorter, the data is freely available from FRED + CME, and the existing multi-task plumbing accommodates them without architectural changes.

**Output methodology.** For the new rates heads, regression is the primary target (bps change, the natural finance unit); an auxiliary 3-class label (easing / neutral / tightening) is computed alongside as an optional product-surface output. For the existing vol-regime head, #304 retrofits a parallel regression head on `log(RV)` so the same model produces both a calibrated bin label and a continuous estimate. The shift away from classification-only is deliberate: 3-bin quantile classification on a continuous target ignores ordering, wastes intra-bin gradient, and drifts the bin edges across folds. The dual-head formulation keeps the productized output (conformal sets, calm / normal / high badge) while giving the encoder a richer learning signal and a defensible apples-to-apples comparison between classification-only, regression-only, and dual-head configurations.

**Empirical motivation for #304 (2026-05-25).** The Bundle A.2 5-seed × 4-fold sweep on both cross-bank arms surfaced a structural failure mode that directly motivates the dual-head retrofit. Class-1 (`normal` vol-regime) recall stayed near 7% across both arms (mean 0.074 for arm A `stance_masked`, 0.071 for arm B `weighted`) — the model collapses on the middle bin and predicts almost exclusively class 0 (`calm`, recall ~0.80) or class 2 (`high`, recall ~0.55). A follow-up null probe added a `class_weight_power` knob (PR #308) and ran a 1-seed × 4-fold smoke at `power=2.0` on arm B; the steepened inverse-frequency weighting did not move class-1 recall (0.071 vs 0.074 baseline) and dropped mean macro-F1 by 0.018 (within 1-seed noise). The collapse is not a loss-weighting problem. The mechanism is the one the dual-head methodology paragraph above describes: the middle bin's quantile edges (33rd and 67th percentile) sit in the meat of a continuous-target distribution where data density is highest, so small shifts in train composition move both edges meaningfully — the middle class is a moving target while the extremes are stable tail observations. Quantile classification on a continuous target therefore has a structural macro-F1 ceiling that no head-side trick (class weights, focal loss, label smoothing) can break, because the issue is target construction rather than gradient flow. The dual-head retrofit (regression head on `log(RV)` alongside the existing classifier) is the architectural answer; the three-way comparison (classification-only / regression-only / dual-head) lands the methodological note for the report regardless of which configuration wins macro-F1.

**SNR-lifting methodology.** Three issues sit alongside the panel work and push past the empirical noise floor without changing the encoder or the architecture:

- **#305 Surprise decomposition.** The Kuttner / Gürkaynak-Sack-Swanson construction: actual rate change = expected (priced before the meeting) + surprise. Subtracting the expected component leaves a target whose variance is dominated by what the text added. The hypothesis is that text-only models fit the surprise target meaningfully better than the raw level target, because the surprise target removes noise the text cannot predict.
- **#306 Retrieval-augmented forecasting.** The retrieval encoder built for Panel 3 earns double duty as a model component: the top-k analog statements' realized post-event reactions become input features on the forecaster head. Retrieval-augmented prediction lifts SNR by injecting an empirical prior from analog events.
- **#307 Macro-regime conditioning.** The FOMC-text → market mapping is regime-dependent — "patient" is dovish in 2014 and neutral in 2022. Adding macro-regime indicators (rate level, VIX percentile, recession dummy, curve slope) as gate features directly addresses the "same text, different meaning" failure mode and is expected to narrow cross-fold variance even when it doesn't move the mean.

Pre-meeting expectation features (futures-implied next-move probability, 5d trailing yield trajectory, VIX term-structure slope, etc.) are folded into #291 as the supply-side prerequisite for #305 and as conditioning inputs that the encoder can consume regardless of which heads are mounted.

**Data-pipeline audit.** A separate audit of the existing FeatureVector surfaces a structural redundancy worth investigating before scaling other methodology. The forecaster head currently reads two text paths in parallel: (a) a rich 128-dim text feature from the encoder over the full document, and (b) five lossy derived features (`sentiment_score`, `stance_label`, `factor_labels`, `certainty_score`, `topic_label`) produced by per-sentence inference + hand-rolled majority-vote / mean aggregation. Path (b) is a degraded version of the same signal path (a) extracts — the per-sentence classifier sees sentences in isolation while the encoder sees the full document with context, and majority vote / argmax both destroy structure the encoder preserves. The multi-task joint-training null result (#273, PR #282) is circumstantial evidence that the encoder already extracts the multi-axis signal implicitly. [#309](https://github.com/yusufizzetmurat/fed-pulse/issues/309) runs the ablation to decide whether the derived features stay as forecaster inputs, get separated from the forecaster (Panel 1 presentation only), or get dropped entirely. [#310](https://github.com/yusufizzetmurat/fed-pulse/issues/310) is the conditional follow-up: if the ablation justifies keeping derived features, replace the argmax collapse with softmax distributions, swap the domain-mismatched ProsusAI sentiment model, and switch to salience-weighted aggregation.

### Panel 3 — Historical analog retrieval (new)

**Methodology hardening note (post-#329).** The originally-shipped retrieval encoder (per #294) was trained with MNRL on same-meeting positive pairs — supervision that learns "same-meeting-ness," not "same-stance-ness." #329 rebuilds the contrastive supervision on shared-axis pairs (stance / factor / topic), adds a hand-labelled recall@k eval set, and only promotes the new encoder if it beats the FinBERT-FedAdjacent cosine baseline. The framing below describes the in-place behaviour; the supervision rebuild rides on top of that surface without changing the API contract.

A sentence-transformer fine-tuned on the FOMC corpus, starting from the cross-bank pretrained encoder. Indexes every historical FOMC statement. New `/analyze/analogs` endpoint returning top-k similar past statements with the regime that followed each. Answers the analyst-facing question "when did the Fed last sound like this?".

### Panel 4 — Hawkish / dovish trajectory (new)

**Methodology hardening note (post-#332).** The Transformer arm shipped in #296 runs at 4 layers × 64 d_model × 4 heads (~200k parameters) against ~250 historical statements, with no published baseline against naive predictors that high-autocorrelation stance sequences score well on by default. #332 publishes the `previous_stance` + `rolling_majority(N=3)` + small-LSTM baselines on the canonical fold protocol, caps the Transformer arm at 2 layers × 32 d_model unless the floor is cleanly beaten by ≥5pp directional accuracy, and surfaces an explicit lift-or-no-lift badge on `/analyze/trajectory`. The framing below describes the in-place panel; the baseline + cap discipline rides on top.

A sequence-of-meetings model predicting next-meeting stance from the last N meeting-level embeddings + market context. Distinct from the per-statement classifier — different time scale, different mechanism. New `/analyze/trajectory` endpoint and a chart panel showing the last 12 meetings as semantic markers with a projected next point and confidence band.

---

## 4. Sequencing

```mermaid
flowchart LR
    classDef done fill:#dcfce7,stroke:#16a34a,color:#111
    classDef now  fill:#fef3c7,stroke:#ca8a04,color:#111
    classDef todo fill:#eff6ff,stroke:#2563eb,color:#111

    A0[Cross-bank pretraining<br/>concurrent workstream]:::now

    B1[#291 Rates data + pre-meeting features]:::todo
    C1[#292 Multi-target heads + conformal]:::done
    C2[#293 Market reaction panel]:::done
    C3[#304 Dual-head retrofit on vol-regime]:::todo
    C4[#305 Surprise decomposition]:::todo
    C5[#307 Macro-regime conditioning]:::todo
    D1[#294 Retrieval encoder + API]:::todo
    D2[#295 Retrieval panel]:::todo
    D3[#306 Retrieval-augmented features]:::todo
    E1[#296 Trajectory model + panel]:::todo
    F1[#297 XAI attribution]:::todo
    F2[#201 Design system polish]:::todo
    F4[#302 Deployability]:::todo
    F3[#298 Demo + report figures]:::todo

    B1 --> C1 --> C2
    B1 --> C4 --> F3
    C1 --> C5 --> F3
    C3 --> F3
    A0 --> D1 --> D2
    D1 --> D3 --> F3
    A0 --> E1
    C1 --> F1
    D1 --> F1
    E1 --> F1
    C2 --> F2
    D2 --> F2
    E1 --> F2
    A0 --> F4
    C1 --> F4
    F1 --> F3
    F2 --> F3
    F4 --> F3
```

Wave 1 (foundations) unblocks Wave 2 (market reaction panel). Wave 3 (retrieval) is independent of Waves 1-2 once the cross-bank encoder lands. Wave 4 (trajectory) is independent of Waves 2-3 and depends only on the cross-bank encoder. Wave 5 (cross-cutting) starts once at least one head from Waves 2-4 is mounted; #298 closes last and depends on deployability (#302) being live so the demo can hit the deployed URL.

**Methodology-hardening batch sequencing (2026-05-26).** The eighteen post-analysis issues (#322 – #324 + #326 – #339 + #341 – #342) hang off the original-roadmap nodes above. The chart below carries only the dependency edges between the new issues plus their anchor points back into the original-roadmap surface; rendering them in one combined chart was unreadable.

```mermaid
flowchart LR
    classDef must fill:#fee2e2,stroke:#dc2626,color:#111
    classDef should fill:#fef3c7,stroke:#ca8a04,color:#111
    classDef stretch fill:#eff6ff,stroke:#2563eb,color:#111

    G322[#322 Regression-canonical objective]:::must
    G323[#323 Honest headline]:::must
    G324[#324 Provenance audit]:::must
    G326[#326 Class-conditional conformal]:::must
    G339[#339 Encoder + train/inference parity audit]:::must
    G341[#341 Contract enforcement]:::must

    G327[#327 Text-path A/B + adapter warm-start]:::should
    G328[#328 Multi-task null + factor disposition]:::should
    G329[#329 Retrieval supervision rebuild]:::should
    G330[#330 Encoder split classifier/retrieval]:::should
    G331[#331 TFT faithful or drop]:::should
    G332[#332 Trajectory baselines + cap]:::should
    G333[#333 Reserved holdout + sealed eval]:::should
    G334[#334 Reporting honesty pass]:::should
    G335[#335 Reproducibility CI]:::should
    G342[#342 Inference observability]:::should

    G336[#336 ForecasterModel split]:::stretch
    G337[#337 Per-fold framing + LLM cache pin]:::stretch
    G338[#338 UI alignment]:::stretch

    G322 --> G323
    G322 --> G326
    G322 --> G327
    G322 --> G330
    G322 --> G333
    G322 --> G338
    G324 -.->|may force re-baseline| G323
    G336 --> G341
    G339 --> G341
    G341 --> G342
    G328 --> G338
    G332 --> G338
    G330 --> G339
    G327 --> G339
    G329 -.->|builds on| G330
```

The umbrella tracking issue is [#299](https://github.com/yusufizzetmurat/fed-pulse/issues/299).

---

## 5. Issue index

| # | Title | Scope | Depends on |
|---|---|---|---|
| [#291](https://github.com/yusufizzetmurat/fed-pulse/issues/291) | Rates-complex data foundations (2y / 5y Treasury + terminal rate) + pre-meeting expectation features | FRED ingestion, strict-forward targets in raw bps, optional auxiliary 3-class labels, MAE / R² / dir-acc metrics with bootstrap CI, pre-meeting expectation columns on every FeatureVector | — |
| [#292](https://github.com/yusufizzetmurat/fed-pulse/issues/292) | Multi-target heads on shared encoder (regime + rates, regression-primary) | Mount rates heads as regression by default, optional classification surface, extend conformal schema for both head shapes | #291 |
| [#293](https://github.com/yusufizzetmurat/fed-pulse/issues/293) | Market reaction panel — response surface + frontend | `RatesReactionCard` schema, `MarketReactionPanel` React component | #292 |
| [#304](https://github.com/yusufizzetmurat/fed-pulse/issues/304) | Dual-head output methodology — regression + classification on shared target | Retrofit regression head on `log(RV)` alongside existing classifier; three-way comparison (classification-only / regression-only / dual-head); methodological note for the report | none (lands compatibly with #292) |
| [#305](https://github.com/yusufizzetmurat/fed-pulse/issues/305) | Surprise decomposition — predict the FOMC-attributable component of the rates move | Kuttner / GSS construction; surprise heads alongside level heads; three-way comparison of raw level / quantile classification / surprise regression | #291 (pre-meeting features), #292 |
| [#307](https://github.com/yusufizzetmurat/fed-pulse/issues/307) | Macro-regime conditioning — gating features for regime-dependent text→market mapping | Macro-regime indicator columns (rate level, VIX percentile, recession dummy, curve slope, time since last move) on FeatureVector; with-vs-without ablation | #291, #292 |
| [#294](https://github.com/yusufizzetmurat/fed-pulse/issues/294) | Historical analog retrieval — encoder fine-tune + /analyze/analogs | Sentence-transformer fine-tune, contrastive objective, retrieval endpoint | cross-bank encoder |
| [#295](https://github.com/yusufizzetmurat/fed-pulse/issues/295) | Historical analog panel (frontend) | `HistoricalAnalogPanel`, top-3 analog cards, "what happened next" mini-charts | #294 |
| [#306](https://github.com/yusufizzetmurat/fed-pulse/issues/306) | Retrieval-augmented forecasting — top-k analog reactions as input features | Index top-k analog reactions per FeatureVector with strict-forward time discipline; ablation showing the lift; retrieval system earns double duty as UI + model component | #294, #292 |
| [#309](https://github.com/yusufizzetmurat/fed-pulse/issues/309) | Multi-axis derived features ablation — does the forecaster head need them? | `--use-derived-text-features` toggle, three-way comparison (baseline / ablation / replacement-with-pre-meeting), ADR on whether derived features feed the forecaster or stay panel-only | #291 (for the replacement arm) |
| [#310](https://github.com/yusufizzetmurat/fed-pulse/issues/310) | Derived feature improvements (conditional on #309 keeping them) | Feed softmax distributions instead of argmax, replace ProsusAI sentiment with an in-domain model, switch majority vote to salience-weighted aggregation | #309 (won't-fix if #309 says drop derived features) |
| [#296](https://github.com/yusufizzetmurat/fed-pulse/issues/296) | Hawkish / dovish trajectory model + panel | Sequence model over meetings, `/analyze/trajectory`, `TrajectoryPanel`. Post-review hardening (PR #316): strict-backward history slice, train-only PCA / standardisation, walk-forward holdout reads post-`train_end` slice, persisted parquet filtered to `train_end` and carries market columns, transformer all-pad guard, `weights_only=True` checkpoint load, parameter-count manifest, conformal cal-slice spy + atomic-write crash test. | cross-bank encoder |
| [#297](https://github.com/yusufizzetmurat/fed-pulse/issues/297) | XAI attribution layer across panels (integrated gradients) | Per-head attribution helper, response schema extension, frontend overlay | any head from #292 / #294 / #296 |
| [#201](https://github.com/yusufizzetmurat/fed-pulse/issues/201) | Design-system unification and product polish | Tokens, navigation, calendar, asset selector, history view, a11y pass | panels exist |
| [#302](https://github.com/yusufizzetmurat/fed-pulse/issues/302) | Deployability — make inference + retraining portable to any machine | HF Hub push of encoders + checkpoints + training packages + caches, `hf://` registry support, inference container, cloud deploy, reproducibility script | #292 (canonical checkpoint), cross-bank encoder |
| [#298](https://github.com/yusufizzetmurat/fed-pulse/issues/298) | End-to-end demo flow + thesis report figures | `demo_end_to_end.py` script, figure-generation notebook, §6 figure refresh | all of the above |

### Methodology hardening batch (2026-05-26)

These sixteen child issues address the post-analysis methodology pass. They slot into the existing waves (§4) — Wave 1 (foundations: #324, #333), Wave 2 (architecture: #322, #327, #330, #331), Wave 3 (retrieval: #329), Wave 4 (trajectory: #332), Wave 5 (reporting + cross-cutting: #323, #326, #328, #334, #335, #336, #337, #338).

| # | Title | Scope | Depends on |
|---|---|---|---|
| [#322](https://github.com/yusufizzetmurat/fed-pulse/issues/322) | Regression-canonical training objective + dual-head three-way comparison | Promote regression head on `log(RV)` to canonical; demote 3-class to UI-side bucket; publish three-way comparison; ADR | #304 (merged) |
| [#323](https://github.com/yusufizzetmurat/fed-pulse/issues/323) | Honest headline reporting (FOMC-only + per-class P/R/F1 + fold-4 with/without + aggregation rule + macro-release ablation) | Four reporting variants per canonical cell; benchmark-policy §Aggregation; R-17 mitigation note updated | #322 |
| [#324](https://github.com/yusufizzetmurat/fed-pulse/issues/324) | Per-feature provenance audit + leak-path closure | Audit every FeatureVector column; benchmark-policy §Feature Provenance; per-feature as-of regression test | — |
| [#326](https://github.com/yusufizzetmurat/fed-pulse/issues/326) | Class-conditional conformal coverage + set-size distribution | Per-class-conditional coverage per fold; set-size distribution; switch to regression bands if #322 lands | #322 |
| [#327](https://github.com/yusufizzetmurat/fed-pulse/issues/327) | Text-path architecture decision (per-bar features or drop sequence wrap) + adapter warm-start | A/B comparison vs broadcast-static baseline; warm-start text adapters | #322 |
| [#328](https://github.com/yusufizzetmurat/fed-pulse/issues/328) | Multi-task null finding lead + factor-axis disposition | Report joint-vs-stance-only as a null finding; backfill factor axis or drop the head | — |
| [#329](https://github.com/yusufizzetmurat/fed-pulse/issues/329) | Retrieval supervision rebuild on shared-axis pairs + recall@k eval | MNRL on shared-stance pairs; hand-labelled recall@k eval set; replace encoder if it beats baseline | #294 (merged), #295 (PR open) |
| [#330](https://github.com/yusufizzetmurat/fed-pulse/issues/330) | Canonical encoder split (classifier substrate vs retrieval substrate) | Register two canonical encoders with `role:` tags in `registry.yaml`; rerun headline against classifier substrate | #322 |
| [#331](https://github.com/yusufizzetmurat/fed-pulse/issues/331) | TFT faithful implementation or drop from architecture comparison | Either implement TFT's native quantile head OR drop TFT + footnote | — |
| [#332](https://github.com/yusufizzetmurat/fed-pulse/issues/332) | Trajectory baselines vs `previous_stance` + `rolling_majority` + parameter-count cap | Publish naive-baseline cells; cap Transformer arm; lift-or-no-lift badge on `/analyze/trajectory` | #296 (merged) |
| [#333](https://github.com/yusufizzetmurat/fed-pulse/issues/333) | Reserved post-cutoff holdout scrape + sealed-once eval contract | Scrape post-cutoff FOMC events; sealed-eval loader contract + audit token; one-shot final-report number | #322 |
| [#334](https://github.com/yusufizzetmurat/fed-pulse/issues/334) | Reporting honesty pass (rich-features dominance + substitution finding + per-family ablation) | Per-family ablation on the rich-feature block; lead §6 with substitution + negative-interaction finding; rewrite §16 framing | — |
| [#335](https://github.com/yusufizzetmurat/fed-pulse/issues/335) | Reproducibility numerical-contract CI smoke | `reproduce-smoke` workflow that asserts macro-F1 within ±0.005 of pinned reference | #302 (PR open) |
| [#336](https://github.com/yusufizzetmurat/fed-pulse/issues/336) | ForecasterModel split (research vs serving) + forward dedup + dead-code sweep | Two model classes; promotion contract; extract `_prepare_recurrent_input`; delete retired `forecast_mode` paths | — |
| [#337](https://github.com/yusufizzetmurat/fed-pulse/issues/337) | Per-fold quantile framing + benchmark-policy aggregation + LLM cache pinning | Drop "per-fold leakage protection" framing; pin LLM-features cache SHA + size in `registry.yaml`; LLM-cache-immutability rule | — |
| [#338](https://github.com/yusufizzetmurat/fed-pulse/issues/338) | UI surface alignment with regression-canonical headline | `/analyze` renders regression bands as primary; evidence cards link each panel to backing §6 cell | #322, #328, #332 |
| [#339](https://github.com/yusufizzetmurat/fed-pulse/issues/339) | Encoder usage + train/inference parity audit | Forecaster `text_embedding` kwarg wired at `/analyze` (regime card no longer silently `None` on canonical checkpoint); legacy sentiment service retired, stance routed through `TextMultiAxisClassifier` (prescriptive resolution per issue comment); `fomc-roberta-any-exp` contamination audit; `compute_credibility_vector` wired at inference | #322, #327, #330 |
| [#341](https://github.com/yusufizzetmurat/fed-pulse/issues/341) | Train/inference contract enforcement + structured failure mode | Forward-parity property test in CI; structured error surfacing replaces `_safe_*` swallow-everything; per-checkpoint `inference_contract.json` sidecar; loader/serving kwarg-superset test; `registry.yaml` `inference_features:` block | #336, #339 |
| [#342](https://github.com/yusufizzetmurat/fed-pulse/issues/342) | Inference observability (cold-start parity + settings UI + per-request kwarg log) | `_bootstrap_cold_start` uses serving forward signature; `/settings/checkpoints` surfaces `required_kwargs` + `supplied_at_inference` per checkpoint with red-badge mismatches; per-request structured log line aggregates supplied-vs-zero-default ratio on the deploy dashboard | #341, #336 |

---

## 6. PR bundling

One PR per child issue is the default. Per the bigger-PR preference established earlier in the project:

- **#292 + #293** can land as one PR — multi-target heads plus their panel. Expected size ~2.5 kLoC.
- **#304** stays standalone or bundles with #292 if both land in the same window. Standalone size ~0.8 kLoC; bundled with #292 it bumps the multi-target PR to ~3 kLoC.
- **#305 + #307** bundle as one "SNR-lifting methodology" PR (~1.8 kLoC). Both share the multi-target plumbing extension and the §16 comparison-table update, so reviewing them together avoids reworking the same code path twice.
- **#294 + #295 + #306** can bundle as one "retrieval and its features" PR (~2.8 kLoC) since the retrieval index is the dependency for both the panel and the feature columns. Alternatively split if review surface exceeds 3 kLoC.
- **#309** is small (~0.4 kLoC) and bundles cleanly with #304 (dual-head retrofit) since both touch the forecaster's input-fusion path. Combined PR ~1.2 kLoC.
- **#310** is conditional on #309 and stays standalone if it runs. Expected size ~0.8 kLoC.
- **#296** is already a single bundle (model + panel). Expected size ~2.0 kLoC.
- **#297** stays standalone — touches every head, deserves its own review surface. Expected size ~1.2 kLoC.
- **#201** may split into a tokens-and-shell PR plus a per-panel polish PR if it gets too wide.
- **#302** typically splits into two PRs — Stages 1+4 (Hub push + container + cloud deploy) as the critical-path PR, Stages 2+3+5 (training packages + caches + reproducibility script) as a follow-up. Each ~1-1.5 kLoC.
- **#298** stays standalone and closes last.

That gives roughly 8-9 PRs total for the remaining roadmap, each comfortably in the 1.5-3 kLoC review-friendly range. The three SNR-lifting issues (#305, #306, #307) account for one extra PR each over the previous count and slot naturally into the existing wave bundles.

**Methodology-hardening bundles.** The 2026-05-26 batch adds eight additional PRs:

- **#322 stays standalone** — the training-objective flip is a real model change with downstream effects on conformal, UI, and the encoder split. Expected size ~1.2 kLoC.
- **#323 + #326** bundle as one "honest reporting + class-conditional conformal" PR (~1.5 kLoC). Both rewrite the §6 / §6.12 publication surface for the canonical headline; reviewing together avoids two passes over the same wiki sections.
- **#324 stays standalone** — provenance audit is doc-heavy + per-feature regression tests; standalone review surface keeps the audit auditable. Expected size ~0.8 kLoC (mostly tests + docs).
- **#327 + #330** bundle as one "text-path architecture" PR (~1.8 kLoC) — both touch the encoder + fusion path; the encoder-split work registers the canonical classifier substrate the text-path A/B then targets.
- **#328 + #334** bundle as one "reporting honesty + multi-task disposition" PR (~1.2 kLoC). Both lead §6 reframing changes and both touch the multi-axis surface.
- **#329 stays standalone** — retrieval supervision rebuild is a self-contained workstream against the in-flight #295 panel. Expected size ~1.5 kLoC.
- **#331 stays standalone** — TFT decision is small either way (~0.4 kLoC) and is on the architecture-sweep critical path.
- **#332 stays standalone** — trajectory baselines + cap are localised to the trajectory module. Expected size ~0.8 kLoC.
- **#333 stays standalone** — sealed-eval contract is a foundation change; pairing it with anything risks coupling reviewers don't need. Expected size ~1.0 kLoC.
- **#335 stays standalone** — CI workflow + pinned reference is its own review surface (deployment / CI side). Expected size ~0.6 kLoC.
- **#336 stays standalone** — the ForecasterModel split is a large refactor (~2.5 kLoC) that should not bundle with anything else; reviewers need to track the model surface change end-to-end.
- **#337 stays standalone** — three small documentation + registry edits (~0.4 kLoC).
- **#338 stays standalone** — UI alignment depends on #322 / #328 / #332 landing first; bundling it with any of those would force a UI re-review every time the underlying model decision moves. Expected size ~1.5 kLoC.
- **#339 + #324 bundle** as one "parity audit" PR (~1.8 kLoC). Both produce audit reports + regression tests; both touch `docs/benchmark-policy.md`; both surface findings that may force canonical-cell re-baselines. Reviewing together avoids two passes over the policy doc and the per-cell rerun loop. If #324 surfaces a leak that re-baselines the headline, #339's parity test acts as the regression guard for the rerun.
- **#341 stays standalone** — the five-item structural enforcement bundle (parity test + structured failure + manifest sidecar + superset test + registry `inference_features:`) is one coherent PR (~2.2 kLoC). Depends on #336 (`ServingForecaster` split) for the stable serving signature and on #339 for the surface fixes the enforcement hardens. Splitting risks half-fixed states where one enforcement layer ships and the rest does not.
- **#342 stays standalone** — three deploy-side observability surfaces (cold-start parity + settings UI + per-request log) cleanly self-contained (~1.2 kLoC). Depends on #341 for the `inference_contract` sidecar that drives the UI and the log labels.

That adds roughly twelve PRs (after bundling) on top of the original eight, for a total review surface of twenty PRs across the finalization window.

---

## 7. Acceptance for finalization

The roadmap has three closure tiers (defined in §11). Acceptance is keyed to each tier so partial closure still ships a defensible submission rather than an incomplete one.

**MUST closure (submittable thesis).** Required for the submission to be considered complete:

- Every MUST-tier child issue (§11) closed and merged to `dev`.
- At least one new panel renders end-to-end with live backend data on the `/analyze` page beyond the existing statement-decomposition panel.
- A fresh machine with only Docker and an HF token can pull the inference container, start it, and receive a valid `/analyze` response. The deployed surface is reachable at a public URL.
- This wiki page reports per-head metrics with block-bootstrap CIs under the canonical walk-forward protocol for every mounted head.
- Demo script in #298 runs cleanly on the deployed URL via documented commands.
- Canonical training objective is the dual head (`head_mode='dual'` with `regression_alpha=0.5`) per #322 + the dual-head three-way comparison; 3-class classification is recovered UI-side from the dual head's classifier branch as well as bucketed UI-side from the regression branch for the calm/normal/high badge.
- Headline reports both the FOMC-only stratified number and the mixed-pool number per #323, with per-class P/R/F1 footnote on every macro-F1 cell and an explicit aggregation rule in `docs/benchmark-policy.md`.
- Per-feature provenance audit per #324 is published; any leak found re-baselined the canonical cell before the headline locks.
- Conformal coverage per #326 is reported per-class-conditional + with set-size distribution (or the canonical surface has flipped to regression bands per #322).
- Encoder usage + train/inference parity audit per #339 is closed: the forecaster's `text_embedding` kwarg is fed at `/analyze` (the regime card renders end-to-end on the canonical checkpoint), the legacy sentiment service is retired with stance routed through `TextMultiAxisClassifier`, the `fomc-roberta-any-exp` fallback's contamination status is documented, the credibility kwarg is computed at inference.
- Train/inference contract enforcement per #341 is closed: forward-parity property test green in CI on every canonical checkpoint, `_safe_*` surfaces structured errors (no bare `None` swallows), every checkpoint ships an `inference_contract.json` sidecar, the loader/serving kwarg-superset test is green, and `registry.yaml` carries `inference_features:` on every encoder + artefact slot.

**SHOULD closure (strong thesis).** Lifts the submission from minimum-viable to defensible product + methodology:

- Every SHOULD-tier child issue (§11) closed and merged to `dev`.
- Retrieval panel renders top-3 analog cards with real backend data.
- Dual-head methodology comparison (#304) reported in §6 with the three configurations evaluated on the same fold protocol.
- XAI overlay (#297) available across every mounted head.
- Design system unified (#201) across all panels.
- Text-path architecture decision (#327) published as an A/B against the broadcast-static baseline.
- Retrieval encoder rebuilt on shared-axis pairs (#329) with recall@k vs the cosine baseline, OR the baseline encoder is documented as the canonical retrieval surface if the rebuild does not lift.
- Encoder roles split per #330: `role: classifier` and `role: retrieval` registered separately in `registry.yaml`.
- TFT is either implemented faithfully or dropped per #331 — no hostile-evaluation row in the architecture-comparison table.
- Trajectory baselines per #332 published; `/analyze/trajectory` carries an explicit lift-or-no-lift badge.
- Reserved post-cutoff holdout per #333 exists; the report's headline cites both the in-protocol headline and the sealed-eval headline.
- Rich-feature per-family ablation per #334 published in §6.
- Reproducibility CI smoke per #335 green on `main`.
- Inference observability per #342 shipped: `_bootstrap_cold_start` exercises the serving forward signature, `/settings/checkpoints` surfaces `required_kwargs` + `supplied_at_inference` per checkpoint with red-badge mismatches, and every `/analyze` call emits the per-kwarg structured log line.

**STRETCH closure (publishable extension).** Methodological depth that turns the submission into a publishable contribution:

- Every STRETCH-tier child issue (§11) closed and merged to `dev`.
- Trajectory panel mounted.
- Surprise decomposition comparison (#305) reported with the three target formulations side by side.
- Retrieval-augmented features ablation (#306) reported.
- Macro-regime conditioning ablation (#307) reported.
- A documented `make reproduce-all` command on a fresh checkout fetches the training package + caches from HF and runs a training smoke successfully.
- §6 figures regenerated and referenced from the report.
- `ForecasterModel` refactored per #336 with research vs serving split + dead-code sweep.
- Per-fold quantile framing + LLM cache pinning per #337 shipped.
- UI surface aligned with regression-canonical headline per #338.

If MUST closes but SHOULD slips, the submission is honest about which methodological lanes are deferred. If MUST slips, escalate per the schedule guardrails in §13.

---

## 8. Deployability lane

The four panels are necessary but not sufficient for a software-product deliverable. Today the system runs only on the author's machine: inference depends on local `/data/` mounts and local checkpoints; retraining additionally depends on local training packages and embedding caches. Both must be portable to a fresh machine.

Tracked under [#302](https://github.com/yusufizzetmurat/fed-pulse/issues/302). The lane is split into five stages:

| Stage | What | Why |
|---|---|---|
| 1 | Inference artefacts on the Hub — encoder backbones + canonical multi-head forecaster checkpoint pushed as HF model repos; registry resolver accepts `hf://` URIs | Without this, no machine other than the author's can run inference. |
| 2 | Training package portability — canonical training package pushed to HF Datasets; loaders accept HF Dataset references | Without this, retraining requires the local parquet tree. |
| 3 | Embedding cache portability — ~1-2 GB of derived caches pushed to HF Hub with lazy-fetch on first use | Without this, even with packages on HF, recomputing caches takes hours per encoder. |
| 4 | Inference container + cloud deploy — Dockerfile that loads everything via `from_pretrained` at boot, backend on Fly.io / Railway / Render, frontend on Vercel | Without this, "deployable" stops at "can be downloaded"; we need a public URL. |
| 5 | Reproducibility script + docs — `make reproduce-all` that pulls package + caches from HF and runs a training smoke; end-to-end documentation | Without this, the reproducibility claim is documented but not validated. |

**Acceptance:** a fresh machine with only Docker + an HF token can pull the inference container, start it, hit `/analyze` from a browser, and receive a valid response. A public URL exists. A documented `make reproduce-all` on a fresh checkout fetches the canonical artefacts from HF and runs a training smoke.

**Dependencies:**
- Stage 1 partly depends on #292 closing so the canonical multi-head forecaster checkpoint exists. Encoder backbones can be pushed earlier.
- Stages 2-5 can run in parallel once Stage 1 lands.
- Cross-bank pretraining feeds the encoder push in Stage 1.

**Explicitly out of scope on this lane:**
- Push-button hyperparameter sweep on cloud GPUs (research workflow, not product).
- Multi-region deploy, autoscaling, observability stack.
- Any modification of the existing model architecture or training code beyond the path-resolution layer.

---

## 9. Risks and what is out of scope

Tracked in `09_Risk_Register.md` once the new heads land. The 2026-05-26 methodology-hardening batch partially supersedes five existing risks:

- **R-12 (latency drift under attention)** is touched by #339 / #341: the train/inference parity surface forces a re-measurement of `/analyze` p95 once the previously-dropped `text_embedding` kwarg is actually wired and the regime card renders end-to-end. The original latency budget needs revalidation against the corrected request path.
- **R-13 (gtfintechlab encoder contamination)** is actively addressed by #339 item 3, which extends the contamination flag from `FOMC-RoBERTa` to its sibling `fomc-roberta-any-exp` (the production HF fallback) pending audit, and by item 6 / the prescriptive resolution which retires the sentiment service in favour of `TextMultiAxisClassifier` — eliminating both gtfintechlab encoders from the production stance path.
- **R-14 (post-2022 holdout gap)** is addressed by #333, which scrapes a sealed post-cutoff slice that is queried exactly once at report time. The "we cannot evaluate against the post-2022 regime" caveat is replaced by a single sealed-eval number.
- **R-17 (wf_fold_4 regime-coverage)** is mitigated by #323: the headline reports with-and-without fold-4 inclusion explicitly.
- **R-18 (SNR ceiling on forward 10-day vol)** reframes under #322: the ceiling is target-construction, not signal; the regression head removes the structural classification limit.

Known risks at the time of writing:

- **Cross-bank encoder transfer might disappoint.** If MLM-pretrained encoder on BIS speeches does not lift downstream FOMC retrieval or per-axis classifier metrics, the retrieval panel falls back to FinBERT-FedAdjacent and the encoder story shifts to "tested but did not transfer cleanly". This is reported honestly either way.
- **Rates targets might not show the expected SNR advantage.** The hypothesis is that 2y and terminal-rate regression heads beat the vol-regime classifier in directional accuracy and R² by a meaningful margin. If they don't, the multi-target panel still ships but the headline finding becomes "rates complex is comparable, not better".
- **Dual-head retrofit might show no lift over classification-only.** #304 is set up so that even a null result is a publishable methodological finding: three configurations evaluated on the same fold protocol, the comparison is the artefact. If regression beats classification, that's a reason to revisit how vol-regime literature reports results; if the dual head matches but does not exceed classification-only, the result still validates the existing baseline.
- **Trajectory model SNR is uncertain.** Predicting next-meeting stance from prior meetings has no published baseline on this corpus. If the directional-accuracy improvement over a naive baseline is below the ≥ 5 pp acceptance threshold, the panel ships with an honest "no lift" badge.
- **Deployability cold-start latency on free PaaS.** Free Fly.io / Railway / Render tiers spin down on idle, giving 10-30 s cold starts. Acceptable for a defense demo if warmed before the run; documented in the deploy guide.
- **HF Hub artefact size.** The cross-bank pretrained encoder + multi-head checkpoint + embedding caches together push ~3-4 GB. Within HF Hub limits but worth pinning the LFS quota.
- **Scope risk on the SNR-lifting lane.** Adding #305 (surprise decomposition), #306 (retrieval-augmented features), and #307 (regime conditioning) to the pre-submission roadmap is aggressive given the 2026-06-05 anchor. The trade-off is deliberate: each of the three is a defensible methodological contribution on its own, and #305 in particular is the highest-expected-value SNR move available. If any of the three falls behind, the panels still ship without it and the report frames the missing piece as future work rather than a gap.
- **Pre-meeting expectation feature quality.** Futures-implied next-move probabilities and OIS curves both have data-quality edge cases (rolls, expiry, sparse history before ~2003). #291 documents the cleaning recipe; some early-history events may have to be dropped if pre-meeting features are missing, which slightly shrinks the labeled set for #305.

Explicitly out of scope:

- Intraday data pipeline and any high-frequency target.
- Live trading harness, transaction-cost-adjusted backtest, position-sizing logic.
- Cross-corpus retrieval (Fed → ECB / BoE) — a natural next-paper extension, not a finalization deliverable.
- Generation-flavoured tasks (next-statement language modelling). The cross-bank pretraining objective already exercises this implicitly.

---

## 10. Open issues outside this roadmap — where they slot

This section maps every other open issue (as of 2026-05-25) to its disposition relative to the finalization roadmap. Anything not listed here is either tracked above in §5 / §8 or already closed. The intent is that a reviewer scanning the issue tracker can tell at a glance which open issues are pre-submission deliverables and which are explicitly deferred.

### Absorbed into existing finalization issues

| Issue | Title | Absorbed into | Notes |
|---|---|---|---|
| [#273](https://github.com/yusufizzetmurat/fed-pulse/issues/273) | Wire MultiTaskLoss through the training loop | (already complete) | PR #282 wired multi-task loss through the training loop end-to-end. Ready to verify and close. |
| [#33](https://github.com/yusufizzetmurat/fed-pulse/issues/33) | Optional DAPT on Financial PhraseBank | Cross-bank encoder workstream | DAPT is running in the concurrent workstream alongside the BIS-speeches MLM pretraining; treat as part of the encoder bake-off. |
| [#213](https://github.com/yusufizzetmurat/fed-pulse/issues/213) | B2 — End-to-end fine-tune small LM on vol-regime | [#294](https://github.com/yusufizzetmurat/fed-pulse/issues/294) cross-bank encoder fine-tune | LoRA-style fine-tune of the encoder is the recipe used by the retrieval encoder work; original formulation was deferred per the 2026-05-12 pivot. |
| [#99](https://github.com/yusufizzetmurat/fed-pulse/issues/99) | Pydantic strict mode on response models | [#302](https://github.com/yusufizzetmurat/fed-pulse/issues/302) deployability hygiene | Strict response schemas are a deployability prerequisite — fold into the container-readiness work. |

### Methodology-hardening batch reclassifications (2026-05-26)

The post-analysis batch reopened scope on two previously-deferred items:

| Originally | Now |
|---|---|
| [#83](https://github.com/yusufizzetmurat/fed-pulse/issues/83) v2 cross-source transfer matrix — *deferred* | Partially absorbed by #329 (retrieval supervision rebuild on shared-axis pairs) and #330 (canonical encoder split). The cross-bank slice of #83's intent now ships inside the methodology batch; the cross-source slice (FOMC → speeches / testimony / press-conf / Beige Book / NY Fed) stays deferred. |
| [#236](https://github.com/yusufizzetmurat/fed-pulse/issues/236) GARCH(1,1)-residual target — *deferred* | Stays deferred, but the framing strengthens: #322's regression-canonical flip means a follow-up "predict the GARCH residual" experiment lands on the same regression-output infrastructure (no new head plumbing required). The deferral is now "add one more comparison" rather than "add a comparison + the infra for it." |

### Explicitly deferred to post-submission

These are real and worth doing, but each requires substantial work (data + GPU + integration) that would push the roadmap past 2026-06-05. Each is one strong follow-up issue post-defence.

| Issue | Title | Why deferred |
|---|---|---|
| [#209](https://github.com/yusufizzetmurat/fed-pulse/issues/209) | A4 — Sequence length extension to 60 trading days | Architecture parameter sweep; expected lift is modest and competes with the dashboard surface for thesis attention. |
| [#214](https://github.com/yusufizzetmurat/fed-pulse/issues/214) | C1 — Ingest FOMC press conference Q&A transcripts | Corpus expansion; cross-bank pretraining already adds far more text material than this would. |
| [#215](https://github.com/yusufizzetmurat/fed-pulse/issues/215) | C2 — SEP dot-plot ingestion as a structured feature | Strong feature, but ingestion + alignment + integration is heavy lift; better as an input to a follow-up trajectory paper. |
| [#217](https://github.com/yusufizzetmurat/fed-pulse/issues/217) | D2 — Architecture ensemble (LSTM + TFT + TCN) | Engineering complexity without proportional NLP-flavoured methodology lift. |
| [#236](https://github.com/yusufizzetmurat/fed-pulse/issues/236) | GARCH(1,1)-residual target | Strong methodology — predict the GARCH residual rather than raw vol. Adds a fourth target comparison on top of the already-rich #304 dual-head experiment; defer rather than dilute. |
| [#72](https://github.com/yusufizzetmurat/fed-pulse/issues/72) | External corpus adapters for four replication packages | Partially landed (2026-05-28): Op-Fed wrapped as the first file-backed `BaseSourceScraper`; the other three packages stay deferred (Lucca-Trebbi / Swanson abandoned upstream, Hansen-McMahon blocked, GSS already in registry on the factor axis). Follow-up issues filed. |
| [#81](https://github.com/yusufizzetmurat/fed-pulse/issues/81) | v2 — embedding bake-off (nomic, BGE, Qwen, FinBERT-FedAdjacent, voyage) | Cross-bank work covers the most important encoder comparison (single-bank vs cross-bank); going wider is post-submission. |
| [#83](https://github.com/yusufizzetmurat/fed-pulse/issues/83) | v2 — cross-source transfer matrix (FOMC → speeches / testimony / press-conf / Beige Book / NY Fed) | Harness landed 2026-05-28 alongside #72 (Op-Fed adapter); see §6.25. Canonical Runpod sweep against the classifier-role encoder is the follow-up that populates the matrix cells. |

### Hygiene

Once §16 closes:

- Close [#273](https://github.com/yusufizzetmurat/fed-pulse/issues/273) with a pointer to PR #282 (multi-task wiring delivered).
- Close each "Absorbed into existing finalization issues" entry with a pointer to the absorbing issue or PR.
- Open a new "post-submission backlog" tracking issue listing every deferred item above so they remain visible after the defence.

### Finish-line summary

Pre-submission scope is exactly the issues in §5 plus [#302](https://github.com/yusufizzetmurat/fed-pulse/issues/302). Every other open issue is accounted for in the tables above. The total pre-submission deliverable count is:

- **15 child issues** — #291, #292, #293, #294, #295, #296, #297, #298, #302, #304, #305, #306, #307, #309, #310
- **2 absorbing umbrellas** — #201 (design system polish, pre-existing), #299 (this roadmap's umbrella)
- **4 absorbed in-flight items** — #273, #33, #213, #99 (closed or folded as work lands)

That is the complete list. The fifteen child issues partition into four panels + their methodology (#291-#296, #304, #305, #306, #307, #309, #310), three cross-cutting concerns (#297 XAI, #302 deployability, #201 design polish), and one closing-out deliverable (#298 demo + figures).

---

## 11. Tiering

The thirty-five child issues partition into three tiers based on whether the submission is incomplete without them, materially weaker without them, or genuinely follow-up extensions. The tiering exists so cuts under schedule pressure are pre-decided rather than emergency-decided.

| Tier | Definition | Issues | Count |
|---|---|---|---|
| **MUST** | Submission is incomplete without it; cuts here mean failing the product bar | #291, #292, #293, #302, #298, #322, #323, #324, #326, #339, #341 | 11 |
| **SHOULD** | Strong submission if shipped, materially weaker if cut; cuts here mean a thinner story but still defensible | #294, #295, #304, #297, #201, #309, #327, #328, #329, #330, #331, #332, #333, #334, #335, #342 | 16 |
| **STRETCH** | Ships if MUST + SHOULD close cleanly; cuts here are publishable as follow-up work | #296, #305, #306, #307, #310, #336, #337, #338 | 8 |

**Reading the tiers:**

The MUST tier is the floor — rates data + multi-target heads + reaction panel + deployable container + demo + the six methodology-hardening items (regression-canonical objective, honest headline, provenance audit, class-conditional conformal, encoder + train/inference parity audit, train/inference contract enforcement). Without any one of those, the submission has a structural gap that the report cannot paper over.

The SHOULD tier is what turns the submission from minimum-viable to defensible product + methodology — retrieval panel + dual-head methodology comparison + XAI overlay + design polish + the nine methodology-hardening SHOULDs (text-path A/B, multi-task null disposition, retrieval supervision rebuild, encoder split, TFT decision, trajectory baselines, reserved holdout, reporting honesty, reproducibility CI).

The STRETCH tier is the SNR-lifting work + the trajectory panel + the three methodology-hardening STRETCHes (`ForecasterModel` refactor, per-fold framing + LLM cache, UI alignment). Each is publishable independently as follow-up; cutting any one does not invalidate the thesis story but each retained one adds methodological depth.

**Cut decision tree.** If the burn-down (§13) shows progress trailing the schedule guardrails, cuts are taken in this order:

1. **First cut:** anything in STRETCH not yet in active development. Preferred cut order — #310 (conditional on #309 anyway) → #338 (UI alignment; depends on #322 anyway) → #337 (doc + registry edits; low methodology cost) → #336 (large refactor; defer to follow-up paper) → #307 (smallest standalone SNR value) → #306 (depends on retrieval panel) → #305 (largest methodological loss, cut last in SNR group) → #296 (full panel; cutting late is expensive).
2. **Second cut:** SHOULD items not yet in active development. Preferred order — #297 (XAI; demoable without it) → #309 (data-pipeline audit; defer to a follow-up paper if needed) → #335 (CI smoke; the rest of #302 still ships) → #331 (TFT; drop-with-footnote is cheap) → #334 (reporting honesty; can be condensed into a paragraph in the report) → #295 (retrieval panel; can keep the API surface but no UI) → #332 (trajectory baselines; panel still ships with a no-lift badge derived from #296 numbers) → #304 (dual-head; #322's regression flip remains canonical even without the historical comparison) → #201 (design polish; functional UI without it) → #333 (sealed holdout; the in-protocol headline still ships) → #330 (encoder split; the canonical encoder stays as the cross-bank one with an explicit caveat) → #327 (text-path A/B; ships as a documented limitation if cut) → #328 (multi-task null; reports as a passing footnote in §6) → #329 (retrieval supervision; the existing #294 encoder stays canonical).
3. **Third cut:** never. If we are about to cut into MUST — including any of the six methodology-hardening MUSTs (#322, #323, #324, #326, #339, #341) — the timeline has failed and the right move is to ask the advisor for a brief extension rather than ship an incomplete submission. The six methodology MUSTs are explicitly in the cut-never set because each addresses a structural defect that a reviewer can independently raise against the published numbers or the deployed surface.

An issue is considered cut when it has not entered active development by the corresponding deadline in §13. Once an issue is in flight, it finishes — partial-implementations create maintenance debt that costs more than the cut would have saved.

---

## 12. Report and defense logistics

The wiki + ADRs + per-head metric tables are the methodology source of truth. The submission report extracts from those; the defense talks against the same artefacts. These items are not engineering deliverables but they are submission-critical.

**Report draft.** Lives at `fed-pulse.wiki/_drafts/thesis_report.md` (kept out of the public sidebar so working revisions do not clutter the wiki history). Final PDF is generated via pandoc against the wiki's existing markdown structure plus the §6 / §16 metric tables. The report does not contain new prose that is not already in the wiki; it reorders + summarises.

**Pre-submission review window.** Two passes:

- **Internal pass** — ≥ 48 h before the 2026-06-05 anchor. The report draft + the deployed product URL are self-reviewed against the README contracts and the wiki's §16 acceptance bullets. Anything missing is either patched or explicitly flagged in the report's "limitations" section.
- **Advisor pass** — ≥ 24 h before 2026-06-05. The draft + the demo URL go to the advisor with a brief talking-points summary so the conversation is grounded.

**Demo warm-up procedure.** Free-tier PaaS deploys cold-start in 10–30 seconds; uncontrolled cold starts in front of an examiner are a unforced error. Before any live demo (including the defense itself):

1. Hit `/health` 5 minutes before the session to wake the container.
2. Hit `/analyze` 2 minutes before with a known statement to warm the embedding + retrieval caches.
3. Verify `/analyze/analogs` (if shipped) returns within 500 ms.
4. Keep a screenshot of a known-good `/analyze` response open in a tab as a fallback if the live demo glitches.

**Slide deck.** Source lives at `docs/defense-slides.md` (or a Quarto / Marp pipeline producing a PDF). Pulls every figure from `fed-pulse.wiki/assets/` so there are not two sources of truth between the report and the slides.

**Defense talking points.** Stored at `docs/defense-talking-points.md`. Recommended structure — one slide per shipped panel, one per methodological contribution that closed (cross-bank encoder, dual-head methodology, multi-target, any STRETCH lever that closed), one slide for honest limitations (SNR ceiling, class-1 collapse pattern, scope cuts).

---

## 13. Burn-down

Live status against the roadmap. Updated by whichever session is closing work. Anyone reading this should see exactly what is in flight without checking the issue tracker. The table is markdown so updates are diff-friendly.

| Issue | Tier | Wave | Status | Notes |
|---|---|---|---|---|
| #291 | MUST | 1 | merged (#312, squash `5ecfaf6`) | rates panel + 3 forward bps targets + 12 pre-meeting columns + regression metric panel; double-shift production bug surfaced in review and fixed before merge |
| #292 | MUST | 2 | merged (#317, squash `d9768f4`) — (rates heads on shared encoder, regression-primary; aux 3-class easing/neutral/tightening surface per head; per-fold bps standardiser + tertile edges persisted; conformal schema extended with `rates_residual_quantiles` + `rates_softmax_quantiles`; per-trial `rates_metrics` block carries MAE-bps / dir-acc / R² with block-bootstrap CIs; `--rates-heads`, `--rates-head-mode`, `--rates-alpha` CLI flags; `scripts/run_rates_heads_sweep.py` runs the official 5-seed × 4-fold protocol; bundled with #293; review pass corrected `rates_alpha` discarded in regression mode, averaged per-head losses so vol-regime CE is not dwarfed, wired per-head APS calibration into `rates_softmax_quantiles`, extended `_coerce_model_config` + `_metrics_from_payload` to forward rates fields, skipped rates conformal calibration when val partition falls back to train, persisted per-fold `rates_quantile_edges` into the fold manifest, fail-fast on `rates_heads` + `output_mode='regression'`, tightened `_unpack_batch` dtype-sniff with value-range guard, added `make rates-heads-sweep` target) | — |
| #293 | MUST | 2 | merged (#317, squash `d9768f4`) — (`/analyze/market` endpoint + `MarketReactionPanel` + `RatesReactionCard` Pydantic schemas; React `MarketReactionPanel` component renders one card per rates head plus the dual-head vol-regime card; wired into `pages/index.tsx`; bundled with #292; review pass made `directional_bucket` / `bucket_probabilities` nullable so a missing aux classifier renders an explicit "unavailable" badge, ungated rates cards on `output_mode='regression'` with active rates heads, added cold-start guard on `/analyze/market`, parallelised `/analyze` + `/analyze/market` fetches with a monotonic seq guard, refetched market panel under sentence-strike counterfactuals) | — |
| #302 | MUST | 5 | merged (#320, squash `28dea54`) | bundled five-stage deployability lane — hf:// resolver on the registry, training-package + embedding-cache HF Hub loaders, `Dockerfile.prod` + `compose.prod.yml` + Caddy reverse proxy, GH Actions `deploy.yml` + `promote.yml`, `make reproduce-all`, and docs (`docs/deploy.md`, `docs/reproduce.md`). Five-angle review hardening before merge: non-root container user via `s6-setuidgid`, hash-pinned `backend/requirements.lock`, sha-verified s6-overlay download, `NEXT_PUBLIC_API_URL` baked at build time, named `hf-cache` volume, pinned action shas, `wait-for-ci` gate on `deploy.yml`, rollback smoke retry with distinct exit code, `parse_hf_uri` path-traversal hardening, `ensure_local` typed `EmbeddingCacheUnavailable` errors wired into the production loader, idempotent push_artefacts with `ignore_patterns` + sha pin verification, `--force-with-lease` on `promote.yml`, manual `hf-push.yml` workflow for write-token isolation, Caddyfile CSP + trusted_proxies, docs/deploy.md DNS-first ordering. One-time operator follow-up: trigger the `hf-push` GH Actions workflow (`--dry-run` first to inspect, then `--all`) to push canonical artefacts and pin the resulting commit shas in `backend/app/models/registry.yaml` under the `artefacts:` block. |
| #298 | MUST | 5 | merged (#377) | `scripts/figures/build_thesis_figures.py` (pure-PIL) renders four figures under `assets/figures/` with paired `.caption.txt` carrying SHA + TP id + source path; `scripts/demo_end_to_end.py` drives the live front-end via Playwright at 1440×900 to `assets/demo/`; `docs/demo.md` documents the reproduction. §6.10 / §6.15 / §6.18 cite the new figures. Screenshot capture itself runs once before submission with the stack up. Closes the §16 roadmap. |
| #294 | SHOULD | 3 | merged (#313, squash `6716381`) | retrieval encoder fine-tune (sentence-transformer MNRL on FOMC same-meeting pairs, base `finbert_fed_adjacent_xbank_dapt`) + on-disk analog index + new `/analyze/analogs` endpoint serving top-k past statements with stance + a coarse `subsequent_vol_regime` bucket (raw target value withheld so the API output is not a label leak). Review pass added the walk-forward `--train-end` / `--fold-id` cut at training time, an `as_of_date` strict-backward filter at query time, atomic bundle writes, self-match suppression, and a sanitised 503 path before merge. |
| #295 | SHOULD | 3 | merged (#321, squash `0fe66ef`) | HistoricalAnalogPanel renders top-3 hits from /analyze/analogs with date, similarity %, axis stance badge, excerpt, and a calm/normal/high mini-chart for the coarse post-event bucket; long excerpts (>=280 char) collapse with an expand toggle; three empty states (loading skeletons, retrieval index absent, no analogs above the 0.40 similarity floor); panel fetched alongside /analyze + /analyze/market via Promise.allSettled with a monotonic seq guard mirroring the market panel; runCounterfactual deliberately does NOT refetch analogs on a sentence strike (AnalogsRequest has no mask_sentence_indices, the panel is contextual not attributional); review pass added a composite React key (event_date, similarity, idx) so per-card expand state stays distinct when the index returns two same-date rows |
| #304 | SHOULD | 2 | merged (#314, squash `e88dbfa`) | dual-head wired; `--head-mode={classification,regression,dual}` + `--regression-alpha`; bundled with #309; review findings addressed before merge (per-fold log_rv standardisation on train slice with downstream `log_rv_scaler` invertibility, row-alignment + finite-guard on the partition target, multi-task loss preserved under `head_mode='regression'`, regression head reachable via standard `forward()`, head-mode-specific early-stop signal, dual + alpha=0 byte-identical to classification, legacy 80/20 path supports dual head) |
| #297 | SHOULD | 5 | merged (#384) | Integrated-gradients attribution across panels, opt-in via `include_xai`. Per-panel feature-family bars + "Explanation unavailable" badge on inactive panels. `n_steps=20` default, env override + hard cap 64. ADR 0026. Trajectory dispatch followed up in #385 (PR #387). |
| #201 | SHOULD | 5 | in progress | pre-existing umbrella, ongoing UI polish |
| #309 | SHOULD | 2 | merged (#314, squash `e88dbfa`) | derived-text-features toggle wired; `--use-derived-text-features` + `--no-derived-text-features`; bundled with #304; review findings addressed before merge (toggle now zeros all derived-text slices `[0]`, `[10:25]`, `[25:29]`, `[29:35]`, `[45:80]` before the scaler fit so post-scaling values stay literal 0; replacement-arm sentinel path corrected to `data/external/fred/rates_panel.parquet`; runner iterates fold ids correctly; pre-meeting wiring deferred via `--replacement-arm-status` flag, follow-up tracked in #315; Makefile targets `dual-head-comparison` / `derived-features-ablation` added) |
| #296 | STRETCH | 4 | merged (#316, squash `22ddc82`) | trajectory model (LSTM + Transformer) + /analyze/trajectory + TrajectoryPanel; bundle under `data/artifacts/trajectory/<run>/`; APS conformal calibration on the next-meeting softmax; consumes cross-bank DAPT encoder + #291 pre-meeting market features. Review pass tightened walk-forward semantics (PCA on train slice only, standardise after train/cal/holdout split, persist_bundle filters to event_date < train_end, runtime as_of_date filter strict <), persisted market columns to embedding_index.parquet, fixed Transformer all-pad NaN, added LSTM/Transformer parameter-count logging for the architecture comparison, and added the real-encoder end-to-end test the synthetic-state bypass had hidden |
| #305 | STRETCH | 2 | merged (#391) | Surprise-decomposition rates target: `--rates-target-mode={raw,fomc_attributable}` opts into a Kuttner-style 1-D projection of the observed 5d move onto `sign(mp_surprise_level)` (post-#350 strict-prior). Pause meetings (`<1 bp surprise`) mark target missing. Default `raw` byte-identical to pre-#305. ADR 0027 + §6.21. Canonical sweep is a Runpod follow-up. |
| #306 | STRETCH | 3 | merged (#396) | Retrieval-augmented input features: `--use-retrieval-analogs` adds a 5-dim contextual summary block (similarity max / mean / dispersion + above-floor count + stance-agreement fraction) over top-K=3 analogs from the #294 index, strict-backward filter `analog_event_date < event_date`. Analog's post-event move is excluded by design. Default OFF is byte-identical to pre-#306. ADR 0028 + §6.22. Canonical sweep is a Runpod follow-up. |
| #307 | STRETCH | 2 | merged (#398) | Macro-regime conditioning: `--use-regime-conditioning` adds three strict-prior indicators (policy-cycle phase from 12-month `ff_target_prior` direction, T-1 VIX tertile vs the supervised sequence's own prior-bar VIX series, sign of T-1 `tnx_close − irx_close`) plus a `2*sigmoid` gate (zero-init → output 1.0 at step 0) that modulates the legacy rich-feature slice position-wise. Default OFF byte-identical to pre-#307. ADR 0029 + §6.23. Follow-ups in #399 (gate gradient-flow test + bars-sort guard). Canonical sweep is a Runpod follow-up. |
| #215 | C2 | — | in progress | SEP dot-plot ingestion: `--use-sep` adds a 5-scalar block (current-year / next-year / longer-run median FFR projections + current-year central-tendency range + release flag) to every supervised event, forward-filling the most recent prior SEP on non-SEP meetings. Release flag distinguishes fresh-SEP meetings (`T (snapshot)`) from carry-forward rows (`T-Δ`). FRED median series with a CSV fixture fallback (`backend/app/data/sep_projections.py`); pure-Python composer in `backend/app/training/sep_features.py`. Recurrent core widens by 6 (5 scalars + 1 missing flag) when on; conditional emission past `RICH_FEATURE_SIZE` keeps the default OFF path byte-identical to pre-#215. ADR 0030 + §6.24. Canonical sweep is a Runpod follow-up. |
| #310 | STRETCH | 2 | not started | conditional on #309; closes won't-fix if #309 drops derived features |
| #322 | MUST | 2 | merged (#349, squash `7e41c8e`) | regression-canonical objective shipped; `head_mode` default flipped to `regression`; new `regime_bucketing` UI-side helpers + soft-demote at `_combine_dual_head_loss` and the `output_mode != classification` branch; `/analyze` regime card carries `log_rv_point` + band + `bucket_source`; `canonical-comparison` Make target wraps the 5-seed × 4-fold sweep; ADR 0015 + §6.10 row 10 deprecation + §6.15 three-way table scaffold + R-18 reframe in place. Follow-up commit (`04c0123`) fixed pre-existing `_coerce_model_config` field-dropping bug that was silently masking checkpoint state. Sweep numbers + §6.15 cell population pending on the canonical training package; dual head adopted as canonical post-sweep |
| #323 | MUST | 5 | merged (#355) | honest headline reporting (FOMC-only + per-class + fold-4 + aggregation + macro-release); four-variant reporting helpers + `docs/benchmark-policy.md §Aggregation Rule` + §6.7 placeholder table |
| #324 | MUST | 1 | merged (#351) | per-feature provenance audit shipped (`docs/feature-provenance-audit.md` + benchmark-policy §Per-Feature Provenance + `tests/regression/test_feature_provenance_as_of.py`); audit found `mp_surprise_level` / `mp_surprise_path_factor` / `fed_info_factor` use a `[T-1, T+1]` window → follow-up tracked as #350 |
| #326 | MUST | 5 | merged (#352) | class-conditional conformal coverage + set-size distribution shipped on `ConformalManifest`; class-conditional gap flag + regression-band variant for canonical-dual; NaN→null round-trip fix landed before merge; §6.12 wiki diagnostic subsection added |
| #327 | SHOULD | 2 | merged (#357) | text-path A/B (per-bar features + flat MLP) + adapter warm-start + `scripts/run_text_path_ab.py` runner + ADR 0017; rebased onto dev to resolve `factory.py` import conflict before merge. **Follow-up bug**: A/B sweep crashes on `text_channel='per_bar'` in `backend/app/models/lstm.py:146` — the legacy class kept for back-compat per ADR 0016 didn't pick up the per_bar enum extension. Sweep numbers + §6.15 cell population pending the small lstm.py fix |
| #329 | SHOULD | 3 | merged (#363) | retrieval supervision rebuild — `--pair-policy {same_meeting, shared_axis}` flag on `train.py`; shared-axis pair builder for stance/factor/topic; `compute_recall_at_k` helper; hand-labelled eval set (10 starter probes) under `tests/fixtures/retrieval_recall_at_k.jsonl`; ADR 0021 + promotion contract (only flip `role: retrieval` if recall@k beats baseline at k=1, k=3, AND k=5) |
| #330 | SHOULD | 2 | merged (#358) | canonical encoder split: `role: classifier` (FinBERT-FedAdjacent FOMC-only) + `role: retrieval` (cross-bank DAPT); `registry.yaml` + `resolve_by_role` + ADR 0019 |
| #331 | SHOULD | 2 | merged (#359) | TFT dropped from canonical architecture sweep with `architecture-mismatch` footnote in §6.7; ADR 0020 documents exclusion; `backend/app/models/tft.py` kept for back-compat |
| #332 | SHOULD | 4 | merged (#365) | trajectory baselines (previous_stance / rolling_majority(N=3) / small-LSTM ≤5k params) + parameter-count cap (75_000 default; admits 2×32 transformer at 768-d DAPT embedding, blocks 4×64 ~250k) + `lift_vs_baseline` / `delta_dir_acc` / `baseline_used` on `TrajectoryResponse`; ADR 0022 |
| #333 | SHOULD | 1 | merged (#362) | reserved post-cutoff holdout — sealed-once eval contract; `data/external/sealed_holdout/fomc_2025.jsonl` (5 stub entries — real scrape is a follow-up), AUDIT_TOKEN with seal_status flip on first read, `app.data.sealed_holdout_loader.load_sealed_holdout` raises on second read, `docs/benchmark-policy.md §Sealed Holdout`, R-14 narrowed |
| #328 | SHOULD | 5 | merged (#356) | multi-task null lead + factor-axis disposition: gate factor head on coverage threshold so 0%-coverage checkpoint emits `factor=None`; ADR 0018 + §6.13 null framing |
| #334 | SHOULD | 5 | merged (#371) | per-family ablation runner (`scripts/run_per_family_ablation.py` + Make target); §0 substitution-finding lead + §6.19 table scaffold pending the canonical sweep; §16 softened off the "Fed-watcher product" framing. Re-run post-#350. |
| #335 | SHOULD | 5 | merged (#364) | reproducibility numerical-contract CI smoke — `.github/workflows/reproduce-smoke.yml` on push-to-dev + `workflow_dispatch`; `make reproduce-smoke` + `scripts/run_reproducibility_smoke.py` + `scripts/assert_reproducibility_smoke.py`; pinned reference `0.419 ± 0.005` in `tests/regression/reproducibility_reference.json` |
| #336 | STRETCH | 5 | merged (#353) | ForecasterModel split into `ForecasterResearchModel` + `ForecasterServingModel` + shared `ForecasterBase.prepare_recurrent_input` helper; promotion utility `scripts/promote_checkpoint.py`; dead-code sweep on `forecast_mode` enum; ADR 0016 |
| #337 | STRETCH | 5 | merged (#360) | per-fold quantile framing rewrite + LLM-features cache SHA-pin in `registry.yaml::llm_features` + `docs/data-and-training-contracts.md` LLM-cache-immutability rule + §6.6 caveat |
| #350 | MUST | 1 | merged (#372) | mp_surprise leak follow-up from #324 audit. Strict-prior rewrite of `mp_surprise_level` / `mp_surprise_path_factor` / `fed_info_factor`; Alpha Vantage ±30 min route rejected at runtime. ADR 0024, audit-doc update, regression test. §6.10 row `10b'` re-baseline (`canonical_comparison_post_350.json`) deferred to a follow-up commit once the canonical sweep runs. |
| #338 | STRETCH | 5 | merged (#376) | UI alignment with regression-canonical headline. `RegimeHeadline` leads with `log(RV)` regression band + bucket chip when the dual-head checkpoint mounts one; per-class softmax + APS demoted to a foldable block; inline fold-4 with/without callout (F1 0.419 ± 0.070 vs 0.414 ± 0.079; RMSE 1.004 vs 1.043) hard-coded from `dual_head_comparison_canonical.json`. Shared `EvidenceLink` chip on every panel pinning §6 sections; trajectory + factor demoted with null-result badges per #332 / #328 framing. Classifier-only checkpoints keep the softmax fallback. Review pass before merge fixed a hyphenated wiki slug that 404'd every chip and a 0.071→0.070 off-by-one on the fold-4 std. Depends on #322, #326, #328, #332. |
| #339 | MUST | 5 | merged (#366) | encoder usage + train/inference parity audit — `_resolve_inference_text_embedding` wires text_embedding + text_embedding_missing on `/analyze`, `_resolve_inference_credibility` calls live vtasca + FRED loader (zero-fallback only on None / loader exception), legacy `backend/app/services/sentiment.py` deleted + 3 callers re-routed to `app.services.text_encoder`, `fomc-roberta-any-exp` deny-listed (HF 404 under authenticated token; treated as inheriting gtfintechlab TDW provenance per R-13), R-13 extended in wiki, 1756 passed / 5 skipped on full unit+integration suite |
| #341 | MUST | 5 | merged (#373) | train/inference contract enforcement: forward-parity property test, structured error surfacing on `_safe_regime_classification` + `build_market_reaction_panel` (three states + counter + WARNING log + `/health` readout), per-checkpoint `inference_contract.json` sidecar with hard refusal on signature mismatch (soft `sidecar_absent` for legacy artefacts), kwarg-superset test, `registry.yaml::inference_features:` block. ADR 0023. Review pass before merge stripped raw exception detail from /analyze client payloads and closed the bare-`None` gap in the market panel. Follow-up #374 to thread `encoder_alias` + `inference_features` from the trainer so the registry cross-check arms. Depends on #336, #339. |
| #342 | SHOULD | 5 | merged (#375) | inference observability: cold-start re-invokes `_get_model` so a sidecar mismatch raises at boot; `/settings/checkpoints` carries `required_kwargs` + `supplied_at_inference` + `inference_contract_status` per row with red / legacy / outline badges on the settings page; one structured INFO line per /analyze request. ADR 0025. Review pass before merge: introspection-failure degrade falls back to `SERVING_FORWARD_KWARGS` instead of zeroing `supplied_at_inference`. Depends on #341, #336. |
| #72 | STRETCH | 5 | in progress | External-corpus adapter (first of four): Op-Fed (Keith et al. 2025) wrapped as a file-backed `BaseSourceScraper` under source_type `fomc_meeting_transcript`, provenance `peer_reviewed`. The other three packages stay deferred: Lucca-Trebbi and Swanson abandoned upstream (no per-meeting data series in the published replication packages), Hansen-McMahon blocked on dead URLs / login walls, GSS already in the registry on the continuous factor axis (no near-term consumer for a `BaseSourceScraper` wrapper). Follow-up issues filed for the three deferred adapters. Pairs with #83. ADR 0032. |
| #83 | STRETCH | 5 | in progress | Cross-source transfer matrix at `backend/app/evaluation/cross_source_transfer.py`. Inference-only harness — buckets the training package's `registry_normalized.jsonl` by `source_type` and scores the held checkpoint per stratum (FOMC statements / minutes / meeting transcripts / press conferences, chair / governor speeches, congressional testimony, Beige Book, regional research, NY Fed Liberty Street). Drops sample_weight=0 rows so cross-bank stays disjoint. CSV emits per-source `support` + per-label counts so under-populated cells stay visible. `make cross-source-transfer TRAINING_PACKAGE_ID=<id> ENCODER_CHECKPOINTS=alias=path` runs end-to-end. CI smoke uses an injected `predict_fn`, < 60 s on CPU. Canonical sweep against the classifier-role encoder per ADR 0019 is a Runpod follow-up; §6.25 placeholder populates when the artefact lands. Pairs with #72. ADR 0032. |
| #213 | STRETCH | 5 | in progress | B2 end-to-end fine-tune harness on vol-regime classification. Standalone module at `backend/app/data/finetune_pilot_b2.py` runs `AutoModelForSequenceClassification.from_pretrained(encoder_alias, num_labels=3)` against the per-fold tertile labels fitted on the train slice only; default encoder via `resolve_by_role("classifier")` per ADR 0019 (fallback `finbert_fed_adjacent`). `make finetune-pilot-b2 TRAINING_PACKAGE_ID=<id>` wires the 5-seed × 4-fold sweep at AdamW `lr=2e-5`, `wd=0.01`, batch 16, 5 epochs; output JSON at `backend/artifacts/experiments/finetune_pilot_b2.json` mirrors the canonical-comparison schema so the §6.6 row drops in without bespoke aggregation. CI smoke is 1-epoch synthetic-fixture, < 60s on CPU. Headline sweep is a Runpod follow-up; the harness does NOT touch the LSTM-on-frozen-embeddings path. ADR 0031. |
| #273 | absorbed | — | in progress | MultiTaskLoss training-loop wire-up + per-axis class-weight persistence. PR #282 landed the DataLoader plumbing + `MultiTaskLoss` swap in `train_model` (per-fold class weights fitted on the train slice for stance / certainty / topic; mask-aware so 0%-coverage axes contribute zero gradient). This pass adds per-axis class weights + lambdas onto the checkpoint payload via `TrainingRunSummary.multi_task_class_weights` so resume reads back the same loss config; new tests cover no-leak (weights derived from train rows only) + checkpoint round-trip. CLI flag `--multi-task-loss` is opt-in (default off → stance F1 byte-identical to pre-#273). Verification gate per the issue body — Transformer / seed 97 / 4 folds with `--multi-task-loss on` stays within ±0.005 of the Path B 0.5225 baseline — is a Runpod follow-up. Per-axis macro-F1 + bootstrap CIs scaffolded as placeholders in §6.8 appendix. |
| #33 | absorbed | — | in progress | PhraseBank as a supervised auxiliary task on the B2 encoder fine-tune (Path B; Path A — DAPT substrate — rejected as noise-level vs the 909k BIS NSP pool). PhraseBank loader at `backend/app/data/phrasebank.py` reads `takala/financial_phrasebank` (defaults to `sentences_allagree`, 2 264 rows, 100% annotator agreement; opt-in `sentences_50agree` for the full 4 840-row pool) into 3-class rows (negative / neutral / positive); on-disk parquet cache under `data/external/phrasebank/`. B2 harness gains `--enable-phrasebank-aux` + `--phrasebank-aux-lambda` (default 0.3, matching the LSTM-stage `MultiTaskLoss` per-axis defaults from #273); when on, a fresh `nn.Linear(hidden_size, 3)` head reads the encoder's pooled output, a second DataLoader cycles PhraseBank batches one-for-one with FOMC batches, combined loss `main_ce + lambda * aux_ce` flows back through the shared encoder body. Default off → harness reproduces pre-#33 B2 byte-identically (unit test locks the contract). `make finetune-pilot-b2-phrasebank TRAINING_PACKAGE_ID=<id>` wires the headline sweep. CI smoke at `tests/unit/test_finetune_pilot_b2_phrasebank.py` covers default-off identity + aux-on loss flow + aux-head gradient flow + JSONL-fixture sweep round-trip (4 tests, all < 60 s on CPU); PhraseBank loader has its own contract suite at `tests/unit/test_phrasebank_loader.py` (10 tests). Headline 5-seed × 4-fold sweep against `finbert_fed_adjacent` is a Runpod follow-up — expected lift band per ADR 0033 is +0.01 to +0.02 macro-F1, label-space mismatch caveat documented in the ADR. §6.x PhraseBank-augmented row alongside the existing B2 cell populates when the artefact lands. ADR 0033. |

**Parallel session state** (cross-bank pretraining + DAPT — separate from the §5 roadmap children):

| Workstream | Status |
|---|---|
| Cross-bank Phase 1 (supervised aux fine-tune) | null result on 5-seed × 4-fold sweep; both arms below baseline CI |
| Cross-bank Phase 2 (DAPT, ~12 GPU-hr) | queued, not started |
| `class_weight_power` knob (null-result probe) | code merged via PR #308; default `1.0` (byte-identical to legacy) |
| Bundle A.2 PRs to `dev` | 8 merged, all CI green |

**Schedule guardrails.**

The MUST tier now carries eleven issues — the original five product-completeness MUSTs (#291, #292, #293, #302, #298) plus the six methodology-hardening MUSTs (#322, #323, #324, #326, #339, #341) added by the 2026-05-26 batch. The two cohorts are gated separately so the original guardrail thresholds stay meaningful.

*Product-completeness MUST cohort (original five):*
- If by **EOD 2026-05-28** fewer than three of the original-five MUST items are merged to `dev`, escalate to the advisor for either a brief extension or a scope-cut decision.
- If by **EOD 2026-05-31** fewer than four of the original-five MUST items are merged, all STRETCH work pauses and resources shift to closing MUST.
- If by **EOD 2026-06-02** any original-five MUST item remains unmerged, the submission target shifts to MUST-only acceptance and the SHOULD / STRETCH content is explicitly framed in the report as future work.

*Methodology-hardening MUST cohort (#322, #323, #324, #326, #339, #341):*
- If by **EOD 2026-05-31** fewer than three of the methodology MUSTs are merged, the report acknowledges the unaddressed defects explicitly in the limitations section rather than burying them.
- The methodology MUSTs are cut-never per §11 — under no schedule pressure does the submission ship without addressing them. Slipping into 2026-06-05 with any methodology MUST unmerged triggers an advisor extension request rather than a scope cut.

These guardrails are conservative on purpose. Hitting them early is much cheaper than discovering on 2026-06-04 that the timeline failed. The current "not started" status on all six methodology MUSTs is a known state of the 2026-05-26 batch and is expected to move quickly: each is structurally smaller than the original-five MUSTs (none requires new GPU sweeps; most are doc + test + code-wiring changes).

---

## 14. Critical path and earliest finish (full STRETCH plan)

This section computes the earliest possible finish for the complete roadmap (every MUST + SHOULD + STRETCH issue) under perfect parallelism — every chain of dependencies that can run concurrently does. The single-number answer is **23 working days**, gated by one chain through six issues. The section exists so a reviewer can see at a glance which issues are on the critical path and which carry significant slack; it is not a schedule commitment, and §13's anchor date + guardrails remain the binding constraints.

### Headline

| Metric | Value |
|---|---|
| Earliest finish (perfect parallelism, ∞ workers) | **23 working days** |
| Critical-path length | 6 issues |
| Total person-effort (linear single-developer) | 81 person-days (~16 working weeks) |
| Realistic single-developer with 2-3 parallel chains | 40-50 working days (~8-10 weeks) |

The 23-day lower bound is achievable only when work streams genuinely execute in parallel (multi-developer execution, or a tight dispatch-driven multi-agent loop). Single-developer linear execution lands at the 81-day upper bound. Reality lies between.

### Critical path

`#322 → #327 → #339 → #341 → #342 → #298` — 4 + 4 + 4 + 5 + 3 + 3 = **23 working days**.

| Edge | Why it gates |
|---|---|
| `#322 → #327` | text-path A/B cannot run until the canonical training objective is regression — otherwise the A/B is against a deprecated target |
| `#327 → #339` | the encoder + parity audit cannot validate the forecaster's `text_embedding` wiring until `#327` decides whether the text path stays sequence-wrapped or flattens to an MLP (the wiring shape changes) |
| `#339 → #341` | the contract enforcement hardens the surface fixes `#339` ships; without the surface fixes, the `inference_contract.json` sidecar has nothing meaningful to declare |
| `#341 → #342` | observability surfaces consume the `inference_contract.json` sidecar that `#341` introduces |
| `#342 → #298` | the demo cannot render the regime card with operator-visible status until both `#341` (sidecar) and `#342` (settings UI surfaces it) are live |

### Flow diagram

```mermaid
flowchart LR
    classDef done fill:#dcfce7,stroke:#16a34a,color:#111
    classDef crit fill:#fee2e2,stroke:#dc2626,color:#111,stroke-width:3px
    classDef near fill:#fed7aa,stroke:#ea580c,color:#111
    classDef slack fill:#fef3c7,stroke:#ca8a04,color:#111

    M304([#304 ✓ merged]):::done
    M336start([start]):::done

    C322["#322 regression-canonical<br/>4d · EF=4"]:::crit
    C327["#327 text-path A/B<br/>4d · EF=8"]:::crit
    C339["#339 encoder + parity audit<br/>4d · EF=12"]:::crit
    C341["#341 contract enforcement<br/>5d · EF=17"]:::crit
    C342["#342 inference observability<br/>3d · EF=20"]:::crit
    C298["#298 demo + figures<br/>3d · EF=23"]:::crit

    N330["#330 encoder split<br/>2d · EF=6 · slack=2"]:::near
    N336["#336 ForecasterModel split<br/>5d · EF=5 · slack=7"]:::near

    P323["#323 honest headline<br/>2d · slack=15"]:::slack
    P326["#326 class-cond conformal<br/>2d · slack=15"]:::slack
    P333["#333 reserved holdout<br/>3d · slack=14"]:::slack
    P338["#338 UI alignment<br/>3d · slack=14"]:::slack
    P332["#332 trajectory baselines<br/>3d · slack=18"]:::slack
    P328["#328 multi-task null<br/>2d · slack=19"]:::slack
    P324["#324 provenance audit<br/>3d (+2 if leak) · slack=17"]:::slack
    P334["#334 reporting honesty<br/>5d · slack=15"]:::slack

    M304 ==> C322
    C322 ==> C327
    C327 ==> C339
    C339 ==> C341
    C341 ==> C342
    C342 ==> C298

    C322 --> N330
    N330 --> C339
    M336start --> N336
    N336 --> C341

    C322 --> P323 --> C298
    C322 --> P326 --> C298
    C322 --> P333 --> C298
    C322 --> P338
    P328 --> P338
    P332 --> P338
    P338 --> C298
    P324 --> C298
    P334 --> C298
```

### Near-critical chains (watch list)

- **`#336` (ForecasterModel split)** — 5d effort, latest acceptable finish day 12 (gates `#341`). Slack 7d. If `#336` does not start by day 7, it becomes critical.
- **`#330` (encoder split)** — 2d effort, must finish by day 8 (gates `#339`). Slack 2d. Tight.
- **`#324` (provenance audit)** — 3d standalone (+2 if leak found). Off the critical path, but if it surfaces a leak the re-baseline cascade (`#323` + canonical cell re-publish + `#326` re-runs) could re-route the critical path through `#324`. Hidden critical-path risk worth buffering against.

### Per-issue effort and slack

| # | Tier | Effort (d) | Earliest Start | Earliest Finish | Slack | On critical path |
|---|---|---:|---:|---:|---:|:---:|
| 322 | MUST | 4 | 0 | 4 | 0 | ✓ |
| 327 | SHOULD | 4 | 4 | 8 | 0 | ✓ |
| 339 | MUST | 4 | 8 | 12 | 0 | ✓ |
| 341 | MUST | 5 | 12 | 17 | 0 | ✓ |
| 342 | SHOULD | 3 | 17 | 20 | 0 | ✓ |
| 298 | MUST | 3 | 20 | 23 | 0 | ✓ |
| 336 | STRETCH | 5 | 0 | 5 | 7 | — |
| 330 | SHOULD | 2 | 4 | 6 | 2 | — |
| 323 | MUST | 2 | 4 | 6 | 14 | — |
| 326 | MUST | 2 | 4 | 6 | 14 | — |
| 333 | SHOULD | 3 | 4 | 7 | 13 | — |
| 338 | STRETCH | 3 | 4 | 7 | 13 | — |
| 324 | MUST | 3 | 0 | 3 | 17 | — |
| 328 | SHOULD | 2 | 0 | 2 | 18 | — |
| 332 | SHOULD | 3 | 0 | 3 | 17 | — |
| 334 | SHOULD | 5 | 0 | 5 | 15 | — |
| 335 | SHOULD | 2 | 0 | 2 | 18 | — |
| 337 | STRETCH | 1 | 0 | 1 | 19 | — |
| 297 | SHOULD | 3 | 0 | 3 | 17 | — |
| 305 | STRETCH | 4 | 0 | 4 | 16 | — |
| 306 | STRETCH | 4 | 0 | 4 | 16 | — |
| 307 | STRETCH | 3 | 0 | 3 | 17 | — |
| 310 | STRETCH | 2 | 0 | 2 | 18 | — |
| 329 | SHOULD | 4 | 0 | 4 | 16 | — |
| 331 | SHOULD | 5 / 1 | 0 | 5 / 1 | 15 / 19 | — |

### Implications for execution

- The 23-day projection assumes ≥4 chains running concurrently — the critical chain, the `#336` refactor, the merged-issue-driven STRETCH chains (`#305` – `#307`, `#329`, `#332`, `#334`), and the after-`#322` fan-out (`#323`, `#326`, `#330`, `#333`, `#338`).
- The critical-chain bottleneck is `#341` at 5 days, gated by both `#336` and `#339`. Compressing total duration means either reducing `#341`'s scope (defer the registry `inference_features:` declaration as a follow-up) or pre-staging `#336` and `#339` to land simultaneously.
- `#327` running fast is the single highest-leverage compression on the critical path — once `#322` lands on day 4, `#327` is the next critical edge and unblocks `#339` → `#341` → `#342`.
- `#298` always closes last at +3d from the latest parent; its 3-day duration is unavoidable closure overhead regardless of how the rest plays out.

### Assumptions

- Per-issue effort estimates are single-developer working days for focused execution. They include implementation, tests, ADR (where applicable), and PR-cycle latency. They exclude review iteration, GPU queue time, and context-switching overhead.
- **`#331` (TFT faithful or drop)** is shown with both branches: 5d (faithful sweep) or 1d (drop-with-footnote). It is off the critical path either way; the total person-effort drops from 81 to 77 days under the drop branch.
- **`#310` (derived feature improvements)** is conditional on `#309` keeping derived features. If `#309`'s ablation says drop them, `#310` closes won't-fix and total person-effort drops by another 2 days.
- **No re-baseline cost is assumed in the headline 23-day number.** If `#324` surfaces a leak or `#339`'s `sentiment_score` change re-routes the canonical cell, the cascade adds 2-3 days to the critical path. Conservative planning would buffer +5 days for re-baseline risk.

---

## 15. Pointers

- Umbrella tracking issue — [#299](https://github.com/yusufizzetmurat/fed-pulse/issues/299)
- Deployability tracking issue — [#302](https://github.com/yusufizzetmurat/fed-pulse/issues/302)
- Dual-head methodology issue — [#304](https://github.com/yusufizzetmurat/fed-pulse/issues/304)
- Methodology-hardening MUST batch — [#322](https://github.com/yusufizzetmurat/fed-pulse/issues/322), [#323](https://github.com/yusufizzetmurat/fed-pulse/issues/323), [#324](https://github.com/yusufizzetmurat/fed-pulse/issues/324), [#326](https://github.com/yusufizzetmurat/fed-pulse/issues/326), [#339](https://github.com/yusufizzetmurat/fed-pulse/issues/339), [#341](https://github.com/yusufizzetmurat/fed-pulse/issues/341)
- Methodology-hardening SHOULD batch — [#327](https://github.com/yusufizzetmurat/fed-pulse/issues/327)–[#335](https://github.com/yusufizzetmurat/fed-pulse/issues/335), [#342](https://github.com/yusufizzetmurat/fed-pulse/issues/342)
- Methodology-hardening STRETCH batch — [#336](https://github.com/yusufizzetmurat/fed-pulse/issues/336), [#337](https://github.com/yusufizzetmurat/fed-pulse/issues/337), [#338](https://github.com/yusufizzetmurat/fed-pulse/issues/338)
- Earlier phase plan — [Project Plan](05_Project_Plan)
- Deep-learning backlog this page consolidates — [DL Roadmap](06_Deep_Learning_Roadmap)
- Architecture and lifecycle — [System Architecture](03_System_Architecture), [ML Lifecycle](11_ML_Lifecycle)
- ADRs covering target convention and multi-task loss — ADR 0012, 0013, 0014 in [Architecture Decision Records](12_Architecture_Decision_Records)

---

## 17. Post-finalization industry-pattern additions (2026-05-28)

After the §16 critical chain closed and the Tier S/A methodology batch landed (#421, #422, #424, #431, #432, #434, #437, #438, #439, #440, #441, #442), we audited the pipeline against the standard hedge-fund FOMC analysis framework (quant algorithmic parsing + discretionary macro). The audit surfaced four structured-signal gaps and one UX gap. Each gets its own issue; all are pre-submission scope.

| # | Tier | Source | Scope | Cost | Why |
|---|---|---|---|---|---|
| [#443](https://github.com/yusufizzetmurat/fed-pulse/issues/443) | A | column 1 (quant) | Statement-delta (redline) feature block; FinBERT-Fed-Adjacent encoder over insertions / deletions / substitutions vs prior statement; three-config ablation (encoder-only / delta-only / combined). | ~300 LOC + 1 canonical retrain | Industry quants treat this as the *first* signal. Currently invisible to the pipeline; the document embedding dilutes single-word changes across 3-5k tokens. |
| [#444](https://github.com/yusufizzetmurat/fed-pulse/issues/444) | A | column 2 (discretionary) | Vote tally + dissent count + direction (`hawkish_dissent` / `dovish_dissent`) parsed from the FOMC press release; `is_unanimous` flag. | ~80 LOC parser + ablation | Dissent is structural disagreement; markets historically move on it. One of the four sections discretionary macro analysts read. |
| [#445](https://github.com/yusufizzetmurat/fed-pulse/issues/445) | A | column 1 (baseline) | Loughran-McDonald financial sentiment lexicon as an ablation arm against the FinBERT-Fed-Adjacent encoder. Lexicon loader at `backend/app/data/loughran_mcdonald.py` reads the SHA-pinned Master Dictionary CSV under `data/external/loughran_mcdonald/<sha>__master_dictionary.csv` (pin `lm_master_2024_q4`); the lexicon is public but never auto-downloaded at runtime (missing cache → `FileNotFoundError`; tests pin a 10-word fixture via `local_csv=`). Six per-document category percentages (`lm_positive_pct` / `lm_negative_pct` / `lm_uncertainty_pct` / `lm_litigious_pct` / `lm_constraining_pct` / `lm_modal_pct`; the `modal` count unions Strong_Modal + Weak_Modal so the vector stays at six dims). Per-family ablation runner gains `--arm {encoder, lm_lexicon}`: on `lm_lexicon` the loader runs with `text_encoder=None` + `encoder_lora=True` (harvest of `vectors[-1].raw_text` only — LoRA training is not activated), `compute_lm_feature_vector(text, lexicon)` runs on the target text, and the six L-M percentages are broadcast into `text_embedding_pooled` on every bar of every sequence; `ModelConfig.text_embedding_dim / text_adapter_dim` pin to 6 so the text-adapter sees the substituted block at the same slot the canonical FinBERT-Fed-Adjacent pooled vector occupies on the default arm. CI smoke at `tests/unit/test_loughran_mcdonald_loader.py` (loader contract, fixture round-trip, missing-cache failure, case-insensitive lookup, modal-column union) + `tests/unit/test_lm_features.py` (empty / all-positive / all-uncertainty / mixed / modal-union / punctuation-stripped / case-insensitive). Headline 5-seed × walk-forward × 11-cell × 40-epoch sweep against `finbert_fed_adjacent` is a Runpod follow-up; §6.19 head-to-head row populates when the L-M arm artefact lands. ADR 0036. |
| [#446](https://github.com/yusufizzetmurat/fed-pulse/issues/446) | B (UX) | column 2 (discretionary) | `PolicyActionCard` on `/analyze`: extracted target range, change direction, balance-sheet posture as a structured render. Mirrors the analyst-style dashboard. | ~250 LOC, no GPU | Zero metric gain. Completes the Bloomberg-terminal-style dashboard the §16 roadmap promised under #299. |
| [#214](https://github.com/yusufizzetmurat/fed-pulse/issues/214) | **A (re-tiered from C)** | column 3 (contextual) | FOMC press conference Q&A scraper + corpus + feature wiring + joint training. 2011-onwards only. | ~2-3 days code + 1 canonical retrain | The hedge-fund framework names this the highest-information-density Fed artefact. *"A hawkish written statement can be entirely undone by a dovish tone of voice in the Q&A."* Leaving it out is the realistic reviewer punch on the thesis. |

### Execution order

- Wave 1 (parallel, no GPU): #446 (policy-action card, frontend), #445 (L-M ablation runner, no events.parquet edits), and a bundled implementer for #443 + #444 (both touch `event_dataset_builder.py` + `FeatureVector.as_rich_list`; bundling avoids the conflict surface).
- Wave 2 (queue when GPU returns): #443 canonical retrain (with statement-delta feature on), #444 small ablation, #445 ablation sweep on existing fold protocol.
- Wave 3 (heavier): #214 press-conference Q&A scraper + corpus build + joint-training canonical sweep. Code-side can land independently; canonical retrain rides the GPU queue.

### Strategic framing

This section is the explicit reply to the question *"is the thesis claim 'methodologically-defensible quant pipeline' or 'model of FOMC market reaction'?"* — we land *both* by closing the structured-signal gaps (#443, #444, #214) so the model genuinely consumes the artefacts a hedge-fund analyst would, while keeping the methodology-rigor lever (#445 L-M ablation) so reviewers cannot punch on the baseline choice. The UX gap (#446) is the demo polish.

---

## 18. Current scope (2026-05-30)

§16 + §17 are closed as scope documents. The §16 critical chain merged in PRs #349–#377; the §17 industry-pattern additions merged in PRs #447–#450 / #468. The current backlog is the 31 issues that opened *during* and *after* those waves. They are not a continuation of §16's MUST/SHOULD/STRETCH cohorts; they are a re-prioritisation of what is left to ship before submission and what is honestly post-submission. The tier labels below mirror the Tier S/A/B/C tags carried in the open-issue bodies themselves.

The audit (`make audit-training-package`) against the current pinned TP `tp_v3_macro_aug_2026_05_25_fwd_strict` reports zero of the eight optional feature families populated on `events.parquet` — every sweep that relies on rates panel, GARCH residual, statement delta, vote tally, multi-horizon vol, per-asset vol, press-conference Q&A or SEP projections is currently producing the no-op cell rather than the methodology cell its CLI flag advertises. The rebuild path in `docs/training-package-rebuild.md` is the prerequisite for everything below.

### Infrastructure unblockers (cleared 2026-05-30)

| # | Title | Status |
|---|---|---|
| #463 | Registry classifier-role default is a placeholder | fixed: `role: classifier` re-pointed off `finbert_fomc_only` (unproduced FOMC-only DAPT) onto `finbert_fed_adjacent`; ADR 0019 addendum + integrity test in `test_model_registry.py` |
| #464 | Registry encoder local paths assume stale Runpod fs layout | fixed: `finbert_fed_adjacent`, `finbert_fed_adjacent_xbank`, `finbert_fed_adjacent_xbank_dapt` repointed from `/data/artifacts/...` filesystem paths to their pinned Hugging Face mirrors |

Both were Runpod fail-modes that hard-failed every classifier-role sweep at `from_pretrained` time on a fresh GPU pod. Local dev workflows are unaffected — `snapshot_download` caches idempotently after the first fill.

### Tier S — defense-grade methodology (reviewer can punch on these)

| # | Title | Scope | Depends on |
|---|---|---|---|
| #495 | Confounder ablation: year / meeting-type / document-length controls | Three controls fitted as residual covariates; substitution-finding row in §6.19 against the raw-encoder cell | rebuilt TP |
| #496 | Ordinal CM decomposition: adjacent vs non-adjacent errors on regime head | Per-fold confusion matrix split into ±1-bin vs ±2-bin error mass; defends or refutes the #304 dual-head ordinality claim | canonical sweep (#322 re-baseline) |
| #497 | Paired statistical test on the 25-cell config comparisons (L-M vs encoder) | Paired Wilcoxon over 25 (5-seed × 5-fold) cells per arm; converts the §6.19 head-to-head from "means with bootstrap CIs" to "p-value on the same folds" | #445 sweep artefact |

The three together address the reviewer attack on the methodology surface ("did the encoder learn structure or year-as-vol-regime memory?", "is dual-head a real fix or a hash on the bin edges?", "is the L-M vs encoder gap statistically robust?"). Each is a small standalone PR; #496 and #497 reuse the existing canonical-comparison runner.

### Tier A — high-signal additions already scoped

| # | Title | Scope | Depends on |
|---|---|---|---|
| #498 | Discretize-at-eval companion metric | Train the dual head's regression branch, evaluate its classification output by post-hoc bucketing at fixed quantile edges; companion row in §6.15 | canonical sweep (#322) |
| #499 | Horizon sensitivity profile sweep | Re-run the regime head at horizons 5d / 10d / 20d; §6 response-curve row replaces the single 10d cell | rebuilt TP (multi-horizon vol cols) |
| #470 | Ordinal cross-entropy on the regime head | Replace standard CE with an ordinal CE that penalises ±2 errors more than ±1; same fold protocol | canonical sweep |
| #471 | Multi-horizon auxiliary targets (5d + 20d) under multi-task | Add the 5d and 20d vol columns as auxiliary heads under the existing `MultiTaskLoss`; weight schedule documented | rebuilt TP |
| #472 | Absolute regime cutoffs as an alternative-target row | Replace per-fold quantile edges with literature-style absolute cutoffs (e.g. annualised vol < 10 / 10-20 / > 20); §6 alternative-target row | rebuilt TP |
| #477 | Temperature scaling + Platt calibration | Single-parameter T on val slice; standard reliability diagram + ECE in §6.12 alongside the conformal block | canonical sweep |
| #478 | VIX term structure + VRP features | Add three features (VIX9D − VIX, VIX − VIX3M, VRP) as macro-condition inputs to #307's gate | rebuilt TP + FRED build extension |
| #479 | Auxiliary intermediate tasks during encoder fine-tune | Add stance / certainty / topic auxiliary heads to the B2 fine-tune harness so the encoder body sees the multi-axis structure during fine-tune | #213 harness merged |
| #476 | Sequence length 20→60 trading days | `--prior-window` CLI flag is already merged (#494); the canonical re-train against the longer window is the open work | rebuilt TP |
| #506 | Linguistic block hygiene | LDA misc-bucket logging, lexicon jackknife, L-M baseline writeup, ALR/CLR on compositional probes; four small standalone items | none |

Tier A is where the productivity is once the TP rebuild lands. The trainer flags exist, the harnesses exist; what is missing is the data populating the columns those flags consume and the GPU time to run the sweeps.

### Tier B — UX honesty + secondary methodology

| # | Title | Scope |
|---|---|---|
| #474 | Horizon picker is misleading | The frontend horizon picker drives the legacy AR forecast only, not the regime head; either wire it into the regime head or gray it out with an explicit "not consumed by regime" badge |
| #475 | Asset picker is misleading | Same shape as #474 for the asset picker; per-asset target columns from #482 unlock the wiring, the picker just needs to route through the symbol-conditioned regime head |
| #502 | Class-imbalance-aware loss on regime head | Inverse-frequency CE or focal loss; pure perf lever, no scientific content. Prior probe (`class_weight_power`, PR #308) was null at `power=2.0` on the cross-bank DAPT arm — re-run on the rebuilt TP before declaring this dead |
| #310 | Derived feature improvements (softmax + sentiment swap + salience-weighted aggregation) | Conditional on #309 keeping derived features. #309's 3-arm ablation merged in #456 + #467; the §6 row pending the canonical sweep against the rebuilt TP. If the ablation says drop, #310 closes won't-fix |
| #315 | Wire #291 pre-meeting columns into FeatureVector for #309 replacement arm | Sentinel path is `data/external/fred/rates_panel.parquet`; the wiring just needs to flip the placeholder to the live column read in the replacement-arm path |
| #217 | Architecture ensemble (LSTM + TFT + TCN) | TFT decision (#331) already excludes TFT from the canonical sweep, so this collapses to LSTM + TCN ensemble. Engineering surface without proportional methodology lift; re-tiered down from §16's STRETCH |

### Tier C — hygiene / cleanup / explicit defer

| # | Title | Status |
|---|---|---|
| #425 | #33 Path B harness polish + reproducibility pinning | Cleanup items surfaced during #424 review; lands after the canonical PhraseBank-aux sweep numbers come in |
| #454 | Roll #410 sticky-cache pattern into trajectory + multi_axis_classifier singletons | Repeat the cache antipattern fix in two more singletons |
| #486 | Per-asset target columns follow-ups | Cache filename convention + refresh CLI + orchestrator test coverage; surfaced during #482 review |
| #99 | Pydantic strict-mode extension to response models | Audit numpy float casts; deployability hygiene |
| #485 | Source adapter `--ingest` CLIs | 6 of 8 shipped via #487–#489 (op-fed, beige-book, press-conferences, speeches, testimonies, regional-research); remaining: GSS `--ingest`, Swanson `--ingest` materialisation into events.parquet |
| #81 | v2 embedding bake-off (nomic / BGE / Qwen / FinBERT-FedAdjacent / voyage) | Cross-bank work already covered the most important encoder comparison; this is post-submission backlog |
| #209 | Sequence length 60 (deferred) | Supersede with #476; close #209 with a pointer |
| #331 | TFT faithful-or-drop | Resolved by ADR 0020 + PR #359 (TFT dropped from canonical sweep with footnote); the open issue is a hangover, close it |
| #299 | Finalization roadmap umbrella | Closes when this §18 section + §13 burn-down match all-merged |

### In-flight on Runpod (code-complete; pending GPU)

| # | What is missing | Notes |
|---|---|---|
| #72 / #83 | Cross-source transfer matrix canonical sweep against the classifier-role encoder | §6.25 placeholder; harness `backend/app/evaluation/cross_source_transfer.py` runs end-to-end with a `predict_fn` |
| #213 | B2 fine-tune headline sweep (5-seed × 4-fold) | `make finetune-pilot-b2`; output JSON mirrors canonical-comparison schema |
| #33 | PhraseBank-aux headline sweep | `make finetune-pilot-b2-phrasebank`; expected lift band per ADR 0033 is +0.01–0.02 macro-F1 |
| #273 | MultiTaskLoss verification gate (±0.005 of the Path B 0.5225 baseline) | Transformer / seed 97 / 4 folds with `--multi-task-loss on` |
| #305 / #306 / #307 / #309 | Canonical sweep rows that populate §6.21 / §6.22 / §6.23 / §6.16 | Each code merged; §6 cells stay as placeholders until the rebuilt-TP sweep lands |
| #322 / #334 / #350 | Headline canonical-comparison re-baseline against the rebuilt TP | Post-#350 mp_surprise strict-prior changes the §6.6 row 10b' value |
| #327 | Text-path A/B sweep numbers + §6.15 cell | Follow-up bug: A/B sweep crashes on `text_channel='per_bar'` in `lstm.py:146` — small lstm.py fix unblocks |
| #443 / #444 / #445 / #214 | Industry-pattern arms — §6.19 head-to-head against the canonical encoder | Each ablation runner exists; needs rebuilt TP + GPU |

### Execution sequencing

1. **Data substrate first.** The rebuild path in `docs/training-package-rebuild.md` populates the eight optional feature families that every Tier S / A sweep consumes. Without this, the sweeps publish the no-op cell rather than the methodology cell.
2. **Push rebuilt TP to HF and pin the SHA in `registry.yaml::artefacts.training_package`.** Without the pin, the canonical-comparison runner pulls the old TP that the audit just demonstrated is degraded.
3. **Run the in-flight Runpod block above.** Each of those sweeps is code-complete; they fill the §6.x placeholder cells that the report cites.
4. **Tier S in parallel.** #495 / #496 / #497 each piggyback on the in-flight sweep artefacts; the diagnostic surface lands without new training runs.
5. **Tier A as GPU time allows.** Most of Tier A is one-arm sweeps against the canonical fold protocol, ≤2 GPU-hours each on RTX 4080.
6. **Tier B / C as polish.** Close hangover issues (#209 / #331 / #299), wire the UX honesty fixes (#474 / #475), publish the linguistic hygiene block (#506).

### Pointers

- Audit script: `scripts/audit_training_package_coverage.py` (`make audit-training-package`)
- Pre-sweep column gate: `scripts/run_pre_sweep_column_audit.py` (`make pre-sweep-column-audit`)
- Rebuild recipe: `docs/training-package-rebuild.md`
- Sealed-holdout protocol: `docs/sealed_holdout_protocol.md` (`data/external/sealed_holdout/fomc_2025.jsonl` sha-pinned per #504)
- Registry fix ADR addendum: `docs/adr/0019-canonical-encoder-split-classifier-retrieval.md` (Addendum 2026-05-30)
