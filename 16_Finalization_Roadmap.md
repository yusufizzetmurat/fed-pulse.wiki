# Finalization Roadmap

Anchor date: 2026-06-05 (final submission). Today when this page is current: 2026-05-25. All dates are UTC.

This page is the master document for everything that needs to ship between today and submission. It supersedes the open scope listed in `05_Project_Plan.md` §3 onward; that page stays as historical context for the earlier phases.

The premise of the roadmap: the 10-day vol-regime classifier is locked at macro-F1 = 0.4538 [0.434, 0.469] under the strict-forward target convention (see §6.7 row 10) and is sitting close to the documented SNR ceiling on that target. Pushing further on the same target hits diminishing returns. The remaining runway is better spent expanding the dashboard surface so the submission deliverable is a multi-head, multi-panel Fed-watcher product backed by one shared encoder, rather than a single classifier whose ceiling we keep poking.

---

## 1. North star

Build a shared FOMC-text encoder via cross-central-bank pretraining and apply it to multiple downstream tasks — statement decomposition, market reaction forecasting (regime + rates), historical analog retrieval, and policy-trajectory sequence modelling — comparing LSTM and Transformer architectures, evaluating each under walk-forward + conformal calibration, and surfaced as panels in a unified dashboard that is deployable on any machine via a container + an HF token.

This is one sentence and it has to do a lot of work. Every issue below maps to a clause in it. The "deployable on any machine" clause is non-negotiable: a research repo that only runs on the author's machine does not clear the product bar regardless of how strong the methodology is.

---

## 2. What is already locked

The infrastructure these panels share is in place. The roadmap below only adds new heads, new endpoints, and new panels — it does not rewrite anything.

- Walk-forward + 20-day embargo + block-bootstrap CI protocol — `docs/benchmark-policy.md`
- Multi-task encoder + per-axis loss + per-bank evaluation — PRs in §6.13
- Strict-forward target convention — §6.7 "Target convention correction", `tests/unit/test_forward_realized_vol_strict_forward.py`
- Conformal prediction wrapper (regression + classification) — §6.12, ADR 0012
- Multi-axis text classifier (stance / factor / certainty / topic) — already mounted on `/analyze`
- Cross-bank pretraining against `samchain/BIS_speeches_97_23_MLM` — running in a parallel session against the FinBERT-FedAdjacent base

---

## 3. The four panels

### Panel 1 — Statement decomposition (already shipped)

Multi-axis text classifier. Per-statement labels for stance, factor, certainty, and topic. Visual polish and design-system unification tracked under [#201](https://github.com/yusufizzetmurat/fed-pulse/issues/201).

### Panel 2 — Market reaction forecast (new)

Three side-by-side forecasts on a shared encoder:

- Regime classification at 10 days (existing head, dual-head regression retrofit via #304)
- 2y Treasury yield change at 5 days (new head, regression-primary)
- Terminal-rate change at 5 days (new head, regression-primary)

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

A sentence-transformer fine-tuned on the FOMC corpus, starting from the cross-bank pretrained encoder. Indexes every historical FOMC statement. New `/analyze/analogs` endpoint returning top-k similar past statements with the regime that followed each. Answers the natural Fed-watcher question "when did the Fed last sound like this?".

### Panel 4 — Hawkish / dovish trajectory (new)

A sequence-of-meetings model predicting next-meeting stance from the last N meeting-level embeddings + market context. Distinct from the per-statement classifier — different time scale, different mechanism. New `/analyze/trajectory` endpoint and a chart panel showing the last 12 meetings as semantic markers with a projected next point and confidence band.

---

## 4. Sequencing

```mermaid
flowchart LR
    classDef done fill:#dcfce7,stroke:#16a34a,color:#111
    classDef now  fill:#fef3c7,stroke:#ca8a04,color:#111
    classDef todo fill:#eff6ff,stroke:#2563eb,color:#111

    A0[Cross-bank pretraining<br/>parallel session]:::now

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

---

## 7. Acceptance for finalization

The roadmap has three closure tiers (defined in §11). Acceptance is keyed to each tier so partial closure still ships a defensible submission rather than an incomplete one.

**MUST closure (submittable thesis).** Required for the submission to be considered complete:

- Every MUST-tier child issue (§11) closed and merged to `dev`.
- At least one new panel renders end-to-end with live backend data on the `/analyze` page beyond the existing statement-decomposition panel.
- A fresh machine with only Docker and an HF token can pull the inference container, start it, and receive a valid `/analyze` response. The deployed surface is reachable at a public URL.
- This wiki page reports per-head metrics with block-bootstrap CIs under the canonical walk-forward protocol for every mounted head.
- Demo script in #298 runs cleanly on the deployed URL via documented commands.

**SHOULD closure (strong thesis).** Lifts the submission from minimum-viable to defensible product + methodology:

- Every SHOULD-tier child issue (§11) closed and merged to `dev`.
- Retrieval panel renders top-3 analog cards with real backend data.
- Dual-head methodology comparison (#304) reported in §16 with the three configurations evaluated on the same fold protocol.
- XAI overlay (#297) available across every mounted head.
- Design system unified (#201) across all panels.

**STRETCH closure (publishable extension).** Methodological depth that turns the submission into a publishable contribution:

- Every STRETCH-tier child issue (§11) closed and merged to `dev`.
- Trajectory panel mounted.
- Surprise decomposition comparison (#305) reported with the three target formulations side by side.
- Retrieval-augmented features ablation (#306) reported.
- Macro-regime conditioning ablation (#307) reported.
- A documented `make reproduce-all` command on a fresh checkout fetches the training package + caches from HF and runs a training smoke successfully.
- §6 figures regenerated and referenced from the report.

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

Tracked in `09_Risk_Register.md` once the new heads land. Known risks at the time of writing:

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
| [#33](https://github.com/yusufizzetmurat/fed-pulse/issues/33) | Optional DAPT on Financial PhraseBank | Cross-bank encoder workstream | DAPT is running in the parallel session alongside the BIS-speeches MLM pretraining; treat as part of the encoder bake-off. |
| [#213](https://github.com/yusufizzetmurat/fed-pulse/issues/213) | B2 — End-to-end fine-tune small LM on vol-regime | [#294](https://github.com/yusufizzetmurat/fed-pulse/issues/294) cross-bank encoder fine-tune | LoRA-style fine-tune of the encoder is the recipe used by the retrieval encoder work; original formulation was deferred per the 2026-05-12 pivot. |
| [#99](https://github.com/yusufizzetmurat/fed-pulse/issues/99) | Pydantic strict mode on response models | [#302](https://github.com/yusufizzetmurat/fed-pulse/issues/302) deployability hygiene | Strict response schemas are a deployability prerequisite — fold into the container-readiness work. |

### Explicitly deferred to post-submission

These are real and worth doing, but each requires substantial work (data + GPU + integration) that would push the roadmap past 2026-06-05. Each is one strong follow-up issue post-defence.

| Issue | Title | Why deferred |
|---|---|---|
| [#209](https://github.com/yusufizzetmurat/fed-pulse/issues/209) | A4 — Sequence length extension to 60 trading days | Architecture parameter sweep; expected lift is modest and competes with the dashboard surface for thesis attention. |
| [#214](https://github.com/yusufizzetmurat/fed-pulse/issues/214) | C1 — Ingest FOMC press conference Q&A transcripts | Corpus expansion; cross-bank pretraining already adds far more text material than this would. |
| [#215](https://github.com/yusufizzetmurat/fed-pulse/issues/215) | C2 — SEP dot-plot ingestion as a structured feature | Strong feature, but ingestion + alignment + integration is heavy lift; better as an input to a follow-up trajectory paper. |
| [#217](https://github.com/yusufizzetmurat/fed-pulse/issues/217) | D2 — Architecture ensemble (LSTM + TFT + TCN) | Engineering complexity without proportional NLP-flavoured methodology lift. |
| [#236](https://github.com/yusufizzetmurat/fed-pulse/issues/236) | GARCH(1,1)-residual target | Strong methodology — predict the GARCH residual rather than raw vol. Adds a fourth target comparison on top of the already-rich #304 dual-head experiment; defer rather than dilute. |
| [#72](https://github.com/yusufizzetmurat/fed-pulse/issues/72) | External corpus adapters for four replication packages | Substantial data work; thesis already validates transfer via the cross-bank pretraining. |
| [#81](https://github.com/yusufizzetmurat/fed-pulse/issues/81) | v2 — embedding bake-off (nomic, BGE, Qwen, FinBERT-FedAdjacent, voyage) | Cross-bank work covers the most important encoder comparison (single-bank vs cross-bank); going wider is post-submission. |
| [#83](https://github.com/yusufizzetmurat/fed-pulse/issues/83) | v2 — cross-source transfer matrix (FOMC → speeches / testimony / press-conf / Beige Book / NY Fed) | Cross-bank pretraining is the closest analogue at the institution level; cross-source is a complementary follow-up. |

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

The thirteen child issues partition into three tiers based on whether the submission is incomplete without them, materially weaker without them, or genuinely follow-up extensions. The tiering exists so cuts under schedule pressure are pre-decided rather than emergency-decided.

| Tier | Definition | Issues | Count |
|---|---|---|---|
| **MUST** | Submission is incomplete without it; cuts here mean failing the product bar | #291, #292, #293, #302, #298 | 5 |
| **SHOULD** | Strong submission if shipped, materially weaker if cut; cuts here mean a thinner story but still defensible | #294, #295, #304, #297, #201, #309 | 6 |
| **STRETCH** | Ships if MUST + SHOULD close cleanly; cuts here are publishable as follow-up work | #296, #305, #306, #307, #310 | 5 |

**Reading the tiers:**

The MUST tier is the floor — rates data + multi-target heads + reaction panel + deployable container + demo. Without any one of those, the submission has a structural gap that the report cannot paper over.

The SHOULD tier is what turns the submission from minimum-viable to defensible product + methodology — retrieval panel + dual-head methodology comparison + XAI overlay + design polish.

The STRETCH tier is the SNR-lifting work and the trajectory panel. Each is publishable independently as follow-up; cutting any of the four does not invalidate the thesis story but each retained one adds methodological depth.

**Cut decision tree.** If the burn-down (§13) shows progress trailing the schedule guardrails, cuts are taken in this order:

1. **First cut:** anything in STRETCH not yet in active development. Preferred cut order — #310 (conditional on #309 anyway) → #307 (smallest standalone value, simplest cut to absorb) → #306 (depends on retrieval panel) → #305 (largest methodological loss, cut last) → #296 (full panel; cutting late is expensive).
2. **Second cut:** SHOULD items not yet in active development. Preferred order — #297 (XAI; demoable without it) → #309 (data-pipeline audit; defer to a follow-up paper if needed) → #295 (retrieval panel; can keep the API surface but no UI) → #304 (dual-head; keeps existing classifier untouched) → #201 (design polish; functional UI without it).
3. **Third cut:** never. If we are about to cut into MUST, the timeline has failed and the right move is to ask the advisor for a brief extension rather than ship an incomplete submission.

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
| #302 | MUST | 5 | PR open (#320) | bundled five-stage deployability lane — hf:// resolver on the registry, training-package + embedding-cache HF Hub loaders, `Dockerfile.prod` + `compose.prod.yml` + Caddy reverse proxy, GH Actions `deploy.yml` + `promote.yml`, `make reproduce-all`, and docs (`docs/deploy.md`, `docs/reproduce.md`). Five-angle review hardening before merge: non-root container user via `s6-setuidgid`, hash-pinned `backend/requirements.lock`, sha-verified s6-overlay download, `NEXT_PUBLIC_API_URL` baked at build time, named `hf-cache` volume, pinned action shas, `wait-for-ci` gate on `deploy.yml`, rollback smoke retry with distinct exit code, `parse_hf_uri` path-traversal hardening, `ensure_local` typed `EmbeddingCacheUnavailable` errors wired into the production loader, idempotent push_artefacts with `ignore_patterns` + sha pin verification, `--force-with-lease` on `promote.yml`, manual `hf-push.yml` workflow for write-token isolation, Caddyfile CSP + trusted_proxies, docs/deploy.md DNS-first ordering. One-time operator follow-up: trigger the `hf-push` GH Actions workflow (`--dry-run` first to inspect, then `--all`) to push canonical artefacts and pin the resulting commit shas in `backend/app/models/registry.yaml` under the `artefacts:` block. |
| #298 | MUST | 5 | not started | — |
| #294 | SHOULD | 3 | merged (#313, squash `6716381`) | retrieval encoder fine-tune (sentence-transformer MNRL on FOMC same-meeting pairs, base `finbert_fed_adjacent_xbank_dapt`) + on-disk analog index + new `/analyze/analogs` endpoint serving top-k past statements with stance + a coarse `subsequent_vol_regime` bucket (raw target value withheld so the API output is not a label leak). Review pass added the walk-forward `--train-end` / `--fold-id` cut at training time, an `as_of_date` strict-backward filter at query time, atomic bundle writes, self-match suppression, and a sanitised 503 path before merge. |
| #295 | SHOULD | 3 | PR open (#321) | HistoricalAnalogPanel renders top-3 hits from /analyze/analogs with date, similarity %, stance badge, excerpt, and a calm/normal/high mini-chart for the coarse post-event bucket; three empty states (loading, retrieval index absent, no analogs above 0.40 similarity floor); panel fetched alongside /analyze + /analyze/market with a monotonic seq guard |
| #304 | SHOULD | 2 | merged (#314, squash `e88dbfa`) | dual-head wired; `--head-mode={classification,regression,dual}` + `--regression-alpha`; bundled with #309; review findings addressed before merge (per-fold log_rv standardisation on train slice with downstream `log_rv_scaler` invertibility, row-alignment + finite-guard on the partition target, multi-task loss preserved under `head_mode='regression'`, regression head reachable via standard `forward()`, head-mode-specific early-stop signal, dual + alpha=0 byte-identical to classification, legacy 80/20 path supports dual head) |
| #297 | SHOULD | 5 | not started | — |
| #201 | SHOULD | 5 | in progress | pre-existing umbrella, ongoing UI polish |
| #309 | SHOULD | 2 | merged (#314, squash `e88dbfa`) | derived-text-features toggle wired; `--use-derived-text-features` + `--no-derived-text-features`; bundled with #304; review findings addressed before merge (toggle now zeros all derived-text slices `[0]`, `[10:25]`, `[25:29]`, `[29:35]`, `[45:80]` before the scaler fit so post-scaling values stay literal 0; replacement-arm sentinel path corrected to `data/external/fred/rates_panel.parquet`; runner iterates fold ids correctly; pre-meeting wiring deferred via `--replacement-arm-status` flag, follow-up tracked in #315; Makefile targets `dual-head-comparison` / `derived-features-ablation` added) |
| #296 | STRETCH | 4 | merged (#316, squash `22ddc82`) | trajectory model (LSTM + Transformer) + /analyze/trajectory + TrajectoryPanel; bundle under `data/artifacts/trajectory/<run>/`; APS conformal calibration on the next-meeting softmax; consumes cross-bank DAPT encoder + #291 pre-meeting market features. Review pass tightened walk-forward semantics (PCA on train slice only, standardise after train/cal/holdout split, persist_bundle filters to event_date < train_end, runtime as_of_date filter strict <), persisted market columns to embedding_index.parquet, fixed Transformer all-pad NaN, added LSTM/Transformer parameter-count logging for the architecture comparison, and added the real-encoder end-to-end test the synthetic-state bypass had hidden |
| #305 | STRETCH | 2 | not started | depends on #291 pre-meeting features |
| #306 | STRETCH | 3 | not started | depends on #294 |
| #307 | STRETCH | 2 | not started | depends on #292 |
| #310 | STRETCH | 2 | not started | conditional on #309; closes won't-fix if #309 drops derived features |

**Parallel session state** (cross-bank pretraining + DAPT — separate from the §5 roadmap children):

| Workstream | Status |
|---|---|
| Cross-bank Phase 1 (supervised aux fine-tune) | null result on 5-seed × 4-fold sweep; both arms below baseline CI |
| Cross-bank Phase 2 (DAPT, ~12 GPU-hr) | queued, not started |
| `class_weight_power` knob (null-result probe) | code merged via PR #308; default `1.0` (byte-identical to legacy) |
| Bundle A.2 PRs to `dev` | 8 merged, all CI green |

**Schedule guardrails.**

- If by **EOD 2026-05-28** fewer than three MUST items are merged to `dev`, escalate to the advisor for either a brief extension or a scope-cut decision.
- If by **EOD 2026-05-31** fewer than four MUST items are merged, all STRETCH work pauses and resources shift to closing MUST.
- If by **EOD 2026-06-02** any MUST item remains unmerged, the submission target shifts to MUST-only acceptance and the SHOULD / STRETCH content is explicitly framed in the report as future work.

These guardrails are conservative on purpose. Hitting them early is much cheaper than discovering on 2026-06-04 that the timeline failed.

---

## 14. Pointers

- Umbrella tracking issue — [#299](https://github.com/yusufizzetmurat/fed-pulse/issues/299)
- Deployability tracking issue — [#302](https://github.com/yusufizzetmurat/fed-pulse/issues/302)
- Dual-head methodology issue — [#304](https://github.com/yusufizzetmurat/fed-pulse/issues/304)
- Earlier phase plan — [Project Plan](05_Project_Plan)
- Deep-learning backlog this page consolidates — [DL Roadmap](06_Deep_Learning_Roadmap)
- Architecture and lifecycle — [System Architecture](03_System_Architecture), [ML Lifecycle](11_ML_Lifecycle)
- ADRs covering target convention and multi-task loss — ADR 0012, 0013, 0014 in [Architecture Decision Records](12_Architecture_Decision_Records)
