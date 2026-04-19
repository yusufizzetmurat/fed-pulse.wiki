# Test and Verification Plan

Traces every requirement in `02_Software_Requirements_Specification.md` to a test and defines how the quantitative claims in the project will be backed. Reference commit: `fed-pulse` @ `840b886`.

---

## 1. Current test inventory

Total: 825 lines across 8 files under `tests/`.

| File | Lines | What it asserts |
|---|---|---|
| `tests/conftest.py` | 10 | Python path and fixtures. |
| `tests/unit/test_forecaster.py` | 159 | `parse_horizon_steps`, `build_last5_sequence` padding, `build_feature_vectors` change signals, `inspect_training_data_sources` status classification, `train_model` smoke on tiny in-memory input, `forecast_quantitative_series` happy path. |
| `tests/unit/test_main_api.py` | 120 | `/analyze` in all three modes with mocked services. Includes `include_realized=true` path. |
| `tests/unit/test_market_data.py` | 49 | Snapshot + sequence against a canned `yfinance` DataFrame. |
| `tests/unit/test_prepare_training_data.py` | 85 | Pipeline stages on synthetic inputs. |
| `tests/unit/test_train_forecaster.py` | 79 | CLI entrypoint honours hyperparameter sweep arguments. |
| `tests/test_integration.py` | 110 | End-to-end flow with mocks; service contracts. |
| `tests/e2e/test_api_e2e.py` | 93 | API contract surface: `/health`, `/documents`, `/analyze`, `/train-jobs/{id}`. |

Coverage is smoke-level. There is no calibration test, no regime-stratified test, no fault-injection, no latency budget test.

## 2. Target coverage before submission

Priority order: tests that produce numbers the project will cite come first.

1. **Phase-3 NLP aggregate.** The seeded zero-shot batch already produces per-run `metrics.json` files across three encoders and two sanity baselines. The Phase-3 fine-tune pilot extends it with one deep-model row. Phase 4 will expand the fine-tune batch to all encoders and seeds.
2. **Forecaster reporting holdout runs** in all three runtime modes across seeds `{11, 29, 47, 71, 97}`. Emit one `metrics.json` per `(mode, seed)`.
3. **Attention + decay ablation.** Four runs on the reporting holdout. Variant A only, Variant B only, both off, both on (see `06_Deep_Learning_Roadmap.md §1.4`).
4. **Calibration of 80% confidence bands.** On the reporting holdout, compute empirical coverage; require `|coverage - 0.8| ≤ 0.05`.
5. **Regime-stratified evaluation.** Same metrics, faceted by three windows defined below.
6. **Fault-injection tests.** Primary sentiment model unavailable → fallback loads; yfinance returns empty → HTTP 500 with structured message.
7. **Latency budget tests.** Tag a small test set and assert p95 under the NFR thresholds on the reference hardware.

## 3. Evaluation protocol

### 3.1 Splits

Expanding walk-forward, with `train_end < val_start < test_start` and identical folds across the NLP comparison. Fold manifest: `fold_manifest_expanding_walk_forward.json` inside the training package.

### 3.2 Seeds

Official set `{11, 29, 47, 71, 97}`. Report mean ± std. No seed substitution without a version bump.

### 3.3 Metrics

- **Forecasting.** Combined RMSE, close RMSE, volatility RMSE, MAPE on close, directional accuracy on close, calibration error on 80% bands.
- **Classification.** Macro-F1, weighted-F1, accuracy, per-class precision / recall / F1, RMSE / MAPE proxy on label indices `{hawkish=1, neutral=0, dovish=-1}`.
- **Runtime.** p50, p95 latency per sample; adaptation wall-clock; peak memory on the GPU profile.

### 3.4 Regime windows

All in the test-side of the reporting holdout (for models trained up to, but not including, each window's first date).

| Regime | Start | End | Notes |
|---|---|---|---|
| Calm market | 2015-07-01 | 2019-12-31 | Post-crisis recovery, low volatility. |
| COVID shock | 2020-02-15 | 2020-07-31 | Liquidity breakdown and emergency action. |
| Taper / hike cycle | 2022-01-01 | 2023-07-31 | Tightening cycle. |

If the reporting holdout does not contain a given window, mark the row `n/a` in the results table.

### 3.5 Baselines

**Classification row (Phase-3 NLP aggregate):**

- **Majority-class sanity.** Always predicts the most frequent class in the training registry. Implemented in the harness.
- **Random-class sanity.** Uniform over `{hawkish, dovish, neutral}` with the official seed set. Implemented in the harness.
- **Zero-shot public encoders.** `bert-base-uncased`, `ProsusAI/finbert`, `ZiweiChen/FinBERT-FOMC`, seeded, evaluated on the labelled test surface.
- **Fine-tune pilot.** Same encoder fine-tuned on the fold-specific train split. Phase 3 provides a single-seed / single-fold / single-encoder pilot (FinBERT-FOMC on fold 2 at seed 11). Phase 4 extends to all encoders and seeds (FR-30).

**Forecasting row (Phase-5 reporting holdout):**

- **Market-only.** LSTM with the text features zeroed out. Isolates the contribution of sentiment and elapsed-time.
- **Text-only.** Last-observation sentiment with a static mapping (`hawkish → +1`, `neutral → 0`, `dovish → -1`) as the forecast direction. Trivial but required as a floor.
- **Pure-LSTM MVP.** The current forecaster as of the reference commit. Control for all Phase-4 / Phase-5 comparisons.
- **LSTM alternatives.** GRU, Temporal Convolutional Network, small Transformer. FR-36.

## 4. Fault-injection tests

| Scenario | How to simulate | Expected behaviour |
|---|---|---|
| Primary sentiment model load failure | Monkey-patch `transformers.pipeline` to raise on the primary model id. | Fallback model loads; result still returned; test asserts `model.name` in response points to the fallback. |
| yfinance returns empty frame | Monkey-patch `_download_close_series_in_window` to return an empty DataFrame. | HTTP 500 with message matching `^No market data found for `. |
| Non-trading-day request within lookback | Use a weekend `target_date`. | Snapshot returns `date_used = Friday`, no error. |
| Non-trading-day request outside lookback | Force a lookback of 2 days on a Monday after a long holiday. | HTTP 500 with message matching `^Nearest trading day is \d+ days before`. |
| Real-train exception | Monkey-patch `bootstrap_checkpoint` to raise. | Job state reaches `failed`, `error` message captured, no HTTP 500 to the accepting call. |
| Invalid `forecast_mode` | POST with `"forecast_mode": "unknown"`. | HTTP 422 with `forecast_mode must be 'fast', 'quick_train', or 'real_train'`. |

## 5. Manual UI smoke checklist (demo day)

Run on a warm backend container with the reference checkpoint present.

1. Open `http://localhost:3000`. The form loads with default text, today's date, `^GSPC`, `fast`, `3d`, realized overlay off.
2. Change date to a historical date (e.g. 2022-03-16. March FOMC). Tick realized overlay. Click analyse.
3. Verify: sentiment card renders with a label and score; dual charts render with history, forecast, and realized overlay; four error-metric badges render with tone classes.
4. Switch mode to `quick_train`. Re-analyse. Verify latency under 20 s and a different `adaptation_epochs_completed` value in the diagnostics panel.
5. Switch mode to `real_train`. Submit. Verify job card shows `queued → running → succeeded`. Verify final result renders as in step 3.
6. Switch symbol to `EURUSD=X`. Verify the feature vector's scaling stays reasonable (close values under 10 in the raw history table).
7. Switch symbol to `BTC-USD`. Accept that `close_scale=10000` yields history values in the tens; note that this is a known limitation.
8. Switch horizon between `1d`, `3d`, `5d`, `10d`. Verify forecast length and confidence-band widening with horizon.

## 6. Traceability to the SRS

See `02_Software_Requirements_Specification.md §5 Appendix B`. Every FR maps to a test or a planned test.

## 7. Unresolved testing gaps

- No browser-automation test for the dashboard; all UI validation is manual. Out of scope for the project.
- No adversarial text test (e.g. inserting misleading quotations). Could be added as a `[Stretch]` robustness check.
- No guard against model card drift (if Hugging Face silently updates a checkpoint). Pin the checkpoint revision in `MODEL_SPECS` once Phase 3 is complete.
