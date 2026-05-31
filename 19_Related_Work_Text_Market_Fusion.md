# Related work: FOMC text + market fusion — what the literature really shows

**Purpose.** Position the project's text-null (page 18) against the published literature, with verified methodology from the papers examined. Headline: our null is *consistent* with a careful reading of the field, not anomalous — the genuine "successes" are either a different question (market-surprise identification) or a more favorable setting / weaker test than ours.

## Two literatures, often conflated

### A. Monetary-policy *surprise* identification — the genuine, replicated success (and it is **not** text-forecasting)

The robust body of work extracts the policy *surprise* from **fed-funds / STIR futures in a ~30-minute window** around the announcement, and decomposes the reaction via high-frequency co-movement — not by reading the statement text in advance:

- Gürkaynak, Sack & Swanson (2005) — "target" and "path" factors from futures.
- Nakamura & Steinsson (2018); Swanson (2021) — high-frequency identification.
- Cieslak & Schrimpf (2019); Jarociński & Karadi (2020) — monetary vs *information* shock via futures×equity co-movement ([Swanson reassessment](https://sites.socsci.uci.edu/~swanson2/papers/mps.pdf); [IMF HF-shock dataset 2024](https://www.elibrary.imf.org/view/journals/001/2024/224/article-A001-en.xml)).

These are **(a) market-data-driven** and **(b) contemporaneous identification, not out-of-sample forecasting**. The surprise that moves markets is measured *from markets*; text/news serves only to *interpret* which shock occurred. This is the project's own division of labour: forecast from market data, use text to explain.

Where text *does* show predictive value in the careful literature, it is narrow: Lucca & Trebbi (2009) — statement semantic orientation correlates with *future Treasury yields* (rates, contested); Hansen & McMahon (2016) — communication moves macro/markets via FAVAR (modest financial effect); Gorodnichenko, Pham & Talavera (2023, AER) — the Chair's *tone of voice* (audio) moves markets (contemporaneous). None is a clean out-of-sample equity-vol/volume forecast over a strong market baseline.

### B. ML "text + market late-fusion" forecasting — claims gains; the bar varies

Examined two representative recent papers and verified their methodology:

**MANAGER — graph + LLM on monetary-policy conference calls ([arXiv 2403.16055](https://arxiv.org/abs/2403.16055)).**
- Target: price-movement (binary) + a volatility regression, 1/3/7/15-day, 6 assets, from multimodal (text/audio/video) policy calls.
- Baselines: ARIMA, SVM, LSTM, MLP, prior multimodal MPCNet — **no HAR, no GARCH**. Single 7:1:2 split; batch size 1, ≤10 epochs.
- Result: F1 0.694 vs MPCNet 0.590 (3-day direction), marked p<0.01 — **but vs a weak baseline, not HAR**.
- Reading: classic "beats a weak baseline." Does not establish text value over a strong market model; on a target (direction) we found null.

**M2VN — fusing narrative semantics for volatility ([arXiv 2510.20699](https://arxiv.org/abs/2510.20699), ICAIF 2025).**
- Target: equity realized volatility from per-stock **news** + price.
- Baselines: **HAR + HAR-X (OLS/Ridge/Lasso)** + modern neural (Informer/Autoformer/DLinear/TimesNet/TimeXer/PAttn). Proper walk-forward (test 2021–23, ~1,010 days), **explicit look-ahead-bias mitigation**, and a **text ablation** (news improves QLike ~6–8% on several names).
- Caveats: **no confidence intervals** ("standard deviations… omitted"); margins often <5% with *losses* on some names. And critically it is **per-stock idiosyncratic news → that stock's vol** — a far more favorable text setting than templated FOMC macro text → index vol.

## Why the "fusion works" results don't refute our FOMC null

1. **Domain.** Idiosyncratic equity *news* plausibly carries stock-specific signal (M2VN). FOMC statements are near-templated macro communication; the move is to the *surprise*, already priced. Different information content.
2. **Baseline strength.** Several papers benchmark against weak price-only nets (MANAGER), not HAR/GARCH. HAR is brutally strong for vol; "beats vanilla LSTM" ≠ "beats HAR." We used HAR/AR.
3. **Marginal isolation.** "Model with text is good" ≠ "text adds value." Our test holds market features fixed and ablates only text (multi-encoder, FOMC-day rows).
4. **Significance.** Even the rigorous M2VN omits CIs; sub-5% margins are unconfirmed. We report bootstrap CIs and the text Δ clears 0 *negative* / straddles 0.
5. **Publication bias.** Positive fusion results publish; careful nulls (ours; the event-based vol-regime analysis's "LLM ≈ NLP, substitutable not additive" finding) largely do not.

**It is not fabrication.** It is weaker baselines, more favorable domains, missing uncertainty quantification, and selection toward positive results — none of which is deceit.

## Our contribution

A rigorous FOMC-specific test: dense daily forecasting (vol/volume strongly predictable, R² up to ~0.56, beats HAR), and FOMC text's *marginal* value isolated over a strong baseline with walk-forward, bootstrap CIs, three encoders, and leakage controls (returns R²≈0 proves no leakage). Result: **FOMC text adds no out-of-sample forecasting value for vol, volume, direction, magnitude, or returns** — consistent with markets pricing the public statement efficiently. The honest positioning: text is for measurement / explanation / retrieval; market data is for the forecast.
