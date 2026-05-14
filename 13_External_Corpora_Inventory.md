# External corpora inventory

_Probed: 2026-05-13. Re-probed and partly downloaded: 2026-05-14. Hub-wide rescan: 2026-05-15._

Status legend: ✓ downloaded and ingestion-ready · ⬇ downloaded, ingestion pending · ✗ access blocked (URL dead or login wall) · ⊘ probed and abandoned (publication ships methodology only, no data series) · ? not yet probed.

| Status | Name | Kind | Axes covered | Rows | License | URL |
| --- | --- | --- | --- | --- | --- | --- |
| ✓ | FOMC Communication (Trillion Dollar Words) | hf_dataset | stance | 2,476 sentences (2,421 after dedup) | cc-by-nc-4.0 | [link](https://huggingface.co/datasets/gtfintechlab/fomc_communication) |
| ✓ | gtfintechlab/federal_reserve_system | hf_dataset | stance, time (forward-looking), certainty | 3,000 sentences | research_only | [link](https://huggingface.co/datasets/gtfintechlab/federal_reserve_system) |
| ✓ | gtfintechlab cross-bank pool (ECB / BoJ / BoE / BoC / RBA — 5 banks ingested) | hf_dataset | stance, time, certainty | 3,000 sentences each (15,000 total); ~30 more banks available on the org | research_only | [link](https://huggingface.co/gtfintechlab) |
| ? | samchain/BIS_speeches_97_23_MLM | hf_dataset | continued-pretraining substrate (NSP+MLM ready) | 909,877 sentence-pair rows | unknown | [link](https://huggingface.co/datasets/samchain/BIS_speeches_97_23_MLM) |
| ⊘ | alea-institute/kl3m-data-dotgov-www.federalreserve.gov | hf_dataset | n/a | 169,279 rows / 3.15 GB | check on Hub | [link](https://huggingface.co/datasets/alea-institute/kl3m-data-dotgov-www.federalreserve.gov) — abandoned 2026-05-15: payload is pre-tokenized with a KL3M-specific tokenizer, no raw text field. Decoding would require their non-AutoTokenizer-compatible tokenizer (0-download HF artifacts), adding fragility for a corpus where `vtasca/fomc-statements-minutes` ships clean text. |
| ✓ | vtasca/fomc-statements-minutes | hf_dataset | full FOMC statement + minutes archive (unlabelled, credibility-only) | 463 documents | check on Hub | [link](https://huggingface.co/datasets/vtasca/fomc-statements-minutes) |
| ✓ | Op-Fed (Keith et al. 2025) | github_repo | stance, opinion, monetary-policy | 1,044 sentences (159 stance-labelled) | mit | [link](https://github.com/kakeith/op-fed) |
| ✓ | Gürkaynak–Sack–Swanson (GSS) factor decomposition | paper_replication | factor | 138 FOMC meetings (1990-02-08 to 2004-12-14); 60 with explanatory statements | research_only | IJCB 2005 data appendix PDF (manual download) |
| ⬇ | Financial PhraseBank | hf_dataset | sentiment (positive/negative/neutral on company news, NOT FOMC) | 4,846 / 4,217 / 3,453 / 2,264 sentences across four agreement thresholds | cc-by-nc-sa-3.0 | [link](https://huggingface.co/datasets/takala/financial_phrasebank) |
| ⊘ | Swanson three-factor update | paper_replication | factor | n/a | unknown | Probed 2026-05-14: JME 2021 supplement is a 3-page formula PDF with no per-meeting series. Abandoned. The 2005 GSS data appendix above is the canonical source — modern factors can be added later if Swanson publishes them. |
| ⊘ | Lucca–Trebbi communication index | paper_replication | stance | n/a | unknown | Probed 2026-05-14: paper PDF + methodology appendix together have zero data tables. Series exists only as plotted figures. Abandoned. |
| ✗ | Hansen–McMahon topic shares | paper_replication | topic | n/a | unknown | Hansen's Google Site requires login; Imperial Spiral 404s; not yet abandoned but no public download |
| ✗ | Aruoba–Drechsel narrative shocks | paper_replication | factor | n/a | unknown | DNS resolution fails on `aruoba.econ.umd.edu` |
| ✓ | Cieslak–Schrimpf monetary-vs-growth news | paper_replication | factor, topic | not yet downloaded | unknown | [link](https://sites.google.com/view/anna-cieslak/) |
| ✓ | Shapiro–Wilson FOMC tone series | fed_data_release | stance | not yet downloaded | unknown | [link](https://www.frbsf.org/economic-research/indicators-data/daily-news-sentiment-index/) |
| ✓ | Bauer–Bernanke–Milstein risk-appetite | paper_replication | factor | not yet downloaded | unknown | [link](https://www.michaeldbauer.com/research.html) |

## Per-source notes

### FOMC Communication (Trillion Dollar Words)

- **Kind:** hf_dataset
- **URL:** https://huggingface.co/datasets/gtfintechlab/fomc_communication
- **Citation:** Shah, Paturi, Chava (ACL 2023). Hand-labelled hawkish / dovish / neutral on FOMC statements, minutes, and press conferences.
- **Axes covered:** stance
- **Notes:** Primary labelled source; already ingested under the TDW alias.
- **Last-modified:** 2024-12-16T23:55:12.000Z

### gtfintechlab/federal_reserve_system

- **Kind:** hf_dataset
- **Status:** ingestion-ready 2026-05-15. Loader lives in `backend/app/data/ingest_sources.py::_iter_gtfintechlab_federal_reserve_records`; enabled via `python -m app.data.ingest_sources --include-gtfintechlab-fed` (or `--all-sources`).
- **URL:** https://huggingface.co/datasets/gtfintechlab/federal_reserve_system
- **Citation:** Shah et al. (gtfintechlab, 2024). Same annotation team as Trillion Dollar Words; extends the FOMC sentence corpus to multi-axis labels.
- **Schema:** `sentences, stance_label, time_label, certain_label, year`. Stance maps directly to canonical hawkish/dovish/neutral. `time_label` (forward-looking vs not) and `certain_label` (certain vs uncertain) populate `multi_axis_extras` for downstream temporal-certainty heads.
- **Configs:** two configs on the Hub repo (`5768`, `78516`). The loader iterates both plus every split (train/test/val) and dedupes by `text_hash`. First-seen split wins in collisions.
- **Provenance:** peer_reviewed.
- **Notes:** more than doubles the labelled-sentence pool (was 2,421 TDW rows; this adds ~3,000 sentences with two additional axes). Some TDW overlap is likely; dedup catches exact text matches but near-duplicates between the two datasets are not currently filtered.

### gtfintechlab cross-bank pool

- **Kind:** hf_dataset (~30 sibling datasets under the gtfintechlab org)
- **Status:** ingestion-ready 2026-05-15 for the five-bank pilot (ECB, BoJ, BoE, BoC, RBA). The remaining ~25 banks are inventoried but not yet routed through a loader.
- **Loader:** `backend/app/data/ingest_sources.py::_iter_gtfintechlab_cross_bank_records` walks the `GTFINTECHLAB_CROSS_BANK_DATASETS` tuple of `(bank_key, hf_id, document_type)` triples and routes each through the generic `_iter_gtfintechlab_records(...)`. Enabled via `python -m app.data.ingest_sources --include-gtfintechlab-cross-bank`.
- **Pilot banks:** `gtfintechlab/european_central_bank`, `gtfintechlab/bank_of_japan`, `gtfintechlab/bank_of_england`, `gtfintechlab/bank_of_canada`, `gtfintechlab/reserve_bank_of_australia` (3,000 sentences each = 15,000 multi-axis labels).
- **Remaining inventory:** `gtfintechlab/peoples_bank_of_china`, `gtfintechlab/swiss_national_bank`, `gtfintechlab/reserve_bank_of_india`, `gtfintechlab/bank_of_mexico`, `gtfintechlab/central_reserve_bank_of_peru`, `central_bank_of_china_taiwan`, `bank_negara_malaysia`, `bank_of_thailand`, `central_bank_of_the_russian_federation`, `central_bank_of_brazil`, `bank_of_israel`, `central_bank_republic_of_turkey`, `bank_of_the_republic_colombia`, `central_bank_of_egypt`, `central_bank_of_chile`, `central_bank_of_the_philippines`, etc. — adding any of these is a one-line append to `GTFINTECHLAB_CROSS_BANK_DATASETS`.
- **Schema:** identical to `federal_reserve_system` (sentences + stance + time + certain + year).
- **Provenance:** `peer_reviewed_cross_bank` (new class, weight 0.0 in `data/schema/labels.yaml`). Cross-bank rows enter the source registry but are *excluded from the FOMC training loss* by sample_weight=0. The cross-CB evaluation harness (sprint 3) opts them in explicitly.

### samchain/BIS_speeches_97_23_MLM

- **Kind:** hf_dataset
- **Status:** inventoried 2026-05-15, **continued-pretraining ingestion pending** (sprint 1B).
- **URL:** https://huggingface.co/datasets/samchain/BIS_speeches_97_23_MLM
- **Schema:** NSP-formatted pairs `sequenceA, sequenceB, next_sentence_label`. Pre-chunked, pre-tokenized for MLM+NSP continued pretraining.
- **Size:** 909,877 rows / 365 MB. The MLM-substrate ceiling jumps from the previous 5.8M tokens (44 local docs) to ~365M tokens of central-bank-speech language. Closes the corpus-scale gap with Araci's original FinBERT substrate (4.9B tokens) within ~2 orders of magnitude.
- **Intended use:** primary substrate for the FinBERT-FedAdjacent continued-pretraining run. Replaces the document-level JSON loader currently in `continued_pretraining.py`.

### alea-institute/kl3m-data-dotgov-www.federalreserve.gov — ABANDONED 2026-05-15

- **Kind:** hf_dataset (web-scrape archive)
- **Status:** abandoned 2026-05-15. The dataset payload is `{identifier, dataset, mime_type, tokens}` — `tokens` is a pre-tokenized integer array under a KL3M-specific tokenizer (`alea-institute/kl3m-001-32k`, `kl3m-003-64k`, `kl3m-004-128k-cased`, etc.; all show 0 downloads on the Hub and are not AutoTokenizer-validated). Recovering raw text requires probing which tokenizer was used per row and decoding tokens with that tokenizer, then re-tokenizing for FinBERT. That's a fragile dependency chain.
- **URL:** https://huggingface.co/datasets/alea-institute/kl3m-data-dotgov-www.federalreserve.gov
- **Size:** 169,279 rows / 3.15 GB (in tokens, not text).
- **Replacement:** `vtasca/fomc-statements-minutes` ships 463 whole-document FOMC texts as plain text — exactly the credibility-module input we needed, no decoding required.

### vtasca/fomc-statements-minutes

- **Kind:** hf_dataset
- **Status:** ingestion-ready 2026-05-15. Loader lives in `backend/app/data/ingest_sources.py::_iter_fomc_archive_records`; enabled via `python -m app.data.ingest_sources --include-fomc-archive` (or `--all-sources`).
- **URL:** https://huggingface.co/datasets/vtasca/fomc-statements-minutes
- **Schema:** `Date, Release Date, Type, Text`. `Type` is `Statement` or `Minutes`; loader routes to `document_type` accordingly. `Release Date` is preserved in `multi_axis_extras` when it differs from `Date` (minutes are typically released ~3 weeks after the meeting).
- **Size:** 463 rows / 12 MB. Whole-document plain text, no tokenizer dependency.
- **Provenance:** scraped. Rows enter the unified source registry with `label=""`, `sample_weight=0`, and the rest of the schema fields populated. They do not contaminate the supervised training pool.
- **Intended use:**
  1. **Credibility module** (Phase 4.4): provides the per-meeting document time series for drift computation (cosine drift of one statement vs the mean of the prior 4). Closes the §4.4 corpus-richness blocker.
  2. **Auxiliary continued-pretraining substrate**: full FOMC-statement text supplements the BIS speeches corpus and is more FOMC-specific.

### Op-Fed (Keith et al. 2025)

- **Kind:** github_repo
- **URL:** https://github.com/kakeith/op-fed
- **Citation:** Keith, K. A. et al. (2025). "Op-Fed: Opinion, Stance, and Monetary Policy Annotations on FOMC Transcripts Using Active Learning." arXiv:2509.13539.
- **Axes covered:** stance (NLI-framed: entailment → hawkish, contradiction → dovish, neutral → neutral), opinion (yes/no/ambiguous), monetary-policy (yes/no/ambiguous), context-level annotations for both stance and MP.
- **Notes:** Sentence-level annotations on FOMC **meeting transcripts** (not statements/minutes/press-conferences) covering 1977–2008. 159 of 1,044 sentences carry a non-ambiguous stance label; the remaining 885 still carry opinion + MP annotations (1,042 opinion, 486 MP-yes/no), useful for the multi-axis schema's secondary axes. Downloaded as `data/external/op_fed/opfed_v1.csv` (SHA-256 5e0ebc11…21adf) under MIT licence. Ingested via `python -m app.data.ingest_sources --include-op-fed`.
- **Provenance:** peer_reviewed.

### Financial PhraseBank

- **Kind:** hf_dataset
- **URL:** https://huggingface.co/datasets/takala/financial_phrasebank
- **Citation:** Malo et al. (2014). 4,846 finance news sentences labelled positive / negative / neutral across four annotator-agreement thresholds (50/66/75/100%).
- **Axes covered:** sentiment on **company news**, NOT monetary-policy stance.
- **Notes:** Downloaded as `data/external/financial_phrasebank/FinancialPhraseBank-v1.0/` from the HF resolve endpoint (SHA-256 of all four .txt files recorded in `SOURCES.lock`). **Deliberately NOT routed to the source registry**: the positive/negative/neutral labels are about company commercial news, mostly Finnish corporates ("GAAP earnings rose 5%", "Company X laid off employees"). Mapping positive → dovish or positive → hawkish has no academic basis. The corpus is reserved for **continued-pretraining of the FinBERT-FedAdjacent checkpoint** (Araci recipe, §2 Lever 3 in `06_Deep_Learning_Roadmap.md`).
- **Last-modified:** 2025-12-15T05:51:57.000Z

### Gürkaynak–Sack–Swanson factor decomposition (IJCB 2005)

- **Kind:** paper_replication
- **Status:** downloaded + ingestion-ready 2026-05-14.
- **Files:** `data/external/gss/gss_ijcb_2005.pdf` (data appendix, 7 pages, SHA-256 `a98d5c9b…`), `gss_factors.csv` (138 rows, target/path factors per FOMC meeting 1990-02-08 → 2004-12-14, 60 with FOMC statement flag), `gss_surprises.csv` (139 rows, 30-min / 1-hour / 1-day monetary-policy surprise windows per FOMC meeting). All SHA-256s and row counts recorded in `data/external/gss/SOURCES.lock`.
- **Citation:** Gürkaynak, R. S., Sack, B., Swanson, E. T. (2005). 'Do Actions Speak Louder Than Words? The Response of Asset Prices to Monetary Policy Actions and Statements.' IJCB 1(1), 55–93.
- **Axes covered:** factor (target-rate vs forward-guidance shocks per FOMC meeting). Stance-unlabelled — the factor decomposition is continuous, not categorical, so rows populate `multi_axis_extras` only and do NOT enter the hawkish/dovish/neutral training pool.
- **Pipeline:** `scripts/extract_gss_factors.py` parses the IJCB PDF's Table 2 (pages 4-6) and Table 3 (page 7) into the two CSVs. `_iter_gss_factors_records` in `backend/app/data/ingest_sources.py` loads both, joins the surprise window onto each meeting, and emits one registry row per FOMC date with `{gss_target_factor, gss_path_factor, gss_fomc_statement, surprise_30min_bp, surprise_1hour_bp, surprise_1day_bp, diff_wide_minus_tight, diff_daily_minus_tight}` on `multi_axis_extras`. Ingested via `python -m app.data.ingest_sources --include-gss-factors`.
- **Caveats:** coverage stops at 2004-12-14 (the cutoff of the IJCB 2005 appendix). The 17-Sep-01 surprise row is marked `omitted` per the paper (intraday futures quotes were unavailable that morning); the loader maps it to `None` so downstream consumers can skip cleanly. A modern continuation of the factor series (Swanson 2021 JME) would extend through 2020+ but the JME supplement is methodology-only, so the modern extension stays out of reach until the author publishes data.

### Swanson three-factor update — ABANDONED 2026-05-14

- **Kind:** paper_replication
- **Status:** abandoned. The Journal of Monetary Economics 2021 supplement turned out to be a 3-page formula PDF with no per-meeting time series. The author's homepage xlsx link is dead and the web archive has no snapshot. Without a CSV the source is unusable.
- **URLs probed:**
  - https://www.federalreserve.gov/econresdata/notes/feds-notes/2015/effects-fomc-text-on-market-expectations-20151113.html (Fed Note, 404)
  - https://www.ericswanson.org/papers/pre-and-post-ZLB-factors-extended.xlsx (404)
  - https://www.ericswanson.org/papers/three-monetary-policy-factors.xlsx (404)
  - https://www.ericswanson.org/data/three-monetary-policy-factors.xlsx (404)
  - https://www.newyorkfed.org/medialibrary/media/research/economists/sack/GSSShocks.xls (302 → 404)
  - https://web.archive.org/web/2021–2024/... (no archived copy of the xlsx)
  - JME 2021 online supplement (downloaded 2026-05-14 by the user): methodology only, no data series.
- **Citation:** Gürkaynak, Sack, Swanson (IJCB 2005); modern continuation Swanson (J. Mon. Econ. 2021).
- **Axes covered:** factor (target-rate / forward-guidance / asset-purchase shocks per FOMC meeting since 1991).
- **Notes:** Adapter code was never added (PR #120 carried the inventory entry only). If a CSV materialises through direct contact with Eric Swanson later, follow the Op-Fed adapter pattern in `backend/app/data/ingest_sources.py::_iter_op_fed_records` to wire it in.

### Aruoba–Drechsel narrative shocks

- **Kind:** paper_replication
- **URL:** https://www.aruoba.econ.umd.edu/research/
- **Citation:** Aruoba & Drechsel (NBER w29307). Narrative identification of monetary policy shocks from FOMC text.
- **Axes covered:** factor
- **Notes:** Posted on Aruoba's UMD page. Per-meeting shock series, csv format last time it was published.
- **Last-modified:** <urlopen error [Errno -2] Name or service not known>

### Cieslak–Schrimpf monetary-vs-growth news

- **Kind:** paper_replication
- **URL:** https://sites.google.com/view/anna-cieslak/
- **Citation:** Cieslak & Schrimpf (J. Int. Econ. 2019). Decomposition of FOMC-day price moves into monetary news and growth news.
- **Axes covered:** factor, topic
- **Notes:** Per-event labels for the FOMC release window. Posted on Cieslak's Duke page.

### Hansen–McMahon topic shares

- **Kind:** paper_replication
- **URLs probed (all blocked 2026-05-14):**
  - https://stephenhansen.eu/research/ (DNS failure)
  - https://sites.google.com/site/stephenhansenecon/ (302 → Google login wall)
  - https://www.stephenhansen.uk/ (DNS failure)
  - https://www.imperial.ac.uk/people/stephen.hansen/research.html (page exists, no dataset link)
  - https://mcmahonecon.com/research/ (page exists, links only the paper PDF, no replication data)
  - https://spiral.imperial.ac.uk/bitstream/10044/1/30715/2/Hansen_McMahon_JIE_2016_revised_version.pdf (404)
- **Citation:** Hansen & McMahon (J. Int. Econ. 2016). 'Shocking Language' — LDA topic shares over FOMC statements (15-topic distribution per meeting since 1998, ~150 rows).
- **Axes covered:** topic
- **Notes:** Path forward: (a) email Stephen Hansen for the LDA topic-share CSV, or (b) pull from the JIE 2016 online supplement (subscription required). Until then this source stays missing.
- **Last-modified:** all URLs blocked when probed 2026-05-14T08:25:00Z.

### Lucca–Trebbi communication index — ABANDONED 2026-05-14

- **Kind:** paper_replication
- **Status:** abandoned. The main paper (`ftrebbi.com/research/lt.pdf`, 37 pp) renders GSOe / GSOh / FSOe / FSOh only as Figures 1-3 on pages 30-31 (plotted lines, no underlying data). The methodology appendix (`lt_Appendix.pdf`, 15 pp) is the chunking pipeline + antonymy lists + a single worked example, with zero data tables. A pdfplumber sweep across 52 combined pages returned no per-meeting series. Without a CSV the source is unusable in the same way the Swanson factors are.
- **Citation:** Lucca, D., Trebbi, F. (2009). 'Measuring Central Bank Communication.' NY Fed Staff Report 357 / NBER w15367.
- **Axes covered:** stance (continuous index, not categorical).
- **Notes:** The loader stub that PR #120 originally carried has been removed in the same PR after the abandonment decision. If the per-meeting series ever surfaces (via direct contact with David O. Lucca at the NY Fed Research, or Francesco Trebbi at UBC), reintroduce a loader following the Op-Fed adapter pattern in `backend/app/data/ingest_sources.py::_iter_op_fed_records`.

### Shapiro–Wilson FOMC tone series

- **Kind:** fed_data_release
- **URL:** https://www.frbsf.org/economic-research/indicators-data/daily-news-sentiment-index/
- **Citation:** Shapiro & Wilson (San Francisco Fed). FOMC-day tone series built from a constrained text-sentiment dictionary.
- **Axes covered:** stance
- **Notes:** SF Fed publishes the tone series openly. Verify which subseries covers FOMC text vs general news.

### Bauer–Bernanke–Milstein risk-appetite

- **Kind:** paper_replication
- **URL:** https://www.michaeldbauer.com/research.html
- **Citation:** Bauer, Bernanke & Milstein (NBER 2023). Risk-appetite channel of monetary policy; FOMC-day shock decomposition.
- **Axes covered:** factor
- **Notes:** Posted on Bauer's UC Irvine page.

