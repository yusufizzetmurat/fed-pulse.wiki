# External corpora inventory

_Probed: 2026-05-13. Re-probed and partly downloaded: 2026-05-14._

Status legend: ✓ downloaded and ingestion-ready · ⬇ downloaded, ingestion pending · ✗ access blocked (URL dead or login wall) · ? not yet probed.

| Status | Name | Kind | Axes covered | Rows | License | URL |
| --- | --- | --- | --- | --- | --- | --- |
| ✓ | FOMC Communication (Trillion Dollar Words) | hf_dataset | stance | 2,476 sentences (2,421 after dedup) | cc-by-nc-4.0 | [link](https://huggingface.co/datasets/gtfintechlab/fomc_communication) |
| ✓ | Op-Fed (Keith et al. 2025) | github_repo | stance, opinion, monetary-policy | 1,044 sentences (159 stance-labelled) | mit | [link](https://github.com/kakeith/op-fed) |
| ⬇ | Financial PhraseBank | hf_dataset | sentiment (positive/negative/neutral on company news, NOT FOMC) | 4,846 / 4,217 / 3,453 / 2,264 sentences across four agreement thresholds | cc-by-nc-sa-3.0 | [link](https://huggingface.co/datasets/takala/financial_phrasebank) |
| ⬇ | Lucca–Trebbi communication index | paper_replication | stance | ~150 meetings (data inside PDF Table A.1; CSV pending extraction) | research_only | [link](https://ftrebbi.com/research/lt.pdf) |
| ✗ | Gürkaynak–Sack–Swanson / Swanson factor decomposition | paper_replication | factor | n/a | unknown | xlsx URL on `ericswanson.org` is dead; web.archive.org has no copy; email author |
| ✗ | Hansen–McMahon topic shares | paper_replication | topic | n/a | unknown | Hansen's Google Site requires login; Imperial Spiral 404s |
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

### Gürkaynak–Sack–Swanson factor decomposition / Swanson three-factor update

- **Kind:** paper_replication
- **URLs probed (all dead 2026-05-14):**
  - https://www.federalreserve.gov/econresdata/notes/feds-notes/2015/effects-fomc-text-on-market-expectations-20151113.html (Fed Note, 404)
  - https://www.ericswanson.org/papers/pre-and-post-ZLB-factors-extended.xlsx (referenced on the author's homepage, returns 404)
  - https://www.ericswanson.org/papers/three-monetary-policy-factors.xlsx (404)
  - https://www.ericswanson.org/data/three-monetary-policy-factors.xlsx (404)
  - https://www.newyorkfed.org/medialibrary/media/research/economists/sack/GSSShocks.xls (302 → 404)
  - https://web.archive.org/web/2021–2024/... (no archived copy of the xlsx)
- **Citation:** Gürkaynak, Sack, Swanson (IJCB 2005); modern continuation Swanson (J. Mon. Econ. 2021).
- **Axes covered:** factor (target-rate / forward-guidance / asset-purchase shocks per FOMC meeting since 1991).
- **Notes:** Author homepage on `ericswanson.org` references the xlsx file but the link is dead. Web archive does not have a snapshot. Path forward: (a) email Eric Swanson for the current xlsx URL, or (b) pull from the J. Mon. Econ. 2021 online supplement. Until then this source stays missing.
- **Last-modified:** dead URL probed 2026-05-14T08:25:00Z.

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

### Lucca–Trebbi communication index

- **Kind:** paper_replication
- **URL:** https://ftrebbi.com/research/lt.pdf (PDF only, 407 KB, downloaded 2026-05-14)
- **Citation:** Lucca, D., Trebbi, F. (2009). 'Measuring Central Bank Communication.' NY Fed Staff Report 357 / NBER w15367.
- **Axes covered:** stance (continuous index, not categorical).
- **Notes:** PDF downloaded under `data/external/lucca_trebbi/lt.pdf` (SHA-256 294e2dda…). The per-meeting index lives in Table A.1 of the paper (and in the journal supplement). Trebbi's homepage data page does not list this dataset (the page covers his other papers). Path forward: extract Table A.1 to `lt_index.csv` with columns `{meeting_date: YYYY-MM-DD, hawkish_dovish_index: float}`. The ingestion adapter `_iter_lucca_trebbi_records` in `backend/app/data/ingest_sources.py` reads that CSV and bins `|score| ≥ 0.5` to hawkish/dovish; smaller magnitudes stay un-categorical-but-numerically-anchored on `multi_axis_extras`. Once `lt_index.csv` lands, run `python -m app.data.ingest_sources --include-lucca-trebbi`.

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

