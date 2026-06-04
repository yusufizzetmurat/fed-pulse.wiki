# References and Citations

## 1. Primary labelled corpus and raw sources

### Shah, Paturi, Chava 2023. Trillion Dollar Words (labelled FOMC corpus)

```bibtex
@inproceedings{shah2023trillion,
  author    = {Shah, Agam and Paturi, Suvan and Chava, Sudheer},
  title     = {Trillion Dollar Words: A New Financial Dataset, Task \& Market Analysis},
  booktitle = {Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2023},
  publisher = {Association for Computational Linguistics}
}
```

Labelled hawkish / dovish / neutral FOMC passages. Source for the `hf_fomc_communication` ingestion path.

### Kaggle, `drlexus/fed-statements-and-minutes`

```bibtex
@misc{kaggle_fed_statements_minutes,
  author       = {drlexus},
  title        = {Fed Statements and Minutes},
  howpublished = {\url{https://www.kaggle.com/datasets/drlexus/fed-statements-and-minutes}},
  year         = {2023}
}
```

Consumed via `kagglehub`. Kaggle dataset terms.

### Federal Reserve. FOMC calendar archive

```bibtex
@misc{fomc_calendars,
  author       = {{Board of Governors of the Federal Reserve System}},
  title        = {{FOMC Calendars, Statements, and Minutes}},
  howpublished = {\url{https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm}},
  year         = {2026}
}
```

Scraper source (`backend/app/services/scraper.py`). Public content.

### Hansen & McMahon 2016. The single econ-side anchor

```bibtex
@article{hansen2016shocking,
  author  = {Hansen, Stephen and McMahon, Michael},
  title   = {Shocking Language: Understanding the Macroeconomic Effects of Central Bank Communication},
  journal = {Journal of International Economics},
  volume  = {99},
  pages   = {S114--S133},
  year    = {2016},
  doi     = {10.1016/j.jinteco.2015.12.008}
}
```

Reduced-form evidence that FOMC tone (especially forward-guidance language) moves market and real variables. Anchors the macro-impact motivation without pulling in additional economics references.

## 2. Pretrained models used in-system

### Araci 2019. FinBERT (arXiv preprint)

```bibtex
@misc{araci2019finbert,
  author = {Araci, Dogu Tan},
  title  = {FinBERT: Financial Sentiment Analysis with Pre-trained Language Models},
  year   = {2019},
  eprint = {1908.10063},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/1908.10063}
}
```

Pre-trained on financial text, fine-tuned for sentence-level sentiment. Comparator in `backend/app/data/nlp_baseline_batch.py::MODEL_SPECS`. Original venue is the arXiv preprint, not a peer-reviewed conference.

### GT FinTech Lab. FOMC-RoBERTa (model card)

```bibtex
@misc{gtfintechlab_fomc_roberta,
  author       = {{Georgia Tech FinTech Lab}},
  title        = {{FOMC-RoBERTa} model card},
  year         = {2023},
  howpublished = {\url{https://huggingface.co/gtfintechlab/FOMC-RoBERTa}}
}
```

Paired with Shah et al. 2023. The earlier `fomc-roberta-any-exp` mirror no longer resolves on HF Hub. The working canonical id is `gtfintechlab/FOMC-RoBERTa`. Registry pins the canonical id. Encoder is excluded from the primary NLP table under R-13 (contamination against the ingested TDW corpus).

### ZiweiChen. FinBERT-FOMC (model card)

```bibtex
@misc{ziweichen2023finbertfomc_card,
  author       = {Chen, Ziwei},
  title        = {{FinBERT-FOMC (Hugging Face model card)}},
  year         = {2023},
  howpublished = {\url{https://huggingface.co/ZiweiChen/FinBERT-FOMC}}
}
```

Public FinBERT checkpoint fine-tuned on FOMC minutes 2006–2023 with the Sentiment Focus relabelling method from Chen et al. 2023 (below). Pinned as the primary sentiment model since the Phase-3 rerun. GT FinTech Lab's gated RoBERTa remains as an optional fallback.

### Devlin et al. 2019. BERT (base encoder reference)

```bibtex
@inproceedings{devlin2019bert,
  author    = {Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  title     = {{BERT}: Pre-training of Deep Bidirectional Transformers for Language Understanding},
  booktitle = {Proceedings of NAACL-HLT},
  year      = {2019},
  pages     = {4171--4186},
  url       = {https://aclanthology.org/N19-1423/}
}
```

Control baseline in `backend/app/data/nlp_baseline_batch.py::MODEL_SPECS` is `bert-base-uncased`.

## 3. Directly adjacent methodology papers (FinBERT × FOMC × LSTM × LLM)

### Chen, Gössi, Kim, Bermeitinger, Handschuh 2023. FinBERT-FOMC (ICAIF)

```bibtex
@inproceedings{chen2023finbertfomc,
  author    = {Chen, Ziwei and G\"ossi, Sandro and Kim, Wonseong and Bermeitinger, Bernhard and Handschuh, Siegfried},
  title     = {{FinBERT-FOMC}: Fine-Tuned FinBERT Model with Sentiment Focus Method for Enhancing Sentiment Analysis of FOMC Minutes},
  booktitle = {Proceedings of the Fourth ACM International Conference on AI in Finance (ICAIF '23)},
  year      = {2023},
  doi       = {10.1145/3604237.3626843}
}
```

Direct prior art. Reports 5% overall accuracy improvement over vanilla FinBERT and a 17.4% margin on complex sentences with contradictory conjunctions. NLP comparison includes both FinBERT-FOMC and GT FinTech Lab's FOMC-RoBERTa.

### Kim, Niklaus, Lee, Handschuh 2025. DisSim-FinBERT (arXiv)

```bibtex
@misc{kim2025dissim,
  author = {Kim, Wonseong and Niklaus, Christina and Lee, Choong Lyol and Handschuh, Siegfried},
  title  = {{DisSim-FinBERT}: Text Simplification for Core Message Extraction in Complex Financial Texts},
  year   = {2025},
  eprint = {2501.04959},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2501.04959}
}
```

Adds a discourse-simplification preprocessing step before aspect-based sentiment analysis on FOMC minutes. Improves aspect-selection accuracy and pulls the sentiment distribution closer to human labels.

### ICAIF 2024, "Is Small Really Beautiful for Central Bank Communication?"

```bibtex
@inproceedings{kim2024smallbeautiful,
  author    = {Kim, Wonseong and Sp\"orer, Jan and Lee, Choong Lyol and Handschuh, Siegfried},
  title     = {Is Small Really Beautiful for Central Bank Communication? Evaluating Language Models for Finance: Llama-3-70B, GPT-4, FinBERT-FOMC, FinBERT, and VADER},
  booktitle = {Proceedings of the Fifth ACM International Conference on AI in Finance (ICAIF '24)},
  year      = {2024},
  doi       = {10.1145/3677052.3698675}
}
```

Cited as literature context for the LLM zero-shot scope (FR-26). The paper reports the following accuracies on its FOMC test set: Llama-3-70B 79.3% (F1 0.784), GPT-4 68.2% (F1 0.627), FinBERT-FOMC 63.8% (F1 0.639), FinBERT 59.7% (F1 0.600), VADER 44.3% (F1 0.440). Those numbers are reproduced here as the paper's reported values for comparison; they were not re-run on this codebase. The on-disk LLM zero-shot artefact is a single Qwen/Qwen2.5-3B-Instruct run (`data/artifacts/phase4_llm_zero_shot/llm_zs_20260504T105312Z_s11/metrics.json`) at macro-F1 = 0.229, accuracy = 0.204 on `wf_fold_2` test (167 rows, seed 11). Llama-3-70B, GPT-4, FinBERT-FOMC, FinBERT, and VADER were not run as zero-shot comparators in this project; FinBERT and FinBERT-FOMC appear in the supervised NLP comparison (`06_Models_and_Methods.md`) under fine-tuning, not zero-shot.

### Kim & Lee 2024. Bounded Rationality in Central Bank Communication (arXiv)

```bibtex
@misc{kim2024bounded,
  author = {Kim, Wonseong and Lee, Choong Lyol},
  title  = {Bounded Rationality in Central Bank Communication},
  year   = {2024},
  eprint = {2411.04286},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2411.04286}
}
```

Combines FOMC-minutes sentiment with a bounded-rationality model of expectation formation. Relevant to the framing of who the dashboard serves (researcher vs. retail).

### Jiang & Zeng 2023. FinBERT + LSTM for stock movement (arXiv)

```bibtex
@misc{jiang2023finbertlstm,
  author = {Jiang, Tingsong and Zeng, Qingyun},
  title  = {Financial Sentiment Analysis Using {FinBERT} with Application in Predicting Stock Movement},
  year   = {2023},
  eprint = {2306.02136},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2306.02136}
}
```

Couples FinBERT sentence embeddings with an LSTM to predict stock movements. Benchmarks against BERT, pure LSTM, and ARIMA. Same design pattern as the sentiment-plus-LSTM fusion here, applied to news rather than FOMC text.

### Wu et al. 2023. BloombergGPT (arXiv)

```bibtex
@misc{wu2023bloomberggpt,
  author = {Wu, Shijie and Irsoy, Ozan and Lu, Steven and Dabravolski, Vadim and Dredze, Mark and Gehrmann, Sebastian and Kambadur, Prabhanjan and Rosenberg, David and Mann, Gideon},
  title  = {{BloombergGPT}: A Large Language Model for Finance},
  year   = {2023},
  eprint = {2303.17564},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2303.17564}
}
```

50-billion-parameter LM trained on 363B tokens of Bloomberg financial text plus 345B general tokens. Outperforms similarly sized open models on finance tasks while holding parity on general NLP. Marks what domain-scale pretraining yields when the target corpus is much smaller than Bloomberg's.

### Xie et al. 2023. PIXIU / FinMA (NeurIPS Datasets & Benchmarks)

```bibtex
@inproceedings{xie2023pixiu,
  author    = {Xie, Qianqian and Han, Weiguang and Zhang, Xiao and Lai, Yanzhao and Peng, Min and Lopez-Lira, Alejandro and Huang, Jimin},
  title     = {{PIXIU}: A Large Language Model, Instruction Data and Evaluation Benchmark for Finance},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS Datasets and Benchmarks Track)},
  year      = {2023},
  eprint    = {2306.05443},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2306.05443}
}
```

Open instruction-tuned financial LLM (FinMA), 136K instruction samples, and an evaluation benchmark covering five financial NLP tasks plus one prediction task. Predecessor to FinBen 2024.

### Xie et al. 2024. FinBen (NeurIPS Datasets & Benchmarks)

```bibtex
@inproceedings{xie2024finben,
  author    = {Xie, Qianqian and others},
  title     = {{FinBen}: A Holistic Financial Benchmark for Large Language Models},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS Datasets and Benchmarks Track)},
  year      = {2024},
  eprint    = {2402.12659},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2402.12659},
  note      = {36 datasets across 24 tasks; 15 LLMs evaluated including GPT-4, ChatGPT, Gemini}
}
```

2024 benchmark spanning information extraction, textual analysis, QA, generation, risk management, forecasting, and decision-making. The LLM zero-shot comparison reuses the textual-analysis sentiment protocol from FinBen so the numbers are directly comparable.

### Open FinLLM Leaderboard 2025 (arXiv)

```bibtex
@misc{openfinllm2025,
  author = {Xie, Qianqian and others},
  title  = {Open {FinLLM} Leaderboard: Towards Financial AI Readiness},
  year   = {2025},
  eprint = {2501.10963},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2501.10963}
}
```

Standing evaluation platform hosted by FinOS and Hugging Face, zero-shot across seven task categories. Used to cross-check Phase-3 evaluation numbers against a model's public ranking.

### Kraus & Feuerriegel 2017. DSS

```bibtex
@article{kraus2017decision,
  author  = {Kraus, Mathias and Feuerriegel, Stefan},
  title   = {Decision Support from Financial Disclosures with Deep Neural Networks and Transfer Learning},
  journal = {Decision Support Systems},
  volume  = {104},
  pages   = {38--48},
  year    = {2017},
  doi     = {10.1016/j.dss.2017.10.001}
}
```

Shows that deep NN + transfer learning on financial-disclosure text yields higher directional accuracy than classical ML. Precedent for the transfer-learning-from-pretrained path Fed Pulse takes.

## 4. Method references (reused but not prior art)

### Vaswani et al. 2017. Attention is All You Need

```bibtex
@inproceedings{vaswani2017attention,
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, Lukasz and Polosukhin, Illia},
  title     = {Attention Is All You Need},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2017}
}
```

Reference for the planned attention-over-chunks module (FR-24, `06_Models_and_Methods.md §2` (Forecaster architectures)).

### Beltagy, Peters, Cohan 2020. Longformer (EMNLP)

```bibtex
@inproceedings{beltagy2020longformer,
  author    = {Beltagy, Iz and Peters, Matthew E. and Cohan, Arman},
  title     = {Longformer: The Long-Document Transformer},
  year      = {2020},
  eprint    = {2004.05150},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2004.05150}
}
```

Alternative to Fed Pulse's chunked-encoding approach for long FOMC documents. Discussed in the methodology chapter's alternatives box.

### Lim, Arık, Loeff, Pfister 2021. Temporal Fusion Transformer (IJF)

```bibtex
@article{lim2021temporal,
  author  = {Lim, Bryan and Arık, Sercan {\"O}. and Loeff, Nicolas and Pfister, Tomas},
  title   = {Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting},
  journal = {International Journal of Forecasting},
  volume  = {37},
  number  = {4},
  pages   = {1748--1764},
  year    = {2021},
  doi     = {10.1016/j.ijforecast.2021.03.012}
}
```

Adjacent architecture for interpretable multi-horizon forecasting. Not reimplemented.

### Che, Purushotham, Cho, Sontag, Liu 2018. GRU-D (Scientific Reports)

```bibtex
@article{che2018recurrent,
  author  = {Che, Zhengping and Purushotham, Sanjay and Cho, Kyunghyun and Sontag, David and Liu, Yan},
  title   = {Recurrent Neural Networks for Multivariate Time Series with Missing Values},
  journal = {Scientific Reports},
  volume  = {8},
  number  = {6085},
  year    = {2018},
  doi     = {10.1038/s41598-018-24271-9}
}
```

Theoretical reference for the elapsed-time exponential-decay proposal. Cited in the methodology chapter; not reimplemented verbatim.

### Lee 2013. Pseudo-Label

```bibtex
@inproceedings{lee2013pseudo,
  author    = {Lee, Dong-Hyun},
  title     = {Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks},
  booktitle = {Workshop on Challenges in Representation Learning, ICML},
  year      = {2013}
}
```

Basis for the pseudo-labelling pipeline retired in the 2026-05-12 pivot (`06_Models_and_Methods.md §9` (Retired roads)).

### Hochreiter & Schmidhuber 1997. LSTM

```bibtex
@article{hochreiter1997long,
  author  = {Hochreiter, Sepp and Schmidhuber, J{\"u}rgen},
  title   = {Long Short-Term Memory},
  journal = {Neural Computation},
  volume  = {9},
  number  = {8},
  pages   = {1735--1780},
  year    = {1997}
}
```

LSTM used by `ForecasterModel`.

### Lee, Lee, Lee, Shin 2018. Mahalanobis-distance OOD (NeurIPS)

```bibtex
@inproceedings{lee2018simple,
  author    = {Lee, Kimin and Lee, Kibok and Lee, Honglak and Shin, Jinwoo},
  title     = {A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2018},
  url       = {https://arxiv.org/abs/1807.03888}
}
```

Reference for the encoder-embedding-space OOD detector used on the sentiment classifier (`06_Models_and_Methods.md §8.2`, implementation `backend/app/evaluation/ood_mahalanobis.py`, manifest generated by `scripts/calibrate_ood_mahalanobis.py`). Picks min-over-class Mahalanobis distance against tied covariance and gates on the 95th percentile of training-set distances.

### Liu, Wang, Owens, Li 2020. Free-energy OOD (NeurIPS)

```bibtex
@inproceedings{liu2020energy,
  author    = {Liu, Weitang and Wang, Xiaoyun and Owens, John and Li, Yixuan},
  title     = {Energy-based Out-of-distribution Detection},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2020},
  url       = {https://arxiv.org/abs/2010.03759}
}
```

Reference for the energy-based OOD detector kept as a fallback (`06_Models_and_Methods.md §8.1`, implementation `backend/app/evaluation/ood.py`, manifest generated by `scripts/calibrate_ood.py`). Reads classifier logit sharpness through `E(x) = -T · logsumexp(logits / T)`. Underperforms on confidently miscalibrated heads (see §8.1 for the specific failure mode).

## 5. Tools

### Wolf et al. 2020. Hugging Face Transformers

```bibtex
@inproceedings{wolf2020transformers,
  author    = {Wolf, Thomas and Debut, Lysandre and Sanh, Victor and Chaumond, Julien and Delangue, Clement and Moi, Anthony and Cistac, Pierric and Rault, Tim and Louf, R{\'e}mi and Funtowicz, Morgan and others},
  title     = {Transformers: State-of-the-Art Natural Language Processing},
  booktitle = {EMNLP: System Demonstrations},
  year      = {2020}
}
```

### yfinance

```bibtex
@misc{yfinance,
  author       = {Aroussi, Ran},
  title        = {yfinance: Yahoo! Finance market data downloader},
  howpublished = {\url{https://github.com/ranaroussi/yfinance}},
  year         = {2017}
}
```

### FastAPI

```bibtex
@misc{fastapi,
  author       = {Ram{\'\i}rez, Sebasti{\'a}n},
  title        = {FastAPI},
  howpublished = {\url{https://fastapi.tiangolo.com/}},
  year         = {2018}
}
```

## 6. Standards

```bibtex
@standard{ieee29148,
  key    = {IEEE29148},
  title  = {IEEE/ISO/IEC 29148-2018, Systems and Software Engineering --- Life Cycle Processes --- Requirements Engineering},
  year   = {2018},
  organization = {IEEE}
}

@standard{ieee830,
  key    = {IEEE830},
  title  = {IEEE Std 830-1998, Recommended Practice for Software Requirements Specifications},
  year   = {1998},
  organization = {IEEE}
}
```

---

## Source access terms

| Source | Access | Terms |
|---|---|---|
| `hf_fomc_communication` (Shah et al.) | Hugging Face Datasets | Research-only; cite Shah et al. 2023. |
| `drlexus/fed-statements-and-minutes` | Kaggle CLI (`kagglehub`) | Kaggle ToS; attribute owner. |
| `federalreserve.gov` | HTTPS scrape | Public. |
| Yahoo Finance | `yfinance` | Retail-grade; treat as experimental. |
