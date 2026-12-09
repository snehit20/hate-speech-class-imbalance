# Addressing Class Imbalance in Hate Speech Detection: A Comparative Study

A modular, reproducible PyTorch and scikit-learn implementation of the research paper **"Addressing Class Imbalance in Hate Speech Detection: A Comparative Study"** by Snehit Singh and Merry K.P.

---

## 1. Project Overview

Automated hate speech detection on social media suffers from severe class imbalance: hate speech examples make up only a small fraction of real-world datasets compared to offensive and neutral posts. Standard classifiers trained under this skew optimize overall accuracy by predicting majority classes, resulting in dangerously low minority-class recall (the **Accuracy Paradox**).

This repository provides a complete, leak-free, seed-controlled reproduction pipeline evaluating **data-level** (undersampling, oversampling, SMOTE), **model-level** (weighted cross-entropy, focal loss), and **hybrid** imbalance-handling techniques across **TF-IDF + Linear SVM** (plus Logistic Regression baseline) and **BERT (`bert-base-uncased`)**.

---

## 2. Research Motivation

- **Accuracy Paradox:** Baseline TF-IDF + SVM and Logistic Regression achieve ~0.88–0.89 accuracy while detecting only 18%–27% of hate speech instances (`Hate Recall = 0.18–0.27`).
- **Asymmetric Error Costs:** Missing hate speech (false negatives) is substantially more harmful than occasional false positives in content moderation pipelines.
- **Paradigm Comparison:** Evaluates whether data-level and model-level imbalance interventions generalize across sparse lexical models (SVM) and deep contextual transformers (BERT).

---

## 3. Original Paper Reference

> **Title:** Addressing Class Imbalance in Hate Speech Detection: A Comparative Study  
> **Authors:** Snehit Singh, Merry K.P  
> **Affiliation:** School of Advanced Computing, DBS Global University, Dehradun, Uttarakhand, India

See [`docs/PAPER_ANALYSIS.md`](docs/PAPER_ANALYSIS.md) for a complete breakdown of equations, tables, and documented implementation assumptions.

---

## 4. Dataset Description

The study uses the publicly available **Hate Speech and Offensive Language Dataset** (Davidson et al., 2017) hosted on Kaggle:

- **Source:** https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset
- **Label Mapping:**
  - `0`: Hate speech (minority class)
  - `1`: Offensive language (majority class)
  - `2`: Neither / neutral
- **Imbalance Ratio:** $\rho = \frac{N_0}{\max(N_1, N_2)}$ ($\approx 0.05$ reported in the paper).

Because third-party Kaggle data cannot be redistributed in this repository, place the downloaded `labeled_data.csv` at `data/raw/labeled_data.csv` (see [`data/README.md`](data/README.md)).

---

## 5. Methodology

1. **Preprocessing (`src/preprocessing/text_preprocessing.py`):**
   - HTML entity unescaping, lowercasing, removal of URLs, `@mentions`, `RT` markers, and non-alphabetic noise, hashtag `#` stripping while retaining hashtag words, and whitespace normalization.
2. **Leak-Free Splitting (`src/data/load_dataset.py`):**
   - Schema & label validation, deduplication on cleaned tweets, stratified 70% train / 10% validation / 20% test split (`split_seed=42`), and strict zero-overlap verification before any feature fitting or resampling.
3. **Evaluation Metrics (`src/evaluation/metrics.py`):**
   - Accuracy, Macro-F1, Weighted-F1, class-wise precision/recall/F1, **Hate-Recall** ($R_0$), **Hate-F1** ($F1_0$), confusion matrices, and mean/std aggregation across 3 random seeds (`[42, 123, 456]`).

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for mathematical formulations and design details.

---

## 6. Models and Imbalance Techniques

| Component | Implementations |
|---|---|
| **Traditional ML** | TF-IDF (`max_features=10000`, 1–2 n-grams) + One-vs-Rest `LinearSVC(C=1.0)`, `LogisticRegression(C=1.0)` |
| **Transformer** | `bert-base-uncased` (`[CLS]` pooling, dropout `0.1`, `AdamW`, `lr=2e-5`, `batch_size=16`, `max_seq_length=128`, `epochs=3`) |
| **Data-Level** | Random Undersampling, Random Oversampling, SMOTE (in TF-IDF space for SVM; in 768-d `[CLS]` embedding space for BERT) |
| **Model-Level** | Weighted Cross-Entropy ($w_c = \frac{N_{\text{total}}}{3 N_c}$), Multi-Class Focal Loss ($\gamma = 2.0$, $\alpha_c = w_c$) |
| **Hybrid** | Combinations of Undersampling/Oversampling/SMOTE with Weighted Loss or Focal Loss |

---

## 7. Experimental Workflow

```text
Raw CSV (labeled_data.csv)
  └─▶ Validation + Deduplication + Tweet Cleaning
        └─▶ Stratified Train / Val / Test Split (fixed seed=42)
              ├─▶ TF-IDF (fit on train only) ─▶ Resampling / Class Weights ─▶ Linear SVM / LR
              └─▶ BERT Tokenizer / [CLS]     ─▶ Resampling / Weighted / Focal ─▶ BERT Fine-tuning
                    └─▶ 3-Seed Evaluation ─▶ CSV/JSON Metrics, Confusion Matrices, Comparison Charts
```

---

## 8. Repository Structure

```text
├── config/
│   └── config.yaml                 # Centralized paths, hyperparameters, seeds
├── data/
│   ├── raw/                        # Place labeled_data.csv here (gitignored)
│   ├── processed/                  # Cached train/val/test splits (gitignored)
│   └── README.md                   # Dataset download & schema instructions
├── docs/
│   ├── PAPER_ANALYSIS.md           # Full paper breakdown & documented assumptions
│   ├── METHODOLOGY.md              # Pipeline and mathematical details
│   └── REPRODUCIBILITY.md          # Environment & execution instructions
├── experiments/
│   ├── run_experiments.py          # Unified CLI for all 21 paper experiments
│   └── extensions/
│       └── run_distilbert_extension.py  # Isolated Phase 8 extension
├── notebooks/
│   ├── 01_data_exploration.ipynb   # Dataset & imbalance inspection
│   └── 02_results_analysis.ipynb   # Published vs. reproduced analysis
├── results/
│   ├── published/                  # Frozen original paper results (CSV/JSON)
│   ├── reproduced/                 # Local reproduction outputs (per-seed & aggregated)
│   ├── extensions/                 # Optional extension outputs (kept separate)
│   ├── tables/                     # Published vs. reproduced comparison tables
│   └── figures/                    # Comparison charts & confusion matrices
├── src/
│   ├── data/load_dataset.py
│   ├── preprocessing/text_preprocessing.py
│   ├── imbalance/imbalance_methods.py
│   ├── models/{traditional_ml.py,transformers.py}
│   ├── training/{train_ml.py,train_transformer.py}
│   ├── evaluation/{metrics.py,confusion_matrix.py,comparison.py}
│   └── utils/{config.py,logging.py,reproducibility.py}
├── tests/                          # Unit & pipeline smoke tests
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 9. Installation Instructions

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Run the unit test suite to verify the installation:

```bash
python -m unittest discover -s tests -v
```

---

## 10. How to Run the Experiments

1. **Validate and split the dataset** (requires `data/raw/labeled_data.csv`):
   ```bash
   python -m src.data.load_dataset --config config/config.yaml --save-processed
   ```
2. **List all 21 configured paper experiments:**
   ```bash
   python experiments/run_experiments.py --list
   ```
3. **Run all traditional ML experiments (SVM & Logistic Regression):**
   ```bash
   python experiments/run_experiments.py --group ml
   ```
4. **Run BERT experiments individually (recommended on single-GPU machines):**
   ```bash
   python experiments/run_experiments.py --experiments bert_undersampling_weighted
   python experiments/run_experiments.py --experiments bert_weighted
   python experiments/run_experiments.py --experiments bert_focal
   ```
5. **Run all experiments or resume skipped runs:**
   ```bash
   python experiments/run_experiments.py --group all --skip-existing
   ```

---

## 11. Published Paper Results

The table below preserves the **original published metrics** from Abstract, Section 4.1, and Tables 3–5 of the paper (`results/published/published_results.csv`). Once you supply `data/raw/labeled_data.csv` and execute `experiments/run_experiments.py`, reproduced metrics are saved independently to `results/reproduced/reproduced_results.csv` and compared in `results/tables/published_vs_reproduced.csv`.

| Category | Method | Accuracy | Macro F1 | Hate Recall | Hate F1 |
|---|---|---:|---:|---:|---:|
| Baseline | SVM + Baseline *(Abstract / Sec. 4.1)* | 0.89 | — | 0.18 | — |
| Data-Level | SVM + Undersampling | 0.78 | 0.65 | 0.67 | 0.33 |
| Data-Level | SVM + Oversampling | 0.85 | 0.69 | 0.43 | 0.34 |
| Data-Level | SVM + SMOTE | 0.85 | 0.69 | 0.45 | 0.33 |
| Data-Level | BERT + SMOTE | 0.89 | 0.72 | 0.34 | 0.35 |
| Data-Level | BERT + Undersampling | 0.80 | 0.70 | **0.83** | 0.36 |
| Data-Level | BERT + Oversampling | 0.90 | 0.74 | 0.43 | 0.43 |
| Model-Level | SVM + Weighted Loss | 0.88 | 0.71 | 0.38 | 0.37 |
| Model-Level | BERT + Weighted Loss | 0.90 | **0.78** | 0.58 | **0.51** |
| Model-Level | BERT + Focal Loss | 0.90 | 0.75 | 0.43 | 0.45 |
| Hybrid | SVM + Weighted + Undersampling | 0.80 | 0.67 | 0.69 | 0.35 |
| Hybrid | BERT + Focal + Oversampling | **0.91** | 0.75 | 0.39 | 0.43 |
| Hybrid | SVM + Oversampling + Weighted | 0.87 | 0.68 | 0.31 | 0.32 |
| Hybrid | BERT + Oversampling + Weighted | 0.81 | 0.77 | 0.44 | 0.48 |
| Hybrid | BERT + Undersampling + Focal | **0.91** | 0.75 | 0.40 | 0.44 |
| **Hybrid (Optimal)** | **BERT + Undersampling + Weighted** | **0.90** | **0.77** | **0.59** | **0.50** |
| Hybrid | SVM + SMOTE + Weighted | 0.85 | 0.68 | 0.45 | 0.33 |
| Hybrid | BERT + SMOTE + Focal | 0.46 | 0.41 | 0.63 | 0.14 |
| Hybrid | BERT + SMOTE + Weighted | 0.43 | 0.38 | 0.59 | 0.14 |

---

## 12. Visualizations

Running the experiment pipeline generates the following charts in `results/figures/` and per-experiment confusion matrices in `results/reproduced/<experiment_id>/`:

- `dataset_class_distribution.png`: Class counts and imbalance ratio $\rho$.
- `reproduced_macro_f1_comparison.png`: Ranked Macro-F1 across all configurations.
- `reproduced_hate_recall_comparison.png`: Ranked Hate-Class Recall across all configurations.
- `reproduced_hate_f1_comparison.png`: Ranked Hate-Class F1 across all configurations.
- `reproduced_hate_recall_vs_f1_tradeoff.png`: Recall–F1–Accuracy bubble plot mirroring Figure 6 of the paper.
- `comparison_macro_f1.png`, `comparison_hate_f1.png`, `comparison_hate_recall.png`: Side-by-side published vs. reproduced comparisons.

---

## 13. Reproducibility Details

- All hyperparameters, paths, and random seeds (`[42, 123, 456]`) are centralized in [`config/config.yaml`](config/config.yaml).
- Random seeds are fixed across Python `random`, `numpy`, and `torch` (`src/utils/reproducibility.py`).
- Where the paper omitted specific implementation parameters (split ratio, TF-IDF vocabulary cap, seed integers, BERT+SMOTE embedding mechanism), choices are documented in [`docs/PAPER_ANALYSIS.md`](docs/PAPER_ANALYSIS.md).

---

## 14. Limitations

- **Single Dataset Scope:** Evaluated solely on the English Davidson et al. (2017) Twitter dataset; dialect bias and domain shift are not tested across external corpora.
- **Undersampling Information Loss:** Balancing majority classes down to $N_0$ discards substantial offensive and neutral training examples.
- **BERT + SMOTE Mechanism:** Because SMOTE cannot operate on discrete token IDs, the paper's `BERT + SMOTE` runs are modeled in continuous 768-d `[CLS]` embedding space, which may differ from undocumented custom augmentation variants.

---

## 15. Future Improvements

Isolated optional extensions (kept separate from paper reproduction under `experiments/extensions/` and `results/extensions/`):
- **DistilBERT Efficiency Benchmark:** Compare `distilbert-base-uncased` via `experiments/extensions/run_distilbert_extension.py`.
- **Explainability & Error Analysis:** Inspect false negatives on implicit hate speech using LIME/SHAP token attributions.
- **Experiment Tracking & Serving:** Enable `mlflow.enabled: true` in `config/config.yaml` or wrap the saved `BERT + Undersampling + Weighted` checkpoint in a FastAPI inference service.
