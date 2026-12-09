# Methodology Documentation

This document details the exact implementation of the research methodology from *"Addressing Class Imbalance in Hate Speech Detection: A Comparative Study"* (Snehit Singh & Merry K.P).

## 1. Problem Formulation

Multi-class text classification over three classes:
- `0`: Hate speech ($y = 0$, minority class)
- `1`: Offensive language ($y = 1$, majority class)
- `2`: Neither / neutral ($y = 2$)

Imbalance ratio (Eq. 3):
$$\rho = \frac{N_{\min}}{N_{\max}} = \frac{N_0}{\max(N_1, N_2)}$$

## 2. Text Preprocessing (`src/preprocessing/text_preprocessing.py`)

Sequential tweet normalization matching Section 3.2:
1. Unescape HTML entities (`&amp;` $\rightarrow$ `&`) so punctuation removal does not leave `amp` artifacts.
2. Lowercase all text.
3. Remove URLs (`http://`, `https://`, `www.`).
4. Remove `@username` mentions.
5. Remove retweet markers (`\brt\b`).
6. Retain hashtag text by stripping `#` (`#hate` $\rightarrow$ `hate`).
7. Remove non-alphabetic characters (`[^a-z\s]`).
8. Collapse extra whitespace.

## 3. Data Splitting & Leakage Prevention (`src/data/load_dataset.py`)

1. Validate required columns (`tweet`, `class`) and integer label domain `{0, 1, 2}`.
2. Drop missing rows and empty post-cleaning strings.
3. Deduplicate on `clean_tweet` so identical normalized texts cannot span train/validation/test splits.
4. Apply stratified splitting (`split_seed=42`): 70% train / 10% validation / 20% test.
5. Assert zero string intersection across splits.
6. Fit TF-IDF vectorizers and apply resampling **exclusively on the training split**.

## 4. Imbalance-Handling Techniques (`src/imbalance/imbalance_methods.py`)

### Data-Level
- **Random Undersampling:** Reduces classes `1` and `2` to $N_0$ ($3N_0$ total training examples).
- **Random Oversampling:** Replicates classes `0` and `2` up to $\max(N_1, N_2)$.
- **SMOTE (Eq. 4):** Interpolates synthetic minority/smaller-class vectors $\mathbf{x}_{\text{new}} = \mathbf{x}_i + \lambda(\mathbf{x}_{nn} - \mathbf{x}_i)$ with $\lambda \sim \mathcal{U}(0, 1)$ strictly in numeric feature space (TF-IDF vectors for SVM; 768-d `[CLS]` embeddings for BERT).

### Model-Level
- **Weighted Cross-Entropy (Eq. 5):** Class weights $w_c = \frac{N_{\text{total}}}{3 \cdot N_c}$. In hybrid setups (`Undersampling/Oversampling/SMOTE + Weighted`), weights are computed from the **pre-resampling** training distribution so cost sensitivity is preserved even after class counts are balanced.
- **Focal Loss (Eq. 6):** $\mathcal{L}_{\text{focal}} = -\alpha_c (1 - p_t)^\gamma \log(p_t)$ with $\gamma = 2.0$ and $\alpha_c = w_c$.

## 5. Models & Hyperparameters

- **TF-IDF + Linear SVM:** `TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)` + `LinearSVC(C=1.0, multi_class="ovr")`.
- **TF-IDF + Logistic Regression (Baseline):** `LogisticRegression(C=1.0, solver="lbfgs")`.
- **BERT Classifier (`bert-base-uncased`):** `[CLS]` representation ($d=768$) $\rightarrow$ Dropout ($0.1$) $\rightarrow$ Linear ($3$). Trained with `AdamW(lr=2e-5)`, batch size `16`, max sequence length `128`, for `3` epochs.
- **BERT + SMOTE:** Extracts 768-d `[CLS]` embeddings from `bert-base-uncased`, applies SMOTE to the training embeddings, and trains the 3-class classification head with `AdamW(lr=2e-5)`, batch size `16`, `3` epochs.
