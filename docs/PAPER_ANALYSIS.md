# Paper Analysis: Addressing Class Imbalance in Hate Speech Detection: A Comparative Study

## 1. Bibliographic Information

- **Title:** Addressing Class Imbalance in Hate Speech Detection: A Comparative Study
- **Authors:** Snehit Singh, Merry K.P
- **Affiliation:** School of Advanced Computing, DBS Global University, Dehradun, Uttarakhand, India
- **Source:** Provided PDF (`Addressing Class Imbalance in Hate Speech Detection: A Comparative Study`)

---

## 2. Research Objectives and Motivation

Automated hate speech detection on social media is formulated as a multi-class text classification problem with three categories: **hate speech** ($y = 0$), **offensive language** ($y = 1$), and **neutral / neither** ($y = 2$).

The core problem investigated is **severe class imbalance**: hate speech constitutes a small minority of examples ($N_0 \ll N_1, N_2$), causing standard classifiers to favor majority classes. Under severe imbalance:

1. **Accuracy Paradox:** Baseline models (TF-IDF + Logistic Regression, TF-IDF + SVM) achieve high overall accuracy ($\approx 0.88\text{–}0.89$) while missing the vast majority of hate speech instances (Hate-Recall $= 0.18\text{–}0.27$).
2. **Asymmetric Error Costs:** False negatives (missed hate speech) are more harmful in content moderation than false positives. Therefore, minority-class recall ($R_0$), minority-class F1 ($F1_0$), and Macro-F1 are prioritized alongside accuracy.
3. **Systematic Comparison:** The paper compares **data-level** (undersampling, oversampling, SMOTE), **model-level** (weighted cross-entropy loss, focal loss), and **hybrid** combinations across two modeling paradigms:
   - Classical feature-based ML: **TF-IDF + Linear SVM** (plus baseline TF-IDF + Logistic Regression).
   - Deep contextual transformer: **BERT** (with `[CLS]` classification head).

---

## 3. Dataset Source, Label Mapping, and Imbalance Formulation

- **Dataset:** Publicly available *Hate Speech and Offensive Language Dataset* on Kaggle (`mrmorj/hate-speech-and-offensive-language-dataset`, derived from Davidson et al., 2017, `labeled_data.csv`).
- **Label Mapping:**
  - `0`: Hate speech ($y = 0$, minority class)
  - `1`: Offensive language ($y = 1$, majority class)
  - `2`: Neither / neutral ($y = 2$)
- **Imbalance Ratio (Eq. 3):**
  $$\rho = \frac{N_{\min}}{N_{\max}} = \frac{N_0}{\max(N_1, N_2)}$$
  The paper states $\rho \approx 0.05$ (and describes $N_0 \ll N_1 \approx N_2$ in Section 3.1; note that in the canonical Davidson et al. dataset of 24,783 tweets, class counts are typically 1,430 hate / 19,190 offensive / 4,163 neither, where $1430 / 19190 \approx 0.0745$ and $1430 / 24783 \approx 0.0577$).

---

## 4. Text Preprocessing Methodology (Section 3.2, Figs. 1 & 2)

Tweets undergo the following sequential normalization steps:
1. **Lowercasing:** Convert all characters to lowercase.
2. **Retweet marker removal:** Strip retweet indicators (`RT`).
3. **URL removal:** Remove HTTP/HTTPS/www links.
4. **User mention removal:** Remove `@username` mentions.
5. **Hashtag retention:** Retain hashtag words by removing only the `#` symbol (`#word` $\rightarrow$ `word`).
6. **Non-alphabetic / noise removal:** Remove punctuation, digits, emojis, and non-alphabetic characters.
7. **Extra whitespace normalization:** Collapse repeated spaces and trim leading/trailing whitespace.

---

## 5. Imbalance Handling Techniques (Section 3.3)

### 5.1 Data-Level Techniques
1. **Random Undersampling:** Majority classes are downsampled to match the minority class size: $N'_{\text{maj}} = N_{\min} = N_0$, producing a balanced training set of $3N_0$ examples.
2. **Random Oversampling:** Minority (and intermediate) classes are replicated with replacement until all classes match the largest majority class: $N'_{\min} = N_{\max} = \max(N_1, N_2)$.
3. **SMOTE (Eq. 4):** Synthetic minority examples are generated via linear interpolation in feature space:
   $$\mathbf{x}_{\text{new}} = \mathbf{x}_i + \lambda \cdot (\mathbf{x}_{nn} - \mathbf{x}_i), \quad \lambda \sim \mathcal{U}(0, 1)$$

### 5.2 Model-Level Techniques
1. **Weighted Cross-Entropy / Class-Weighted Loss (Eq. 5):**
   $$\mathcal{L}_{\text{weighted}} = -w_c \cdot \log P(y = c \mid \mathbf{x}), \quad w_c = \frac{N_{\text{total}}}{|C| \cdot N_c} = \frac{\sum_j N_j}{3 \cdot N_c}$$
   (Equivalent to scikit-learn's `class_weight="balanced"`.)
2. **Focal Loss (Eq. 6):**
   $$\mathcal{L}_{\text{focal}} = -\alpha_c (1 - p_t)^\gamma \log(p_t)$$
   where $p_t = P(y = c \mid \mathbf{x})$ for the true class $c$, $\alpha_c$ is the class weight, and focusing parameter $\gamma \ge 0$ (paper notes typically $\gamma = 2$).

---

## 6. Model Architectures & Hyperparameters (Section 3.4, Tables 1 & 2)

### 6.1 Traditional ML: TF-IDF + SVM (Table 2, Fig. 1)
- **Feature representation:** TF-IDF vectors $\mathbf{x}_i \in \mathbb{R}^d$.
- **Classifier:** Linear kernel SVM (`kernel="linear"` / `LinearSVC`), Regularization $C = 1.0$, One-vs-Rest (OvR) multi-class strategy ($f(\mathbf{x}) = \mathbf{w}^T \mathbf{x} + b$).
- **Baseline companion (Section 4.1):** TF-IDF + Logistic Regression is also referenced in the baseline evaluation.

### 6.2 Transformer: BERT (Table 1, Fig. 2)
- **Encoder:** BERT base (`d = 768`), extracting `[CLS]` representation $h_{\text{CLS}} \in \mathbb{R}^{768}$, followed by dropout and linear classification layer $W \in \mathbb{R}^{3 \times 768}$ with softmax.
- **Hyperparameters (Table 1):**
  - Batch Size: `16`
  - Learning Rate: `2e-5` (`0.00002`)
  - Number of Epochs: `3`
  - Optimizer: `AdamW`
  - Max Sequence Length: `128`
  - Loss Function: Cross-Entropy / Weighted Cross-Entropy / Focal Loss (depending on experiment)

### 6.3 Experimental Protocol (Sections 3.5 & 3.7)
- All methods evaluated on the **same data split**.
- Every experiment repeated across **3 different random seeds** and averaged.
- Hyperparameters held constant across class-balancing experiments.

---

## 7. Evaluation Metrics (Section 3.6)

For each class $c \in \{0, 1, 2\}$:
- Precision: $P_c = \frac{TP_c}{TP_c + FP_c}$
- Recall: $R_c = \frac{TP_c}{TP_c + FN_c}$
- F1-score: $F1_c = \frac{2 P_c R_c}{P_c + R_c}$
- **Hate-Recall:** $R_0$
- **Hate-F1:** $F1_0$
- **Macro-F1:** $\frac{1}{3}(F1_0 + F1_1 + F1_2)$
- **Overall Accuracy:** $\frac{\sum_c TP_c}{N_{\text{total}}}$

---

## 8. Complete Inventory of Reported Experiments & Published Results

### 8.1 Baselines (Section 4.1 & Abstract)
- **TF-IDF + Logistic Regression (Baseline):** Accuracy $\approx 0.88\text{–}0.89$, Hate Recall $\in [0.18, 0.27]$.
- **TF-IDF + SVM (Baseline):** Accuracy $\approx 0.88\text{–}0.89$ (Abstract cites `0.89` accuracy, `0.18` hate recall).

### 8.2 Data-Level Techniques (Table 3)
| Method | Accuracy | Macro F1 | Hate Recall | Hate F1 |
|---|---:|---:|---:|---:|
| SVM + Undersampling | 0.78 | 0.65 | 0.67 | 0.33 |
| SVM + Oversampling | 0.85 | 0.69 | 0.43 | 0.34 |
| SVM + SMOTE | 0.85 | 0.69 | 0.45 | 0.33 |
| BERT + SMOTE | 0.89 | 0.72 | 0.34 | 0.35 |
| BERT + Undersampling | 0.80 | 0.70 | 0.83 | 0.36 |
| BERT + Oversampling | 0.90 | 0.74 | 0.43 | 0.43 |

### 8.3 Model-Level Techniques (Table 4)
| Method | Accuracy | Macro F1 | Hate Recall | Hate F1 |
|---|---:|---:|---:|---:|
| SVM + Weighted Loss | 0.88 | 0.71 | 0.38 | 0.37 |
| BERT + Weighted Loss | 0.90 | 0.78 | 0.58 | 0.51 |
| BERT + Focal Loss | 0.90 | 0.75 | 0.43 | 0.45 |

### 8.4 Hybrid Techniques (Table 5)
| Method | Accuracy | Macro F1 | Hate Recall | Hate F1 |
|---|---:|---:|---:|---:|
| SVM + Weighted + Undersampling | 0.80 | 0.67 | 0.69 | 0.35 |
| BERT + Focal + Oversampling | 0.91 | 0.75 | 0.39 | 0.43 |
| SVM + Oversampling + Weighted | 0.87 | 0.68 | 0.31 | 0.32 |
| BERT + Oversampling + Weighted | 0.81 | 0.77 | 0.44 | 0.48 |
| BERT + Undersampling + Focal | 0.91 | 0.75 | 0.40 | 0.44 |
| **BERT + Undersampling + Weighted** *(Selected Optimal)* | **0.90** | **0.77** | **0.59** | **0.50** |
| SVM + SMOTE + Weighted | 0.85 | 0.68 | 0.45 | 0.33 |
| BERT + SMOTE + Focal | 0.46 | 0.41 | 0.63 | 0.14 |
| BERT + SMOTE + Weighted | 0.43 | 0.38 | 0.59 | 0.14 |

**Total distinct named experimental configurations in Tables 3–5:** 18 configurations (+ 2 baseline models reported in Section 4.1 = 20 total; we can also include BERT Baseline without balancing for completeness).

---

## 9. Key Paper Conclusions

1. **Accuracy Paradox confirmed:** High accuracy (0.88–0.90) masks failure on the minority hate class.
2. **Data-level trade-off:** Undersampling maximizes Hate Recall (0.83 for BERT, 0.67 for SVM) at the expense of overall accuracy (0.80 / 0.78). Oversampling and SMOTE preserve accuracy (0.85–0.90) but yield lower recall gains.
3. **Model-level:** Weighted Cross-Entropy outperforms Focal Loss for BERT (Hate F1 0.51 vs. 0.45, Macro F1 0.78 vs. 0.75).
4. **Optimal Hybrid Configuration:** `BERT + Undersampling + Weighted Loss` provides the best overall balance (Accuracy 0.90, Macro F1 0.77, Hate Recall 0.59, Hate F1 0.50).
5. **SMOTE Interference with BERT:** Combining SMOTE with cost-sensitive BERT training (`BERT + SMOTE + Weighted` / `Focal`) severely degrades performance (Accuracy 0.43–0.46, Hate F1 0.14).

---

## 10. Unspecified Details, Discrepancies, and Documented Assumptions

The paper leaves several implementation details unspecified. Rather than inventing them silently, we explicitly document our reproducible defaults below:

| Item | Paper Status | Documented Implementation Assumption / Note |
|---|---|---|
| **Train / Val / Test Split** | "Same data split" used (Section 3.7), exact ratio omitted. | Use a stratified 70% train / 10% validation / 20% test split (or 80/20 stratified train/test with 10% of train as val for BERT early logging) with a fixed split seed (`42`), applied **before** any resampling to guarantee zero data leakage. |
| **Random Seeds (3 runs)** | Averaged over 3 random seeds (Section 3.5), exact seed integers omitted. | Default seeds `[42, 123, 456]` configured centrally in `config/config.yaml`. |
| **BERT Model Checkpoint** | Architecture shows $d = 768$, 3-class `[CLS]` head, and lowercased preprocessing. | `bert-base-uncased` (standard 768-d English uncased BERT). Dropout `0.1` (Hugging Face default `hidden_dropout_prob=0.1`). |
| **TF-IDF Parameters** | Only "TF-IDF" is stated (Table 2). | `TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)` — configurable in `config/config.yaml`. Note: `max_features=10000` also keeps SMOTE nearest-neighbor computation tractable and memory-safe. |
| **SVM Implementation** | "Kernel: Linear, C: 1.0, One-vs-Rest (OvR)" (Table 2 & Section 3.4). | `LinearSVC(C=1.0, multi_class="ovr", random_state=seed)` (or `SVC(kernel="linear", decision_function_shape="ovr")`). `LinearSVC` implements exact OvR linear SVM efficiently on sparse TF-IDF matrices. |
| **BERT + SMOTE Mechanism** | Paper evaluates `BERT + SMOTE`, `BERT + SMOTE + Weighted`, and `BERT + SMOTE + Focal`, noting synthetic examples interfere with BERT's representations, without specifying the exact embedding pipeline. | SMOTE cannot mathematically operate on raw text or discrete token IDs. Therefore, for `BERT + SMOTE` variants, we extract `[CLS]` embeddings ($h_{\text{CLS}} \in \mathbb{R}^{768}$) from the `bert-base-uncased` encoder for the training set, apply SMOTE in the 768-dimensional continuous embedding space, and train the linear/MLP classification head (with standard CE, weighted CE, or focal loss) on the SMOTE-resampled embeddings. This preserves mathematical validity and explains the paper's observed representation mismatch! |
| **Focal Loss $\alpha_c$ and $\gamma$** | Eq. 6 specifies $\alpha_c$ as class weight and $\gamma \ge 0$ (typically $\gamma = 2$). | $\gamma = 2.0$; $\alpha_c$ set to normalized inverse class frequencies $w_c$ (computed on the training set prior to or after resampling as configured). |
| **Undersampling / Oversampling with Intermediate Class** | Eq. text mentions $N_0 \ll N_1 \approx N_2$; in practice Davidson dataset has $N_0 < N_2 < N_1$. | `RandomUnderSampler(sampling_strategy="not minority")` balances all classes to $N_0$; `RandomOverSampler(sampling_strategy="not majority")` / `SMOTE(sampling_strategy="not majority")` balances all classes to $\max(N_1, N_2) = N_1$. |
| **Paper Minor Inconsistency (Fig. 5 vs Table 5)** | In Fig. 5 (p. 8), row 3 is labeled `BERT + Undersampling + Weighted` (0.80, 0.67, 0.40, 0.44) and row 6 is `SVM + SMOTE + Weighted` (0.85, 0.77, 0.45, 0.33), whereas Table 5 (p. 9) and Fig. 7 (p. 9) report `BERT + Undersampling + Weighted` as (0.90, 0.77, 0.59, 0.50) and `BERT + Undersampling + Focal` as (0.91, 0.75, 0.40, 0.44). | We treat Tables 3, 4, 5 and the main text/abstract (which agree with Fig. 7) as the authoritative published numbers in `results/published/`. |
| **Class Weight Interaction in Hybrid (`Undersampling + Weighted`)** | Table 5 includes `BERT + Undersampling + Weighted` and `SVM + Weighted + Undersampling`. | When undersampling balances the training classes to equal counts ($N'_0 = N'_1 = N'_2$), computing weights *after* resampling yields $w_c = 1.0$, which would make `Undersampling + Weighted` identical to `Undersampling` alone. Therefore, in hybrid `Undersampling/Oversampling/SMOTE + Weighted` experiments, class weights $w_c$ are computed from the **original imbalanced training distribution** (pre-resampling) to retain cost-sensitive minority emphasis alongside data-level balancing. |
