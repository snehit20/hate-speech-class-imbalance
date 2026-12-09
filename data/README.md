# Dataset Setup Instructions

This project uses the **Hate Speech and Offensive Language Dataset** (Davidson et al., 2017) hosted on Kaggle:

- **Kaggle URL:** https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset
- **Original Citation:** Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). *Automated Hate Speech Detection and the Problem of Offensive Language*. ICWSM.

## Expected File Location

Download the dataset archive from Kaggle (requires accepting Kaggle dataset terms), extract it, and place the CSV file at:

```text
data/raw/labeled_data.csv
```

> **Note:** Raw and processed dataset CSV files are excluded by `.gitignore` so third-party data is never redistributed in GitHub commits.

## Expected Schema

The loader validates that the CSV contains at minimum:

- `tweet`: Raw tweet text (`str`)
- `class`: Integer class label in `{0, 1, 2}`:
  - `0`: Hate speech (minority class)
  - `1`: Offensive language (majority class)
  - `2`: Neither / neutral

Standard Davidson `labeled_data.csv` columns (`count`, `hate_speech`, `offensive_language`, `neither`, `class`, `tweet`) are supported automatically.

## Verifying the Dataset

Once `data/raw/labeled_data.csv` is in place, run:

```bash
python -m src.data.load_dataset --config config/config.yaml --save-processed
```

This validates columns, label mappings, missing/duplicate rows, computes the imbalance ratio $\rho = N_0 / \max(N_1, N_2)$, and saves stratified train/val/test splits into `data/processed/`.
