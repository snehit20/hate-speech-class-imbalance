# Reproducibility Guide

## 1. Environment Setup

Python 3.10+ (verified on Python 3.12.7 with CUDA 12.1 / PyTorch 2.5.1) is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Dataset Setup

1. Download the **Hate Speech and Offensive Language Dataset** from Kaggle:
   https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset
2. Place `labeled_data.csv` at:
   `data/raw/labeled_data.csv`
3. Validate and generate cached splits:
   ```bash
   python -m src.data.load_dataset --config config/config.yaml --save-processed
   ```

## 3. Running Experiments

All 21 configurations run across 3 seeds (`[42, 123, 456]`) defined in `config/config.yaml`.

### List All Experiments
```bash
python experiments/run_experiments.py --list
```

### Run Traditional ML Experiments (Fast, CPU)
```bash
python experiments/run_experiments.py --group ml
```

### Run Individual BERT Experiments (Recommended for GPU Scheduling)
```bash
python experiments/run_experiments.py --experiments bert_baseline
python experiments/run_experiments.py --experiments bert_undersampling
python experiments/run_experiments.py --experiments bert_oversampling
python experiments/run_experiments.py --experiments bert_smote
python experiments/run_experiments.py --experiments bert_weighted
python experiments/run_experiments.py --experiments bert_focal
python experiments/run_experiments.py --experiments bert_undersampling_weighted
python experiments/run_experiments.py --experiments bert_undersampling_focal
python experiments/run_experiments.py --experiments bert_oversampling_weighted
python experiments/run_experiments.py --experiments bert_focal_oversampling
python experiments/run_experiments.py --experiments bert_smote_weighted
python experiments/run_experiments.py --experiments bert_smote_focal
```

### Resume Interrupted Runs or Regenerate Charts Only
```bash
python experiments/run_experiments.py --group all --skip-existing
python experiments/run_experiments.py --aggregate-only
```

## 4. Determinism & Hardware Notes

- `src/utils/reproducibility.py` sets `PYTHONHASHSEED`, `random`, `numpy`, and `torch` / `cudnn` deterministic flags.
- Note that minor floating-point variations across GPU architectures or cuDNN versions can occur even with fixed seeds, which is why all results are averaged across 3 random seeds.
- Published paper reference tables remain frozen in `results/published/` and are never overwritten.
