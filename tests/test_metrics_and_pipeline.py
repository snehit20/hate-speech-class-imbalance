"""Unit tests for evaluation metrics and ML pipeline smoke test."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.load_dataset import prepare_and_split_dataset
from src.evaluation.metrics import aggregate_seed_metrics, compute_classification_metrics
from src.training.train_ml import run_ml_experiment
from src.utils.config import load_config


class TestMetricsAndPipeline(unittest.TestCase):
    def test_compute_classification_metrics_exact(self) -> None:
        # 2 hate (1 TP, 1 FN), 2 offensive (2 TP), 2 neutral (1 TP, 1 FP from hate)
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 2, 1, 1, 2, 2]
        m = compute_classification_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["accuracy"], 5 / 6, places=5)
        self.assertAlmostEqual(m["hate_precision"], 1.0, places=5)
        self.assertAlmostEqual(m["hate_recall"], 0.5, places=5)
        self.assertAlmostEqual(m["hate_f1"], 2 / 3, places=5)
        self.assertEqual(m["confusion_matrix"][0], [1, 0, 1])

    def test_aggregate_seed_metrics(self) -> None:
        s1 = {
            "accuracy": 0.80,
            "macro_precision": 0.70,
            "macro_recall": 0.70,
            "macro_f1": 0.70,
            "weighted_precision": 0.80,
            "weighted_recall": 0.80,
            "weighted_f1": 0.80,
            "hate_precision": 0.50,
            "hate_recall": 0.60,
            "hate_f1": 0.55,
        }
        s2 = {k: v + 0.10 for k, v in s1.items()}
        agg = aggregate_seed_metrics([s1, s2])
        self.assertAlmostEqual(agg["accuracy"], 0.85, places=5)
        self.assertAlmostEqual(agg["hate_recall"], 0.65, places=5)
        self.assertAlmostEqual(agg["accuracy_std"], 0.05, places=5)

    def test_ml_pipeline_smoke_test(self) -> None:
        rows = []
        for i in range(15):
            tag = f"{chr(97 + i // 26)}{chr(97 + i % 26)}"
            rows.append({"tweet": f"hateful slur attack target group {tag}", "class": 0})
        for i in range(45):
            tag = f"{chr(97 + i // 26)}{chr(97 + i % 26)}"
            rows.append({"tweet": f"rude offensive insult curse word {tag}", "class": 1})
        for i in range(30):
            tag = f"{chr(97 + i // 26)}{chr(97 + i % 26)}"
            rows.append({"tweet": f"neutral weather sports food update {tag}", "class": 2})

        splits = prepare_and_split_dataset(pd.DataFrame(rows), test_size=0.20, val_size=0.10, split_seed=42)
        cfg = load_config("config/config.yaml")
        cfg["tfidf"]["min_df"] = 1

        exp_spec = {
            "experiment_id": "svm_weighted_undersampling",
            "method": "SVM + Weighted + Undersampling",
            "category": "hybrid",
            "model": "svm",
            "data_imbalance": "undersampling",
            "model_imbalance": "weighted",
        }

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_ml_experiment(exp_spec, splits, cfg, seeds=[42, 123], output_dir=tmp)
            self.assertEqual(summary["num_seeds"], 2)
            self.assertTrue((Path(tmp) / "svm_weighted_undersampling" / "summary.json").exists())
            self.assertTrue((Path(tmp) / "svm_weighted_undersampling" / "confusion_matrix_mean.png").exists())


if __name__ == "__main__":
    unittest.main()
