"""Unit tests for dataset loading, validation, and leak-free splitting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.load_dataset import (
    compute_class_distribution,
    load_raw_dataset,
    prepare_and_split_dataset,
    validate_raw_dataframe,
)


def _alpha_tag(i: int) -> str:
    return f"{chr(97 + (i // 26) % 26)}{chr(97 + i % 26)}"


def _sample_dataframe() -> pd.DataFrame:
    rows = []
    # Imbalanced sample: 10 hate (0), 40 offensive (1), 20 neutral (2)
    for i in range(10):
        rows.append({"tweet": f"Hate speech example {_alpha_tag(i)} #hate", "class": 0})
    for i in range(40):
        rows.append({"tweet": f"Offensive tweet sample {_alpha_tag(i)} @user", "class": 1})
    for i in range(20):
        rows.append({"tweet": f"Neutral normal message {_alpha_tag(i)} https://example.com", "class": 2})
    return pd.DataFrame(rows)


class TestDatasetLoader(unittest.TestCase):
    def test_missing_file_raises_helpful_error(self) -> None:
        with self.assertRaises(FileNotFoundError) as ctx:
            load_raw_dataset("nonexistent_path/labeled_data.csv")
        self.assertIn("kaggle.com", str(ctx.exception).lower())

    def test_validate_missing_columns(self) -> None:
        df = pd.DataFrame({"text": ["hello"], "label": [0]})
        with self.assertRaises(ValueError):
            validate_raw_dataframe(df)

    def test_validate_invalid_labels(self) -> None:
        df = pd.DataFrame({"tweet": ["a", "b"], "class": [0, 99]})
        with self.assertRaises(ValueError):
            validate_raw_dataframe(df)

    def test_compute_class_distribution_and_rho(self) -> None:
        df = _sample_dataframe()
        dist = compute_class_distribution(df["class"])
        self.assertEqual(dist["counts"], {0: 10, 1: 40, 2: 20})
        self.assertAlmostEqual(dist["imbalance_ratio_rho"], 10 / 40, places=5)

    def test_prepare_and_split_prevents_leakage(self) -> None:
        df = _sample_dataframe()
        # Add an exact duplicate that should be deduplicated before splitting
        dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        splits = prepare_and_split_dataset(
            dup_df,
            drop_duplicates=True,
            test_size=0.20,
            val_size=0.10,
            split_seed=42,
        )
        train_set = set(splits.train["clean_tweet"])
        val_set = set(splits.val["clean_tweet"])
        test_set = set(splits.test["clean_tweet"])

        self.assertEqual(len(train_set & test_set), 0)
        self.assertEqual(len(train_set & val_set), 0)
        self.assertEqual(len(val_set & test_set), 0)
        self.assertEqual(splits.summary["duplicates_dropped"], 1)

    def test_load_raw_dataset_from_csv(self) -> None:
        df = _sample_dataframe()
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "labeled_data.csv"
            df.to_csv(csv_path, index=False)
            loaded, stats = load_raw_dataset(csv_path)
            self.assertEqual(len(loaded), len(df))
            self.assertEqual(stats["observed_labels"], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
