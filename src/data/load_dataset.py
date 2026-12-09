"""Dataset loader, schema validator, and leak-free stratified splitter.

Supports the Kaggle Hate Speech and Offensive Language Dataset
(Davidson et al., 2017): `data/raw/labeled_data.csv`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing.text_preprocessing import (
    PreprocessingConfig,
    clean_tweet,
    config_from_dict,
)
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_LABEL_NAMES: dict[int, str] = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither / Neutral",
}


@dataclass(frozen=True)
class DatasetSplits:
    """Container holding stratified train, validation, and test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    summary: dict[str, Any]


def validate_raw_dataframe(
    df: pd.DataFrame,
    text_column: str = "tweet",
    label_column: str = "class",
    expected_labels: tuple[int, ...] | list[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Validate required columns, label values, missing values, and duplicates."""
    required = {text_column, label_column}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required column(s): {sorted(missing_cols)}. "
            f"Found columns: {list(df.columns)}"
        )

    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    missing_text = int(df[text_column].isna().sum())
    missing_label = int(df[label_column].isna().sum())
    duplicate_rows = int(df.duplicated(subset=[text_column, label_column]).sum())
    duplicate_texts = int(df.duplicated(subset=[text_column]).sum())

    non_null_labels = df[label_column].dropna()
    try:
        numeric_labels = pd.to_numeric(non_null_labels, errors="raise").astype(int)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Column '{label_column}' contains non-integer values.") from exc

    observed_labels = set(numeric_labels.unique().tolist())
    allowed = set(int(x) for x in expected_labels)
    unexpected = observed_labels - allowed
    if unexpected:
        raise ValueError(
            f"Unexpected label values {sorted(unexpected)} in '{label_column}'. "
            f"Expected subset of {sorted(allowed)}."
        )

    return {
        "raw_rows": int(len(df)),
        "missing_text": missing_text,
        "missing_label": missing_label,
        "duplicate_pairs": duplicate_rows,
        "duplicate_texts": duplicate_texts,
        "observed_labels": sorted(observed_labels),
    }


def compute_class_distribution(
    labels: pd.Series,
    label_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute class counts, proportions, and minority imbalance ratio (Eq. 3)."""
    names = label_names or DEFAULT_LABEL_NAMES
    counts_raw = labels.astype(int).value_counts().to_dict()
    total = int(len(labels))
    counts = {int(k): int(counts_raw.get(k, 0)) for k in sorted(names.keys())}

    n0 = counts.get(0, 0)
    maj_max = max(counts.get(1, 0), counts.get(2, 0))
    imbalance_ratio = float(n0 / maj_max) if maj_max > 0 else 0.0

    distribution = {}
    for cls_id, cnt in counts.items():
        distribution[str(cls_id)] = {
            "name": names.get(cls_id, str(cls_id)),
            "count": cnt,
            "proportion": round(cnt / total, 6) if total > 0 else 0.0,
        }

    return {
        "total": total,
        "counts": counts,
        "imbalance_ratio_rho": round(imbalance_ratio, 6),
        "classes": distribution,
    }


def load_raw_dataset(
    csv_path: str | Path,
    text_column: str = "tweet",
    label_column: str = "class",
    expected_labels: tuple[int, ...] | list[int] = (0, 1, 2),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate raw Kaggle Hate Speech dataset CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found at '{path}'.\n"
            "Download 'Hate Speech and Offensive Language Dataset' from:\n"
            "  https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset\n"
            "and place `labeled_data.csv` at `data/raw/labeled_data.csv` (see data/README.md)."
        )

    df = pd.read_csv(path)
    validation_stats = validate_raw_dataframe(
        df,
        text_column=text_column,
        label_column=label_column,
        expected_labels=expected_labels,
    )
    logger.info(
        "Loaded raw dataset from %s (%d rows, %d missing texts, %d duplicate texts).",
        path,
        validation_stats["raw_rows"],
        validation_stats["missing_text"],
        validation_stats["duplicate_texts"],
    )
    return df, validation_stats


def prepare_and_split_dataset(
    df: pd.DataFrame,
    text_column: str = "tweet",
    label_column: str = "class",
    prep_config: PreprocessingConfig | None = None,
    drop_duplicates: bool = True,
    test_size: float = 0.20,
    val_size: float = 0.10,
    split_seed: int = 42,
    label_names: dict[int, str] | None = None,
    validation_stats: dict[str, Any] | None = None,
) -> DatasetSplits:
    """Clean dataset, deduplicate, and create leak-free stratified train/val/test splits."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    if not (0.0 <= val_size < 1.0) or (test_size + val_size >= 1.0):
        raise ValueError(f"Invalid val_size={val_size} with test_size={test_size}")

    working = df[[text_column, label_column]].copy()
    working = working.dropna(subset=[text_column, label_column]).reset_index(drop=True)
    working[label_column] = pd.to_numeric(working[label_column]).astype(int)
    working = working.rename(columns={text_column: "raw_tweet", label_column: "label"})

    resolved_prep = prep_config or PreprocessingConfig()
    working["clean_tweet"] = working["raw_tweet"].map(lambda t: clean_tweet(t, resolved_prep))

    empty_after_clean = int((working["clean_tweet"].str.len() == 0).sum())
    working = working[working["clean_tweet"].str.len() > 0].reset_index(drop=True)

    dropped_dups = 0
    if drop_duplicates:
        before = len(working)
        # Deduplicate on normalized text to avoid cross-split leakage of identical cleaned tweets
        working = working.drop_duplicates(subset=["clean_tweet"], keep="first").reset_index(drop=True)
        dropped_dups = before - len(working)

    full_dist = compute_class_distribution(working["label"], label_names=label_names)

    train_val_df, test_df = train_test_split(
        working,
        test_size=test_size,
        stratify=working["label"],
        random_state=split_seed,
    )

    if val_size > 0.0:
        relative_val_size = val_size / (1.0 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=relative_val_size,
            stratify=train_val_df["label"],
            random_state=split_seed,
        )
    else:
        train_df = train_val_df
        val_df = working.iloc[0:0].copy()

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Leakage verification
    train_texts = set(train_df["clean_tweet"])
    val_texts = set(val_df["clean_tweet"])
    test_texts = set(test_df["clean_tweet"])
    if (train_texts & test_texts) or (train_texts & val_texts) or (val_texts & test_texts):
        raise AssertionError("Detected text overlap across train/val/test splits.")

    summary = {
        "validation": validation_stats or {},
        "empty_after_cleaning_dropped": empty_after_clean,
        "duplicates_dropped": dropped_dups,
        "cleaned_total_rows": int(len(working)),
        "full_distribution": full_dist,
        "splits": {
            "train": compute_class_distribution(train_df["label"], label_names=label_names),
            "val": compute_class_distribution(val_df["label"], label_names=label_names),
            "test": compute_class_distribution(test_df["label"], label_names=label_names),
        },
        "split_config": {
            "test_size": test_size,
            "val_size": val_size,
            "split_seed": split_seed,
            "drop_duplicates": drop_duplicates,
        },
    }

    logger.info(
        "Prepared dataset: total=%d | train=%d, val=%d, test=%d | rho=%.4f",
        len(working),
        len(train_df),
        len(val_df),
        len(test_df),
        full_dist["imbalance_ratio_rho"],
    )
    return DatasetSplits(train=train_df, val=val_df, test=test_df, summary=summary)


def save_processed_splits(splits: DatasetSplits, output_dir: str | Path) -> Path:
    """Save train, val, test CSVs and dataset summary JSON into output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits.train.to_csv(out / "train.csv", index=False)
    splits.val.to_csv(out / "val.csv", index=False)
    splits.test.to_csv(out / "test.csv", index=False)
    with (out / "dataset_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(splits.summary, fh, indent=2)
    logger.info("Saved processed splits to %s", out)
    return out


def load_or_prepare_splits(config: dict[str, Any], save_processed: bool = True) -> DatasetSplits:
    """Load processed splits if already cached, otherwise build from raw CSV."""
    paths_cfg = config["paths"]
    ds_cfg = config["dataset"]
    split_cfg = ds_cfg["split"]
    processed_dir = Path(paths_cfg["processed_dir"])

    train_path = processed_dir / "train.csv"
    val_path = processed_dir / "val.csv"
    test_path = processed_dir / "test.csv"
    summary_path = processed_dir / "dataset_summary.json"

    if train_path.exists() and val_path.exists() and test_path.exists() and summary_path.exists():
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        with summary_path.open("r", encoding="utf-8") as fh:
            summary = json.load(fh)
        logger.info("Loaded cached processed splits from %s", processed_dir)
        return DatasetSplits(train=train_df, val=val_df, test=test_df, summary=summary)

    raw_df, validation_stats = load_raw_dataset(
        csv_path=paths_cfg["raw_data"],
        text_column=ds_cfg["text_column"],
        label_column=ds_cfg["label_column"],
        expected_labels=ds_cfg["expected_labels"],
    )
    label_names = {int(k): v for k, v in ds_cfg.get("label_names", DEFAULT_LABEL_NAMES).items()}
    splits = prepare_and_split_dataset(
        df=raw_df,
        text_column=ds_cfg["text_column"],
        label_column=ds_cfg["label_column"],
        prep_config=config_from_dict(config),
        drop_duplicates=bool(ds_cfg.get("drop_duplicates", True)),
        test_size=float(split_cfg["test_size"]),
        val_size=float(split_cfg["val_size"]),
        split_seed=int(split_cfg["split_seed"]),
        label_names=label_names,
        validation_stats=validation_stats,
    )
    if save_processed:
        save_processed_splits(splits, processed_dir)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate, preprocess, and split the dataset.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--save-processed",
        action="store_true",
        help="Persist processed train/val/test CSVs and summary JSON.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    splits = load_or_prepare_splits(cfg, save_processed=args.save_processed)
    print(json.dumps(splits.summary, indent=2))


if __name__ == "__main__":
    main()
