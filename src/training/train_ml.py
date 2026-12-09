"""Training and evaluation pipeline for TF-IDF + SVM / Logistic Regression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.load_dataset import DatasetSplits
from src.evaluation.confusion_matrix import save_confusion_matrix_plot
from src.evaluation.metrics import aggregate_seed_metrics, compute_classification_metrics
from src.imbalance.imbalance_methods import compute_class_weight_dict, resample_features
from src.models.traditional_ml import (
    build_linear_svm,
    build_logistic_regression,
    build_tfidf_vectorizer,
)
from src.utils.logging import get_logger
from src.utils.reproducibility import set_seed

logger = get_logger(__name__)


def run_ml_experiment(
    experiment_spec: dict[str, Any],
    splits: DatasetSplits,
    config: dict[str, Any],
    seeds: list[int] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run a traditional ML experiment across multiple seeds and persist outputs."""
    exp_id = experiment_spec["experiment_id"]
    model_type = experiment_spec["model"]
    data_imbalance = experiment_spec["data_imbalance"]
    model_imbalance = experiment_spec["model_imbalance"]
    run_seeds = seeds or list(config["experiments"]["seeds"])

    results_root = Path(output_dir or config["paths"]["results_reproduced_dir"])
    exp_dir = results_root / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_texts = splits.train["clean_tweet"].astype(str).tolist()
    y_train_orig = splits.train["label"].to_numpy(dtype=int)
    val_texts = splits.val["clean_tweet"].astype(str).tolist() if not splits.val.empty else []
    y_val = splits.val["label"].to_numpy(dtype=int) if not splits.val.empty else np.array([], dtype=int)
    test_texts = splits.test["clean_tweet"].astype(str).tolist()
    y_test = splits.test["label"].to_numpy(dtype=int)

    # Fit TF-IDF strictly on the training split (matches Fig. 1 and prevents leakage)
    vectorizer = build_tfidf_vectorizer(config)
    X_train_tfidf = vectorizer.fit_transform(train_texts)
    X_val_tfidf = vectorizer.transform(val_texts) if val_texts else None
    X_test_tfidf = vectorizer.transform(test_texts)

    orig_class_weights = compute_class_weight_dict(y_train_orig)
    smote_k = int(config["imbalance"].get("smote_k_neighbors", 5))
    use_orig_weights = bool(config["imbalance"].get("hybrid_weights_from_original_train", True))

    seed_metrics_list: list[dict[str, Any]] = []
    label_names = {int(k): v for k, v in config["dataset"]["label_names"].items()}

    for seed in run_seeds:
        set_seed(seed)
        X_res, y_res = resample_features(
            X_train_tfidf,
            y_train_orig,
            strategy=data_imbalance,
            random_state=seed,
            smote_k_neighbors=smote_k,
        )

        if model_imbalance == "weighted":
            class_weight = (
                orig_class_weights
                if (use_orig_weights or data_imbalance == "none")
                else compute_class_weight_dict(y_res)
            )
        elif model_imbalance == "none":
            class_weight = None
        else:
            raise ValueError(f"Unsupported model_imbalance '{model_imbalance}' for traditional ML.")

        if model_type == "svm":
            svm_cfg = config["models"]["svm"]
            clf = build_linear_svm(
                C=float(svm_cfg["C"]),
                class_weight=class_weight,
                max_iter=int(svm_cfg.get("max_iter", 5000)),
                random_state=seed,
            )
        elif model_type == "logistic_regression":
            lr_cfg = config["models"]["logistic_regression"]
            clf = build_logistic_regression(
                C=float(lr_cfg["C"]),
                class_weight=class_weight,
                max_iter=int(lr_cfg.get("max_iter", 1000)),
                solver=str(lr_cfg.get("solver", "lbfgs")),
                random_state=seed,
            )
        else:
            raise ValueError(f"Unsupported traditional ML model_type: '{model_type}'")

        clf.fit(X_res, y_res)
        y_pred_test = clf.predict(X_test_tfidf)
        metrics = compute_classification_metrics(y_test, y_pred_test, class_names=label_names)
        metrics["seed"] = int(seed)
        metrics["train_samples_after_resampling"] = int(len(y_res))

        if X_val_tfidf is not None and len(y_val) > 0:
            y_pred_val = clf.predict(X_val_tfidf)
            val_metrics = compute_classification_metrics(y_val, y_pred_val, class_names=label_names)
            metrics["val_macro_f1"] = val_metrics["macro_f1"]
            metrics["val_hate_recall"] = val_metrics["hate_recall"]

        seed_metrics_list.append(metrics)

        # Save seed predictions & confusion matrix
        seed_dir = exp_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"y_true": y_test, "y_pred": y_pred_test}).to_csv(
            seed_dir / "test_predictions.csv", index=False
        )
        with (seed_dir / "metrics.json").open("w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        save_confusion_matrix_plot(
            metrics["confusion_matrix"],
            seed_dir / "confusion_matrix.png",
            title=f"{experiment_spec['method']} (Seed {seed})",
        )

        logger.info(
            "[%s | seed=%d] acc=%.4f macro_f1=%.4f hate_recall=%.4f hate_f1=%.4f",
            exp_id,
            seed,
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["hate_recall"],
            metrics["hate_f1"],
        )

    agg = aggregate_seed_metrics(seed_metrics_list)
    summary = {
        **experiment_spec,
        **agg,
        "seeds": run_seeds,
        "tfidf_vocab_size": int(len(vectorizer.vocabulary_)),
        "per_seed": [
            {
                "seed": m["seed"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "hate_precision": m["hate_precision"],
                "hate_recall": m["hate_recall"],
                "hate_f1": m["hate_f1"],
            }
            for m in seed_metrics_list
        ],
    }

    # Aggregate confusion matrix across seeds (mean counts rounded for display)
    mean_cm = np.mean([np.asarray(m["confusion_matrix"], dtype=float) for m in seed_metrics_list], axis=0)
    save_confusion_matrix_plot(
        mean_cm,
        exp_dir / "confusion_matrix_mean.png",
        title=f"{experiment_spec['method']} (Mean over {len(run_seeds)} seeds)",
    )

    with (exp_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary
