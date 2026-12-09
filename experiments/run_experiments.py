"""Experiment registry and CLI runner reproducing all paper configurations."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import pandas as pd

# Allow running directly as `python experiments/run_experiments.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_dataset import load_or_prepare_splits
from src.evaluation.comparison import (
    build_comparison_table,
    generate_all_charts,
    plot_class_distribution,
    plot_published_vs_reproduced,
)
from src.training.train_ml import run_ml_experiment
from src.training.train_transformer import run_transformer_experiment
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Complete catalog of baselines + Tables 3, 4, and 5 from the paper.
PAPER_EXPERIMENTS: list[dict[str, Any]] = [
    # Section 4.1 Baselines
    {
        "experiment_id": "lr_baseline",
        "method": "Logistic Regression + Baseline",
        "category": "baseline",
        "model": "logistic_regression",
        "data_imbalance": "none",
        "model_imbalance": "none",
    },
    {
        "experiment_id": "svm_baseline",
        "method": "SVM + Baseline",
        "category": "baseline",
        "model": "svm",
        "data_imbalance": "none",
        "model_imbalance": "none",
    },
    {
        "experiment_id": "bert_baseline",
        "method": "BERT + Baseline",
        "category": "baseline",
        "model": "bert",
        "data_imbalance": "none",
        "model_imbalance": "none",
    },
    # Table 3: Data-Level Techniques
    {
        "experiment_id": "svm_undersampling",
        "method": "SVM + Undersampling",
        "category": "data_level",
        "model": "svm",
        "data_imbalance": "undersampling",
        "model_imbalance": "none",
    },
    {
        "experiment_id": "svm_oversampling",
        "method": "SVM + Oversampling",
        "category": "data_level",
        "model": "svm",
        "data_imbalance": "oversampling",
        "model_imbalance": "none",
    },
    {
        "experiment_id": "svm_smote",
        "method": "SVM + SMOTE",
        "category": "data_level",
        "model": "svm",
        "data_imbalance": "smote",
        "model_imbalance": "none",
    },
    {
        "experiment_id": "bert_smote",
        "method": "BERT + SMOTE",
        "category": "data_level",
        "model": "bert",
        "data_imbalance": "smote",
        "model_imbalance": "none",
    },
    {
        "experiment_id": "bert_undersampling",
        "method": "BERT + Undersampling",
        "category": "data_level",
        "model": "bert",
        "data_imbalance": "undersampling",
        "model_imbalance": "none",
    },
    {
        "experiment_id": "bert_oversampling",
        "method": "BERT + Oversampling",
        "category": "data_level",
        "model": "bert",
        "data_imbalance": "oversampling",
        "model_imbalance": "none",
    },
    # Table 4: Model-Level Techniques
    {
        "experiment_id": "svm_weighted",
        "method": "SVM + Weighted Loss",
        "category": "model_level",
        "model": "svm",
        "data_imbalance": "none",
        "model_imbalance": "weighted",
    },
    {
        "experiment_id": "bert_weighted",
        "method": "BERT + Weighted Loss",
        "category": "model_level",
        "model": "bert",
        "data_imbalance": "none",
        "model_imbalance": "weighted",
    },
    {
        "experiment_id": "bert_focal",
        "method": "BERT + Focal Loss",
        "category": "model_level",
        "model": "bert",
        "data_imbalance": "none",
        "model_imbalance": "focal",
    },
    # Table 5: Hybrid Techniques
    {
        "experiment_id": "svm_weighted_undersampling",
        "method": "SVM + Weighted + Undersampling",
        "category": "hybrid",
        "model": "svm",
        "data_imbalance": "undersampling",
        "model_imbalance": "weighted",
    },
    {
        "experiment_id": "bert_focal_oversampling",
        "method": "BERT + Focal + Oversampling",
        "category": "hybrid",
        "model": "bert",
        "data_imbalance": "oversampling",
        "model_imbalance": "focal",
    },
    {
        "experiment_id": "svm_oversampling_weighted",
        "method": "SVM + Oversampling + Weighted",
        "category": "hybrid",
        "model": "svm",
        "data_imbalance": "oversampling",
        "model_imbalance": "weighted",
    },
    {
        "experiment_id": "bert_oversampling_weighted",
        "method": "BERT + Oversampling + Weighted",
        "category": "hybrid",
        "model": "bert",
        "data_imbalance": "oversampling",
        "model_imbalance": "weighted",
    },
    {
        "experiment_id": "bert_undersampling_focal",
        "method": "BERT + Undersampling + Focal",
        "category": "hybrid",
        "model": "bert",
        "data_imbalance": "undersampling",
        "model_imbalance": "focal",
    },
    {
        "experiment_id": "bert_undersampling_weighted",
        "method": "BERT + Undersampling + Weighted",
        "category": "hybrid",
        "model": "bert",
        "data_imbalance": "undersampling",
        "model_imbalance": "weighted",
    },
    {
        "experiment_id": "svm_smote_weighted",
        "method": "SVM + SMOTE + Weighted",
        "category": "hybrid",
        "model": "svm",
        "data_imbalance": "smote",
        "model_imbalance": "weighted",
    },
    {
        "experiment_id": "bert_smote_focal",
        "method": "BERT + SMOTE + Focal",
        "category": "hybrid",
        "model": "bert",
        "data_imbalance": "smote",
        "model_imbalance": "focal",
    },
    {
        "experiment_id": "bert_smote_weighted",
        "method": "BERT + SMOTE + Weighted",
        "category": "hybrid",
        "model": "bert",
        "data_imbalance": "smote",
        "model_imbalance": "weighted",
    },
]


def _maybe_log_mlflow(summary: dict[str, Any], config: dict[str, Any]) -> None:
    """Optionally log experiment summary to MLflow when enabled and installed."""
    mlflow_cfg = config.get("mlflow", {})
    if not mlflow_cfg.get("enabled", False):
        return
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow.enabled=True in config, but mlflow is not installed.")
        return

    mlflow.set_tracking_uri(str(mlflow_cfg.get("tracking_uri", "mlruns")))
    mlflow.set_experiment(str(mlflow_cfg.get("experiment_name", "hate_speech_reproduction")))
    with mlflow.start_run(run_name=summary["experiment_id"]):
        mlflow.log_params(
            {
                "experiment_id": summary["experiment_id"],
                "model": summary["model"],
                "data_imbalance": summary["data_imbalance"],
                "model_imbalance": summary["model_imbalance"],
                "seeds": str(summary.get("seeds", [])),
            }
        )
        for metric_key in (
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "hate_precision",
            "hate_recall",
            "hate_f1",
        ):
            if metric_key in summary:
                mlflow.log_metric(metric_key, float(summary[metric_key]))


def _select_experiments(
    experiment_ids: list[str] | None,
    group: str,
) -> list[dict[str, Any]]:
    """Filter PAPER_EXPERIMENTS by explicit IDs or group name."""
    if experiment_ids:
        by_id = {exp["experiment_id"]: exp for exp in PAPER_EXPERIMENTS}
        unknown = [eid for eid in experiment_ids if eid not in by_id]
        if unknown:
            raise ValueError(f"Unknown experiment ID(s): {unknown}. Run with --list to view valid IDs.")
        return [by_id[eid] for eid in experiment_ids]

    if group == "all":
        return list(PAPER_EXPERIMENTS)
    if group == "ml":
        return [e for e in PAPER_EXPERIMENTS if e["model"] in {"svm", "logistic_regression"}]
    if group == "bert":
        return [e for e in PAPER_EXPERIMENTS if e["model"] == "bert"]
    if group in {"baseline", "data_level", "model_level", "hybrid"}:
        return [e for e in PAPER_EXPERIMENTS if e["category"] == group]

    raise ValueError(f"Unsupported group: '{group}'")


def aggregate_and_save_reports(config: dict[str, Any]) -> None:
    """Aggregate all completed reproduced summaries into CSV/JSON tables and figures."""
    reproduced_dir = Path(config["paths"]["results_reproduced_dir"])
    tables_dir = Path(config["paths"]["tables_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])
    published_csv = Path(config["paths"]["results_published_dir"]) / "published_results.csv"

    summaries: list[dict[str, Any]] = []
    for exp in PAPER_EXPERIMENTS:
        summary_file = reproduced_dir / exp["experiment_id"] / "summary.json"
        if summary_file.exists():
            with summary_file.open("r", encoding="utf-8") as fh:
                summaries.append(json.load(fh))

    if not summaries:
        logger.warning("No reproduced experiment summaries found in %s", reproduced_dir)
        return

    reproduced_csv = reproduced_dir / "reproduced_results.csv"
    reproduced_json = reproduced_dir / "reproduced_results.json"

    flat_rows = []
    for s in summaries:
        flat_rows.append(
            {
                "experiment_id": s["experiment_id"],
                "method": s["method"],
                "category": s["category"],
                "model": s["model"],
                "data_imbalance": s["data_imbalance"],
                "model_imbalance": s["model_imbalance"],
                "num_seeds": s.get("num_seeds", 0),
                "accuracy": round(float(s["accuracy"]), 4),
                "accuracy_std": round(float(s.get("accuracy_std", 0.0)), 4),
                "macro_f1": round(float(s["macro_f1"]), 4),
                "macro_f1_std": round(float(s.get("macro_f1_std", 0.0)), 4),
                "weighted_f1": round(float(s["weighted_f1"]), 4),
                "hate_precision": round(float(s["hate_precision"]), 4),
                "hate_recall": round(float(s["hate_recall"]), 4),
                "hate_recall_std": round(float(s.get("hate_recall_std", 0.0)), 4),
                "hate_f1": round(float(s["hate_f1"]), 4),
                "hate_f1_std": round(float(s.get("hate_f1_std", 0.0)), 4),
            }
        )

    pd.DataFrame(flat_rows).to_csv(reproduced_csv, index=False)
    with reproduced_json.open("w", encoding="utf-8") as fh:
        json.dump({"results": flat_rows}, fh, indent=2)

    generate_all_charts(reproduced_csv, figures_dir, prefix="reproduced")

    if published_csv.exists():
        comp_df = build_comparison_table(
            reproduced_csv=reproduced_csv,
            published_csv=published_csv,
            output_csv=tables_dir / "published_vs_reproduced.csv",
        )
        plot_published_vs_reproduced(
            comp_df,
            metric="macro_f1",
            title="Published vs. Reproduced Macro-F1",
            output_path=figures_dir / "comparison_macro_f1.png",
        )
        plot_published_vs_reproduced(
            comp_df,
            metric="hate_f1",
            title="Published vs. Reproduced Hate-Class F1",
            output_path=figures_dir / "comparison_hate_f1.png",
        )
        plot_published_vs_reproduced(
            comp_df,
            metric="hate_recall",
            title="Published vs. Reproduced Hate-Class Recall",
            output_path=figures_dir / "comparison_hate_recall.png",
        )

    summary_json = Path(config["paths"]["processed_dir"]) / "dataset_summary.json"
    if summary_json.exists():
        plot_class_distribution(
            summary_json,
            output_path=figures_dir / "dataset_class_distribution.png",
        )

    logger.info("Saved aggregated tables and charts to %s and %s", tables_dir, figures_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run paper reproduction experiments (TF-IDF+SVM, Logistic Regression, and BERT)."
    )
    parser.add_argument("--config", default="config/config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Specific experiment IDs to run (e.g. svm_baseline bert_undersampling_weighted).",
    )
    parser.add_argument(
        "--group",
        default="all",
        choices=["all", "ml", "bert", "baseline", "data_level", "model_level", "hybrid"],
        help="Run a predefined group of experiments when --experiments is not passed.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Override random seeds from config (default: [42, 123, 456]).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip experiments that already have a summary.json output.",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Only aggregate existing results and regenerate tables/charts.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all 21 paper experiment IDs and exit.",
    )
    args = parser.parse_args()

    if args.list:
        print("Available Paper Experiments:")
        for idx, exp in enumerate(PAPER_EXPERIMENTS, start=1):
            print(
                f"  {idx:2d}. {exp['experiment_id']:<28} "
                f"[{exp['category']:<11}] {exp['method']}"
            )
        return

    config = load_config(args.config)
    if args.aggregate_only:
        aggregate_and_save_reports(config)
        return

    splits = load_or_prepare_splits(config, save_processed=True)
    selected = _select_experiments(args.experiments, args.group)
    reproduced_dir = Path(config["paths"]["results_reproduced_dir"])

    for exp in selected:
        exp_summary_path = reproduced_dir / exp["experiment_id"] / "summary.json"
        if args.skip_existing and exp_summary_path.exists():
            logger.info("Skipping existing experiment: %s", exp["experiment_id"])
            continue

        if exp["model"] in {"svm", "logistic_regression"}:
            summary = run_ml_experiment(exp, splits, config, seeds=args.seeds)
        elif exp["model"] == "bert":
            summary = run_transformer_experiment(exp, splits, config, seeds=args.seeds)
        else:
            raise ValueError(f"Unknown model type in registry: {exp['model']}")

        _maybe_log_mlflow(summary, config)

    aggregate_and_save_reports(config)


if __name__ == "__main__":
    main()
