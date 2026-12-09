"""Result comparison tables and evaluation visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def build_comparison_table(
    reproduced_csv: str | Path,
    published_csv: str | Path,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Merge reproduced metrics with published paper metrics and compute deltas."""
    rep_df = pd.read_csv(reproduced_csv)
    pub_df = pd.read_csv(published_csv)

    pub_cols = [
        "experiment_id",
        "method",
        "category",
        "accuracy",
        "macro_f1",
        "hate_recall",
        "hate_f1",
        "source_table",
    ]
    pub_renamed = pub_df[pub_cols].rename(
        columns={
            "accuracy": "pub_accuracy",
            "macro_f1": "pub_macro_f1",
            "hate_recall": "pub_hate_recall",
            "hate_f1": "pub_hate_f1",
        }
    )

    rep_cols = [
        "experiment_id",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "hate_precision",
        "hate_recall",
        "hate_f1",
    ]
    available_rep_cols = [c for c in rep_cols if c in rep_df.columns]
    rep_renamed = rep_df[available_rep_cols].rename(
        columns={
            "accuracy": "rep_accuracy",
            "macro_f1": "rep_macro_f1",
            "weighted_f1": "rep_weighted_f1",
            "hate_precision": "rep_hate_precision",
            "hate_recall": "rep_hate_recall",
            "hate_f1": "rep_hate_f1",
        }
    )

    merged = pd.merge(pub_renamed, rep_renamed, on="experiment_id", how="outer")
    for metric in ("accuracy", "macro_f1", "hate_recall", "hate_f1"):
        pub_col = f"pub_{metric}"
        rep_col = f"rep_{metric}"
        if pub_col in merged.columns and rep_col in merged.columns:
            merged[f"delta_{metric}"] = (merged[rep_col] - merged[pub_col]).round(4)

    if output_csv is not None:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(out, index=False)

    return merged


def plot_metric_comparison(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    xlabel: str,
    output_path: str | Path,
    label_col: str = "method",
) -> Path:
    """Create a horizontal bar chart ranking methods on a target metric."""
    valid = df.dropna(subset=[metric_col]).sort_values(by=metric_col, ascending=True)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig_height = max(4.5, 0.36 * len(valid) + 1.5)
    fig, ax = plt.subplots(figsize=(9.5, fig_height))
    colors = [
        "#2563eb" if "BERT" in str(m) else "#64748b" for m in valid[label_col]
    ]
    bars = ax.barh(valid[label_col], valid[metric_col], color=colors)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.2f}",
            va="center",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_published_vs_reproduced(
    comparison_df: pd.DataFrame,
    metric: str,
    title: str,
    output_path: str | Path,
) -> Path:
    """Grouped horizontal bar chart comparing published vs reproduced values."""
    pub_col = f"pub_{metric}"
    rep_col = f"rep_{metric}"
    valid = comparison_df.dropna(subset=[pub_col, rep_col]).copy()
    valid = valid.sort_values(by=rep_col, ascending=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    y_pos = range(len(valid))
    height = 0.38
    fig_height = max(5.0, 0.42 * len(valid) + 1.5)
    fig, ax = plt.subplots(figsize=(10.0, fig_height))

    ax.barh([y - height / 2 for y in y_pos], valid[pub_col], height=height, label="Published", color="#94a3b8")
    ax.barh([y + height / 2 for y in y_pos], valid[rep_col], height=height, label="Reproduced", color="#2563eb")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(valid["method"])
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_recall_f1_tradeoff(
    df: pd.DataFrame,
    output_path: str | Path,
    recall_col: str = "hate_recall",
    f1_col: str = "hate_f1",
    acc_col: str = "accuracy",
    label_col: str = "method",
    title: str = "Hate Recall vs. Hate F1 Trade-off",
) -> Path:
    """Bubble scatter plot matching Figure 6 of the paper."""
    valid = df.dropna(subset=[recall_col, f1_col, acc_col]).copy()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    for _, row in valid.iterrows():
        is_bert = "BERT" in str(row[label_col])
        color = "#2563eb" if is_bert else "#dc2626"
        marker = "o" if is_bert else "^"
        size = max(60.0, float(row[acc_col]) * 260.0)
        ax.scatter(
            row[recall_col],
            row[f1_col],
            s=size,
            c=color,
            marker=marker,
            alpha=0.75,
            edgecolors="black",
            linewidths=0.6,
        )
        ax.annotate(
            str(row[label_col]),
            (row[recall_col], row[f1_col]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.5,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.7)
    ax.set_xlabel("Hate Speech Recall")
    ax.set_ylabel("Hate Speech F1-Score")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_class_distribution(
    summary_or_json: dict[str, Any] | str | Path,
    output_path: str | Path,
    title: str = "Class Distribution (Kaggle Hate Speech Dataset)",
) -> Path:
    """Plot class counts and percentages from dataset_summary.json."""
    if isinstance(summary_or_json, (str, Path)):
        with Path(summary_or_json).open("r", encoding="utf-8") as fh:
            summary = json.load(fh)
    else:
        summary = summary_or_json

    dist = summary["full_distribution"]
    classes = dist["classes"]
    labels = [classes[k]["name"] for k in sorted(classes.keys())]
    counts = [classes[k]["count"] for k in sorted(classes.keys())]
    props = [classes[k]["proportion"] for k in sorted(classes.keys())]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar(labels, counts, color=["#dc2626", "#f59e0b", "#16a34a"])
    ax.set_ylabel("Number of Tweets")
    ax.set_title(f"{title} (Imbalance Ratio rho = {dist['imbalance_ratio_rho']:.4f})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, cnt, prop in zip(bars, counts, props):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.015,
            f"{cnt:,}\n({prop:.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylim(0, max(counts) * 1.18 if counts else 1)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def generate_all_charts(
    results_csv: str | Path,
    figures_dir: str | Path,
    prefix: str = "reproduced",
) -> list[Path]:
    """Generate Macro-F1, Hate Recall, Hate F1, and Trade-off charts from a results CSV."""
    df = pd.read_csv(results_csv)
    fig_dir = Path(figures_dir)
    created: list[Path] = []

    created.append(
        plot_metric_comparison(
            df,
            metric_col="macro_f1",
            title=f"Macro-F1 Comparison ({prefix.title()})",
            xlabel="Macro-F1",
            output_path=fig_dir / f"{prefix}_macro_f1_comparison.png",
        )
    )
    created.append(
        plot_metric_comparison(
            df,
            metric_col="hate_recall",
            title=f"Hate-Class Recall Comparison ({prefix.title()})",
            xlabel="Hate Recall",
            output_path=fig_dir / f"{prefix}_hate_recall_comparison.png",
        )
    )
    created.append(
        plot_metric_comparison(
            df,
            metric_col="hate_f1",
            title=f"Hate-Class F1 Comparison ({prefix.title()})",
            xlabel="Hate F1",
            output_path=fig_dir / f"{prefix}_hate_f1_comparison.png",
        )
    )
    created.append(
        plot_recall_f1_tradeoff(
            df,
            output_path=fig_dir / f"{prefix}_hate_recall_vs_f1_tradeoff.png",
            title=f"Hate Recall vs. Hate F1 Trade-off ({prefix.title()})",
        )
    )
    return created
