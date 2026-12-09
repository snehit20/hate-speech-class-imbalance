"""Confusion matrix generation and visualization utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def save_confusion_matrix_plot(
    cm: np.ndarray | list[list[int]],
    output_path: str | Path,
    title: str = "Confusion Matrix",
    class_labels: tuple[str, ...] = ("Hate (0)", "Offensive (1)", "Neutral (2)"),
    normalize: bool = True,
) -> Path:
    """Save a confusion matrix heatmap PNG to output_path."""
    cm_arr = np.asarray(cm, dtype=float)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        norm_arr = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums != 0)
        annot = np.empty_like(cm_arr, dtype=object)
        for i in range(cm_arr.shape[0]):
            for j in range(cm_arr.shape[1]):
                annot[i, j] = f"{int(cm_arr[i, j])}\n({norm_arr[i, j]:.1%})"
        sns.heatmap(
            norm_arr,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=class_labels,
            yticklabels=class_labels,
            ax=ax,
        )
    else:
        sns.heatmap(
            cm_arr.astype(int),
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_labels,
            yticklabels=class_labels,
            ax=ax,
        )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
