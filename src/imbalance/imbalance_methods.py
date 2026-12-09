"""Class imbalance handling techniques (Equations 4, 5, and 6 of the paper).

Data-level techniques:
- Random Undersampling (majority classes reduced to N_min = N_0)
- Random Oversampling (minority/smaller classes replicated to N_max = max(N_1, N_2))
- SMOTE (synthetic interpolation in continuous/sparse feature space, Eq. 4)

Model-level techniques:
- Class-weighted loss weights w_c = N_total / (|C| * N_c) (Eq. 5)
- Multi-class Focal Loss (Eq. 6)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors

try:
    from imblearn.over_sampling import SMOTE as ImblearnSMOTE
    from imblearn.over_sampling import RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler

    _HAS_IMBLEARN = True
except ImportError:
    _HAS_IMBLEARN = False


def compute_balanced_class_weights(
    y: np.ndarray,
    num_classes: int = 3,
) -> np.ndarray:
    """Compute Eq. (5) class weights: w_c = N_total / (|C| * N_c)."""
    y_arr = np.asarray(y, dtype=int)
    if y_arr.size == 0:
        raise ValueError("Cannot compute class weights on an empty label array.")

    counts = np.bincount(y_arr, minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError(f"All {num_classes} classes must be present; got counts={counts.tolist()}")

    n_total = float(len(y_arr))
    weights = n_total / (float(num_classes) * counts.astype(np.float64))
    return weights.astype(np.float32)


def compute_class_weight_dict(y: np.ndarray, num_classes: int = 3) -> dict[int, float]:
    """Return {class_id: weight} dictionary using Eq. (5)."""
    weights = compute_balanced_class_weights(y, num_classes=num_classes)
    return {idx: float(w) for idx, w in enumerate(weights)}


def get_undersampling_indices(y: np.ndarray, random_state: int = 42) -> np.ndarray:
    """Return balanced indices via random undersampling to N_min = N_0."""
    y_arr = np.asarray(y, dtype=int)
    if _HAS_IMBLEARN:
        rus = RandomUnderSampler(sampling_strategy="not minority", random_state=random_state)
        idx = np.arange(len(y_arr)).reshape(-1, 1)
        resampled_idx, _ = rus.fit_resample(idx, y_arr)
        return resampled_idx.ravel()

    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y_arr, return_counts=True)
    n_min = int(counts.min())
    selected = []
    for cls in classes:
        cls_indices = np.where(y_arr == cls)[0]
        if len(cls_indices) > n_min:
            chosen = rng.choice(cls_indices, size=n_min, replace=False)
        else:
            chosen = cls_indices
        selected.append(chosen)
    merged = np.concatenate(selected)
    rng.shuffle(merged)
    return merged


def get_oversampling_indices(y: np.ndarray, random_state: int = 42) -> np.ndarray:
    """Return balanced indices via random oversampling to N_max = max(N_c)."""
    y_arr = np.asarray(y, dtype=int)
    if _HAS_IMBLEARN:
        ros = RandomOverSampler(sampling_strategy="not majority", random_state=random_state)
        idx = np.arange(len(y_arr)).reshape(-1, 1)
        resampled_idx, _ = ros.fit_resample(idx, y_arr)
        return resampled_idx.ravel()

    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y_arr, return_counts=True)
    n_max = int(counts.max())
    selected = []
    for cls in classes:
        cls_indices = np.where(y_arr == cls)[0]
        if len(cls_indices) < n_max:
            extra = rng.choice(cls_indices, size=n_max - len(cls_indices), replace=True)
            chosen = np.concatenate([cls_indices, extra])
        else:
            chosen = cls_indices
        selected.append(chosen)
    merged = np.concatenate(selected)
    rng.shuffle(merged)
    return merged


def resample_features(
    X: Any,
    y: np.ndarray,
    strategy: str,
    random_state: int = 42,
    smote_k_neighbors: int = 5,
) -> tuple[Any, np.ndarray]:
    """Apply data-level imbalance strategy ('none', 'undersampling', 'oversampling', 'smote') to numeric X."""
    y_arr = np.asarray(y, dtype=int)
    strategy_norm = strategy.lower().strip()

    if strategy_norm in {"none", "baseline"}:
        return X, y_arr

    if strategy_norm == "undersampling":
        idx = get_undersampling_indices(y_arr, random_state=random_state)
        return X[idx], y_arr[idx]

    if strategy_norm == "oversampling":
        idx = get_oversampling_indices(y_arr, random_state=random_state)
        return X[idx], y_arr[idx]

    if strategy_norm == "smote":
        return apply_smote(X, y_arr, k_neighbors=smote_k_neighbors, random_state=random_state)

    raise ValueError(f"Unsupported data-level imbalance strategy: '{strategy}'")


def apply_smote(
    X: Any,
    y: np.ndarray,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> tuple[Any, np.ndarray]:
    """Apply SMOTE (Eq. 4) on numeric vectors (TF-IDF or dense embeddings)."""
    y_arr = np.asarray(y, dtype=int)
    _, counts = np.unique(y_arr, return_counts=True)
    min_count = int(counts.min())
    effective_k = max(1, min(k_neighbors, min_count - 1))

    if _HAS_IMBLEARN:
        smote = ImblearnSMOTE(
            sampling_strategy="not majority",
            k_neighbors=effective_k,
            random_state=random_state,
        )
        X_res, y_res = smote.fit_resample(X, y_arr)
        return X_res, np.asarray(y_res, dtype=int)

    # Pure NumPy / scikit-learn fallback implementing Eq. (4):
    # x_new = x_i + lambda * (x_nn - x_i), lambda ~ U(0, 1)
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y_arr, return_counts=True)
    n_max = int(counts.max())
    is_sparse = sp.issparse(X)

    synthetic_batches_X = [X]
    synthetic_batches_y = [y_arr]

    for cls, cnt in zip(classes, counts):
        n_needed = n_max - int(cnt)
        if n_needed <= 0:
            continue

        cls_mask = y_arr == cls
        X_cls = X[cls_mask]
        n_cls = int(cnt)
        if n_cls == 1:
            dup_idx = np.zeros(n_needed, dtype=int)
            synthetic_batches_X.append(X_cls[dup_idx])
            synthetic_batches_y.append(np.full(n_needed, cls, dtype=int))
            continue

        k = min(effective_k, n_cls - 1)
        nn = NearestNeighbors(n_neighbors=k + 1)
        nn.fit(X_cls)
        neighbors = nn.kneighbors(X_cls, return_distance=False)[:, 1:]

        base_indices = rng.integers(0, n_cls, size=n_needed)
        nn_choice = rng.integers(0, k, size=n_needed)
        target_indices = neighbors[base_indices, nn_choice]
        lambdas = rng.uniform(0.0, 1.0, size=(n_needed, 1))

        X_base = X_cls[base_indices]
        X_nn = X_cls[target_indices]
        if is_sparse:
            diff = X_nn - X_base
            X_syn = X_base + diff.multiply(lambdas)
        else:
            X_syn = X_base + lambdas * (X_nn - X_base)

        synthetic_batches_X.append(X_syn)
        synthetic_batches_y.append(np.full(n_needed, cls, dtype=int))

    if is_sparse:
        X_out = sp.vstack(synthetic_batches_X, format="csr")
    else:
        X_out = np.vstack(synthetic_batches_X)
    y_out = np.concatenate(synthetic_batches_y)
    return X_out, y_out


class FocalLoss(nn.Module):
    """Multi-class Focal Loss (Eq. 6): L = -alpha_c * (1 - p_t)^gamma * log(p_t)."""

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Invalid reduction: {reduction}")
        self.gamma = float(gamma)
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute multi-class focal loss from raw logits and integer class targets."""
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        modulating_factor = (1.0 - pt) ** self.gamma
        loss = modulating_factor * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_torch_loss(
    loss_type: str,
    class_weights: np.ndarray | None = None,
    focal_gamma: float = 2.0,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Build PyTorch loss module ('ce', 'weighted', or 'focal')."""
    loss_norm = loss_type.lower().strip()
    if loss_norm in {"none", "ce", "cross_entropy"}:
        return nn.CrossEntropyLoss()

    if loss_norm == "weighted":
        if class_weights is None:
            raise ValueError("class_weights must be provided for weighted loss.")
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
        return nn.CrossEntropyLoss(weight=weight_tensor)

    if loss_norm == "focal":
        alpha_tensor = (
            torch.tensor(class_weights, dtype=torch.float32, device=device)
            if class_weights is not None
            else None
        )
        return FocalLoss(alpha=alpha_tensor, gamma=focal_gamma)

    raise ValueError(f"Unsupported loss_type: '{loss_type}'")
