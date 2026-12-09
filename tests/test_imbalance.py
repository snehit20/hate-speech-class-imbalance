"""Unit tests for data-level and model-level class imbalance methods."""

from __future__ import annotations

import unittest

import numpy as np
import scipy.sparse as sp
import torch

from src.imbalance.imbalance_methods import (
    FocalLoss,
    apply_smote,
    build_torch_loss,
    compute_balanced_class_weights,
    get_oversampling_indices,
    get_undersampling_indices,
    resample_features,
)


class TestImbalanceMethods(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.array([0] * 10 + [1] * 40 + [2] * 20)
        rng = np.random.default_rng(42)
        self.X_dense = rng.normal(size=(70, 16)).astype(np.float32)
        self.X_sparse = sp.csr_matrix(np.abs(self.X_dense))

    def test_balanced_class_weights_eq5(self) -> None:
        weights = compute_balanced_class_weights(self.y, num_classes=3)
        expected = np.array([70 / (3 * 10), 70 / (3 * 40), 70 / (3 * 20)], dtype=np.float32)
        np.testing.assert_allclose(weights, expected, rtol=1e-5)

    def test_undersampling_balances_to_minority(self) -> None:
        idx = get_undersampling_indices(self.y, random_state=42)
        y_res = self.y[idx]
        counts = np.bincount(y_res)
        self.assertEqual(counts.tolist(), [10, 10, 10])

    def test_oversampling_balances_to_majority(self) -> None:
        idx = get_oversampling_indices(self.y, random_state=42)
        y_res = self.y[idx]
        counts = np.bincount(y_res)
        self.assertEqual(counts.tolist(), [40, 40, 40])

    def test_smote_dense_and_sparse(self) -> None:
        X_res_d, y_res_d = apply_smote(self.X_dense, self.y, k_neighbors=3, random_state=42)
        self.assertEqual(np.bincount(y_res_d).tolist(), [40, 40, 40])
        self.assertEqual(X_res_d.shape, (120, 16))

        X_res_s, y_res_s = resample_features(
            self.X_sparse, self.y, strategy="smote", random_state=42, smote_k_neighbors=3
        )
        self.assertTrue(sp.issparse(X_res_s))
        self.assertEqual(np.bincount(y_res_s).tolist(), [40, 40, 40])

    def test_focal_loss_forward_and_backward(self) -> None:
        alpha = torch.tensor([2.0, 0.5, 1.0])
        criterion = FocalLoss(alpha=alpha, gamma=2.0)
        logits = torch.randn(8, 3, requires_grad=True)
        targets = torch.tensor([0, 1, 2, 0, 1, 1, 2, 0])
        loss = criterion(logits, targets)
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_build_torch_loss_variants(self) -> None:
        weights = compute_balanced_class_weights(self.y)
        self.assertIsInstance(build_torch_loss("none"), torch.nn.CrossEntropyLoss)
        self.assertIsInstance(build_torch_loss("weighted", class_weights=weights), torch.nn.CrossEntropyLoss)
        self.assertIsInstance(build_torch_loss("focal", class_weights=weights, focal_gamma=2.0), FocalLoss)


if __name__ == "__main__":
    unittest.main()
