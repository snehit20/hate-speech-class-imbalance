"""Unit tests for traditional ML and BERT model architectures (offline config)."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import torch
from transformers import BertConfig, BertModel

from src.models.traditional_ml import (
    build_linear_svm,
    build_logistic_regression,
    build_tfidf_vectorizer,
)
from src.models.transformers import BertEmbeddingClassifierHead, BertHateClassifier


class TestModels(unittest.TestCase):
    def test_traditional_ml_builders(self) -> None:
        vec = build_tfidf_vectorizer({"tfidf": {"max_features": 500, "ngram_range": [1, 2], "min_df": 1}})
        X = vec.fit_transform(["hate speech test", "offensive words", "neutral weather"])
        svm = build_linear_svm(C=1.0)
        svm.fit(X, [0, 1, 2])
        self.assertEqual(len(svm.predict(X)), 3)

        lr = build_logistic_regression(C=1.0)
        lr.fit(X, [0, 1, 2])
        self.assertEqual(len(lr.predict(X)), 3)

    def test_bert_embedding_head_forward(self) -> None:
        head = BertEmbeddingClassifierHead(hidden_size=768, num_labels=3, dropout=0.1)
        emb = torch.randn(4, 768)
        logits = head(emb)
        self.assertEqual(logits.shape, (4, 3))

    def test_bert_classifier_forward_offline(self) -> None:
        # Build tiny BertModel from config without network download
        tiny_cfg = BertConfig(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        model = BertHateClassifier.__new__(BertHateClassifier)
        torch.nn.Module.__init__(model)
        model.encoder = BertModel(tiny_cfg)
        model.dropout = torch.nn.Dropout(0.1)
        model.classifier = torch.nn.Linear(32, 3)

        input_ids = torch.randint(0, 128, (3, 16))
        attention_mask = torch.ones((3, 16), dtype=torch.long)
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        self.assertEqual(logits.shape, (3, 3))


if __name__ == "__main__":
    unittest.main()
