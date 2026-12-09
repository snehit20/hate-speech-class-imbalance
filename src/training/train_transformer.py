"""Training and evaluation pipeline for BERT and BERT+SMOTE experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import AutoModel

from src.data.load_dataset import DatasetSplits
from src.evaluation.confusion_matrix import save_confusion_matrix_plot
from src.evaluation.metrics import aggregate_seed_metrics, compute_classification_metrics
from src.imbalance.imbalance_methods import (
    apply_smote,
    build_torch_loss,
    compute_balanced_class_weights,
    get_oversampling_indices,
    get_undersampling_indices,
)
from src.models.transformers import (
    BertEmbeddingClassifierHead,
    BertHateClassifier,
    load_bert_tokenizer,
)
from src.utils.logging import get_logger
from src.utils.reproducibility import set_seed

logger = get_logger(__name__)


class TweetTokenDataset(Dataset):
    """Tokenized tweet dataset for PyTorch DataLoader."""

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray,
        tokenizer,
        max_length: int = 128,
    ) -> None:
        encoded = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]
        self.token_type_ids = encoded.get("token_type_ids")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.labels.size(0))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = self.token_type_ids[idx]
        return item


@torch.no_grad()
def _extract_cls_embeddings(
    texts: list[str],
    tokenizer,
    model_name: str,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Extract frozen [CLS] embeddings (N, 768) for embedding-space SMOTE."""
    encoder = AutoModel.from_pretrained(model_name).to(device)
    encoder.eval()

    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    ds = TensorDataset(encoded["input_ids"], encoded["attention_mask"])
    loader = DataLoader(ds, batch_size=batch_size * 2, shuffle=False)

    chunks: list[np.ndarray] = []
    for input_ids, attention_mask in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
            cls_emb = outputs.last_hidden_state[:, 0, :]
        chunks.append(cls_emb.float().cpu().numpy())

    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(chunks)


@torch.no_grad()
def _predict_bert(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Run batched inference with BertHateClassifier."""
    model.eval()
    preds: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def _predict_head(
    head: torch.nn.Module,
    embeddings: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Run batched inference with BertEmbeddingClassifierHead."""
    head.eval()
    loader = DataLoader(
        TensorDataset(torch.tensor(embeddings, dtype=torch.float32)),
        batch_size=batch_size * 2,
        shuffle=False,
    )
    preds: list[np.ndarray] = []
    for (emb_batch,) in loader:
        logits = head(emb_batch.to(device))
        preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(preds)


def _train_bert_full_seed(
    experiment_spec: dict[str, Any],
    splits: DatasetSplits,
    config: dict[str, Any],
    tokenizer,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train end-to-end BertHateClassifier for one seed."""
    bert_cfg = config["models"]["bert"]
    data_imbalance = experiment_spec["data_imbalance"]
    model_imbalance = experiment_spec["model_imbalance"]

    train_texts_all = splits.train["clean_tweet"].astype(str).tolist()
    y_train_orig = splits.train["label"].to_numpy(dtype=int)

    if data_imbalance == "none":
        train_idx = np.arange(len(y_train_orig))
    elif data_imbalance == "undersampling":
        train_idx = get_undersampling_indices(y_train_orig, random_state=seed)
    elif data_imbalance == "oversampling":
        train_idx = get_oversampling_indices(y_train_orig, random_state=seed)
    else:
        raise ValueError(f"Unsupported data_imbalance for full BERT: '{data_imbalance}'")

    train_texts = [train_texts_all[i] for i in train_idx]
    y_train_res = y_train_orig[train_idx]

    use_orig_weights = bool(config["imbalance"].get("hybrid_weights_from_original_train", True))
    weights_source = y_train_orig if (use_orig_weights or data_imbalance == "none") else y_train_res
    class_weights = compute_balanced_class_weights(weights_source)

    max_len = int(bert_cfg["max_seq_length"])
    batch_size = int(bert_cfg["batch_size"])
    epochs = int(bert_cfg["epochs"])
    lr = float(bert_cfg["learning_rate"])
    weight_decay = float(bert_cfg.get("weight_decay", 0.01))
    use_fp16 = bool(bert_cfg.get("fp16", True)) and device.type == "cuda"

    train_ds = TweetTokenDataset(train_texts, y_train_res, tokenizer, max_length=max_len)
    test_texts = splits.test["clean_tweet"].astype(str).tolist()
    y_test = splits.test["label"].to_numpy(dtype=int)
    test_ds = TweetTokenDataset(test_texts, y_test, tokenizer, max_length=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False)

    val_loader = None
    y_val = np.array([], dtype=int)
    if not splits.val.empty:
        val_texts = splits.val["clean_tweet"].astype(str).tolist()
        y_val = splits.val["label"].to_numpy(dtype=int)
        val_ds = TweetTokenDataset(val_texts, y_val, tokenizer, max_length=max_len)
        val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    model = BertHateClassifier(
        model_name=str(bert_cfg["model_name"]),
        num_labels=int(bert_cfg.get("num_labels", 3)),
        dropout=float(bert_cfg.get("dropout", 0.1)),
    ).to(device)

    criterion = build_torch_loss(
        loss_type=model_imbalance,
        class_weights=class_weights,
        focal_gamma=float(config["imbalance"].get("focal_loss_gamma", 2.0)),
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    label_names = {int(k): v for k, v in config["dataset"]["label_names"].items()}
    epoch_history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_fp16):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))
        ep_info: dict[str, Any] = {"epoch": epoch, "train_loss": avg_loss}
        if val_loader is not None:
            y_val_pred = _predict_bert(model, val_loader, device)
            val_m = compute_classification_metrics(y_val, y_val_pred, class_names=label_names)
            ep_info["val_macro_f1"] = val_m["macro_f1"]
            ep_info["val_hate_recall"] = val_m["hate_recall"]
        epoch_history.append(ep_info)
        logger.info(
            "[%s | seed=%d | epoch=%d/%d] train_loss=%.4f%s",
            experiment_spec["experiment_id"],
            seed,
            epoch,
            epochs,
            avg_loss,
            f" val_macro_f1={ep_info['val_macro_f1']:.4f}" if "val_macro_f1" in ep_info else "",
        )

    y_pred_test = _predict_bert(model, test_loader, device)
    metrics = compute_classification_metrics(y_test, y_pred_test, class_names=label_names)
    metrics["seed"] = int(seed)
    metrics["train_samples_after_resampling"] = int(len(y_train_res))
    metrics["epoch_history"] = epoch_history

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, y_pred_test


def _train_bert_smote_seed(
    experiment_spec: dict[str, Any],
    splits: DatasetSplits,
    config: dict[str, Any],
    emb_cache: dict[str, np.ndarray],
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train classification head on SMOTE-resampled 768-d BERT [CLS] embeddings."""
    bert_cfg = config["models"]["bert"]
    model_imbalance = experiment_spec["model_imbalance"]

    X_train_emb = emb_cache["train"]
    y_train_orig = splits.train["label"].to_numpy(dtype=int)
    X_test_emb = emb_cache["test"]
    y_test = splits.test["label"].to_numpy(dtype=int)

    smote_k = int(config["imbalance"].get("smote_k_neighbors", 5))
    X_res, y_res = apply_smote(
        X_train_emb,
        y_train_orig,
        k_neighbors=smote_k,
        random_state=seed,
    )

    use_orig_weights = bool(config["imbalance"].get("hybrid_weights_from_original_train", True))
    weights_source = y_train_orig if use_orig_weights else y_res
    class_weights = compute_balanced_class_weights(weights_source)

    batch_size = int(bert_cfg["batch_size"])
    epochs = int(bert_cfg["epochs"])
    lr = float(bert_cfg["learning_rate"])
    weight_decay = float(bert_cfg.get("weight_decay", 0.01))

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_res, dtype=torch.float32),
            torch.tensor(y_res, dtype=torch.long),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    head = BertEmbeddingClassifierHead(
        hidden_size=int(X_res.shape[1]),
        num_labels=int(bert_cfg.get("num_labels", 3)),
        dropout=float(bert_cfg.get("dropout", 0.1)),
    ).to(device)

    criterion = build_torch_loss(
        loss_type=model_imbalance,
        class_weights=class_weights,
        focal_gamma=float(config["imbalance"].get("focal_loss_gamma", 2.0)),
        device=device,
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        for emb_batch, target_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = head(emb_batch.to(device))
            loss = criterion(logits, target_batch.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        logger.info(
            "[%s | seed=%d | epoch=%d/%d] smote_head_loss=%.4f",
            experiment_spec["experiment_id"],
            seed,
            epoch,
            epochs,
            total_loss / max(1, len(train_loader)),
        )

    y_pred_test = _predict_head(head, X_test_emb, batch_size=batch_size, device=device)
    label_names = {int(k): v for k, v in config["dataset"]["label_names"].items()}
    metrics = compute_classification_metrics(y_test, y_pred_test, class_names=label_names)
    metrics["seed"] = int(seed)
    metrics["train_samples_after_resampling"] = int(len(y_res))
    metrics["note"] = "SMOTE applied in frozen BERT [CLS] 768-d embedding space."
    return metrics, y_pred_test


def run_transformer_experiment(
    experiment_spec: dict[str, Any],
    splits: DatasetSplits,
    config: dict[str, Any],
    seeds: list[int] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run a BERT experiment across multiple seeds and persist predictions & metrics."""
    exp_id = experiment_spec["experiment_id"]
    data_imbalance = experiment_spec["data_imbalance"]
    run_seeds = seeds or list(config["experiments"]["seeds"])
    bert_cfg = config["models"]["bert"]

    results_root = Path(output_dir or config["paths"]["results_reproduced_dir"])
    exp_dir = results_root / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Running BERT experiment '%s' on device=%s", exp_id, device)

    tokenizer = load_bert_tokenizer(str(bert_cfg["model_name"]))
    y_test = splits.test["label"].to_numpy(dtype=int)

    emb_cache: dict[str, np.ndarray] | None = None
    if data_imbalance == "smote":
        logger.info("Extracting [CLS] embeddings for embedding-space SMOTE...")
        emb_cache = {
            "train": _extract_cls_embeddings(
                splits.train["clean_tweet"].astype(str).tolist(),
                tokenizer,
                str(bert_cfg["model_name"]),
                int(bert_cfg["max_seq_length"]),
                int(bert_cfg["batch_size"]),
                device,
            ),
            "test": _extract_cls_embeddings(
                splits.test["clean_tweet"].astype(str).tolist(),
                tokenizer,
                str(bert_cfg["model_name"]),
                int(bert_cfg["max_seq_length"]),
                int(bert_cfg["batch_size"]),
                device,
            ),
        }

    seed_metrics_list: list[dict[str, Any]] = []
    for seed in run_seeds:
        set_seed(seed)
        if data_imbalance == "smote":
            assert emb_cache is not None
            metrics, y_pred_test = _train_bert_smote_seed(
                experiment_spec, splits, config, emb_cache, seed, device
            )
        else:
            metrics, y_pred_test = _train_bert_full_seed(
                experiment_spec, splits, config, tokenizer, seed, device
            )

        seed_metrics_list.append(metrics)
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
        "device": str(device),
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

    mean_cm = np.mean([np.asarray(m["confusion_matrix"], dtype=float) for m in seed_metrics_list], axis=0)
    save_confusion_matrix_plot(
        mean_cm,
        exp_dir / "confusion_matrix_mean.png",
        title=f"{experiment_spec['method']} (Mean over {len(run_seeds)} seeds)",
    )

    with (exp_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary
