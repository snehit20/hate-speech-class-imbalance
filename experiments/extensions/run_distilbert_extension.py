"""Optional Phase 8 Extension: DistilBERT comparison & error analysis.

Outputs are strictly written to `results/extensions/` and kept separate from
original paper reproduction results in `results/reproduced/`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_dataset import load_or_prepare_splits
from src.training.train_transformer import run_transformer_experiment
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optional extension: DistilBERT with Undersampling + Weighted Loss."
    )
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Optional seed override.")
    args = parser.parse_args()

    config = load_config(args.config)
    config["models"]["bert"]["model_name"] = "distilbert-base-uncased"

    splits = load_or_prepare_splits(config, save_processed=True)
    ext_spec = {
        "experiment_id": "ext_distilbert_undersampling_weighted",
        "method": "DistilBERT + Undersampling + Weighted (Extension)",
        "category": "extension",
        "model": "bert",
        "data_imbalance": "undersampling",
        "model_imbalance": "weighted",
    }
    summary = run_transformer_experiment(
        ext_spec,
        splits,
        config,
        seeds=args.seeds,
        output_dir=config["paths"]["results_extensions_dir"],
    )
    print(
        f"Extension complete: acc={summary['accuracy']:.4f}, "
        f"macro_f1={summary['macro_f1']:.4f}, "
        f"hate_recall={summary['hate_recall']:.4f}, "
        f"hate_f1={summary['hate_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
