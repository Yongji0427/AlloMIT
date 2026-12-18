#!/usr/bin/env python3
"""Create local paths for AlloMIT data and weights.

No training, inference or modification of dataset files is performed.
"""
import argparse
import json
from pathlib import Path
import sys


def default_dataset_root():
    root = Path(__file__).resolve().parents[1] / "data"
    legacy = root / "AlloVSBench"
    if not (root / "model_inputs").exists() and (legacy / "model_inputs").is_dir():
        return legacy
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=default_dataset_root(),
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python interpreter (defaults to the active environment)",
    )
    parser.add_argument(
        "--unicore-train",
        type=Path,
        help="Path to unicore-train if installed outside the Python environment",
    )
    parser.add_argument(
        "--training", action="store_true", help="Include paths for locally available training data"
    )
    parser.add_argument(
        "--hypseek-checkpoint",
        type=Path,
        help="Original HypSeek checkpoint, required only for Stage 1 training",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root.expanduser().resolve()
    # Resolving the interpreter symlink would bypass an active virtual environment.
    python = args.python.expanduser().absolute()
    train = root / "model_inputs/train"
    test = root / "model_inputs/test"
    paths = {
        "python": python,
        "unicore_train": args.unicore_train or python.parent / "unicore-train",
        "test_data": test,
        "test_candidates": test / "candidates.lmdb",
    }
    if args.training or args.hypseek_checkpoint is not None:
        paths.update(
            {
                "train_data": train,
                "crop_indices": train / "candidates.crop_indices.json",
                "train_ligands": train / "ligands.lmdb",
                "train_labels": train / "labels.json",
                "sampler": train / "sampling.json",
                "train_candidates": train / "candidates.lmdb",
            }
        )
    if args.hypseek_checkpoint:
        paths["hypseek_checkpoint"] = args.hypseek_checkpoint.expanduser().absolute()
    for name, path in paths.items():
        if name != "unicore_train" and not path.exists():
            parser.error(f"Missing {name}: {path}")
    payload = {name: str(path.expanduser().absolute()) for name, path in paths.items()}
    args.output = args.output.expanduser()
    if args.output.exists():
        parser.error(f"Output already exists. Choose a new configuration path: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"Created asset configuration: {args.output}")


if __name__ == "__main__":
    main()
