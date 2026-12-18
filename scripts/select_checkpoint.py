#!/usr/bin/env python3
"""Select one run's lowest training-loss checkpoint, ties to earlier epoch."""
import argparse
import json
import math
from pathlib import Path
import re

PAPER_EPOCHS = 20
TRAIN_ROW = re.compile(r"\|\s*train\s*\|\s*epoch\s+(\d+)\s*\|\s*loss\s+([-+0-9.eE]+)(?:\s*\||\s*$)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="directory with train.log and checkpoints/")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    rows = {}
    for number, line in enumerate((run / "train.log").read_text().splitlines(), 1):
        match = TRAIN_ROW.search(line)
        if not match:
            continue
        epoch, loss = int(match.group(1)), float(match.group(2))
        if epoch in rows or not math.isfinite(loss):
            raise ValueError("duplicate or non-finite epoch record on log line {}".format(number))
        rows[epoch] = loss
    if set(rows) != set(range(1, PAPER_EPOCHS + 1)):
        raise ValueError(f"Expected epochs 1 through {PAPER_EPOCHS}, found {sorted(rows)}")
    checkpoints = {epoch: run / "checkpoints" / ("checkpoint{}.pt".format(epoch)) for epoch in rows}
    missing = [str(path) for path in checkpoints.values() if not path.is_file()]
    if missing:
        raise ValueError("missing epoch checkpoints: {}".format(missing))
    epoch = min(rows, key=lambda item: (rows[item], item))
    checkpoint = checkpoints[epoch]
    result = {
        "selection_metric": "epoch_end_train_loss",
        "tie_break": "earlier_epoch",
        "selected_epoch": epoch,
        "selected_train_loss": rows[epoch],
        "checkpoint": str(checkpoint),
        "epochs": [{"epoch": i, "train_loss": rows[i]} for i in sorted(rows)],
    }
    out = run / "selection.json"
    with out.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
