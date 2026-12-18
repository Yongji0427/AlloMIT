#!/usr/bin/env python3
"""Independent NumPy implementation of target-macro U/O/A metrics."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


PANELS = {"Overall": "union", "Orthosteric-hit": "orthosteric", "Allosteric-hit": "allosteric"}
FRACTIONS = (0.005, 0.01, 0.05)


def average_ranks(values):
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def auroc(labels, scores):
    positives = labels == 1
    n_pos = int(positives.sum())
    n_neg = len(labels) - n_pos
    ranks = average_ranks(scores)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bedroc(sorted_labels, alpha=80.5):
    n_total = len(sorted_labels)
    active_indices = np.flatnonzero(sorted_labels) + 1
    n_active = len(active_indices)
    denominator = (1.0 / n_total) * ((1.0 - math.exp(-alpha)) / math.expm1(alpha / n_total))
    rie = float(np.exp(-alpha * active_indices / n_total).sum() / (n_active * denominator))
    ratio = n_active / n_total
    rie_max = (1.0 - math.exp(-alpha * ratio)) / (ratio * (1.0 - math.exp(-alpha)))
    rie_min = (1.0 - math.exp(alpha * ratio)) / (ratio * (1.0 - math.exp(alpha)))
    return float((rie - rie_min) / (rie_max - rie_min))


def enrichment(sorted_labels, fraction):
    top_n = int(math.ceil(len(sorted_labels) * fraction))
    return float(sorted_labels[:top_n].sum() * len(sorted_labels) / (top_n * sorted_labels.sum()))


def score_panel(frame, subtype):
    if subtype == "union":
        subset = frame
        labels = (subset["label"].to_numpy() == 1).astype(np.int8)
    else:
        subset = frame[(frame["label"] == 0) | (frame["hit_subtype"] == subtype)]
        labels = (subset["hit_subtype"].to_numpy() == subtype).astype(np.int8)
    scores = subset["score"].to_numpy(np.float64)
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    return {
        "AUROC": auroc(labels, scores),
        "BEDROC": bedroc(sorted_labels),
        "EF0.5": enrichment(sorted_labels, 0.005),
        "EF1": enrichment(sorted_labels, 0.01),
        "EF5": enrichment(sorted_labels, 0.05),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-dir", required=True, type=Path)
    parser.add_argument("--official-summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = sorted(args.prediction_dir.glob("TC__*.parquet"))
    if not files:
        raise RuntimeError("No prediction files found")
    per_target = []
    for path in files:
        frame = pd.read_parquet(path)
        for panel, subtype in PANELS.items():
            per_target.append(
                {"target_case_id": path.stem, "panel": panel, **score_panel(frame, subtype)}
            )
    frame = pd.DataFrame(per_target)
    independent = {
        panel: {
            metric: float(group[metric].mean())
            for metric in ("AUROC", "BEDROC", "EF0.5", "EF1", "EF5")
        }
        for panel, group in frame.groupby("panel", sort=False)
    }
    official_payload = json.loads(args.official_summary.read_text())
    official = {
        row["panel"]: {
            metric: float(row[metric]) for metric in ("AUROC", "BEDROC", "EF0.5", "EF1", "EF5")
        }
        for row in official_payload["metrics"]
    }
    differences = {
        panel: {
            metric: abs(independent[panel][metric] - official[panel][metric])
            for metric in official[panel]
        }
        for panel in official
    }
    maximum = max(value for panel in differences.values() for value in panel.values())
    payload = {
        "identity": "P3_INDEPENDENT_15_METRIC_AUDIT_V1",
        "status": "PASS" if maximum < 1e-10 else "FAIL",
        "independent_metrics": independent,
        "official_metrics": official,
        "absolute_differences": differences,
        "max_abs_difference": maximum,
        "tolerance": 1e-10,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if payload["status"] != "PASS":
        raise RuntimeError("independent metrics disagree with official evaluator")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
