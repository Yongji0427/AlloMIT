#!/usr/bin/env python3
"""Evaluate saved predictions and optionally compare them with a reference run.

Evaluation reports target-level macro averages.
Comparison is strict: numerically close scores still produce DIFFERENT.
The independent implementation checks metrics, not model inference. PASS without a reference covers the supplied target files only; it does not certify complete benchmark coverage. With a reference, exact_prediction_match additionally requires matching identities, row order, candidate bags, scores and metrics, not reproduction of training.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import PANELS, METRIC_COLUMNS, score_panel
from independent_metrics import score_panel as independent_score_panel


def evaluate(directory):
    """Return per-target metrics, macro averages and independent-metric error."""
    files = sorted(directory.glob("TC__*.parquet"))
    if not files:
        raise ValueError("No prediction files found")

    rows, errors = [], []
    for path in files:
        frame = pd.read_parquet(path)
        if frame.duplicated(["target_case_id", "ligand_id"]).any():
            raise ValueError(f"Duplicate keys: {path}")
        if not np.isfinite(frame[["score", "pocket_score", "protein_score"]]).all().all():
            raise ValueError(f"Nonfinite scores: {path}")
        if not (frame.target_case_id == path.stem).all():
            raise ValueError(f"Target identity mismatch: {path}")

        # Each panel selects its own positives/background before calculating ranks.
        for panel, subtype in PANELS.items():
            metrics = score_panel(frame, subtype)
            independent = independent_score_panel(frame, subtype)
            errors.extend(abs(metrics[m] - independent[m]) for m in METRIC_COLUMNS)
            rows.append(dict(target_case_id=path.stem, panel=panel, **metrics))

    if max(errors) >= 1e-10:
        raise ValueError("Independent metrics disagree")
    table = pd.DataFrame(rows)
    summary = [
        dict(
            panel=p,
            **{m: float(table[table.panel == p][m].mean()) for m in METRIC_COLUMNS},
        )
        for p in PANELS
    ]
    return table, summary, max(errors)


def compare(actual, reference):
    """Compare identities and all three score columns, retaining original row order."""
    names = sorted(p.name for p in actual.glob("TC__*.parquet"))
    if names != sorted(p.name for p in reference.glob("TC__*.parquet")):
        raise ValueError("Target identities differ")

    reports = []
    identity = ["target_case_id", "uniprot", "ligand_id", "label", "hit_subtype"]
    for name in names:
        new, old = pd.read_parquet(actual / name), pd.read_parquet(reference / name)
        # Stable tie sorting makes original row order part of the protocol.
        if not new[identity].equals(old[identity]):
            raise ValueError(f"Keys, labels or row order differ: {name}")

        scores = {}
        for column in ["score", "pocket_score", "protein_score"]:
            new_scores, reference_scores = new[column].to_numpy(), old[column].to_numpy()
            scores[column] = dict(
                exact_equal=bool(np.array_equal(new_scores, reference_scores)),
                max_abs_difference=float(
                    np.max(
                        np.abs(new_scores.astype("float64") - reference_scores.astype("float64"))
                    )
                ),
            )
        reports.append(dict(target=Path(name).stem, scores=scores))

    prediction_metadata = json.loads((actual / "run_metadata.json").read_text())
    reference_metadata = json.loads((reference / "run_metadata.json").read_text())
    if prediction_metadata["candidate_bags"] != reference_metadata["candidate_bags"]:
        raise ValueError("Candidate identities/order differ")

    return dict(
        keys_labels_order_equal=True,
        candidate_bags_equal=True,
        all_scores_exact_equal=all(v["exact_equal"] for r in reports for v in r["scores"].values()),
        per_target=reports,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output must be new or empty")

    table, summary, error = evaluate(args.predictions)
    result = dict(status="PASS", metrics=summary, independent_metric_max_difference=error)
    if args.reference:
        result["prediction_comparison"] = compare(args.predictions, args.reference)
        ref_table, ref_summary, _ = evaluate(args.reference)
        # Both tables use sorted target filenames and the same PANELS order.
        delta = float(
            np.abs(table[METRIC_COLUMNS].to_numpy() - ref_table[METRIC_COLUMNS].to_numpy()).max()
        )
        result.update(reference_metrics=ref_summary, per_target_metric_max_difference=delta)
        result["exact_prediction_match"] = (
            result["prediction_comparison"]["all_scores_exact_equal"] and delta == 0
        )
        result["status"] = "PASS" if result["exact_prediction_match"] else "DIFFERENT"

    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "per_target_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(args.output / "summary.csv", index=False)
    (args.output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "prediction_comparison"}, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
