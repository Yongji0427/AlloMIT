"""Compute screening metrics for one target and evaluation panel."""

import numpy as np
import pandas as pd
from rdkit.ML.Scoring.Scoring import CalcBEDROC, CalcEnrichment
from sklearn.metrics import roc_auc_score

PANELS = {
    "Overall": "union",
    "Orthosteric-hit": "orthosteric",
    "Allosteric-hit": "allosteric",
}
FRACTIONS = [0.005, 0.01, 0.05]
METRIC_COLUMNS = ["AUROC", "BEDROC", "EF0.5", "EF1", "EF5"]


def score_panel(frame: pd.DataFrame, subtype: str) -> dict:
    if subtype == "union":
        subset = frame.copy()
        labels = (subset["label"] == 1).astype(np.int32).to_numpy()
    else:
        subset = frame[(frame["label"] == 0) | (frame["hit_subtype"] == subtype)].copy()
        labels = (subset["hit_subtype"] == subtype).astype(np.int32).to_numpy()
    scores = subset["score"].to_numpy(np.float64)
    positives = int(labels.sum())
    if positives < 1 or positives == len(labels):
        raise ValueError(f"panel={subtype} must contain positive and negative labels")
    ordered = np.column_stack([scores, labels])
    ordered = ordered[np.argsort(-ordered[:, 0], kind="mergesort")]
    enrichment = CalcEnrichment(ordered, 1, FRACTIONS)
    return {
        "AUROC": float(roc_auc_score(labels, scores)),
        "BEDROC": float(CalcBEDROC(ordered, 1, 80.5)),
        "EF0.5": float(enrichment[0]),
        "EF1": float(enrichment[1]),
        "EF5": float(enrichment[2]),
    }
