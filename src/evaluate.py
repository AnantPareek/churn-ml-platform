"""Metrics, threshold selection and latency benchmarking."""

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """ROC-AUC and PR-AUC on scores; F1, precision, recall at `threshold` (pred = p >= t)."""
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def select_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Return the predicted-probability cut-off that maximizes F1 (lowest one on ties)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(f1))])


def benchmark_latency(
    predict_one: Callable[[Any], object], rows: Sequence[Any], n_calls: int
) -> dict[str, float]:
    """Time `n_calls` single-row calls (cycling through `rows`); return p50/p95 in ms."""
    timings = np.empty(n_calls)
    for i in range(n_calls):
        row = rows[i % len(rows)]
        start = time.perf_counter()
        predict_one(row)
        timings[i] = (time.perf_counter() - start) * 1000.0
    p50, p95 = np.percentile(timings, [50, 95])
    return {"p50": float(p50), "p95": float(p95)}


def _interval(values: list[float]) -> list[float] | None:
    return (
        [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if values else None
    )


def subgroup_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """compute_metrics per group at a fixed threshold, with bootstrap 95% intervals.

    Each group is resampled with replacement `n_boot` times (seeded) for the intervals of
    PR-AUC, recall and precision. A group with only one class has no AUCs (None).
    """
    y_true, proba, groups = np.asarray(y_true), np.asarray(proba), np.asarray(groups).astype(str)
    rng = np.random.default_rng(seed)
    result = {}
    for group in sorted(set(groups)):
        y, p = y_true[groups == group], proba[groups == group]
        both_classes = 0 < y.sum() < len(y)
        pred = (p >= threshold).astype(int)
        entry: dict[str, Any] = {
            "n": int(len(y)),
            "n_positive": int(y.sum()),
            "positive_rate": float(y.mean()),
            "flagged_rate": float(pred.mean()),
            "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
            "pr_auc": float(average_precision_score(y, p)) if both_classes else None,
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
        }
        boot: dict[str, list[float]] = {"pr_auc": [], "recall": [], "precision": []}
        for _ in range(n_boot):
            idx = rng.integers(0, len(y), len(y))
            yb, pb = y[idx], p[idx]
            predb = (pb >= threshold).astype(int)
            if 0 < yb.sum() < len(yb):
                boot["pr_auc"].append(average_precision_score(yb, pb))
            tp = int((predb & yb).sum())  # numpy, not sklearn: this loop runs thousands of times
            if yb.sum() > 0:
                boot["recall"].append(tp / yb.sum())
            boot["precision"].append(tp / predb.sum() if predb.sum() else 0.0)
        entry["ci95"] = {
            key: _interval(values) if (key != "pr_auc" or both_classes) else None
            for key, values in boot.items()
        }
        result[group] = entry
    return result
