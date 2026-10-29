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
