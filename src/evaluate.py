"""Metrics, threshold selection and latency benchmarking."""

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest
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


def _interval(values: Any) -> list[float] | None:
    """Central 95% of `values`, ignoring NaN (resamples that had no result)."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return None
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]


def wilson_interval(successes: int, n: int) -> list[float] | None:
    """Wilson 95% interval for a proportion; holds up better than a bootstrap in small groups."""
    if n == 0:
        return None
    ci = binomtest(successes, n).proportion_ci(confidence_level=0.95, method="wilson")
    return [float(ci.low), float(ci.high)]


def newcombe_interval(k_a: int, n_a: int, k_b: int, n_b: int) -> list[float] | None:
    """95% interval for k_b/n_b minus k_a/n_a (Newcombe's method from two Wilson intervals)."""
    if n_a == 0 or n_b == 0:
        return None
    p_a, p_b = k_a / n_a, k_b / n_b
    (low_a, high_a), (low_b, high_b) = wilson_interval(k_a, n_a), wilson_interval(k_b, n_b)
    difference = p_b - p_a
    return [
        difference - float(np.hypot(p_b - low_b, high_a - p_a)),
        difference + float(np.hypot(high_b - p_b, p_a - low_a)),
    ]


def _bootstrap_auc(
    y: np.ndarray, p: np.ndarray, n_boot: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """ROC-AUC and PR-AUC of `n_boot` resamples; NaN where a resample has only one class."""
    boot = {"roc_auc": np.full(n_boot, np.nan), "pr_auc": np.full(n_boot, np.nan)}
    for i in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, pb = y[idx], p[idx]
        if 0 < yb.sum() < len(yb):
            boot["roc_auc"][i] = roc_auc_score(yb, pb)
            boot["pr_auc"][i] = average_precision_score(yb, pb)
    return boot


def _flag_counts(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    """True and false positives, with the churner and non-churner totals they divide by."""
    return {
        "tp": int(pred[y == 1].sum()),
        "fp": int(pred[y == 0].sum()),
        "pos": int((y == 1).sum()),
        "neg": int((y == 0).sum()),
    }


def subgroup_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """compute_metrics per group at a fixed threshold, plus false-positive rate and 95% intervals.

    Proportions (recall, precision, false-positive rate) get Wilson intervals. Each group is
    resampled with replacement `n_boot` times (seeded) for the AUC intervals. A group with only
    one class has no AUCs (None).
    """
    y_true, proba, groups = np.asarray(y_true), np.asarray(proba), np.asarray(groups).astype(str)
    rng = np.random.default_rng(seed)
    result = {}
    for group in sorted(set(groups)):
        y, p = y_true[groups == group], proba[groups == group]
        both_classes = 0 < y.sum() < len(y)
        pred = (p >= threshold).astype(int)
        counts = _flag_counts(y, pred)
        boot = _bootstrap_auc(y, p, n_boot, rng)
        result[group] = {
            "n": int(len(y)),
            "n_positive": int(y.sum()),
            "positive_rate": float(y.mean()),
            "flagged_rate": float(pred.mean()),
            "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
            "pr_auc": float(average_precision_score(y, p)) if both_classes else None,
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "fpr": counts["fp"] / counts["neg"] if counts["neg"] else None,
            "ci95": {
                "roc_auc": _interval(boot["roc_auc"]),
                "pr_auc": _interval(boot["pr_auc"]),
                "recall": wilson_interval(counts["tp"], counts["pos"]),
                "precision": wilson_interval(counts["tp"], counts["tp"] + counts["fp"]),
                "fpr": wilson_interval(counts["fp"], counts["neg"]),
            },
        }
    return result


def subgroup_differences(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Second group minus first, for two groups: each difference with its own 95% interval.

    Two groups' separate intervals can overlap while their difference is real, so the
    difference is what gets tested: Newcombe for recall and false-positive rate, a bootstrap
    (seeded, each group resampled on its own) for the AUCs. None unless there are two groups;
    a metric a group cannot have, such as ROC-AUC with one class, is None.
    """
    y_true, proba, groups = np.asarray(y_true), np.asarray(proba), np.asarray(groups).astype(str)
    names = sorted(set(groups))
    if len(names) != 2:
        return None
    rng = np.random.default_rng(seed)
    y_a, p_a = y_true[groups == names[0]], proba[groups == names[0]]
    y_b, p_b = y_true[groups == names[1]], proba[groups == names[1]]
    a = _flag_counts(y_a, (p_a >= threshold).astype(int))
    b = _flag_counts(y_b, (p_b >= threshold).astype(int))
    boot_a, boot_b = _bootstrap_auc(y_a, p_a, n_boot, rng), _bootstrap_auc(y_b, p_b, n_boot, rng)

    def proportion(hits: str, total: str) -> dict[str, Any] | None:
        if not a[total] or not b[total]:
            return None
        return {
            "difference": b[hits] / b[total] - a[hits] / a[total],
            "ci95": newcombe_interval(a[hits], a[total], b[hits], b[total]),
        }

    def auc(score: Callable[[np.ndarray, np.ndarray], float], key: str) -> dict[str, Any] | None:
        if len(set(y_a)) < 2 or len(set(y_b)) < 2:
            return None
        return {
            "difference": float(score(y_b, p_b) - score(y_a, p_a)),
            "ci95": _interval(boot_b[key] - boot_a[key]),
        }

    return {
        "groups": names,
        "recall": proportion("tp", "pos"),
        "fpr": proportion("fp", "neg"),
        "roc_auc": auc(roc_auc_score, "roc_auc"),
        "pr_auc": auc(average_precision_score, "pr_auc"),
    }
