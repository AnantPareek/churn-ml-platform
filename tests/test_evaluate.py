import numpy as np
import pytest
from sklearn.metrics import f1_score

from src import evaluate


def test_metrics_match_hand_computed_values() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = evaluate.compute_metrics(y, p, threshold=0.5)
    # Predictions [0, 1, 0, 1]: TP=1, FP=1, FN=1.
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    # 3 of 4 (pos, neg) pairs ranked correctly.
    assert m["roc_auc"] == pytest.approx(0.75)
    # Average precision: 0.5 * 1.0 + 0.5 * 2/3.
    assert m["pr_auc"] == pytest.approx(5 / 6)
    assert all(isinstance(v, float) for v in m.values())


def test_metrics_no_predicted_positives_gives_zero_not_error() -> None:
    m = evaluate.compute_metrics(np.array([0, 1]), np.array([0.1, 0.2]), threshold=0.9)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0


def test_select_threshold_simple_case() -> None:
    y = np.array([0, 1, 1])
    p = np.array([0.2, 0.6, 0.7])
    assert evaluate.select_threshold(y, p) == pytest.approx(0.6)


def test_select_threshold_maximizes_f1_by_brute_force() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.2, size=200), 0, 1)
    t = evaluate.select_threshold(y, p)
    best = max(f1_score(y, p >= c) for c in np.unique(p))
    assert f1_score(y, p >= t) == pytest.approx(best)
    assert t in set(p)


def test_latency_benchmark_returns_ordered_percentiles() -> None:
    rows = [np.zeros((1, 3)) for _ in range(5)]
    calls = []
    lat = evaluate.benchmark_latency(lambda r: calls.append(r), rows, n_calls=50)
    assert len(calls) == 50
    assert set(lat) == {"p50", "p95"}
    assert 0.0 <= lat["p50"] <= lat["p95"]
