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


def _subgroup_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.array(["0"] * 300 + ["1"] * 80)
    y = (rng.random(380) < np.where(groups == "1", 0.4, 0.25)).astype(int)
    proba = np.clip(y * 0.3 + rng.random(380) * 0.7, 0, 1)
    return y, proba, groups


def test_subgroup_metrics_match_metrics_on_each_subset() -> None:
    y, proba, groups = _subgroup_data()
    result = evaluate.subgroup_metrics(y, proba, 0.5, groups, n_boot=50)
    assert set(result) == {"0", "1"}
    for g, entry in result.items():
        mask = groups == g
        want = evaluate.compute_metrics(y[mask], proba[mask], 0.5)
        for key, value in want.items():
            assert entry[key] == pytest.approx(value)
        assert entry["n"] == mask.sum() and entry["n_positive"] == y[mask].sum()
        assert entry["positive_rate"] == pytest.approx(y[mask].mean())
        assert entry["flagged_rate"] == pytest.approx((proba[mask] >= 0.5).mean())


def test_subgroup_intervals_bracket_the_estimate_and_are_seeded() -> None:
    y, proba, groups = _subgroup_data()
    first = evaluate.subgroup_metrics(y, proba, 0.5, groups, n_boot=200, seed=3)
    assert first == evaluate.subgroup_metrics(y, proba, 0.5, groups, n_boot=200, seed=3)
    assert first != evaluate.subgroup_metrics(y, proba, 0.5, groups, n_boot=200, seed=4)
    for entry in first.values():
        for key in ("roc_auc", "pr_auc", "recall", "precision", "fpr"):
            lo, hi = entry["ci95"][key]
            assert 0.0 <= lo <= entry[key] <= hi <= 1.0, key
    # The smaller group has the wider interval.
    width = {g: e["ci95"]["recall"][1] - e["ci95"]["recall"][0] for g, e in first.items()}
    assert width["1"] > width["0"]


def test_subgroup_with_one_class_has_no_auc() -> None:
    y = np.array([0, 0, 0, 1, 1, 0])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.4])
    groups = np.array(["a", "a", "a", "b", "b", "b"])
    result = evaluate.subgroup_metrics(y, proba, 0.5, groups, n_boot=20)
    assert result["a"]["roc_auc"] is None and result["a"]["pr_auc"] is None
    assert result["a"]["ci95"]["pr_auc"] is None and result["a"]["ci95"]["roc_auc"] is None
    assert result["b"]["roc_auc"] == 1.0


def test_interval_is_the_central_95_percent() -> None:
    assert evaluate._interval(list(range(1001))) == [25.0, 975.0]
    assert evaluate._interval([float("nan")]) is None


def test_wilson_interval_matches_the_published_value() -> None:
    assert evaluate.wilson_interval(8, 10) == pytest.approx([0.4902, 0.9433], abs=5e-5)
    assert evaluate.wilson_interval(0, 0) is None


def test_newcombe_interval_matches_the_published_value() -> None:
    # Newcombe (1998), method 10: 56/70 minus 48/80.
    low, high = evaluate.newcombe_interval(48, 80, 56, 70)
    assert (low, high) == pytest.approx((0.0524, 0.3339), abs=5e-5)


def test_subgroup_flags_a_score_exactly_at_the_threshold() -> None:
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.5, 0.5, 0.1, 0.9])
    result = evaluate.subgroup_metrics(y, proba, 0.5, np.zeros(4), n_boot=5)
    assert result["0.0"]["flagged_rate"] == 0.75
    assert result["0.0"]["recall"] == 1.0


def test_subgroup_proportions_use_the_right_denominators() -> None:
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    proba = np.array([0.9, 0.9, 0.9, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1])
    entry = evaluate.subgroup_metrics(y, proba, 0.5, np.zeros(10), n_boot=5)["0.0"]
    assert entry["recall"] == 0.75 and entry["precision"] == 0.75
    assert entry["fpr"] == pytest.approx(1 / 6)
    assert entry["ci95"]["recall"] == evaluate.wilson_interval(3, 4)
    assert entry["ci95"]["precision"] == evaluate.wilson_interval(3, 4)
    assert entry["ci95"]["fpr"] == evaluate.wilson_interval(1, 6)


def test_subgroup_differences_are_second_group_minus_first() -> None:
    y, proba, groups = _subgroup_data()
    per_group = evaluate.subgroup_metrics(y, proba, 0.5, groups, n_boot=20)
    diff = evaluate.subgroup_differences(y, proba, 0.5, groups, n_boot=200, seed=3)
    assert diff == evaluate.subgroup_differences(y, proba, 0.5, groups, n_boot=200, seed=3)
    assert diff["groups"] == ["0", "1"]
    for key in ("recall", "fpr", "roc_auc", "pr_auc"):
        want = per_group["1"][key] - per_group["0"][key]
        assert diff[key]["difference"] == pytest.approx(want), key
        low, high = diff[key]["ci95"]
        assert low <= want <= high, key
    pos = {g: int(y[groups == g].sum()) for g in ("0", "1")}
    tp = {g: int(((proba >= 0.5) & (y == 1))[groups == g].sum()) for g in ("0", "1")}
    assert diff["recall"]["ci95"] == evaluate.newcombe_interval(
        tp["0"], pos["0"], tp["1"], pos["1"]
    )


def test_subgroup_differences_need_two_groups_with_both_classes() -> None:
    y, proba, groups = _subgroup_data()
    assert evaluate.subgroup_differences(y, proba, 0.5, np.zeros(len(y)), n_boot=5) is None
    y = np.array([0, 0, 0, 1, 1, 0])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.4])
    groups = np.array(["a", "a", "a", "b", "b", "b"])
    diff = evaluate.subgroup_differences(y, proba, 0.5, groups, n_boot=5)
    assert diff["recall"] is None and diff["roc_auc"] is None
    assert diff["fpr"]["difference"] == 0.0


def test_subgroup_differences_flag_a_score_exactly_at_the_threshold() -> None:
    y = np.array([1, 0, 1, 0])
    proba = np.array([0.5, 0.1, 0.9, 0.5])
    groups = np.array(["a", "a", "b", "b"])
    diff = evaluate.subgroup_differences(y, proba, 0.5, groups, n_boot=5)
    assert diff["recall"]["difference"] == 0.0  # 1/1 in both groups
    assert diff["fpr"]["difference"] == 1.0  # 0/1 against 1/1
