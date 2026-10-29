import json
import math

import numpy as np
import pandas as pd
import pytest

from src import config, data, drift
from tests.conftest import make_synthetic_df


def _features(n: int, seed: int) -> pd.DataFrame:
    return data.clean(make_synthetic_df(n=n, seed=seed)).drop(columns=[config.TARGET])


@pytest.fixture(scope="module")
def reference() -> dict:
    rng = np.random.default_rng(0)
    probs = {name: rng.beta(2, 5, size=1500) for name in config.SERVING_CANDIDATES}
    return drift.build_reference(_features(3000, seed=0), probs)


# ---------- psi ----------


def test_psi_identical_distributions_is_zero() -> None:
    assert drift.psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0, abs=1e-12)


def test_psi_matches_hand_computed_value() -> None:
    # (0.9 - 0.5) ln(0.9 / 0.5) + (0.1 - 0.5) ln(0.1 / 0.5)
    expected = 0.4 * math.log(1.8) + 0.4 * math.log(5.0)
    assert drift.psi([0.5, 0.5], [0.9, 0.1]) == pytest.approx(expected)


def test_psi_clips_empty_bins_to_stay_finite() -> None:
    value = drift.psi([0.5, 0.5], [1.0, 0.0])
    assert math.isfinite(value) and value > 0.25


@pytest.mark.parametrize(
    ("value", "status"),
    [
        (0.0, "stable"),
        (0.099, "stable"),
        (0.1, "moderate"),
        (0.25, "moderate"),
        (0.2501, "significant"),
    ],
)
def test_psi_bands(value: float, status: str) -> None:
    assert drift.psi_status(value) == status


# ---------- binning and reference ----------


def test_numeric_reference_deciles_and_sample() -> None:
    values = np.random.default_rng(1).uniform(0, 100, size=5000)
    ref = drift.numeric_reference(values, seed=7)
    assert len(ref["edges"]) == 9
    assert sum(ref["proportions"]) == pytest.approx(1.0)
    assert all(p == pytest.approx(0.1, abs=0.01) for p in ref["proportions"])
    assert len(ref["sample"]) == config.DRIFT_SAMPLE_SIZE
    assert set(ref["sample"]) <= set(values.tolist())
    assert drift.numeric_reference(values, seed=7) == ref


def test_numeric_reference_drops_nan_and_keeps_small_samples() -> None:
    values = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    ref = drift.numeric_reference(values, seed=0)
    assert len(ref["sample"]) == 4 and not any(math.isnan(v) for v in ref["sample"])


def test_bin_proportions_puts_out_of_range_values_in_end_bins() -> None:
    props = drift.bin_proportions(np.array([-100.0, 0.5, 1.5, 100.0, np.nan]), [1.0, 2.0])
    np.testing.assert_allclose(props, [0.5, 0.25, 0.25])


def test_build_reference_covers_all_features_and_is_json(reference) -> None:
    assert set(reference["numeric"]) == set(config.NUMERIC_FEATURES)
    assert set(reference["categorical"]) == set(config.CATEGORICAL_FEATURES)
    assert set(reference["probability"]) == set(config.SERVING_CANDIDATES)
    for props in reference["categorical"].values():
        assert sum(props.values()) == pytest.approx(1.0)
    assert set(reference["categorical"]["SeniorCitizen"]) == {"0", "1"}
    assert json.loads(json.dumps(reference)) == reference


# ---------- ks ----------


def test_ks_flags_shift_and_not_no_shift() -> None:
    rng = np.random.default_rng(3)
    ref = rng.normal(0, 1, 1000)
    same = drift.ks_numeric(ref, rng.normal(0, 1, 500))
    shifted = drift.ks_numeric(ref, rng.normal(0.5, 1, 500))
    assert same["p_value"] > 0.05
    assert shifted["p_value"] < 0.01 and shifted["statistic"] > same["statistic"]


# ---------- report ----------


def test_report_insufficient_data_below_min_samples(reference) -> None:
    current = _features(1000, seed=5)
    report = drift.drift_report(reference, current.head(199), min_samples=200)
    assert report["status"] == "insufficient_data"
    assert report["n_samples"] == 199 and report["features"] == {}
    assert drift.drift_report(reference, current.head(200))["status"] != "insufficient_data"


def test_report_same_distribution_is_stable(reference) -> None:
    report = drift.drift_report(reference, _features(1000, seed=5))
    assert report["status"] == "stable", {k: v["psi"] for k, v in report["features"].items()}
    assert set(report["features"]) == set(config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES)
    num, cat = report["features"]["MonthlyCharges"], report["features"]["Contract"]
    assert num["type"] == "numeric" and {"psi", "status", "ks_statistic", "ks_p_value"} <= set(num)
    assert cat["type"] == "categorical" and "ks_statistic" not in cat
    assert report["probability"] is None


def test_report_detects_shifted_features(reference) -> None:
    current = _features(1000, seed=5)
    current["MonthlyCharges"] = current["MonthlyCharges"] + 40
    current["Contract"] = "Month-to-month"
    report = drift.drift_report(reference, current)
    assert report["status"] == "significant"
    assert report["features"]["MonthlyCharges"]["status"] == "significant"
    assert report["features"]["Contract"]["status"] == "significant"
    assert report["features"]["tenure"]["status"] == "stable"


def test_report_handles_null_total_charges(reference) -> None:
    current = _features(1000, seed=5)
    current.loc[current.index[:300], "TotalCharges"] = np.nan
    report = drift.drift_report(reference, current)
    assert math.isfinite(report["features"]["TotalCharges"]["psi"])


def test_report_probability_drift_uses_the_served_model(reference) -> None:
    current = _features(1000, seed=5)
    rng = np.random.default_rng(9)
    same = drift.drift_report(
        reference, current, probabilities=rng.beta(2, 5, 1000), model_name="hgb"
    )
    assert same["probability"]["status"] == "stable"
    high = np.clip(rng.beta(2, 5, 1000) + 0.4, 0, 1)
    shifted = drift.drift_report(reference, current, probabilities=high, model_name="hgb")
    assert shifted["probability"]["status"] == "significant"
    assert shifted["status"] == "significant"


def test_report_all_null_numeric_column_has_no_nan(reference) -> None:
    current = _features(300, seed=5)
    current["TotalCharges"] = np.nan
    entry = drift.drift_report(reference, current)["features"]["TotalCharges"]
    assert entry["ks_statistic"] is None and entry["ks_p_value"] is None
    assert math.isfinite(entry["psi"]) and entry["status"] == "significant"
    assert json.dumps(entry, allow_nan=False)
