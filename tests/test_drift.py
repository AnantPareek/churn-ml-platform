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


# ---------- per-check thresholds (chi-square noise model, 0.02 floor) ----------


def _chi2_threshold(alpha: float, n_bins: int, n_cur: int, n_ref: int, n_checks: int) -> float:
    from scipy.stats import chi2

    noise = chi2.ppf(1 - alpha / n_checks, n_bins - 1) * (1 / n_cur + 1 / n_ref)
    return max(config.PSI_FLOOR, noise)


def test_thresholds_follow_the_chi_square_noise_model() -> None:
    t = drift.psi_thresholds(n_bins=10, n_current=500, n_reference=4929, n_checks=22)
    assert t["moderate"] == pytest.approx(_chi2_threshold(0.01, 10, 500, 4929, 22))
    assert t["significant"] == pytest.approx(_chi2_threshold(0.001, 10, 500, 4929, 22))
    assert config.PSI_FLOOR < t["moderate"] < t["significant"]


def test_thresholds_shrink_with_window_size_down_to_the_floor() -> None:
    small = drift.psi_thresholds(10, 500, 4929, 22)["moderate"]
    large = drift.psi_thresholds(10, 2000, 4929, 22)["moderate"]
    assert large < small
    huge = drift.psi_thresholds(3, 1_000_000, 10_000_000, 22)
    assert huge == {"moderate": config.PSI_FLOOR, "significant": config.PSI_FLOOR}


def test_few_category_features_get_lower_thresholds_than_deciles() -> None:
    three = drift.psi_thresholds(3, 500, 4929, 22)["moderate"]
    ten = drift.psi_thresholds(10, 500, 4929, 22)["moderate"]
    assert three < ten


@pytest.mark.parametrize(
    ("value", "status"),
    [
        (0.0, "stable"),
        (0.049, "stable"),
        (0.05, "moderate"),
        (0.1, "moderate"),
        (0.1001, "significant"),
    ],
)
def test_status_against_thresholds(value: float, status: str) -> None:
    assert drift.psi_status(value, {"moderate": 0.05, "significant": 0.1}) == status


def test_numeric_reference_deciles_and_sample() -> None:
    values = np.random.default_rng(1).uniform(0, 100, size=5000)
    ref = drift.numeric_reference(values, seed=7)
    assert len(ref["edges"]) == 9
    assert sum(ref["proportions"]) == pytest.approx(1.0)
    assert all(p == pytest.approx(0.1, abs=0.01) for p in ref["proportions"])
    assert len(ref["sample"]) == config.DRIFT_SAMPLE_SIZE
    assert ref["n"] == 5000 and ref["n_missing"] == 0
    assert set(ref["sample"]) <= set(values.tolist())
    assert drift.numeric_reference(values, seed=7) == ref


def test_numeric_reference_drops_nan_and_keeps_small_samples() -> None:
    values = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    ref = drift.numeric_reference(values, seed=0)
    assert len(ref["sample"]) == 4 and not any(math.isnan(v) for v in ref["sample"])
    assert ref["n"] == 4 and ref["n_missing"] == 1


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


def test_default_min_samples_is_500() -> None:
    # 200-row windows raised false alarms on ~14% of clean real-data windows (M4-5 audit).
    assert config.DRIFT_MIN_SAMPLES == 500


def test_report_insufficient_data_below_min_samples(reference) -> None:
    current = _features(1000, seed=5)
    n = config.DRIFT_MIN_SAMPLES
    report = drift.drift_report(reference, current.head(n - 1))
    assert report["status"] == "insufficient_data"
    assert report["n_samples"] == n - 1 and report["features"] == {}
    assert drift.drift_report(reference, current.head(n))["status"] != "insufficient_data"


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
    current = _features(600, seed=5)
    current["TotalCharges"] = np.nan
    entry = drift.drift_report(reference, current)["features"]["TotalCharges"]
    assert entry["ks_statistic"] is None and entry["ks_p_value"] is None
    assert entry["expected_psi_no_drift"] is None
    missing = drift.drift_report(reference, current)["missing"]["TotalCharges"]
    assert missing["share"] == 1.0 and missing["status"] == "significant"
    assert math.isfinite(entry["psi"]) and entry["status"] == "significant"
    assert json.dumps(entry, allow_nan=False)


def test_unseen_category_counts_as_other_share(reference) -> None:
    current = _features(1000, seed=5)
    current["PaymentMethod"] = current["PaymentMethod"].astype(object)
    current.iloc[:200, current.columns.get_loc("PaymentMethod")] = "Crypto"
    entry = drift.drift_report(reference, current)["features"]["PaymentMethod"]
    assert entry["status"] == "significant"
    clean = drift.drift_report(reference, _features(1000, seed=5))["features"]["PaymentMethod"]
    assert clean["status"] == "stable"


def test_report_gives_the_no_drift_noise_floor(reference) -> None:
    rng = np.random.default_rng(9)
    report = drift.drift_report(
        reference, _features(1000, seed=5), probabilities=rng.beta(2, 5, 1000), model_name="hgb"
    )
    bins = len(reference["numeric"]["tenure"]["proportions"])
    expected = (bins - 1) * (1 / 1000 + 1 / reference["numeric"]["tenure"]["n"])
    assert report["features"]["tenure"]["expected_psi_no_drift"] == pytest.approx(expected)
    cats = len(reference["categorical"]["Contract"])
    assert report["features"]["Contract"]["expected_psi_no_drift"] == pytest.approx(
        (cats - 1) * (1 / 1000 + 1 / reference["n_train"])
    )
    prob_n = reference["probability"]["hgb"]["n"]
    assert report["probability"]["expected_psi_no_drift"] == pytest.approx(
        (len(reference["probability"]["hgb"]["proportions"]) - 1) * (1 / 1000 + 1 / prob_n)
    )


def test_validate_reference_rejects_missing_fields(reference) -> None:
    drift.validate_reference(reference)  # current format passes
    broken = json.loads(json.dumps(reference))
    del broken["numeric"]["tenure"]["n"]
    with pytest.raises(ValueError, match="tenure"):
        drift.validate_reference(broken)
    with pytest.raises(ValueError, match="probability"):
        drift.validate_reference({k: v for k, v in reference.items() if k != "probability"})


# ---------- report: thresholds, missing values, false-alarm budget ----------


def test_report_entries_carry_their_thresholds(reference) -> None:
    rng = np.random.default_rng(9)
    report = drift.drift_report(
        reference, _features(1000, seed=5), probabilities=rng.beta(2, 5, 1000), model_name="hgb"
    )
    n_checks = 2 * len(config.NUMERIC_FEATURES) + len(config.CATEGORICAL_FEATURES) + 1
    assert report["n_checks"] == n_checks
    entry = report["features"]["Contract"]
    expected = drift.psi_thresholds(3, 1000, reference["n_train"], n_checks)
    assert entry["thresholds"] == pytest.approx(expected)
    assert set(report["probability"]["thresholds"]) == {"moderate", "significant"}


def test_missing_share_is_monitored(reference) -> None:
    clean = drift.drift_report(reference, _features(1000, seed=5))
    assert set(clean["missing"]) == set(config.NUMERIC_FEATURES)
    total = clean["missing"]["TotalCharges"]
    assert total["status"] == "stable"
    assert total["reference_share"] == pytest.approx(
        reference["numeric"]["TotalCharges"]["n_missing"] / reference["n_train"]
    )
    current = _features(1000, seed=5)
    current.loc[current.index[:300], "TotalCharges"] = np.nan
    shifted = drift.drift_report(reference, current)
    assert shifted["missing"]["TotalCharges"]["share"] == pytest.approx(0.3, abs=0.01)
    assert shifted["missing"]["TotalCharges"]["status"] == "significant"
    assert shifted["status"] == "significant"
    # The non-null values themselves are unchanged, so only the missing check fires.
    assert shifted["features"]["TotalCharges"]["status"] == "stable"


def test_small_contract_mix_shift_is_now_detected(reference) -> None:
    current = _features(1000, seed=5)
    rng = np.random.default_rng(0)
    others = np.flatnonzero(current["Contract"].to_numpy() != "Month-to-month")
    flip = rng.choice(others, size=100, replace=False)  # +10 points month-to-month
    current.iloc[flip, current.columns.get_loc("Contract")] = "Month-to-month"
    entry = drift.drift_report(reference, current)["features"]["Contract"]
    assert entry["psi"] < 0.1  # the old fixed band would have called this stable
    assert entry["status"] != "stable"


@pytest.mark.slow
def test_false_alarm_rate_on_no_drift_windows_is_within_budget() -> None:
    """Independent synthetic draws: about 1% of clean windows may be flagged, ~0.1% significant."""
    rng = np.random.default_rng(1)
    pool = _features(150_000, seed=11)
    ref_probs = rng.beta(2, 5, 3000)
    ref = drift.build_reference(_features(5000, seed=10), {"hgb": ref_probs})
    statuses = []
    for w in range(300):
        window = pool.iloc[w * 500 : (w + 1) * 500]
        report = drift.drift_report(
            ref, window, probabilities=rng.beta(2, 5, 500), model_name="hgb"
        )
        statuses.append(report["status"])
    flagged = sum(s != "stable" for s in statuses) / len(statuses)
    significant = statuses.count("significant") / len(statuses)
    assert flagged <= 0.03, statuses  # budget 1%; 3% allows for Monte Carlo error
    assert significant <= 0.01


# ---------- bins for the dashboard drill-down ----------


def test_bin_labels_describe_half_open_intervals() -> None:
    assert drift.bin_labels([1.0, 2.5]) == ["< 1", "[1, 2.5)", ">= 2.5"]
    assert drift.bin_labels([7.0]) == ["< 7", ">= 7"]


def test_report_entries_carry_reference_and_current_bins(reference) -> None:
    current = _features(1000, seed=5)
    rng = np.random.default_rng(9)
    report = drift.drift_report(
        reference, current, probabilities=rng.beta(2, 5, 1000), model_name="hgb"
    )
    num = report["features"]["MonthlyCharges"]["bins"]
    ref = reference["numeric"]["MonthlyCharges"]
    assert num["labels"] == drift.bin_labels(ref["edges"])
    assert num["reference"] == ref["proportions"]
    np.testing.assert_allclose(
        num["current"], drift.bin_proportions(current["MonthlyCharges"].to_numpy(), ref["edges"])
    )
    cat = report["features"]["Contract"]["bins"]
    assert cat["labels"] == list(reference["categorical"]["Contract"])
    assert sum(cat["current"]) == pytest.approx(1.0)
    miss = report["missing"]["TotalCharges"]["bins"]
    assert miss["labels"] == ["present", "missing"]
    assert miss["current"][1] == pytest.approx(report["missing"]["TotalCharges"]["share"])
    prob = report["probability"]["bins"]
    assert len(prob["labels"]) == len(prob["reference"]) == len(prob["current"])
    assert json.dumps(report, allow_nan=False)


def test_unseen_categories_get_their_own_bin(reference) -> None:
    current = _features(1000, seed=5)
    current["PaymentMethod"] = current["PaymentMethod"].astype(object)
    current.iloc[:200, current.columns.get_loc("PaymentMethod")] = "Crypto"
    bins = drift.drift_report(reference, current)["features"]["PaymentMethod"]["bins"]
    assert bins["labels"][-1] == "(not in training)"
    assert bins["reference"][-1] == 0.0 and bins["current"][-1] == pytest.approx(0.2)


def test_unseen_share_ignores_float_rounding() -> None:
    tenths = [0.1] * 10
    assert sum(tenths) < 1.0  # the rounding this guards against
    assert drift.unseen_share(tenths) == 0.0
    assert drift.unseen_share([0.5, 0.3]) == pytest.approx(0.2)
    assert drift.unseen_share([0.6, 0.4000000000000001]) == 0.0


# ---------- latent edge cases (bug-hunt R6) ----------


@pytest.mark.parametrize(
    ("expected", "actual"), [([0.5, float("nan")], [0.5, 0.5]), ([0.5, 0.5], [float("inf"), 0])]
)
def test_psi_rejects_non_finite_proportions(expected, actual) -> None:
    # A NaN PSI would otherwise compare False against both thresholds and read "significant".
    with pytest.raises(ValueError, match="finite"):
        drift.psi(expected, actual)


def test_missing_check_on_an_empty_window_is_finite(reference) -> None:
    result = drift._missing_drift(reference["numeric"]["TotalCharges"], np.array([]), 22)
    assert result["share"] == 0.0 and math.isfinite(result["psi"])


def test_numeric_reference_of_an_all_null_column_raises() -> None:
    with pytest.raises(ValueError, match="no non-missing values"):
        drift.numeric_reference(np.array([np.nan, np.nan]))


def test_training_data_with_an_all_null_numeric_column_is_rejected() -> None:
    df = data.clean(make_synthetic_df(n=300, seed=1).assign(TotalCharges=" "))
    with pytest.raises(ValueError, match="TotalCharges.*no values"):
        data.check_trainable(df)


def test_integer_valued_floats_match_integer_categories() -> None:
    # A float column (e.g. SeniorCitizen 0.0/1.0) must not look like unseen categories.
    as_float = drift.categorical_proportions(pd.Series([0.0, 1.0, 1.0]))
    assert as_float == drift.categorical_proportions(pd.Series([0, 1, 1]))
    assert drift.categorical_proportions(pd.Series(["Yes", "No"])) == {"No": 0.5, "Yes": 0.5}
