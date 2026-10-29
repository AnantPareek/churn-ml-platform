import numpy as np
import pandas as pd
import pytest

from src import config, data
from tests.conftest import N_BLANK_TOTAL_CHARGES


def test_clean_blank_total_charges_become_nan_and_rows_kept(synthetic_df: pd.DataFrame) -> None:
    cleaned = data.clean(synthetic_df)
    assert len(cleaned) == len(synthetic_df)
    assert pd.api.types.is_float_dtype(cleaned["TotalCharges"])
    assert cleaned["TotalCharges"].isna().sum() == N_BLANK_TOTAL_CHARGES


def test_clean_drops_id_and_gender(synthetic_df: pd.DataFrame) -> None:
    cleaned = data.clean(synthetic_df)
    assert "customerID" not in cleaned.columns
    assert "gender" not in cleaned.columns


def test_clean_target_is_binary_int(synthetic_df: pd.DataFrame) -> None:
    cleaned = data.clean(synthetic_df)
    assert set(cleaned[config.TARGET].unique()) == {0, 1}
    assert pd.api.types.is_integer_dtype(cleaned[config.TARGET])
    assert cleaned[config.TARGET].sum() == (synthetic_df["Churn"] == "Yes").sum()


def test_clean_strips_whitespace(synthetic_df: pd.DataFrame) -> None:
    synthetic_df.loc[0, "Contract"] = "  Two year "
    synthetic_df.loc[1, "Churn"] = " Yes"
    cleaned = data.clean(synthetic_df)
    assert cleaned.loc[0, "Contract"] == "Two year"
    assert cleaned.loc[1, config.TARGET] == 1


def test_clean_does_not_mutate_input(synthetic_df: pd.DataFrame) -> None:
    before = synthetic_df.copy()
    data.clean(synthetic_df)
    pd.testing.assert_frame_equal(synthetic_df, before)


def test_clean_missing_column_raises_clear_error(synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Contract"):
        data.clean(synthetic_df.drop(columns=["Contract"]))


def test_clean_unexpected_target_value_raises(synthetic_df: pd.DataFrame) -> None:
    synthetic_df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Churn"):
        data.clean(synthetic_df)


def test_load_raw_missing_file_gives_clear_message(tmp_path) -> None:
    missing = tmp_path / "telco_churn.csv"
    with pytest.raises(FileNotFoundError, match="telco_churn.csv"):
        data.load_raw(missing)


def test_load_raw_round_trip_keeps_blank_total_charges(tmp_path, synthetic_df) -> None:
    path = tmp_path / "telco_churn.csv"
    synthetic_df.to_csv(path, index=False)
    cleaned = data.clean(data.load_raw(path))
    assert cleaned["TotalCharges"].isna().sum() == N_BLANK_TOTAL_CHARGES
    assert len(cleaned) == len(synthetic_df)


def _split(df: pd.DataFrame, seed: int = config.SEED):
    return data.split(data.clean(df), random_state=seed)


def test_split_sizes_are_70_15_15(synthetic_df: pd.DataFrame) -> None:
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = _split(synthetic_df)
    n = len(synthetic_df)
    assert len(X_tr) + len(X_va) + len(X_te) == n
    assert len(X_te) == pytest.approx(0.15 * n, abs=1)
    assert len(X_va) == pytest.approx(0.15 * n, abs=1)
    for X, y in [(X_tr, y_tr), (X_va, y_va), (X_te, y_te)]:
        assert X.index.equals(y.index)
        assert config.TARGET not in X.columns


def test_split_is_disjoint(synthetic_df: pd.DataFrame) -> None:
    (X_tr, _), (X_va, _), (X_te, _) = _split(synthetic_df)
    tr, va, te = set(X_tr.index), set(X_va.index), set(X_te.index)
    assert not (tr & va or tr & te or va & te)


def test_split_is_stratified(synthetic_df: pd.DataFrame) -> None:
    (_, y_tr), (_, y_va), (_, y_te) = _split(synthetic_df)
    overall = data.clean(synthetic_df)[config.TARGET].mean()
    for y in (y_tr, y_va, y_te):
        # Stratification keeps each split's positive rate within one sample of overall.
        assert abs(y.mean() - overall) <= 1.0 / len(y) + 1e-9


def test_split_is_deterministic_for_seed(synthetic_df: pd.DataFrame) -> None:
    first, second = _split(synthetic_df), _split(synthetic_df)
    for (X_a, _), (X_b, _) in zip(first, second, strict=True):
        assert X_a.index.equals(X_b.index)
    other = _split(synthetic_df, seed=7)
    assert not np.array_equal(first[0][0].index, other[0][0].index)
