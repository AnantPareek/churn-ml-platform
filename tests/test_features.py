import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src import config, data, features


@pytest.fixture
def splits(synthetic_df: pd.DataFrame):
    return data.split(data.clean(synthetic_df))


def _fitted(X_train: pd.DataFrame):
    return features.build_preprocessor().fit(X_train)


def test_build_preprocessor_is_unfitted() -> None:
    with pytest.raises(NotFittedError):
        check_is_fitted(features.build_preprocessor())


def test_fit_uses_train_only(splits) -> None:
    (X_tr, _), (X_va, _), _ = splits
    pre = _fitted(X_tr)
    num = pre.named_transformers_["num"]
    imputer, scaler = num.named_steps["imputer"], num.named_steps["scaler"]
    medians, means = imputer.statistics_.copy(), scaler.mean_.copy()

    train_num = X_tr[config.NUMERIC_FEATURES]
    np.testing.assert_allclose(medians, train_num.median().to_numpy())
    np.testing.assert_allclose(means, train_num.fillna(train_num.median()).mean().to_numpy())

    pre.transform(X_va)
    np.testing.assert_array_equal(imputer.statistics_, medians)
    np.testing.assert_array_equal(scaler.mean_, means)


def test_unseen_category_does_not_raise(splits) -> None:
    (X_tr, _), (X_va, _), _ = splits
    pre = _fitted(X_tr)
    X_new = X_va.head(3).copy()
    X_new.iloc[0, X_new.columns.get_loc("Contract")] = "Three year"
    out = pre.transform(X_new)
    contract_cols = [i for i, n in enumerate(pre.get_feature_names_out()) if "Contract" in n]
    assert out[0, contract_cols].sum() == 0
    assert out[1, contract_cols].sum() == 1


def test_output_width_matches_feature_names(splits) -> None:
    (X_tr, _), _, _ = splits
    pre = _fitted(X_tr)
    out = pre.transform(X_tr)
    names = pre.get_feature_names_out()
    assert out.shape == (len(X_tr), len(names))
    assert len(set(names)) == len(names)


def test_nan_numeric_is_imputed_with_train_median(splits) -> None:
    (X_tr, _), (X_va, _), _ = splits
    pre = _fitted(X_tr)
    row = X_va.head(1).copy()
    row["TotalCharges"] = np.nan
    out = pre.transform(row)

    idx = list(pre.get_feature_names_out()).index("num__TotalCharges")
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    j = config.NUMERIC_FEATURES.index("TotalCharges")
    expected = (X_tr["TotalCharges"].median() - scaler.mean_[j]) / scaler.scale_[j]
    assert out[0, idx] == pytest.approx(expected)


def test_output_has_no_nan(splits) -> None:
    (X_tr, _), (X_va, _), (X_te, _) = splits
    assert (
        X_tr["TotalCharges"].isna().any()
        or X_va["TotalCharges"].isna().any()
        or X_te["TotalCharges"].isna().any()
    )
    pre = _fitted(X_tr)
    for X in (X_tr, X_va, X_te):
        out = pre.transform(X)
        assert out.dtype.kind == "f"
        assert not np.isnan(out).any()
