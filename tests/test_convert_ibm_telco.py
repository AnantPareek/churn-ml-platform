import pandas as pd
import pytest

from scripts import convert_ibm_telco as conv
from src import config, data
from tests.conftest import N_BLANK_TOTAL_CHARGES

LEAKAGE_AND_LOCATION = {
    "Count": 1,
    # Obviously fake location values; never copy real rows into fixtures.
    "Country": "Testland",
    "State": "Test State",
    "City": "Test City",
    "Zip Code": 0,
    "Lat Long": "0.0, 0.0",
    "Latitude": 0.0,
    "Longitude": 0.0,
    "Churn Value": 0,
    "Churn Score": 50,
    "CLTV": 3000,
    "Churn Reason": "Moved",
}


def _ibm_shaped(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn a Kaggle-schema synthetic frame into the IBM extended schema."""
    ibm = raw.rename(columns={v: k for k, v in conv.COLUMN_MAP.items()})
    ibm["Senior Citizen"] = ibm["Senior Citizen"].map({1: "Yes", 0: "No"})
    for col, value in LEAKAGE_AND_LOCATION.items():
        ibm[col] = value
    return ibm


def test_convert_restores_spec_schema_exactly(synthetic_df: pd.DataFrame) -> None:
    out = conv.convert(_ibm_shaped(synthetic_df))
    assert list(out.columns) == config.RAW_COLUMNS
    pd.testing.assert_frame_equal(out, synthetic_df, check_dtype=False)


def test_convert_drops_leakage_and_location_columns(synthetic_df: pd.DataFrame) -> None:
    out = conv.convert(_ibm_shaped(synthetic_df))
    assert not set(LEAKAGE_AND_LOCATION) & set(out.columns)


def test_converted_csv_loads_and_cleans(tmp_path, synthetic_df: pd.DataFrame) -> None:
    src, dst = tmp_path / "ibm.csv", tmp_path / "telco_churn.csv"
    _ibm_shaped(synthetic_df).to_csv(src, index=False)
    conv.main([str(src), "--out", str(dst)])
    cleaned = data.clean(data.load_raw(dst))
    assert len(cleaned) == len(synthetic_df)
    assert cleaned["TotalCharges"].isna().sum() == N_BLANK_TOTAL_CHARGES


def test_convert_missing_column_raises(synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Tenure Months"):
        conv.convert(_ibm_shaped(synthetic_df).drop(columns=["Tenure Months"]))


def test_convert_unexpected_senior_value_raises(synthetic_df: pd.DataFrame) -> None:
    ibm = _ibm_shaped(synthetic_df)
    ibm.loc[0, "Senior Citizen"] = "Maybe"
    with pytest.raises(ValueError, match="Senior Citizen"):
        conv.convert(ibm)
