"""Load, clean and split the Telco churn data."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

XYPair = tuple[pd.DataFrame, pd.Series]


def load_raw(path: Path | str = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV, failing with instructions if it is missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download the IBM Telco Customer Churn CSV "
            f"manually and save it as {config.RAW_DATA_PATH} (it is never downloaded "
            "automatically)."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, strip strings, drop ID/sensitive columns, coerce types.

    Rows with blank `TotalCharges` are kept as NaN; the preprocessor imputes them.
    """
    missing = [c for c in config.RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing expected columns: {missing}")

    df = df.drop(columns=config.DROP_COLUMNS).reset_index(drop=True)
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    labels = {config.POSITIVE_LABEL: 1, config.NEGATIVE_LABEL: 0}
    bad = sorted(set(df[config.TARGET].dropna()) - labels.keys()) + (
        ["<missing>"] if df[config.TARGET].isna().any() else []
    )
    if bad:
        raise ValueError(f"Column {config.TARGET!r} has unexpected values: {bad}")
    df[config.TARGET] = df[config.TARGET].map(labels).astype("int64")
    return df


def split(
    df: pd.DataFrame, random_state: int = config.SEED
) -> tuple[XYPair, XYPair, XYPair]:
    """Stratified 70/15/15 split into (X, y) pairs for train, val and test."""
    X, y = df.drop(columns=[config.TARGET]), df[config.TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=random_state
    )
    val_fraction = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_fraction, stratify=y_rest, random_state=random_state
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
