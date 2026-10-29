"""Load, clean and split the Telco churn data."""

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

logger = logging.getLogger(__name__)

XYPair = tuple[pd.DataFrame, pd.Series]
# Numeric columns that must be present in every row (blank TotalCharges is allowed).
REQUIRED_NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges"]


def load_raw(path: Path | str = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV, failing with instructions if it is missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download the IBM Telco Customer Churn CSV "
            f"manually and save it as {config.RAW_DATA_PATH} (it is never downloaded "
            "automatically)."
        )
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file {path} is empty.") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Dataset file {path} is not UTF-8 encoded; re-save it as UTF-8.") from exc


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, strip strings, drop ID/sensitive columns, coerce types.

    Rows with blank `TotalCharges` are kept as NaN; the preprocessor imputes them. A row whose
    customerID already appeared is dropped (a repeated customer could land in both train and
    test). String features must use the values the API accepts.
    """
    missing = [c for c in config.RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing expected columns: {missing}")

    repeated = df["customerID"].duplicated()
    if repeated.any():
        logger.warning(
            "Dropped %d rows whose customerID appears earlier in the data", repeated.sum()
        )
        df = df[~repeated]
    df = df.drop(columns=config.DROP_COLUMNS).reset_index(drop=True)
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    # Strip strings only: .str.strip() would turn numbers in a mixed column into NaN.
    df[str_cols] = df[str_cols].apply(
        lambda s: s.map(lambda v: v.strip() if isinstance(v, str) else v)
    )

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    for col in REQUIRED_NUMERIC:
        values = pd.to_numeric(df[col], errors="coerce")
        n_bad = int(values.isna().sum())
        if n_bad:
            raise ValueError(f"Column {col!r} has {n_bad} missing or non-numeric values")
        df[col] = values
    for col, allowed in config.CATEGORY_VALUES.items():
        n_missing = int(df[col].isna().sum())
        if n_missing:
            raise ValueError(f"Column {col!r} has {n_missing} missing values")
        unknown = sorted(set(df[col]) - set(allowed))
        if unknown:
            raise ValueError(
                f"Column {col!r} has values the API does not accept: {unknown[:5]} "
                f"(allowed: {list(allowed)})"
            )
    if not df["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("Column 'SeniorCitizen' must contain only 0 and 1")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype("int64")
    if (df["tenure"] % 1 == 0).all():
        df["tenure"] = df["tenure"].astype("int64")

    labels = {config.POSITIVE_LABEL: 1, config.NEGATIVE_LABEL: 0}
    bad = sorted(set(df[config.TARGET].dropna()) - labels.keys()) + (
        ["<missing>"] if df[config.TARGET].isna().any() else []
    )
    if bad:
        raise ValueError(f"Column {config.TARGET!r} has unexpected values: {bad}")
    df[config.TARGET] = df[config.TARGET].map(labels).astype("int64")
    return df


def check_trainable(df: pd.DataFrame) -> None:
    """Raise ValueError if a cleaned dataset is too small or one-sided to train and split."""
    if len(df) < config.MIN_TRAINING_ROWS:
        raise ValueError(
            f"Training needs at least {config.MIN_TRAINING_ROWS} rows; the dataset has {len(df)}."
        )
    for col in config.NUMERIC_FEATURES:
        if df[col].isna().all():
            raise ValueError(f"Column {col!r} has no values (every row is blank)")
    counts = df[config.TARGET].value_counts()
    smallest = int(min(counts.get(0, 0), counts.get(1, 0)))
    if smallest < config.MIN_ROWS_PER_CLASS:
        raise ValueError(
            f"Training needs at least {config.MIN_ROWS_PER_CLASS} churned and not-churned rows "
            f"each; the dataset has {int(counts.get(1, 0))} churned and "
            f"{int(counts.get(0, 0))} not churned."
        )


def split(df: pd.DataFrame, random_state: int = config.SEED) -> tuple[XYPair, XYPair, XYPair]:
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
