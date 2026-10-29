"""Shared fixtures. Tests never touch the real dataset or the network."""

import numpy as np
import pandas as pd
import pytest

YES_NO = ["Yes", "No"]
INTERNET_ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENT_METHODS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]
N_BLANK_TOTAL_CHARGES = 5


def make_synthetic_df(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Build a raw, Telco-shaped DataFrame (same columns and categories as the CSV).

    `TotalCharges` is a string column with a few blank values, as in the real file.
    The target is loosely tied to tenure, Contract and MonthlyCharges.
    `customerID` holds obviously synthetic placeholders, never real identifiers.
    """
    rng = np.random.default_rng(seed)
    choice = lambda values, p=None: rng.choice(values, size=n, p=p)  # noqa: E731

    tenure = rng.integers(0, 73, size=n)
    monthly = np.round(rng.uniform(18.0, 120.0, size=n), 2)
    contract = choice(CONTRACTS, p=[0.55, 0.25, 0.20])
    phone = choice(YES_NO, p=[0.9, 0.1])
    internet = choice(["DSL", "Fiber optic", "No"], p=[0.35, 0.45, 0.20])

    df = pd.DataFrame(
        {
            "customerID": [f"synthetic-{i:05d}" for i in range(n)],
            "gender": choice(["Female", "Male"]),
            "SeniorCitizen": rng.integers(0, 2, size=n),
            "Partner": choice(YES_NO),
            "Dependents": choice(YES_NO),
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": np.where(phone == "No", "No phone service", choice(YES_NO)),
            "InternetService": internet,
        }
    )
    for col in INTERNET_ADDONS:
        df[col] = np.where(internet == "No", "No internet service", choice(YES_NO))
    df["Contract"] = contract
    df["PaperlessBilling"] = choice(YES_NO)
    df["PaymentMethod"] = choice(PAYMENT_METHODS)
    df["MonthlyCharges"] = monthly

    total = np.round(tenure * monthly + rng.normal(0, 20, size=n).clip(min=0), 2)
    total_str = np.array([f"{v:.2f}" for v in total], dtype=object)
    total_str[rng.choice(n, size=N_BLANK_TOTAL_CHARGES, replace=False)] = " "
    df["TotalCharges"] = total_str

    logit = -1.0 + 1.5 * (contract == "Month-to-month") - 0.04 * tenure + 0.02 * (monthly - 65.0)
    churn = rng.random(n) < 1.0 / (1.0 + np.exp(-logit))
    df["Churn"] = np.where(churn, "Yes", "No")
    return df


@pytest.fixture(autouse=True)
def _no_model_override(monkeypatch) -> None:
    """Keep a CHURN_MODEL from the developer's shell out of every test."""
    monkeypatch.delenv("CHURN_MODEL", raising=False)


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Fresh raw synthetic DataFrame (n=600, seed=0) for each test."""
    return make_synthetic_df()


TEST_MLP_EPOCHS = 15
TEST_LATENCY_CALLS = 20


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory) -> dict:
    """Run the full training pipeline once on synthetic data into a temp dir."""
    from src import config
    from src.train import run_training

    root = tmp_path_factory.mktemp("trained")
    raw = make_synthetic_df(n=4000, seed=1)
    # Ignore any CHURN_MODEL set in the developer's shell.
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv(config.MODEL_ENV_VAR, raising=False)
        metrics = run_training(
            raw,
            artifact_dir=root / "artifacts",
            metrics_path=root / "reports" / "metrics.json",
            mlp_max_epochs=TEST_MLP_EPOCHS,
            latency_calls=TEST_LATENCY_CALLS,
        )
    return {
        "raw": raw,
        "metrics": metrics,
        "artifact_dir": root / "artifacts",
        "metrics_path": root / "reports" / "metrics.json",
    }


VALID_REQUEST = {
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 420.0,
}


@pytest.fixture
def client(trained_artifacts, tmp_path):
    """TestClient over create_app with the synthetic artifacts and a temp DB."""
    from fastapi.testclient import TestClient

    from api.main import create_app

    app = create_app(artifact_dir=trained_artifacts["artifact_dir"], db_path=tmp_path / "p.db")
    with TestClient(app) as test_client:
        yield test_client


def row_to_request(row: pd.Series) -> dict:
    """A cleaned feature row as a /predict JSON body (JSON numbers, null TotalCharges)."""
    body = row.to_dict()
    body["SeniorCitizen"], body["tenure"] = int(body["SeniorCitizen"]), int(body["tenure"])
    body["MonthlyCharges"] = float(body["MonthlyCharges"])
    total = body["TotalCharges"]
    body["TotalCharges"] = None if pd.isna(total) else float(total)
    return body


def log_predictions(client, rows: pd.DataFrame) -> None:
    """Fast path: write predictions for `rows` straight into a TestClient app's prediction log.

    /predict -> log is covered by its own tests; this skips HTTP for tests about /drift.
    """
    serving = client.app.state.serving
    probs = serving.model.predict_proba(serving.preprocessor.transform(rows))
    for (_, row), p in zip(rows.iterrows(), probs, strict=True):
        client.app.state.prediction_log.write(
            serving.version, row_to_request(row), float(p), p >= serving.threshold, 1.0
        )
