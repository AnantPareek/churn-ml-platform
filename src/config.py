"""Single source of truth for paths, seeds and column groups."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT / "data" / "raw" / "telco_churn.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
LOG_DIR = ROOT / "logs"

SEED = 42
VAL_SIZE = 0.15
TEST_SIZE = 0.15

TARGET = "Churn"
POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"

# customerID is an identifier; gender is excluded for responsible-AI reasons (TDD section 13).
DROP_COLUMNS = ["customerID", "gender"]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
# SeniorCitizen is a 0/1 integer in the CSV but is treated as categorical.
CATEGORICAL_FEATURES = [
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

RAW_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]
