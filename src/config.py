"""Single source of truth for paths, seeds and column groups."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT / "data" / "raw" / "telco_churn.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
LOG_DIR = ROOT / "logs"
METRICS_PATH = REPORTS_DIR / "metrics.json"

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

# Models (TDD section 7). The dummy model is a sanity floor and is never served.
SERVING_CANDIDATES = ("logreg", "hgb", "mlp")
MODEL_ENV_VAR = "CHURN_MODEL"

MLP_HIDDEN = (64, 32)
MLP_DROPOUT = 0.3
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4
MLP_BATCH_SIZE = 256
MLP_MAX_EPOCHS = 100
MLP_PATIENCE = 10

LATENCY_CALLS = 1000

# Drift monitoring (TDD section 11).
DRIFT_BINS = 10
DRIFT_SAMPLE_SIZE = 1000
# 200-row windows flagged ~14% of clean real-data windows; 500 flagged none (M4-5 audit).
DRIFT_MIN_SAMPLES = 500
DRIFT_WINDOW = 500
PSI_EPS = 1e-4
# Per-check PSI thresholds come from the chi-square noise model of PSI under no drift,
# with these overall false-alarm budgets split across all checks in a report (Bonferroni).
DRIFT_FALSE_ALARM_MODERATE = 0.01  # ~1% of clean windows flagged moderate or worse
DRIFT_FALSE_ALARM_SIGNIFICANT = 0.001  # ~0.1% flagged significant
PSI_FLOOR = 0.02  # thresholds never go lower, so huge windows don't flag trivial differences
