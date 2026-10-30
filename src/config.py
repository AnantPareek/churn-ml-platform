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

# Allowed values of the string features, as the API accepts them (tests keep the two in sync).
_YES_NO = ("Yes", "No")
_INTERNET_ADDON = ("Yes", "No", "No internet service")
CATEGORY_VALUES = {
    "Partner": _YES_NO,
    "Dependents": _YES_NO,
    "PhoneService": _YES_NO,
    "MultipleLines": ("Yes", "No", "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    "OnlineSecurity": _INTERNET_ADDON,
    "OnlineBackup": _INTERNET_ADDON,
    "DeviceProtection": _INTERNET_ADDON,
    "TechSupport": _INTERNET_ADDON,
    "StreamingTV": _INTERNET_ADDON,
    "StreamingMovies": _INTERNET_ADDON,
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": _YES_NO,
    "PaymentMethod": (
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ),
}

# Training data checks: fewer rows or churners than this fail with a clear message.
MIN_TRAINING_ROWS = 100
MIN_ROWS_PER_CLASS = 10

# API input limits (TDD section 9). Training maxima are about 119 (monthly) and 8,685
# (total); the bounds leave headroom while keeping inputs inside float32 (bug-hunt B1).
MAX_TENURE = 120
MAX_MONTHLY_CHARGES = 1_000.0
MAX_TOTAL_CHARGES = MAX_TENURE * MAX_MONTHLY_CHARGES
MAX_REQUEST_BYTES = 64 * 1024  # a valid /predict body is about 600 bytes
LOG_TIMEOUT_S = 1.0  # SQLite lock wait before a log write is dropped (default is 5 s)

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

# Test-set results per group of these features (model card). SeniorCitizen is a feature and a
# sensitive-attribute proxy (TDD section 13); AUC intervals are seeded bootstrap percentiles.
SUBGROUP_FEATURES = ("SeniorCitizen",)
SUBGROUP_BOOTSTRAP = 1000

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
