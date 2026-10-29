"""Pydantic request/response models for the serving API (TDD section 9)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src import config

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]


class PredictRequest(BaseModel):
    """One customer's features. Unknown fields (e.g. customerID, gender) are rejected.

    Strict mode: numeric fields take JSON numbers only (no booleans or numeric strings);
    integer fields reject floats, while float fields still accept integers. Charges have
    upper bounds well above the training data, so every accepted value gives a finite score.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    SeniorCitizen: int = Field(ge=0, le=1)  # strict int: Literal[0, 1] would accept True and 1.0
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=config.MAX_TENURE)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=config.MAX_MONTHLY_CHARGES)
    TotalCharges: float | None = Field(default=None, ge=0, le=config.MAX_TOTAL_CHARGES)


class PredictResponse(BaseModel):
    churn_probability: float
    churn_prediction: bool
    threshold: float
    model_name: str
    model_version: str
    latency_ms: float


Status = Literal["stable", "moderate", "significant"]


class Thresholds(BaseModel):
    moderate: float
    significant: float


class Bins(BaseModel):
    """Reference (training) and current shares per bin or category."""

    labels: list[str]
    reference: list[float]
    current: list[float]


class FeatureDrift(BaseModel):
    type: Literal["numeric", "categorical"]
    psi: float
    status: Status
    thresholds: Thresholds
    expected_psi_no_drift: float | None
    ks_statistic: float | None = None
    ks_p_value: float | None = None
    bins: Bins


class ProbabilityDrift(BaseModel):
    psi: float
    status: Status
    thresholds: Thresholds
    expected_psi_no_drift: float | None
    ks_statistic: float | None
    ks_p_value: float | None
    bins: Bins


class MissingDrift(BaseModel):
    psi: float
    status: Status
    thresholds: Thresholds
    share: float
    reference_share: float
    bins: Bins


class DriftResponse(BaseModel):
    status: Literal["stable", "moderate", "significant", "insufficient_data"]
    n_samples: int
    n_skipped: int = 0  # log rows in the window that could not be read (not in n_samples)
    min_samples: int
    window: int
    model_name: str
    model_version: str
    n_checks: int
    features: dict[str, FeatureDrift]
    missing: dict[str, MissingDrift]
    probability: ProbabilityDrift | None


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_name: str | None
    model_version: str | None
    # Optional so the dashboard still accepts an API from before these fields existed.
    prediction_log: Literal["ok", "failing"] | None = None
    log_write_failures: int | None = None
