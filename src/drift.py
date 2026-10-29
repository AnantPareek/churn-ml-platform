"""Data drift: reference stats from the training split, PSI and KS against live traffic."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config

STATUS_ORDER = ("stable", "moderate", "significant")


def psi(expected: Sequence[float], actual: Sequence[float], eps: float = config.PSI_EPS) -> float:
    """Population stability index: sum of (a - e) * ln(a / e), proportions clipped at eps."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_status(value: float) -> str:
    """Bands: < 0.1 stable, 0.1 to 0.25 moderate, > 0.25 significant."""
    if value < config.PSI_MODERATE:
        return "stable"
    return "moderate" if value <= config.PSI_SIGNIFICANT else "significant"


def bin_proportions(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Share of non-NaN values per bin; the outer bins are open-ended."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / max(len(values), 1)  # all zeros when nothing is left: PSI then flags it


def numeric_reference(values: np.ndarray, seed: int = config.SEED) -> dict[str, list[float]]:
    """Decile edges, reference bin proportions and a seeded sample (for KS) of non-NaN values."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    quantiles = np.linspace(0, 1, config.DRIFT_BINS + 1)[1:-1]
    edges = np.unique(np.quantile(values, quantiles))
    rng = np.random.default_rng(seed)
    size = min(config.DRIFT_SAMPLE_SIZE, len(values))
    return {
        "edges": edges.tolist(),
        "proportions": bin_proportions(values, edges).tolist(),
        "sample": rng.choice(values, size=size, replace=False).tolist(),
    }


def categorical_proportions(values: pd.Series) -> dict[str, float]:
    """Category shares; keys are strings so the result survives a JSON round trip."""
    return values.astype(str).value_counts(normalize=True).sort_index().to_dict()


def build_reference(
    X_train: pd.DataFrame, val_probabilities: dict[str, np.ndarray], seed: int = config.SEED
) -> dict[str, Any]:
    """Reference stats from the training features and each candidate's validation scores."""
    return {
        "seed": seed,
        "n_train": len(X_train),
        "numeric": {
            c: numeric_reference(X_train[c].to_numpy(), seed) for c in config.NUMERIC_FEATURES
        },
        "categorical": {
            c: categorical_proportions(X_train[c]) for c in config.CATEGORICAL_FEATURES
        },
        "probability": {name: numeric_reference(p, seed) for name, p in val_probabilities.items()},
    }


def ks_numeric(
    reference_sample: Sequence[float], current_values: Sequence[float]
) -> dict[str, float | None]:
    """Two-sample Kolmogorov-Smirnov test (NaN dropped); None when no current values remain."""
    current = np.asarray(current_values, dtype=float)
    current = current[~np.isnan(current)]
    if len(current) == 0:
        return {"statistic": None, "p_value": None}
    result = ks_2samp(reference_sample, current)
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def _numeric_drift(ref: dict[str, list[float]], values: np.ndarray) -> dict[str, Any]:
    value = psi(ref["proportions"], bin_proportions(values, ref["edges"]))
    ks = ks_numeric(ref["sample"], values)
    return {
        "psi": value,
        "status": psi_status(value),
        "ks_statistic": ks["statistic"],
        "ks_p_value": ks["p_value"],
    }


def _worst(statuses: list[str]) -> str:
    return max(statuses, key=STATUS_ORDER.index)


def drift_report(
    reference: dict[str, Any],
    current: pd.DataFrame,
    probabilities: Sequence[float] | None = None,
    model_name: str | None = None,
    min_samples: int = config.DRIFT_MIN_SAMPLES,
) -> dict[str, Any]:
    """Per-feature PSI (plus KS for numeric) and probability PSI; overall status is the worst.

    The overall status uses PSI only; KS results are reported for information.
    """
    n = len(current)
    if n < min_samples:
        return {
            "status": "insufficient_data",
            "n_samples": n,
            "min_samples": min_samples,
            "features": {},
            "probability": None,
        }

    report: dict[str, dict[str, Any]] = {}
    for col, ref in reference["numeric"].items():
        report[col] = {"type": "numeric", **_numeric_drift(ref, current[col].to_numpy())}
    for col, ref_props in reference["categorical"].items():
        cur_props = categorical_proportions(current[col])
        value = psi(list(ref_props.values()), [cur_props.get(k, 0.0) for k in ref_props])
        report[col] = {"type": "categorical", "psi": value, "status": psi_status(value)}

    prob = None
    if probabilities is not None and model_name is not None:
        prob = _numeric_drift(reference["probability"][model_name], np.asarray(probabilities))

    statuses = [f["status"] for f in report.values()] + ([prob["status"]] if prob else [])
    return {
        "status": _worst(statuses),
        "n_samples": n,
        "min_samples": min_samples,
        "features": report,
        "probability": prob,
    }
