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
        "n": len(values),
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


def expected_psi_no_drift(n_bins: int, n_current: int, n_reference: int) -> float | None:
    """Approximate mean PSI from sampling noise alone: (bins - 1) * (1/n_cur + 1/n_ref).

    None when either side has no values (e.g. a window where every TotalCharges is null).
    """
    if n_current == 0 or n_reference == 0:
        return None
    return (n_bins - 1) * (1 / n_current + 1 / n_reference)


NUMERIC_KEYS = {"n", "edges", "proportions", "sample"}


def validate_reference(reference: dict[str, Any]) -> None:
    """Raise ValueError if the reference stats are missing fields this code needs."""
    for section in ("numeric", "categorical", "probability"):
        if section not in reference:
            raise ValueError(f"reference stats have no {section!r} section")
    if "n_train" not in reference:
        raise ValueError("reference stats have no 'n_train'")
    for section in ("numeric", "probability"):
        for name, entry in reference[section].items():
            missing = NUMERIC_KEYS - set(entry)
            if missing:
                raise ValueError(f"reference stats for {name!r} miss {sorted(missing)}")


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


def _numeric_drift(ref: dict[str, Any], values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    value = psi(ref["proportions"], bin_proportions(values, ref["edges"]))
    ks = ks_numeric(ref["sample"], values)
    n_current = int((~np.isnan(values)).sum())
    return {
        "psi": value,
        "status": psi_status(value),
        "expected_psi_no_drift": expected_psi_no_drift(
            len(ref["proportions"]), n_current, ref["n"]
        ),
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
        shares = [cur_props.get(k, 0.0) for k in ref_props]
        # Categories never seen in training count as one extra "other" bin (expected share 0).
        other = max(0.0, 1.0 - sum(shares))
        value = psi([*ref_props.values(), 0.0], [*shares, other])
        report[col] = {
            "type": "categorical",
            "psi": value,
            "status": psi_status(value),
            "expected_psi_no_drift": expected_psi_no_drift(len(ref_props), n, reference["n_train"]),
        }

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
