"""Data drift: reference stats from the training split, PSI and KS against live traffic."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, ks_2samp

from src import config

STATUS_ORDER = ("stable", "moderate", "significant")


def psi(expected: Sequence[float], actual: Sequence[float], eps: float = config.PSI_EPS) -> float:
    """Population stability index: sum of (a - e) * ln(a / e), proportions clipped at eps.

    Raises ValueError for NaN or infinite proportions: a NaN PSI would compare False against
    both thresholds and be reported as significant.
    """
    e, a = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    if not (np.isfinite(e).all() and np.isfinite(a).all()):
        raise ValueError("PSI needs finite proportions")
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_thresholds(
    n_bins: int, n_current: int, n_reference: int, n_checks: int
) -> dict[str, float]:
    """Per-check moderate/significant PSI thresholds from the no-drift noise model.

    Under no drift, PSI is approximately chi-square with (bins - 1) degrees of freedom times
    (1/n_current + 1/n_reference). Each threshold is the chi-square percentile for that check's
    share of the overall false-alarm budget, never below config.PSI_FLOOR.
    """
    if n_current == 0 or n_reference == 0:
        return {"moderate": config.PSI_FLOOR, "significant": config.PSI_FLOOR}
    scale = 1 / n_current + 1 / n_reference
    dof = max(n_bins - 1, 1)
    budgets = {
        "moderate": config.DRIFT_FALSE_ALARM_MODERATE,
        "significant": config.DRIFT_FALSE_ALARM_SIGNIFICANT,
    }
    return {
        level: max(config.PSI_FLOOR, float(chi2.ppf(1 - alpha / n_checks, dof)) * scale)
        for level, alpha in budgets.items()
    }


def psi_status(value: float, thresholds: dict[str, float]) -> str:
    """stable below the moderate threshold, significant above the significant one."""
    if value < thresholds["moderate"]:
        return "stable"
    return "moderate" if value <= thresholds["significant"] else "significant"


def bin_proportions(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Share of non-NaN values per bin; the outer bins are open-ended."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / max(len(values), 1)  # all zeros when nothing is left: PSI then flags it


def numeric_reference(values: np.ndarray, seed: int = config.SEED) -> dict[str, Any]:
    """Decile edges, bin proportions, a seeded sample (for KS) and the missing-value count."""
    values = np.asarray(values, dtype=float)
    n_missing = int(np.isnan(values).sum())
    values = values[~np.isnan(values)]
    if len(values) == 0:
        raise ValueError("no non-missing values to build reference stats from")
    quantiles = np.linspace(0, 1, config.DRIFT_BINS + 1)[1:-1]
    edges = np.unique(np.quantile(values, quantiles))
    rng = np.random.default_rng(seed)
    size = min(config.DRIFT_SAMPLE_SIZE, len(values))
    return {
        "n": len(values),
        "n_missing": n_missing,
        "edges": edges.tolist(),
        "proportions": bin_proportions(values, edges).tolist(),
        "sample": rng.choice(values, size=size, replace=False).tolist(),
    }


def categorical_proportions(values: pd.Series) -> dict[str, float]:
    """Category shares; keys are strings so the result survives a JSON round trip.

    Integer-valued floats are labelled as integers, so a column that arrives as 0.0/1.0 (for
    example after a null forced it to float) matches the training categories "0"/"1".
    """
    labels = values.map(
        lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
    )
    return labels.value_counts(normalize=True).sort_index().to_dict()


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


NUMERIC_KEYS = {"n", "n_missing", "edges", "proportions", "sample"}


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


UNSEEN_LABEL = "(not in training)"


def unseen_share(shares: Sequence[float], tolerance: float = 1e-9) -> float:
    """Share of rows outside the training categories; float rounding below `tolerance` is 0."""
    other = 1.0 - float(sum(shares))
    return other if other > tolerance else 0.0


def bin_labels(edges: Sequence[float]) -> list[str]:
    """Labels for the open-ended bins bin_proportions uses: < e1, [e1, e2), ..., >= ek."""
    middle = [f"[{a:g}, {b:g})" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return [f"< {edges[0]:g}", *middle, f">= {edges[-1]:g}"]


def _bins(labels: list[str], reference: Sequence[float], current: Sequence[float]) -> dict:
    """Reference and current shares per bin, for the dashboard's drill-down."""
    return {
        "labels": labels,
        "reference": [float(v) for v in reference],
        "current": [float(v) for v in current],
    }


def _numeric_drift(ref: dict[str, Any], values: np.ndarray, n_checks: int) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    current_props = bin_proportions(values, ref["edges"])
    value = psi(ref["proportions"], current_props)
    ks = ks_numeric(ref["sample"], values)
    n_current = int((~np.isnan(values)).sum())
    n_bins = len(ref["proportions"])
    thresholds = psi_thresholds(n_bins, n_current, ref["n"], n_checks)
    return {
        "psi": value,
        "status": psi_status(value, thresholds),
        "thresholds": thresholds,
        "expected_psi_no_drift": expected_psi_no_drift(n_bins, n_current, ref["n"]),
        "ks_statistic": ks["statistic"],
        "ks_p_value": ks["p_value"],
        "bins": _bins(bin_labels(ref["edges"]), ref["proportions"], current_props),
    }


def _missing_drift(ref: dict[str, Any], values: np.ndarray, n_checks: int) -> dict[str, Any]:
    """Two-bin PSI (present / missing) of a numeric feature's null share."""
    values = np.asarray(values, dtype=float)
    n_ref = ref["n"] + ref["n_missing"]
    ref_share = ref["n_missing"] / n_ref
    share = float(np.isnan(values).mean()) if len(values) else 0.0
    value = psi([1 - ref_share, ref_share], [1 - share, share])
    thresholds = psi_thresholds(2, len(values), n_ref, n_checks)
    return {
        "psi": value,
        "status": psi_status(value, thresholds),
        "thresholds": thresholds,
        "share": share,
        "reference_share": ref_share,
        "bins": _bins(["present", "missing"], [1 - ref_share, ref_share], [1 - share, share]),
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
    """Per-feature PSI (plus KS for numeric), missing-value shares and probability PSI.

    Each check has its own thresholds (see psi_thresholds); the overall status is the worst.
    KS results are reported for information and do not affect any status.
    """
    n = len(current)
    if n < min_samples:
        return {
            "status": "insufficient_data",
            "n_samples": n,
            "min_samples": min_samples,
            "n_checks": 0,
            "features": {},
            "missing": {},
            "probability": None,
        }

    with_probability = probabilities is not None and model_name is not None
    n_checks = 2 * len(reference["numeric"]) + len(reference["categorical"]) + int(with_probability)
    report: dict[str, dict[str, Any]] = {}
    missing: dict[str, dict[str, Any]] = {}
    for col, ref in reference["numeric"].items():
        values = current[col].to_numpy()
        report[col] = {"type": "numeric", **_numeric_drift(ref, values, n_checks)}
        missing[col] = _missing_drift(ref, values, n_checks)
    for col, ref_props in reference["categorical"].items():
        cur_props = categorical_proportions(current[col])
        shares = [cur_props.get(k, 0.0) for k in ref_props]
        # Categories never seen in training count as one extra "other" bin (expected share 0).
        other = unseen_share(shares)
        value = psi([*ref_props.values(), 0.0], [*shares, other])
        thresholds = psi_thresholds(len(ref_props), n, reference["n_train"], n_checks)
        unseen = [UNSEEN_LABEL] if other > 0 else []
        report[col] = {
            "type": "categorical",
            "psi": value,
            "status": psi_status(value, thresholds),
            "thresholds": thresholds,
            "expected_psi_no_drift": expected_psi_no_drift(len(ref_props), n, reference["n_train"]),
            "bins": _bins(
                [*ref_props, *unseen],
                [*ref_props.values(), *([0.0] if unseen else [])],
                [*shares, *([other] if unseen else [])],
            ),
        }

    prob = None
    if with_probability:
        ref = reference["probability"][model_name]
        prob = _numeric_drift(ref, np.asarray(probabilities), n_checks)

    entries = [*report.values(), *missing.values(), *([prob] if prob else [])]
    return {
        "status": _worst([e["status"] for e in entries]),
        "n_samples": n,
        "min_samples": min_samples,
        "n_checks": n_checks,
        "features": report,
        "missing": missing,
        "probability": prob,
    }
