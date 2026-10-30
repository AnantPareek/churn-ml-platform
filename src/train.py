"""Training CLI: python -m src.train"""

import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch

from src import config, data, drift, evaluate, features, models, registry


def choose_serving_model(val_pr_auc: dict[str, float], override: str | None = None) -> str:
    """Highest validation PR-AUC among serving candidates, unless overridden."""
    if override:
        if override not in config.SERVING_CANDIDATES:
            raise ValueError(
                f"{config.MODEL_ENV_VAR}={override!r} is not one of {config.SERVING_CANDIDATES}"
            )
        return override
    return max(config.SERVING_CANDIDATES, key=lambda name: val_pr_auc[name])


def _library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
    }


def run_training(
    raw: pd.DataFrame,
    artifact_dir: Path = config.ARTIFACT_DIR,
    metrics_path: Path = config.METRICS_PATH,
    mlp_max_epochs: int = config.MLP_MAX_EPOCHS,
    latency_calls: int = config.LATENCY_CALLS,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Clean, split, fit, select on val, report once on test, save artifacts and metrics."""
    df = data.clean(raw)
    data.check_trainable(df)
    (X_tr_df, y_tr), (X_va_df, y_va), (X_te_df, y_te) = data.split(df, random_state=seed)
    y_tr, y_va, y_te = y_tr.to_numpy(), y_va.to_numpy(), y_te.to_numpy()

    pre = features.build_preprocessor().fit(X_tr_df)
    X_tr, X_va, X_te = (pre.transform(X) for X in (X_tr_df, X_va_df, X_te_df))

    fitted: dict[str, registry.Model] = {
        name: models.fit_sklearn(name, X_tr, y_tr, seed) for name in models.SKLEARN_MODELS
    }
    fitted["mlp"], _ = models.train_mlp(
        X_tr, y_tr, X_va, y_va, max_epochs=mlp_max_epochs, seed=seed
    )

    # Validation chooses everything; the test set is scored once at the end.
    thresholds, report, val_probs = {}, {}, {}
    for name, model in fitted.items():
        val_probs[name] = model.predict_proba(X_va)
        thresholds[name] = evaluate.select_threshold(y_va, val_probs[name])
        report[name] = {"val": evaluate.compute_metrics(y_va, val_probs[name], thresholds[name])}
    serving = choose_serving_model(
        {name: report[name]["val"]["pr_auc"] for name in config.SERVING_CANDIDATES},
        override=os.environ.get(config.MODEL_ENV_VAR),
    )

    rows = [X_te_df.iloc[[i]] for i in range(min(len(X_te_df), 100))]
    subgroups: dict[str, dict[str, Any]] = {col: {} for col in config.SUBGROUP_FEATURES}
    differences: dict[str, dict[str, Any]] = {col: {} for col in config.SUBGROUP_FEATURES}
    for name, model in fitted.items():
        p_test = model.predict_proba(X_te)
        report[name]["test"] = evaluate.compute_metrics(y_te, p_test, thresholds[name])
        if name in config.SERVING_CANDIDATES:  # the dummy's subgroup results mean nothing
            for col in config.SUBGROUP_FEATURES:
                subgroups[col][name] = evaluate.subgroup_metrics(
                    y_te,
                    p_test,
                    thresholds[name],
                    X_te_df[col].to_numpy(),
                    n_boot=config.SUBGROUP_BOOTSTRAP,
                    seed=seed,
                )
                differences[col][name] = evaluate.subgroup_differences(
                    y_te,
                    p_test,
                    thresholds[name],
                    X_te_df[col].to_numpy(),
                    n_boot=config.SUBGROUP_BOOTSTRAP,
                    seed=seed,
                )
        report[name]["threshold"] = thresholds[name]
        report[name]["latency_ms"] = evaluate.benchmark_latency(
            lambda row, m=model: m.predict_proba(pre.transform(row)), rows, latency_calls
        )

    meta = {
        "model_name": serving,
        "threshold": thresholds[serving],
        "thresholds": {name: thresholds[name] for name in config.SERVING_CANDIDATES},
        "feature_names": pre.get_feature_names_out().tolist(),
        "trained_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "library_versions": _library_versions(),
        "mlp_args": fitted["mlp"].net.init_args,
    }
    reference = drift.build_reference(
        X_tr_df, {name: val_probs[name] for name in config.SERVING_CANDIDATES}, seed
    )
    registry.save_artifacts(
        artifact_dir,
        pre,
        {name: fitted[name] for name in config.SERVING_CANDIDATES},
        meta,
        reference,
    )

    metrics = {
        "seed": seed,
        "n_train": len(y_tr),
        "n_val": len(y_va),
        "n_test": len(y_te),
        "positive_rate": float(df[config.TARGET].mean()),
        "serving_model": serving,
        "threshold": thresholds[serving],
        "models": report,
        "subgroups": subgroups,
        "subgroup_differences": differences,
        "subgroup_bootstrap": config.SUBGROUP_BOOTSTRAP,
    }
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text_atomic(metrics_path, json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    try:
        raw = data.load_raw(config.RAW_DATA_PATH)
        data.check_trainable(data.clean(raw))  # fail before any training work
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    metrics = run_training(raw, config.ARTIFACT_DIR, config.METRICS_PATH)
    print(f"Serving model: {metrics['serving_model']} (threshold {metrics['threshold']:.3f})")
    for name, entry in metrics["models"].items():
        val, test = entry["val"], entry["test"]
        print(f"  {name:7s} val PR-AUC {val['pr_auc']:.3f}  test PR-AUC {test['pr_auc']:.3f}")
    print(f"Wrote {config.METRICS_PATH} and artifacts to {config.ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
