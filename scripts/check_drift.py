"""Reproducible drift check on the real data (needs data/raw/telco_churn.csv and artifacts/).

1. For each seed, a clean sample of the held-out test split, sent through the API, must be
   `stable`, and the demo's shifted copy must be `significant`.
2. Sensitivity grid: controlled shifts, the status for each seed and the top features by PSI.
3. False alarms: share of random clean test-split windows flagged. The design budget is about
   1%; the check fails above FALSE_ALARM_LIMIT. The test split has only ~1,000 rows, so the
   windows overlap and this estimate is rough.

Exits 1 if step 1 or step 3 fails. Not part of CI, because it needs the dataset.
Usage: python -m scripts.check_drift [--seeds 10] [--n 500] [--windows 200]
"""

import argparse
import contextlib
import io
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from monitoring import simulate_drift as sim
from src import config, data, drift, registry

Shift = Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame]
FALSE_ALARM_LIMIT = 0.05  # budget is ~1%; slack for Monte Carlo error and overlapping windows


def check_seeds(
    make_client: Callable[[int], Any], X_test: pd.DataFrame, seeds: list[int], n: int
) -> list[dict[str, Any]]:
    """Run the demo for each seed; `make_client(seed)` returns a context-managed API client."""
    results = []
    for seed in seeds:
        baseline = sim.sample_baseline(X_test, n, seed)
        with make_client(seed) as client, contextlib.redirect_stdout(io.StringIO()):
            before, after = sim.run(client, baseline, sim.shift(baseline, seed))
        ok = before["status"] == "stable" and after["status"] == "significant"
        results.append(
            {"seed": seed, "baseline": before["status"], "shifted": after["status"], "ok": ok}
        )
    return results


def _scale(col: str, factor: float, as_int: bool = False) -> Shift:
    def apply(rows: pd.DataFrame, _rng: np.random.Generator) -> pd.DataFrame:
        out = rows.copy()
        scaled = out[col] * factor
        out[col] = scaled.round().astype(int).clip(0, 120) if as_int else scaled.round(2)
        return out

    return apply


def _month_to_month(points: int) -> Shift:
    def apply(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        out = rows.copy()
        is_m2m = out["Contract"].to_numpy() == "Month-to-month"
        target = min(len(out), int(round((is_m2m.mean() + points / 100) * len(out))))
        others = np.flatnonzero(~is_m2m)
        picked = rng.choice(others, min(target - int(is_m2m.sum()), len(others)), replace=False)
        out.iloc[picked, out.columns.get_loc("Contract")] = "Month-to-month"
        return out

    return apply


def _null_share(col: str, share: float) -> Shift:
    def apply(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        out = rows.copy()
        picked = rng.choice(len(out), int(round(share * len(out))), replace=False)
        out.iloc[picked, out.columns.get_loc(col)] = np.nan
        return out

    return apply


SHIFTS: dict[str, Shift] = {
    "none": lambda rows, _rng: rows,
    **{f"MonthlyCharges x{k:.2f}": _scale("MonthlyCharges", k) for k in (1.03, 1.05, 1.10, 1.25)},
    **{f"month-to-month +{p} pts": _month_to_month(p) for p in (10, 15, 25)},
    **{f"tenure -{p}%": _scale("tenure", 1 - p / 100, as_int=True) for p in (5, 20)},
    **{f"TotalCharges null {p}%": _null_share("TotalCharges", p / 100) for p in (2, 10, 30)},
}


def sensitivity(
    reference: dict[str, Any],
    preprocessor: Any,
    model: Any,
    model_name: str,
    X_test: pd.DataFrame,
    n: int,
    seeds: list[int],
) -> list[dict[str, Any]]:
    """Status per seed and the top 3 PSIs (first seed) for each controlled shift."""
    rows = []
    for name, apply in SHIFTS.items():
        statuses, top = [], ""
        for seed in seeds:
            window = apply(sim.sample_baseline(X_test, n, seed), np.random.default_rng(seed))
            scores = model.predict_proba(preprocessor.transform(window))
            report = drift.drift_report(
                reference, window, probabilities=scores, model_name=model_name
            )
            statuses.append(report["status"])
            if not top:
                psis = {k: v["psi"] for k, v in report["features"].items()}
                psis["model score"] = report["probability"]["psi"]
                psis.update({f"{k} (missing)": v["psi"] for k, v in report["missing"].items()})
                ranked = sorted(psis.items(), key=lambda kv: -kv[1])[:3]
                top = ", ".join(f"{k} {v:.3f}" for k, v in ranked)
        rows.append({"shift": name, "statuses": statuses, "top": top})
    return rows


def false_alarm_rate(
    reference: dict[str, Any],
    preprocessor: Any,
    model: Any,
    model_name: str,
    X_test: pd.DataFrame,
    n: int,
    windows: int,
) -> dict[str, Any]:
    """Share of seeded clean windows flagged moderate-or-worse, and significant."""
    statuses = []
    for w in range(windows):
        window = sim.sample_baseline(X_test, n, seed=10_000 + w)
        scores = model.predict_proba(preprocessor.transform(window))
        report = drift.drift_report(reference, window, probabilities=scores, model_name=model_name)
        statuses.append(report["status"])
    return {
        "windows": windows,
        "flagged": sum(s != "stable" for s in statuses) / windows,
        "significant": statuses.count("significant") / windows,
    }


def main(argv: list[str] | None = None) -> int:
    from fastapi.testclient import TestClient

    from api.main import create_app

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n", type=int, default=config.DRIFT_WINDOW)
    parser.add_argument("--windows", type=int, default=200, help="clean windows for step 3")
    args = parser.parse_args(argv)
    seeds = list(range(args.seeds))

    try:
        df = data.clean(data.load_raw(config.RAW_DATA_PATH))
        art = config.ARTIFACT_DIR
        meta, reference = registry.load_meta(art), registry.load_reference(art)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _, _, (X_test, _) = data.split(df)

    with tempfile.TemporaryDirectory() as tmp:
        results = check_seeds(
            lambda s: TestClient(create_app(art, Path(tmp) / f"seed{s}.db")), X_test, seeds, args.n
        )
    print(f"Demo check, {args.n}-row windows (clean must be stable, shifted must be significant):")
    for r in results:
        verdict = "ok" if r["ok"] else "FAIL"
        print(f"  seed {r['seed']}: {r['baseline']:>11s} -> {r['shifted']:<11s} {verdict}")

    name = meta["model_name"]
    model, pre = registry.load_model(art, name, meta), registry.load_preprocessor(art)
    parts = (reference, pre, model, name, X_test, args.n)
    print(f"\nSensitivity ({args.n}-row windows, {len(seeds)} seeds, model {name}):")
    for row in sensitivity(*parts, seeds):
        counts = {s: row["statuses"].count(s) for s in drift.STATUS_ORDER if s in row["statuses"]}
        print(f"  {row['shift']:24s} {str(counts):42s} {row['top']}")

    alarms = false_alarm_rate(*parts, args.windows)
    print(
        f"\nFalse alarms on {alarms['windows']} clean {args.n}-row test-split windows: "
        f"{alarms['flagged']:.1%} flagged, {alarms['significant']:.1%} significant "
        f"(budget ~1%; limit {FALSE_ALARM_LIMIT:.0%})"
    )

    problems = (
        [f"seeds {[r['seed'] for r in results if not r['ok']]}"]
        if not all(r["ok"] for r in results)
        else []
    )
    if alarms["flagged"] > FALSE_ALARM_LIMIT:
        problems.append(f"false-alarm rate {alarms['flagged']:.1%}")
    print(f"\n{'FAIL: ' + '; '.join(problems) if problems else 'All checks passed.'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
