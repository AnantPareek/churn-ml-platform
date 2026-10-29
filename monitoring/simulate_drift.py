"""Drift demo: send baseline traffic, then shifted traffic, printing GET /drift after each phase.

Usage, with the API running (e.g. `make serve` in another terminal):
  python -m monitoring.simulate_drift [--url http://127.0.0.1:8000] [--n 500] [--seed 42]

Baseline rows are the held-out test split of data/raw/telco_churn.csv. The shifted copy raises
monthly (and total) charges and moves most customers to month-to-month contracts. This is a
simulated shift only; it does not show that real-world drift would be detected.
"""

import argparse
import sys
from typing import Any

import numpy as np
import pandas as pd

from src import config, data

CHARGE_FACTOR = 1.4
MONTH_TO_MONTH_SHARE = 0.6  # share of rows forced to month-to-month


def shift(rows: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Shifted copy: charges x1.4 and a seeded 60% of rows switched to month-to-month."""
    out = rows.copy()
    for col in ("MonthlyCharges", "TotalCharges"):
        out[col] = (out[col] * CHARGE_FACTOR).round(2)
    flip = np.random.default_rng(seed).random(len(out)) < MONTH_TO_MONTH_SHARE
    out.loc[flip, "Contract"] = "Month-to-month"
    return out


def sample_baseline(X_test: pd.DataFrame, n: int, seed: int = config.SEED) -> pd.DataFrame:
    """A seeded sample of `n` held-out rows (all of them if there are fewer)."""
    return X_test.sample(min(n, len(X_test)), random_state=seed)


def _request(row: pd.Series) -> dict[str, Any]:
    body = row.to_dict()
    body["SeniorCitizen"], body["tenure"] = int(body["SeniorCitizen"]), int(body["tenure"])
    body["MonthlyCharges"] = float(body["MonthlyCharges"])
    body["TotalCharges"] = None if pd.isna(body["TotalCharges"]) else float(body["TotalCharges"])
    return body


def send(client: Any, rows: pd.DataFrame) -> None:
    """POST every row to /predict; `client` is an httpx-style client (or FastAPI TestClient)."""
    for _, row in rows.iterrows():
        response = client.post("/predict", json=_request(row))
        response.raise_for_status()


def run(client: Any, baseline: pd.DataFrame, shifted: pd.DataFrame) -> list[dict[str, Any]]:
    """Send each phase and print the /drift report for exactly that phase's rows."""
    reports = []
    for phase, rows in (("baseline", baseline), ("shifted", shifted)):
        send(client, rows)
        report = client.get("/drift", params={"window": len(rows)}).json()
        reports.append(report)
        top = sorted(report["features"].items(), key=lambda kv: kv[1]["psi"], reverse=True)[:3]
        prob = report["probability"]
        print(f"{phase:8s} n={report['n_samples']:4d}  overall: {report['status']}")
        if prob:
            print(f"         model score PSI {prob['psi']:.3f} ({prob['status']})")
        for name, entry in top:
            print(f"         {name:16s} PSI {entry['psi']:.3f} ({entry['status']})")
    return reports


def main(argv: list[str] | None = None) -> None:
    import httpx2

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=config.DRIFT_WINDOW)
    parser.add_argument("--seed", type=int, default=config.SEED, help="baseline sample and shift")
    args = parser.parse_args(argv)

    try:
        raw = data.load_raw(config.RAW_DATA_PATH)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"error: {exc}")
    _, _, (X_test, _) = data.split(data.clean(raw))
    baseline = sample_baseline(X_test, args.n, args.seed)

    with httpx2.Client(base_url=args.url, timeout=30) as client:
        try:
            health = client.get("/health").json()
        except httpx2.TransportError:
            sys.exit(f"error: no API at {args.url}; start it with `make serve`")
        print(f"API at {args.url}: model {health['model_name']} version {health['model_version']}")
        run(client, baseline, shift(baseline, args.seed))


if __name__ == "__main__":
    main()
