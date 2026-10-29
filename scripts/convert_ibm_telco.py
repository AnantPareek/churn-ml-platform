"""Convert IBM's extended Telco churn export to the spec schema (TDD section 5).

Keeps only the spec columns. Location fields and target-leaking columns
(Churn Value, Churn Score, CLTV, Churn Reason) are dropped.

Usage: python -m scripts.convert_ibm_telco "data/raw/Telco_customer_churn.csv"
"""

import argparse
from pathlib import Path

import pandas as pd

from src import config

# IBM extended column name -> spec column name.
COLUMN_MAP = {
    "CustomerID": "customerID",
    "Gender": "gender",
    "Senior Citizen": "SeniorCitizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "Tenure Months": "tenure",
    "Phone Service": "PhoneService",
    "Multiple Lines": "MultipleLines",
    "Internet Service": "InternetService",
    "Online Security": "OnlineSecurity",
    "Online Backup": "OnlineBackup",
    "Device Protection": "DeviceProtection",
    "Tech Support": "TechSupport",
    "Streaming TV": "StreamingTV",
    "Streaming Movies": "StreamingMovies",
    "Contract": "Contract",
    "Paperless Billing": "PaperlessBilling",
    "Payment Method": "PaymentMethod",
    "Monthly Charges": "MonthlyCharges",
    "Total Charges": "TotalCharges",
    "Churn Label": "Churn",
}


def convert(ibm: pd.DataFrame) -> pd.DataFrame:
    """Return the spec-schema frame; SeniorCitizen becomes 0/1 as in the Kaggle file."""
    missing = [c for c in COLUMN_MAP if c not in ibm.columns]
    if missing:
        raise ValueError(f"Input is missing expected IBM columns: {missing}")
    out = ibm[list(COLUMN_MAP)].rename(columns=COLUMN_MAP)

    senior = out["SeniorCitizen"].astype(str).str.strip()
    bad = sorted(set(senior) - {"Yes", "No"})
    if bad:
        raise ValueError(f"Column 'Senior Citizen' has unexpected values: {bad}")
    out["SeniorCitizen"] = (senior == "Yes").astype("int64")
    return out[config.RAW_COLUMNS]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="IBM extended Telco CSV")
    parser.add_argument("--out", type=Path, default=config.RAW_DATA_PATH)
    args = parser.parse_args(argv)

    out = convert(pd.read_csv(args.source))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} rows x {out.shape[1]} columns to {args.out}")


if __name__ == "__main__":
    main()
