# Churn ML Serving Platform

**Status: In Progress (Milestone 3 of 7: serving API and prediction logging).**

See `MVP.md` for scope and `TDD.md` for the technical design.

## Setup

```bash
make install   # Python 3.11 venv + CPU PyTorch + dev dependencies
make test      # pytest (uses synthetic data only)
make lint      # ruff check
```

## Data

Download the IBM Telco Customer Churn CSV manually and save it as
`data/raw/telco_churn.csv`. It is gitignored and never downloaded automatically.
Tests do not need it.

If you have IBM's extended export instead (33 columns such as `Tenure Months`,
`Churn Label`, `CLTV`), convert it to the spec schema. This drops the location and
target-leaking columns (`Churn Value`, `Churn Score`, `CLTV`, `Churn Reason`):

```bash
.venv/bin/python -m scripts.convert_ibm_telco "data/raw/Telco_customer_churn.csv"
```

## Train

```bash
make train   # writes artifacts/ and reports/metrics.json
```

The serving model is the candidate (`logreg`, `hgb`, `mlp`) with the best validation
PR-AUC; set `CHURN_MODEL` to override. Thresholds are chosen on validation; the test
set is scored once.

## Serve

```bash
make serve   # uvicorn api.main:app on port 8000; needs artifacts/ from `make train`
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 5,
  "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
  "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
  "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5, "TotalCharges": 420.0}'
```

| Env var | Default | Effect |
|---|---|---|
| `CHURN_MODEL` | serving model in `model_meta.json` | Serve `logreg`, `hgb` or `mlp` with that model's own threshold and version |
| `CHURN_ARTIFACT_DIR` | `artifacts` | Where artifacts are loaded from |
| `CHURN_DB_PATH` | `logs/predictions.db` | SQLite prediction log |

Unknown fields such as `customerID` or `gender` are rejected with 422, and numeric fields
accept JSON numbers only (no booleans or numeric strings; `tenure` must be an integer).
Validation errors name the field and rule but do not echo the rejected value. Every prediction is
logged (timestamp, model version, features, probability, prediction, latency) with no
identifiers; a logging failure does not fail the request. Missing or corrupt artifacts give 503.

## Known limitations

- **Scores are not calibrated probabilities.** `logreg` uses `class_weight="balanced"` and
  the MLP uses `pos_weight`, which push scores upward: on validation, non-churners average
  about 0.31 (logreg) and 0.28 (MLP) against a 26.5% base rate. Use the scores for ranking
  and with the stored threshold, not as literal churn probabilities.
- The three candidate models are within about 0.02 PR-AUC of each other; the serving choice
  is made on validation and is not a strong claim that one model is better.
