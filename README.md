# Churn ML Serving Platform

**Status: In Progress (Milestone 2 of 7: models, training, evaluation).**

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
