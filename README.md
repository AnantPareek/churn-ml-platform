# Churn ML Serving Platform

**Status: In Progress (Milestone 1 of 7: scaffold, data, preprocessing).**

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
