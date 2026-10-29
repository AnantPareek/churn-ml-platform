# MVP: Churn ML Serving Platform with Drift Monitoring

## One-liner
Train a scikit-learn baseline and a PyTorch MLP on customer-churn data, serve them through a FastAPI service in Docker, log every prediction, and detect data drift against the training distribution.

## What the project demonstrates

| Skill area | Where the project shows it |
|---|---|
| NumPy, pandas, scikit-learn, PyTorch | Feature pipeline, baselines, MLP |
| Statistics, probability, ML fundamentals | Metrics, threshold choice, PSI / KS drift tests |
| Integrate models with APIs and data pipelines | FastAPI service on top of a reusable preprocessing pipeline |
| Deploy models | Docker image, one-command run |
| Monitor performance and basic drift | Prediction log (SQLite), `/drift` endpoint, dashboard |
| Conduct functional testing of AI components | pytest suite, CI |
| Optimize for latency, scalability | Latency benchmark, optional ONNX export |
| Maintain documentation | README, architecture diagram, model card |
| Responsible AI / data privacy | `gender` excluded from features, no customer IDs in logs, documented in model card |

## Dataset
IBM Telco Customer Churn (~7,000 rows, ~20 features, binary `Churn`). Download the CSV from Kaggle manually and place it at `data/raw/telco_churn.csv`. Do not commit it. Tests must NOT depend on it: they use a small synthetic fixture.

## Scope

### MVP (must have)
1. Data loading and cleaning (`TotalCharges` has blank strings that must be handled).
2. Stratified train/val/test split with a fixed seed.
3. One shared sklearn preprocessing pipeline, fit on train only.
4. Three models: majority-class dummy, logistic regression or gradient boosting baseline, PyTorch MLP.
5. Evaluation report: ROC-AUC, PR-AUC, F1, precision, recall, single-row inference latency. Saved as `reports/metrics.json` and a README table.
6. FastAPI service with `GET /health` and `POST /predict`, with Pydantic validation and the model version in every response.
7. Every prediction logged to SQLite (no customer IDs).
8. Dockerfile; `docker run` serves the API.
9. README: architecture, how to run, results table, honest limitations.
10. A first pytest suite: preprocessing, API happy path, API validation error.

### Phase 2 (should have)
- `src/drift.py`: PSI and KS test against reference stats saved at training time.
- `GET /drift` endpoint and a small Streamlit dashboard.
- Drift demo script: send shifted traffic, show the alert trigger.
- GitHub Actions CI (lint + tests).
- Model card (`docs/MODEL_CARD.md`).

### Stretch (could have)
- ONNX export or quantization of the MLP with a latency / size / accuracy benchmark table.
- Calibration plot and Brier score.
- Batch prediction endpoint.

### Out of scope
Cloud deployment, auth, retraining automation, a front-end for end users. The project does not claim any of these.

## Definition of done (MVP)
- [x] `python -m src.train` trains all models and writes artifacts plus `reports/metrics.json`
- [x] `pytest` passes locally
- [x] `docker build` and `docker run` succeed; `/health` returns 200; `/predict` returns a probability
- [x] README results table is copied from real output of `reports/metrics.json`, not typed by hand
- [x] Repo pushed to GitHub with a clear README

## Reporting rules
Only describe what is checked off above. Keep the README status "In Progress" until Phase 2 is done. Never report a metric that is not in `reports/metrics.json`. Drift detection is tested on simulated shift only; say so.
