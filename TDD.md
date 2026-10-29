# TDD: Churn ML Serving Platform with Drift Monitoring

Technical design document. Companion to `MVP.md` (scope and definition of done). If the two conflict, `MVP.md` wins on scope and this file wins on implementation detail.

## 1. Purpose and non-goals

Build a small, honest, end-to-end ML system: train, evaluate, serve, log, and monitor a churn model. Quality bar is "a reviewer can read the repo, run it in minutes, and every claim in the README is reproducible."

Non-goals: cloud deployment, auth, retraining automation, an end-user UI, state-of-the-art accuracy.

## 2. Architecture

```
data/raw/telco_churn.csv
        |
   src/data.py  (load, clean, stratified split)
        |
   src/features.py  (sklearn ColumnTransformer, fit on train only)
        |
   src/train.py ---> models: Dummy, LogReg, HistGradientBoosting, PyTorch MLP
        |                      evaluate on val (select + threshold) then test (report once)
        v
   artifacts/  (preprocessor.joblib, <model> files, model_meta.json, reference_stats.json)
        |
   api/main.py (FastAPI)  --->  logs/predictions.db (SQLite)
        |                               |
   POST /predict, GET /health      src/drift.py <--- GET /drift, monitoring/dashboard.py
```

Training is offline (CLI). Serving loads artifacts once at startup. Monitoring reads the prediction log and compares against reference stats saved at training time.

## 3. Repository layout

```
churn-ml-platform/
├── MVP.md  TDD.md  README.md  Makefile
├── requirements.txt  requirements-dev.txt  pyproject.toml   # pyproject: ruff + pytest config only
├── data/raw/                 # gitignored; user places telco_churn.csv here
├── src/
│   ├── __init__.py
│   ├── config.py             # paths, seeds, column lists, thresholds (single source of truth)
│   ├── data.py               # load_raw, clean, split
│   ├── features.py           # build_preprocessor
│   ├── models.py             # MLP definition, sklearn model factories, predict_proba wrappers
│   ├── evaluate.py           # metrics, threshold selection, latency benchmark
│   ├── train.py              # CLI: python -m src.train
│   ├── registry.py           # save/load artifacts + model_meta.json
│   └── drift.py              # PSI, KS, reference stats, report (Phase 2)
├── api/
│   ├── __init__.py
│   ├── main.py               # app factory, routes
│   ├── schemas.py            # Pydantic request/response models
│   └── prediction_log.py     # SQLite logging
├── monitoring/
│   ├── dashboard.py          # Streamlit (Phase 2)
│   └── simulate_drift.py     # sends shifted traffic to the API (Phase 2)
├── scripts/make_readme_table.py   # renders reports/metrics.json to a markdown table
├── tests/                    # conftest.py builds a synthetic telco-like DataFrame
├── reports/                  # metrics.json (committed), figures
├── artifacts/                # gitignored
├── logs/                     # gitignored
├── docs/MODEL_CARD.md        # Phase 2
├── Dockerfile  .dockerignore  .gitignore
└── .github/workflows/ci.yml  # Phase 2
```

Run everything from the repo root. `pyproject.toml` sets pytest `pythonpath = ["."]` so `from src...` and `from api...` work without installing the package.

## 4. Stack

- Python 3.11
- Data/ML: pandas, numpy, scikit-learn, scipy, joblib, PyTorch (CPU build)
- Serving: FastAPI, uvicorn, Pydantic v2
- Tests/tooling: pytest, pytest-cov, httpx (FastAPI TestClient), ruff
- Phase 2: streamlit
- Pin exact versions in `requirements.txt` from the environment after the first successful install. Do not guess version numbers.

## 5. Data

Source: IBM Telco Customer Churn CSV, placed manually at `data/raw/telco_churn.csv`. If the file is missing, `src.train` must fail with a clear message telling the user where to put it. Never download it automatically.

Columns: `customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn`.

Cleaning rules (`data.clean`):
1. Drop `customerID` and `gender` (see section 13).
2. `TotalCharges`: blank strings to NaN via `pd.to_numeric(errors="coerce")`. Do not drop rows; the preprocessor imputes.
3. Target: `Churn` "Yes" to 1, "No" to 0.
4. Strip whitespace in string columns.
5. Assert expected columns exist; raise a clear error otherwise.
6. (Added after the bug-hunt audit.) Drop rows whose `customerID` already appeared, with a warning that gives the count, never the IDs. `SeniorCitizen`, `tenure` and `MonthlyCharges` must be numeric in every row, `SeniorCitizen` 0 or 1, and every string feature must use a value the API accepts (`config.CATEGORY_VALUES`, kept equal to the schema by a test); otherwise raise a clear error.

`data.check_trainable` (run by `src.train` before any fitting) requires at least 100 rows, at least 10 churned and 10 not-churned rows, and some values in every numeric feature. `src.train` turns these errors, and an empty or non-UTF-8 file, into an `error:` message and exit code 1.

Split (`data.split`): stratified on target, 70/15/15 train/val/test, `random_state=config.SEED` (42). Return three DataFrame/Series pairs. No row overlap between splits.

Config column groups:
- numeric: `tenure, MonthlyCharges, TotalCharges`
- categorical: all remaining feature columns (including `SeniorCitizen` treated as categorical 0/1)

## 6. Preprocessing

`features.build_preprocessor()` returns an unfitted `ColumnTransformer`:
- numeric: `SimpleImputer(strategy="median")` then `StandardScaler()`
- categorical: `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

Rules: fit on train only; transform val/test/serving with the fitted object; the same fitted preprocessor is saved and used at serving time. Expose `get_feature_names_out()` output in `model_meta.json`.

## 7. Models

All models consume the preprocessor output.

| Name | Implementation | Notes |
|---|---|---|
| `dummy` | `DummyClassifier(strategy="prior")` | Sanity floor. |
| `logreg` | `LogisticRegression(max_iter=1000, class_weight="balanced")` | Interpretable reference. |
| `hgb` | `HistGradientBoostingClassifier` (random_state=SEED) | Expected strong tabular baseline. |
| `mlp` | PyTorch, see below | The deep learning model. |

MLP spec:
- Architecture: Linear(in, 64) - ReLU - Dropout(0.3) - Linear(64, 32) - ReLU - Dropout(0.3) - Linear(32, 1)
- Loss: `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)`
- Optimizer: Adam, lr 1e-3, weight_decay 1e-4; batch size 256; max 100 epochs
- Early stopping: patience 10 on validation PR-AUC; restore best weights
- Seeds: `torch.manual_seed`, `numpy.random.seed` from config; CPU only
- Inference: `model.eval()` and `torch.no_grad()`; sigmoid to get probability
- Save `state_dict` plus the constructor args (input dim, hidden sizes) in `model_meta.json` so it can be rebuilt without pickling the class

Common interface (`models.py`): every model exposes `predict_proba(X: np.ndarray) -> np.ndarray` returning shape `(n,)` probabilities of class 1.

## 8. Training and evaluation

`python -m src.train` does, in order: load, clean, split, fit preprocessor on train, train all models, evaluate on validation, pick the serving model, choose its threshold, evaluate once on test, benchmark latency, write artifacts and `reports/metrics.json`.

- Metrics (all models, val and test): ROC-AUC, PR-AUC, F1, precision, recall at the chosen threshold. Primary metric: PR-AUC (churn is imbalanced, roughly a quarter positive).
- Threshold: chosen on validation to maximize F1; stored in `model_meta.json`. Test set is never used to choose anything.
- Serving model: highest validation PR-AUC among `logreg`, `hgb`, `mlp`. Overridable via env var `CHURN_MODEL`.
- Latency: single-row inference (preprocess + predict) over 1000 calls per model, report p50 and p95 in ms.
- `reports/metrics.json` schema:
  ```json
  {"seed": 42, "n_train": 0, "n_val": 0, "n_test": 0, "positive_rate": 0.0,
   "serving_model": "name", "threshold": 0.0,
   "models": {"<name>": {"val": {...}, "test": {...}, "latency_ms": {"p50": 0.0, "p95": 0.0}}}}
  ```
- `scripts/make_readme_table.py` renders this file to markdown. README numbers come only from this script.

Artifacts (`artifacts/`): `preprocessor.joblib`, `logreg.joblib`, `hgb.joblib`, `mlp.pt`, `model_meta.json` (model name, version, threshold, feature names, trained_at, seed, library versions, MLP args), `reference_stats.json` (section 10). Model version = first 8 chars of a SHA-256 over the artifact bytes (preprocessor + that model's file); `reference_version` is the same hash of `reference_stats.json`. Versions identify the exact files: `make train` reproduces them byte for byte, but the same model pickled from a different Python process can get different bytes and so a different version.

Saving and loading (changed after the bug-hunt audit): training writes every file to a staging directory inside `artifacts/` and then moves them into place with `model_meta.json` last, so a crash while writing leaves the previous artifacts untouched. At startup the API recomputes the served model's version from the files and refuses to serve (503) if it does not match `model_meta.json`; `/drift` likewise needs `reference_stats.json` to match `reference_version`. A crash during the final moves, or a file copied in from another run, therefore gives 503 instead of a silently mismatched model.

## 9. Serving API

App factory `create_app(artifact_dir=None, db_path=None)` so tests can inject temp paths. Defaults come from env vars `CHURN_ARTIFACT_DIR` (`artifacts`) and `CHURN_DB_PATH` (`logs/predictions.db`). Artifacts load once at startup (lifespan), not per request.

`GET /health` returns `{"status": "ok", "model_loaded": true, "model_name": "...", "model_version": "...", "prediction_log": "ok", "log_write_failures": 0}`. If artifacts are missing, corrupt or do not match `model_meta.json`, the app starts but `/health` returns 503 with `model_loaded: false` and `/predict` returns 503. `prediction_log` is `failing` when the last log write failed or the log path is not writable; serving is unaffected.

`POST /predict` request (`extra="forbid"`, so unknown fields such as `customerID` are rejected with 422):

| Field | Type |
|---|---|
| SeniorCitizen | int, 0 or 1 |
| Partner, Dependents, PhoneService, PaperlessBilling | "Yes" / "No" |
| MultipleLines | "Yes" / "No" / "No phone service" |
| InternetService | "DSL" / "Fiber optic" / "No" |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | "Yes" / "No" / "No internet service" |
| Contract | "Month-to-month" / "One year" / "Two year" |
| PaymentMethod | "Electronic check" / "Mailed check" / "Bank transfer (automatic)" / "Credit card (automatic)" |
| tenure | int, 0 to 120 |
| MonthlyCharges | float, 0 to 1,000 |
| TotalCharges | float, 0 to 120,000, optional (null allowed) |

Response:
```json
{"churn_probability": 0.0, "churn_prediction": false, "threshold": 0.0,
 "model_name": "mlp", "model_version": "ab12cd34", "latency_ms": 0.0}
```

The charge bounds sit well above the training maxima (about 119 and 8,685) and keep every accepted input inside float32, so every accepted request gets a finite score. If a model still returns a score outside [0, 1], the API returns 500 "The model returned an invalid score" and logs nothing.

Errors: 422 for validation (default FastAPI), 413 for bodies over 64 KiB, 503 if model not loaded. No stack traces in responses.

## 10. Prediction logging

SQLite table `predictions(id INTEGER PK, ts TEXT ISO-8601 UTC, model_version TEXT, features_json TEXT, probability REAL, prediction INTEGER, latency_ms REAL)`.

- No customer identifiers are ever stored (the API rejects them).
- A logging failure must not fail the request: catch, log a warning, still return the prediction.
- Use a fresh connection per write (or a lock) to stay thread-safe; keep it simple.
- A write waits at most 1 s for a lock (SQLite's default is 5 s), then is dropped and counted; `/health` reports the count.
- `/drift` validates each row it reads against the request schema; rows that fail (invalid JSON, a value the API would reject, a score outside [0, 1]) are skipped, counted in `n_skipped` and logged as a warning, never a 500.

## 11. Drift monitoring (Phase 2)

Reference stats (`reference_stats.json`), computed from the training split at train time:
- numeric features: 10-quantile bin edges, reference bin proportions, and a fixed random subsample of up to 1000 training values
- categorical features: category proportions
- model output: a subsample of validation probabilities

`src/drift.py`:
- `psi(expected_props, actual_props, eps=1e-4)`: sum of (a - e) * ln(a / e) with clipping at `eps`.
- Status thresholds (changed after the Milestone 4-5 audit, replacing fixed bands of 0.1 / 0.25): each check has its own moderate and significant thresholds from the no-drift noise model, chi-square with (bins - 1) degrees of freedom times (1/n_window + 1/n_reference), at overall false-alarm budgets of 1% (moderate) and 0.1% (significant) split across all checks, with a floor of 0.02. The fixed bands missed contract-mix shifts and raised false alarms on small windows.
- `ks_numeric(reference_sample, current_values)`: `scipy.stats.ks_2samp`, returns statistic and p-value.
- `drift_report(reference, current_df, min_samples=500)`: per-feature PSI (plus KS for numeric), PSI of each numeric feature's missing-value share, PSI on the probability distribution, and an overall status of `stable`, `moderate`, `significant`, or `insufficient_data`. (`min_samples` was 200; raised to 500 after the audit.)

`GET /drift?window=500` reads the last `window` logged predictions, rebuilds a feature DataFrame from `features_json`, and returns the report. Fewer than `min_samples` rows returns 200 with `status: "insufficient_data"`.

`monitoring/simulate_drift.py` sends baseline traffic, then shifted traffic (for example higher `MonthlyCharges`, more month-to-month contracts) to the API and prints the drift status moving from stable to significant. `monitoring/dashboard.py` is a Streamlit page that calls `/drift` and charts PSI per feature.

Honest limitation to state in the README: drift is validated on simulated shift only; there are no ground-truth labels in production, so performance drift is not measured.

## 12. Testing strategy (TDD)

Workflow: for each unit, write failing tests first, then implement, then refactor. Tests never need the real dataset or network. `tests/conftest.py` provides:
- `synthetic_df(n=600, seed=0)`: telco-like DataFrame with the real column names and categories, a blank `TotalCharges` in a few rows, and a target loosely tied to `tenure`, `Contract`, `MonthlyCharges` so models can learn something
- `trained_artifacts(tmp_path_factory)`: session-scoped fixture that runs the training function on the synthetic data into a temp dir (small epochs for the MLP)
- `client`: TestClient over `create_app` pointing at those artifacts and a temp DB

| Module | Tests |
|---|---|
| data | blank `TotalCharges` becomes NaN and row is kept; `customerID` and `gender` dropped; target is 0/1; missing column raises clear error; split is stratified, deterministic for a seed, and disjoint |
| features | fit on train only (assert val does not change fitted stats); unseen category does not raise; output width matches feature names; NaN numeric is imputed; output has no NaN |
| models | each model returns probabilities in [0, 1] with shape (n,); MLP loss decreases on a tiny batch; same seed gives the same predictions within 1e-4; MLP state_dict round-trips through save/load |
| evaluate | metrics match hand-computed values on a tiny example; threshold selection returns the F1-maximizing threshold; latency benchmark returns p50 <= p95 |
| train | end-to-end run on synthetic data writes all artifacts and a schema-valid `metrics.json`; test set is not used for threshold choice (assert threshold equals the value computed from val) |
| api | `/health` 200; `/predict` valid input gives probability in [0, 1] and model version; invalid category gives 422; negative charges give 422; extra `customerID` field gives 422; null `TotalCharges` works; a row is written to the log; logging failure still returns 200; missing artifacts give 503 |
| drift (Phase 2) | PSI of identical distributions is ~0; clearly shifted distribution exceeds its significant threshold; KS flags shift and not no-shift; fewer than `min_samples` gives `insufficient_data`; `/drift` after shifted traffic reports significant; false-alarm rate on clean windows stays within budget; a rise in missing values is flagged |

Conventions: mark slow tests with `@pytest.mark.slow`; target at least 80% line coverage on `src/` and `api/` (a guide, not a goal to game); no test may depend on test order.

## 13. Responsible AI and privacy

- `gender` is dropped from features. `customerID` is dropped and never logged; the API schema forbids it.
- `SeniorCitizen` is kept for now but is a sensitive-attribute proxy. Document this in the model card, and consider reporting metrics by `SeniorCitizen` group. (Open question 2.)
- Model card (`docs/MODEL_CARD.md`, Phase 2): intended use, training data and its limits, metrics, subgroup results if done, known failure modes, what the model must not be used for (for example denying service).
- The service logs only the feature values needed for drift monitoring.

## 14. Milestones

Work one milestone at a time. Each ends with green tests, `ruff check` clean, and a short summary.

| # | Milestone | Acceptance |
|---|---|---|
| 1 | Scaffold, config, data loading/cleaning/split, preprocessing | Repo layout and Makefile exist; synthetic fixture works; data and features tests pass |
| 2 | Models, training CLI, evaluation, artifacts, `metrics.json` | Training test on synthetic data passes; running on the real CSV writes artifacts and `reports/metrics.json` |
| 3 | FastAPI service and prediction logging | All api tests pass; `uvicorn api.main:app` serves `/predict` locally |
| 4 | Dockerfile, README with generated results table, honest limitations (**MVP complete**) | `docker build` and `docker run` work (or Claude states it could not run Docker and gives the exact commands to verify); README table produced by script |
| 5 | Drift module, `/drift`, simulation script | Drift tests pass; simulation shows stable then significant |
| 6 | Streamlit dashboard, GitHub Actions CI, model card | CI file runs ruff and pytest without the dataset; model card filled from real results |
| 7 | Stretch: ONNX export or quantization benchmark | Benchmark table of latency, size, and accuracy delta, generated by a script |

Makefile targets: `install`, `train`, `test`, `lint`, `serve`, `docker-build`, `docker-run`, `drift-demo`.

## 15. Working agreement for Claude Code

1. Read `MVP.md` and this file first. Before any code, give a short plan for the current milestone, list ambiguities and risks, and wait for approval.
2. Implement one milestone at a time. Stop at its end and summarize what changed, what was verified, and what was not.
3. Test first: write the failing tests, then the implementation. Run `pytest` and `ruff check` before saying a milestone is done, and report the actual output.
4. Never invent results. Numbers in README or docs come from `reports/metrics.json` via `scripts/make_readme_table.py`. If something could not be run (for example Docker is unavailable), say so plainly instead of implying it worked.
5. Do not download datasets or call external services. If `data/raw/telco_churn.csv` is missing, ask the user to place it.
6. Keep the code concise and readable: type hints, short docstrings, small functions, constants in `config.py`. No speculative abstractions.
7. Fixed seeds everywhere. No customer identifiers in logs, tests, or fixtures.
8. Commit after each milestone with a clear message. Do not push; the user pushes.
9. If a test is flaky, find the root cause rather than loosening tolerances blindly or adding retries.
10. If a requirement here seems wrong or a better option exists, say so and propose the change rather than silently deviating.

## 16. Open questions for the user

1. Should the first run use the real Telco CSV, or the synthetic data until it is downloaded? (Default: real CSV, synthetic only in tests.)
2. Keep `SeniorCitizen` as a feature (default) or drop it?
3. Is Docker installed on the machine running Claude Code? If not, Milestone 4 verification is limited to writing the Dockerfile.
4. Which sklearn baseline should be primary in the README narrative: `logreg` (interpretable) or `hgb` (expected stronger)? (Default: report both, let the numbers decide.)
