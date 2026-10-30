import json
import logging
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app, request_to_frame
from api.schemas import PredictRequest
from src import config, data, registry
from tests.conftest import VALID_REQUEST, log_predictions, make_synthetic_df, row_to_request


def _payload(**changes) -> dict:
    return {**VALID_REQUEST, **changes}


def _rows(db_path) -> list[sqlite3.Row]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute("SELECT * FROM predictions ORDER BY id").fetchall()


class _FixedScore:
    def __init__(self, score: float) -> None:
        self.score = score

    def predict_proba(self, X) -> np.ndarray:
        return np.full(len(X), self.score)


@pytest.mark.parametrize(
    ("score", "threshold", "flagged"),
    [(0.7, 0.9, False), (0.3, 0.2, True), (0.4, 0.4, True)],
    ids=["above-half-below-threshold", "below-half-above-threshold", "exactly-at-threshold"],
)
def test_prediction_compares_the_score_with_the_stored_threshold(
    client, score: float, threshold: float, flagged: bool
) -> None:
    serving = client.app.state.serving
    serving.model, serving.threshold = _FixedScore(score), threshold
    body = client.post("/predict", json=VALID_REQUEST).json()
    assert body["churn_prediction"] is flagged
    assert body["threshold"] == threshold


@pytest.mark.parametrize("body", ["[" * 2000, '{"a":' * 2000, "[" * 60_000], ids=str.__len__)
def test_deeply_nested_json_is_a_validation_error(client, body: str) -> None:
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert "Traceback" not in r.text


def test_health_ok(client, trained_artifacts) -> None:
    meta = registry.load_meta(trained_artifacts["artifact_dir"])
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_name": meta["model_name"],
        "model_version": meta["model_version"],
        "prediction_log": "ok",
        "log_write_failures": 0,
    }


def test_predict_valid_input(client, trained_artifacts) -> None:
    meta = registry.load_meta(trained_artifacts["artifact_dir"])
    r = client.post("/predict", json=VALID_REQUEST)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {
        "churn_probability",
        "churn_prediction",
        "threshold",
        "model_name",
        "model_version",
        "latency_ms",
    }
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["model_name"] == meta["model_name"]
    assert body["model_version"] == meta["model_version"]
    assert body["threshold"] == meta["threshold"]
    assert body["churn_prediction"] == (body["churn_probability"] >= body["threshold"])
    assert body["latency_ms"] >= 0.0


def test_predict_matches_offline_model(client, trained_artifacts) -> None:
    art = trained_artifacts["artifact_dir"]
    meta = registry.load_meta(art)
    pre, model = registry.load_preprocessor(art), registry.load_model(art, meta["model_name"], meta)
    expected = model.predict_proba(pre.transform(request_to_frame(PredictRequest(**VALID_REQUEST))))
    got = client.post("/predict", json=VALID_REQUEST).json()["churn_probability"]
    assert got == pytest.approx(float(expected[0]), abs=1e-9)


def test_request_frame_hits_known_categories(trained_artifacts) -> None:
    # Guards against type mismatches (e.g. "1" vs 1) silently becoming unknown categories.
    pre = registry.load_preprocessor(trained_artifacts["artifact_dir"])
    out = pre.transform(request_to_frame(PredictRequest(**_payload(SeniorCitizen=1))))[0]
    names = pre.get_feature_names_out()
    for col in config.CATEGORICAL_FEATURES:
        idx = [i for i, n in enumerate(names) if n.startswith(f"cat__{col}_")]
        assert out[idx].sum() == 1, col


@pytest.mark.parametrize(
    "changes",
    [
        {"Contract": "Three year"},
        {"InternetService": "Satellite"},
        {"SeniorCitizen": 2},
        {"tenure": -1},
        {"tenure": 121},
        {"MonthlyCharges": -5.0},
        {"TotalCharges": -1.0},
        {"MonthlyCharges": "NaN"},
    ],
)
def test_predict_invalid_values_give_422(client, changes) -> None:
    assert client.post("/predict", json=_payload(**changes)).status_code == 422


def test_predict_missing_field_gives_422(client) -> None:
    body = {k: v for k, v in VALID_REQUEST.items() if k != "Contract"}
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize("extra", [{"customerID": "synthetic-00001"}, {"gender": "Female"}])
def test_predict_extra_field_gives_422(client, extra) -> None:
    r = client.post("/predict", json=_payload(**extra))
    assert r.status_code == 422
    assert next(iter(extra)) in r.text


@pytest.mark.parametrize("total", [None, "omit"])
def test_predict_null_or_missing_total_charges(client, total) -> None:
    body = _payload(TotalCharges=total)
    if total == "omit":
        body.pop("TotalCharges")
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert 0.0 <= r.json()["churn_probability"] <= 1.0


def test_prediction_is_logged_without_identifiers(trained_artifacts, tmp_path) -> None:
    db = tmp_path / "logs" / "p.db"
    with TestClient(create_app(trained_artifacts["artifact_dir"], db_path=db)) as c:
        body = c.post("/predict", json=VALID_REQUEST).json()
        c.post("/predict", json=_payload(TotalCharges=None))
    rows = _rows(db)
    assert len(rows) == 2
    first = rows[0]
    assert set(first.keys()) == {
        "id",
        "ts",
        "model_version",
        "features_json",
        "probability",
        "prediction",
        "latency_ms",
    }
    assert first["ts"].endswith("+00:00")
    assert first["model_version"] == body["model_version"]
    assert first["probability"] == pytest.approx(body["churn_probability"])
    assert first["prediction"] == int(body["churn_prediction"])
    assert json.loads(first["features_json"]) == VALID_REQUEST
    assert json.loads(rows[1]["features_json"])["TotalCharges"] is None
    assert "customerID" not in first["features_json"] and "gender" not in first["features_json"]


def test_logging_failure_still_returns_200(trained_artifacts, tmp_path, caplog) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")  # a file where the log directory should be
    app = create_app(trained_artifacts["artifact_dir"], db_path=blocker / "p.db")
    with TestClient(app) as c, caplog.at_level(logging.WARNING):
        r = c.post("/predict", json=VALID_REQUEST)
    assert r.status_code == 200
    assert 0.0 <= r.json()["churn_probability"] <= 1.0
    assert "prediction log" in caplog.text.lower()


def test_missing_artifacts_give_503(tmp_path) -> None:
    with TestClient(create_app(tmp_path / "empty", db_path=tmp_path / "p.db")) as c:
        health = c.get("/health")
        predict = c.post("/predict", json=VALID_REQUEST)
    assert health.status_code == 503
    assert health.json() == {
        "status": "unavailable",
        "model_loaded": False,
        "model_name": None,
        "model_version": None,
        "prediction_log": "ok",
        "log_write_failures": 0,
    }
    assert predict.status_code == 503
    assert not (tmp_path / "p.db").exists()


@pytest.mark.parametrize("name", config.SERVING_CANDIDATES)
def test_serving_time_model_switch(trained_artifacts, tmp_path, monkeypatch, name) -> None:
    art = trained_artifacts["artifact_dir"]
    meta = registry.load_meta(art)
    monkeypatch.setenv(config.MODEL_ENV_VAR, name)
    with TestClient(create_app(art, db_path=tmp_path / "p.db")) as c:
        health = c.get("/health").json()
        body = c.post("/predict", json=VALID_REQUEST).json()
    assert health["model_name"] == body["model_name"] == name
    assert health["model_version"] == body["model_version"] == meta["versions"][name]
    assert body["threshold"] == meta["thresholds"][name]
    pre, model = registry.load_preprocessor(art), registry.load_model(art, name, meta)
    frame = request_to_frame(PredictRequest(**VALID_REQUEST))
    expected = float(model.predict_proba(pre.transform(frame))[0])
    assert body["churn_probability"] == pytest.approx(expected)


def test_explicit_model_name_beats_env(trained_artifacts, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(config.MODEL_ENV_VAR, "hgb")
    app = create_app(trained_artifacts["artifact_dir"], tmp_path / "p.db", model_name="logreg")
    with TestClient(app) as c:
        assert c.get("/health").json()["model_name"] == "logreg"


def test_unknown_serving_model_fails_startup(trained_artifacts, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(config.MODEL_ENV_VAR, "dummy")
    app = create_app(trained_artifacts["artifact_dir"], db_path=tmp_path / "p.db")
    with pytest.raises(ValueError, match="CHURN_MODEL"), TestClient(app):
        pass


def test_env_var_paths_are_defaults(trained_artifacts, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CHURN_ARTIFACT_DIR", str(trained_artifacts["artifact_dir"]))
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "env.db"))
    with TestClient(create_app()) as c:
        assert c.post("/predict", json=VALID_REQUEST).status_code == 200
    assert len(_rows(tmp_path / "env.db")) == 1


def test_server_error_has_no_stack_trace(client, monkeypatch) -> None:
    def boom(_X: np.ndarray) -> np.ndarray:
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(client.app.state.serving.model, "predict_proba", boom)
    plain = TestClient(client.app, raise_server_exceptions=False)
    r = plain.post("/predict", json=VALID_REQUEST)
    assert r.status_code == 500
    assert "Traceback" not in r.text and "secret internal detail" not in r.text


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_bare_non_finite_json_number_gives_422(client, literal) -> None:
    raw = json.dumps(VALID_REQUEST).replace("85.5", literal)
    r = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "MonthlyCharges"]


def test_validation_errors_do_not_echo_input(client) -> None:
    r = client.post("/predict", json=_payload(customerID="0000-TESTX", Contract="Z" * 10_000))
    assert r.status_code == 422
    assert "0000-TESTX" not in r.text and "ZZZZ" not in r.text
    assert len(r.content) < 1_000
    for err in r.json()["detail"]:
        assert set(err) == {"type", "loc", "msg"}


@pytest.mark.parametrize(
    "changes",
    [
        {"SeniorCitizen": True},
        {"SeniorCitizen": 1.0},
        {"tenure": True},
        {"tenure": "5"},
        {"tenure": 5.0},
        {"MonthlyCharges": True},
        {"MonthlyCharges": "85.5"},
        {"TotalCharges": False},
        {"TotalCharges": "420"},
    ],
)
def test_strict_numeric_fields_reject_bools_strings_and_floats(client, changes) -> None:
    assert client.post("/predict", json=_payload(**changes)).status_code == 422


def test_strict_float_fields_accept_json_integers(client) -> None:
    r = client.post("/predict", json=_payload(MonthlyCharges=85, TotalCharges=420))
    assert r.status_code == 200


def _corrupt(src, dst, change) -> None:
    import shutil

    shutil.copytree(src, dst)
    change(dst)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d: (d / "model_meta.json").write_text("{not json"), id="meta-garbage"),
        pytest.param(lambda d: (d / "preprocessor.joblib").write_bytes(b"x"), id="pre-garbage"),
        pytest.param(
            lambda d: (d / "logreg.joblib").write_bytes((d / "logreg.joblib").read_bytes()[:50]),
            id="model-truncated",
        ),
        pytest.param(
            lambda d: (d / "model_meta.json").write_text(
                json.dumps({"model_name": "logreg", "versions": {}})
            ),
            id="meta-missing-keys",
        ),
    ],
)
def test_corrupted_artifacts_give_503(trained_artifacts, tmp_path, change, caplog) -> None:
    art = tmp_path / "art"
    _corrupt(trained_artifacts["artifact_dir"], art, change)
    with (
        caplog.at_level(logging.WARNING),  # garbage files now fail the version check first
        TestClient(create_app(art, tmp_path / "p.db", "logreg")) as c,
    ):
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=VALID_REQUEST).status_code == 503
    assert "could not be loaded" in caplog.text


def test_openapi_documents_503(client) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "503" in paths["/health"]["get"]["responses"]
    assert "503" in paths["/predict"]["post"]["responses"]


# ---------- /drift ----------


def _send(c: TestClient, rows) -> None:
    for _, row in rows.iterrows():
        assert c.post("/predict", json=row_to_request(row)).status_code == 200


def _feature_rows(n: int, seed: int):
    return data.clean(make_synthetic_df(n=n, seed=seed)).drop(columns=[config.TARGET])


def test_drift_insufficient_data_with_few_predictions(client) -> None:
    for _ in range(5):
        client.post("/predict", json=VALID_REQUEST)
    r = client.get("/drift")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "insufficient_data"
    assert body["n_samples"] == 5 and body["window"] == config.DRIFT_WINDOW
    assert body["min_samples"] == config.DRIFT_MIN_SAMPLES


def test_drift_baseline_is_not_significant_and_shift_is(client) -> None:
    baseline = _feature_rows(600, seed=2)
    log_predictions(client, baseline)
    before = client.get("/drift", params={"window": 600}).json()
    assert before["n_samples"] == 600
    assert before["status"] == "stable", before

    shifted = baseline.copy()
    shifted["MonthlyCharges"] = shifted["MonthlyCharges"] + 40
    shifted["Contract"] = "Month-to-month"
    log_predictions(client, shifted)
    after = client.get("/drift", params={"window": 600}).json()
    assert after["status"] == "significant"
    assert after["features"]["MonthlyCharges"]["status"] == "significant"
    assert after["features"]["Contract"]["status"] == "significant"
    assert (
        after["probability"] is not None
        and after["probability"]["psi"] > before["probability"]["psi"]
    )


def test_drift_window_limits_rows_and_is_validated(client) -> None:
    log_predictions(client, _feature_rows(520, seed=3))
    assert client.get("/drift", params={"window": 499}).json()["status"] == "insufficient_data"
    assert client.get("/drift", params={"window": 520}).json()["n_samples"] == 520
    assert client.get("/drift", params={"window": 0}).status_code == 422


def test_drift_only_counts_the_served_model_version(trained_artifacts, tmp_path) -> None:
    art, db = trained_artifacts["artifact_dir"], tmp_path / "p.db"
    with TestClient(create_app(art, db, model_name="logreg")) as c:
        log_predictions(c, _feature_rows(210, seed=4))
        assert c.get("/drift").json()["n_samples"] == 210
    with TestClient(create_app(art, db, model_name="hgb")) as c:
        body = c.get("/drift").json()
    meta = registry.load_meta(art)
    assert body["n_samples"] == 0
    assert body["model_name"] == "hgb" and body["model_version"] == meta["versions"]["hgb"]


def test_drift_without_reference_stats_gives_503_but_predict_works(
    trained_artifacts, tmp_path
) -> None:
    import shutil

    art = tmp_path / "art"
    shutil.copytree(trained_artifacts["artifact_dir"], art)
    (art / "reference_stats.json").unlink()
    with TestClient(create_app(art, tmp_path / "p.db")) as c:
        assert c.post("/predict", json=VALID_REQUEST).status_code == 200
        r = c.get("/drift")
    assert r.status_code == 503
    assert "reference" in r.json()["detail"].lower()


def test_drift_without_model_gives_503(tmp_path) -> None:
    with TestClient(create_app(tmp_path / "empty", tmp_path / "p.db")) as c:
        assert c.get("/drift").status_code == 503


def test_openapi_documents_drift(client) -> None:
    responses = client.get("/openapi.json").json()["paths"]["/drift"]["get"]["responses"]
    assert {"200", "422", "503"} <= set(responses)


def test_drift_before_any_prediction(trained_artifacts, tmp_path) -> None:
    with TestClient(create_app(trained_artifacts["artifact_dir"], tmp_path / "new.db")) as c:
        body = c.get("/drift").json()
    assert body["status"] == "insufficient_data" and body["n_samples"] == 0
    assert not (tmp_path / "new.db").exists()  # reading never creates the log


def test_drift_log_read_failure_gives_503(client, monkeypatch) -> None:
    def broken(*_args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(client.app.state.prediction_log, "recent", broken)
    r = client.get("/drift")
    assert r.status_code == 503 and "log" in r.json()["detail"].lower()


def test_prediction_log_query_uses_version_index(tmp_path) -> None:
    from api.prediction_log import PredictionLog

    log = PredictionLog(tmp_path / "p.db")
    log.write("v1", VALID_REQUEST, 0.5, True, 1.0)
    with sqlite3.connect(tmp_path / "p.db") as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        plan = " ".join(
            str(r[-1]) for r in conn.execute("EXPLAIN QUERY PLAN " + log.RECENT_QUERY, ("v1", 10))
        )
    assert "idx_predictions_version_id" in names
    assert "idx_predictions_version_id" in plan, plan
    rows, n_skipped = log.recent(10, "v1")
    assert rows[0][1] == 0.5 and n_skipped == 0


def test_drift_with_outdated_reference_gives_503(trained_artifacts, tmp_path) -> None:
    import shutil

    art = tmp_path / "art"
    shutil.copytree(trained_artifacts["artifact_dir"], art)
    ref = json.loads((art / "reference_stats.json").read_text())
    for entry in ref["numeric"].values():
        entry.pop("n_missing")  # written by older code
    (art / "reference_stats.json").write_text(json.dumps(ref))
    with TestClient(create_app(art, tmp_path / "p.db")) as c:
        assert c.post("/predict", json=VALID_REQUEST).status_code == 200
        r = c.get("/drift")
    assert r.status_code == 503
    assert "retrain" in r.json()["detail"].lower()


def test_drift_response_has_thresholds_and_missing_checks(client) -> None:
    rows = _feature_rows(600, seed=2)
    log_predictions(client, rows)
    body = client.get("/drift", params={"window": 600}).json()
    assert (
        body["n_checks"] == 2 * len(config.NUMERIC_FEATURES) + len(config.CATEGORICAL_FEATURES) + 1
    )
    contract = body["features"]["Contract"]["thresholds"]
    assert config.PSI_FLOOR <= contract["moderate"] < contract["significant"]
    assert set(body["missing"]) == set(config.NUMERIC_FEATURES)
    assert body["missing"]["TotalCharges"]["status"] == "stable"
    assert set(body["probability"]["thresholds"]) == {"moderate", "significant"}
    for entry in [*body["features"].values(), *body["missing"].values(), body["probability"]]:
        bins = entry["bins"]
        assert len(bins["labels"]) == len(bins["reference"]) == len(bins["current"]) > 1


def test_drift_flags_a_client_that_starts_sending_null_total_charges(client) -> None:
    rows = _feature_rows(600, seed=2)
    rows.loc[rows.index[:180], "TotalCharges"] = np.nan  # 30% of requests send null
    log_predictions(client, rows)
    body = client.get("/drift", params={"window": 600}).json()
    assert body["missing"]["TotalCharges"]["share"] == pytest.approx(0.3, abs=0.01)
    assert body["missing"]["TotalCharges"]["status"] == "significant"
    assert body["status"] == "significant"


@pytest.mark.slow
def test_drift_end_to_end_through_predict(client) -> None:
    """The full path: HTTP /predict -> SQLite log -> /drift."""
    baseline = _feature_rows(500, seed=2)
    _send(client, baseline)
    assert client.get("/drift").json()["status"] == "stable"
    shifted = baseline.copy()
    shifted["Contract"] = "Month-to-month"
    _send(client, shifted)
    assert client.get("/drift").json()["status"] == "significant"


# ---------- bug-hunt fixes ----------


def _sql(db_path, query: str, params=()) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(query, params)


def _insert_raw_row(db_path, version: str, features_json: str, probability: float = 0.5) -> None:
    _sql(
        db_path,
        "INSERT INTO predictions (ts, model_version, features_json, probability, prediction,"
        " latency_ms) VALUES ('2026-01-01T00:00:00+00:00', ?, ?, ?, 0, 1.0)",
        (version, features_json, probability),
    )


def test_drift_skips_unreadable_log_rows(trained_artifacts, tmp_path, caplog) -> None:
    db = tmp_path / "p.db"
    with TestClient(create_app(trained_artifacts["artifact_dir"], db)) as c:
        log_predictions(c, _feature_rows(520, seed=3))
        version = c.app.state.serving.version
        good = json.dumps(VALID_REQUEST)
        for bad in [
            "{not json",
            good.replace('"tenure": 5', '"tenure": "abc"'),
            good.replace('"MonthlyCharges": 85.5', '"MonthlyCharges": "12"'),
            json.dumps({k: v for k, v in VALID_REQUEST.items() if k != "Contract"}),
            "[]",
        ]:
            _insert_raw_row(db, version, bad)
        _insert_raw_row(db, version, good, probability=1.5)  # outside [0, 1]
        with caplog.at_level(logging.WARNING):
            r = c.get("/drift", params={"window": 526})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_skipped"] == 6
    assert body["n_samples"] == 520
    assert body["status"] in {"stable", "moderate", "significant"}
    assert "6 unreadable" in caplog.text


def test_drift_reports_no_skipped_rows_normally(client) -> None:
    log_predictions(client, _feature_rows(10, seed=3))
    assert client.get("/drift").json()["n_skipped"] == 0


@pytest.mark.parametrize("name", config.SERVING_CANDIDATES)
@pytest.mark.parametrize(
    "changes",
    [
        {"MonthlyCharges": config.MAX_MONTHLY_CHARGES},
        {"TotalCharges": config.MAX_TOTAL_CHARGES},
        {"MonthlyCharges": 0.0, "TotalCharges": 0.0, "tenure": 0},
    ],
)
def test_predict_extreme_valid_inputs_give_a_finite_probability(
    trained_artifacts, tmp_path, name, changes
) -> None:
    with TestClient(create_app(trained_artifacts["artifact_dir"], tmp_path / "p.db", name)) as c:
        r = c.post("/predict", json=_payload(**changes))
    assert r.status_code == 200
    p = r.json()["churn_probability"]
    assert isinstance(p, float) and 0.0 <= p <= 1.0


@pytest.mark.parametrize(
    "changes",
    [
        {"MonthlyCharges": config.MAX_MONTHLY_CHARGES + 0.01},
        {"TotalCharges": config.MAX_TOTAL_CHARGES + 0.01},
        {"MonthlyCharges": 1e300},
        {"TotalCharges": 1.7976931348623157e308},
    ],
)
def test_predict_implausibly_large_charges_give_422(client, changes) -> None:
    r = client.post("/predict", json=_payload(**changes))
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", next(iter(changes))]


@pytest.mark.parametrize("score", [float("nan"), float("inf"), 1.5, -0.1])
def test_invalid_model_score_gives_500_and_is_not_logged(
    trained_artifacts, tmp_path, monkeypatch, caplog, score
) -> None:
    db = tmp_path / "p.db"
    with TestClient(
        create_app(trained_artifacts["artifact_dir"], db), raise_server_exceptions=False
    ) as c:
        monkeypatch.setattr(c.app.state.serving.model, "predict_proba", lambda X: np.array([score]))
        with caplog.at_level(logging.ERROR):
            r = c.post("/predict", json=VALID_REQUEST)
    assert r.status_code == 500
    assert r.json() == {"detail": "The model returned an invalid score"}
    assert "invalid score" in caplog.text
    assert not db.exists()


def _copy_artifacts(trained_artifacts, tmp_path):
    import shutil

    art = tmp_path / "art"
    shutil.copytree(trained_artifacts["artifact_dir"], art)
    return art


def _replace_logreg(art) -> None:
    """A loadable logreg.joblib that is not the one model_meta.json was written for."""
    import joblib

    est = joblib.load(art / "logreg.joblib")
    est.coef_ = est.coef_ * 1.5
    joblib.dump(est, art / "logreg.joblib")


def _replace_preprocessor(art) -> None:
    import joblib

    pre = joblib.load(art / "preprocessor.joblib")
    pre.named_transformers_["num"].named_steps["scaler"].mean_ += 1.0
    joblib.dump(pre, art / "preprocessor.joblib")


@pytest.mark.parametrize("swap", [_replace_logreg, _replace_preprocessor])
def test_artifact_files_that_do_not_match_meta_give_503(
    trained_artifacts, tmp_path, caplog, swap
) -> None:
    art = _copy_artifacts(trained_artifacts, tmp_path)
    swap(art)
    with (
        caplog.at_level(logging.WARNING),
        TestClient(create_app(art, tmp_path / "p.db", "logreg")) as c,
    ):
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=VALID_REQUEST).status_code == 503
    assert "do not match" in caplog.text


def test_untouched_models_still_load_when_another_model_file_changed(
    trained_artifacts, tmp_path
) -> None:
    art = _copy_artifacts(trained_artifacts, tmp_path)
    _replace_logreg(art)
    with TestClient(create_app(art, tmp_path / "p.db", "hgb")) as c:
        assert c.get("/health").status_code == 200


def test_reference_stats_that_do_not_match_meta_give_503_on_drift(
    trained_artifacts, tmp_path
) -> None:
    art = _copy_artifacts(trained_artifacts, tmp_path)
    ref = json.loads((art / "reference_stats.json").read_text())
    ref["n_train"] += 1  # still well-formed, but not the stats this model was trained with
    (art / "reference_stats.json").write_text(json.dumps(ref))
    with TestClient(create_app(art, tmp_path / "p.db")) as c:
        assert c.post("/predict", json=VALID_REQUEST).status_code == 200
        r = c.get("/drift")
    assert r.status_code == 503 and "retrain" in r.json()["detail"].lower()


def test_meta_without_reference_version_gives_503_on_drift(trained_artifacts, tmp_path) -> None:
    art = _copy_artifacts(trained_artifacts, tmp_path)
    meta = json.loads((art / "model_meta.json").read_text())
    meta.pop("reference_version")  # written by older code
    (art / "model_meta.json").write_text(json.dumps(meta))
    with TestClient(create_app(art, tmp_path / "p.db")) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/drift").status_code == 503


def test_oversized_body_gives_413(client) -> None:
    big = json.dumps(_payload(Partner="x" * config.MAX_REQUEST_BYTES))
    r = client.post("/predict", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert r.json() == {"detail": "Request body too large"}


def test_oversized_chunked_body_gives_413(client) -> None:
    chunk = b" " * (config.MAX_REQUEST_BYTES // 2 + 1)
    r = client.post(
        "/predict", content=iter([chunk, chunk]), headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 413


def test_body_at_the_limit_is_accepted(client) -> None:
    body = json.dumps(VALID_REQUEST)
    padded = body + " " * (config.MAX_REQUEST_BYTES - len(body))
    r = client.post("/predict", content=padded, headers={"Content-Type": "application/json"})
    assert r.status_code == 200


def test_health_reports_a_working_log(client) -> None:
    assert client.get("/health").json()["prediction_log"] == "ok"
    client.post("/predict", json=VALID_REQUEST)
    body = client.get("/health").json()
    assert body["prediction_log"] == "ok" and body["log_write_failures"] == 0


def test_health_reports_an_unwritable_log(trained_artifacts, tmp_path) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")  # a file where the log directory should be
    with TestClient(create_app(trained_artifacts["artifact_dir"], blocker / "p.db")) as c:
        before = c.get("/health").json()
        assert c.post("/predict", json=VALID_REQUEST).status_code == 200
        after = c.get("/health").json()
    assert before["prediction_log"] == "failing" and before["log_write_failures"] == 0
    assert after["prediction_log"] == "failing" and after["log_write_failures"] == 1
    assert before["status"] == "ok"  # serving still works; only logging is degraded


def test_health_reports_a_read_only_log_file(trained_artifacts, tmp_path) -> None:
    db = tmp_path / "p.db"
    with TestClient(create_app(trained_artifacts["artifact_dir"], db)) as c:
        c.post("/predict", json=VALID_REQUEST)
        db.chmod(0o444)
        try:
            assert c.get("/health").json()["prediction_log"] == "failing"
        finally:
            db.chmod(0o644)


def test_locked_log_drops_the_write_quickly(tmp_path) -> None:
    import time

    from api.prediction_log import PredictionLog

    log = PredictionLog(tmp_path / "p.db")
    log.write("v1", VALID_REQUEST, 0.5, True, 1.0)
    holder = sqlite3.connect(tmp_path / "p.db", isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        start = time.perf_counter()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            log.write("v1", VALID_REQUEST, 0.5, True, 1.0)
        assert time.perf_counter() - start < config.LOG_TIMEOUT_S + 1.0
    finally:
        holder.execute("COMMIT")
        holder.close()
    assert log.write_failures == 1
