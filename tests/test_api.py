import json
import logging
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app, request_to_frame
from api.schemas import PredictRequest
from src import config, data, registry
from tests.conftest import VALID_REQUEST, make_synthetic_df, row_to_request


def _payload(**changes) -> dict:
    return {**VALID_REQUEST, **changes}


def _rows(db_path) -> list[sqlite3.Row]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute("SELECT * FROM predictions ORDER BY id").fetchall()


def test_health_ok(client, trained_artifacts) -> None:
    meta = registry.load_meta(trained_artifacts["artifact_dir"])
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_name": meta["model_name"],
        "model_version": meta["model_version"],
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
        caplog.at_level(logging.ERROR),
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


def _log(c: TestClient, rows) -> None:
    """Fast path: write predictions for `rows` straight into the app's prediction log.

    /predict -> log is covered by its own tests; this skips HTTP for tests about /drift.
    """
    serving = c.app.state.serving
    probs = serving.model.predict_proba(serving.preprocessor.transform(rows))
    for (_, row), p in zip(rows.iterrows(), probs, strict=True):
        c.app.state.prediction_log.write(
            serving.version, row_to_request(row), float(p), p >= serving.threshold, 1.0
        )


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
    _log(client, baseline)
    before = client.get("/drift", params={"window": 600}).json()
    assert before["n_samples"] == 600
    assert before["status"] == "stable", before

    shifted = baseline.copy()
    shifted["MonthlyCharges"] = shifted["MonthlyCharges"] + 40
    shifted["Contract"] = "Month-to-month"
    _log(client, shifted)
    after = client.get("/drift", params={"window": 600}).json()
    assert after["status"] == "significant"
    assert after["features"]["MonthlyCharges"]["status"] == "significant"
    assert after["features"]["Contract"]["status"] == "significant"
    assert (
        after["probability"] is not None
        and after["probability"]["psi"] > before["probability"]["psi"]
    )


def test_drift_window_limits_rows_and_is_validated(client) -> None:
    _log(client, _feature_rows(520, seed=3))
    assert client.get("/drift", params={"window": 499}).json()["status"] == "insufficient_data"
    assert client.get("/drift", params={"window": 520}).json()["n_samples"] == 520
    assert client.get("/drift", params={"window": 0}).status_code == 422


def test_drift_only_counts_the_served_model_version(trained_artifacts, tmp_path) -> None:
    art, db = trained_artifacts["artifact_dir"], tmp_path / "p.db"
    with TestClient(create_app(art, db, model_name="logreg")) as c:
        _log(c, _feature_rows(210, seed=4))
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
    assert log.recent(10, "v1")[0][1] == 0.5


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
    _log(client, rows)
    body = client.get("/drift", params={"window": 600}).json()
    assert (
        body["n_checks"] == 2 * len(config.NUMERIC_FEATURES) + len(config.CATEGORICAL_FEATURES) + 1
    )
    contract = body["features"]["Contract"]["thresholds"]
    assert config.PSI_FLOOR <= contract["moderate"] < contract["significant"]
    assert set(body["missing"]) == set(config.NUMERIC_FEATURES)
    assert body["missing"]["TotalCharges"]["status"] == "stable"
    assert set(body["probability"]["thresholds"]) == {"moderate", "significant"}


def test_drift_flags_a_client_that_starts_sending_null_total_charges(client) -> None:
    rows = _feature_rows(600, seed=2)
    rows.loc[rows.index[:180], "TotalCharges"] = np.nan  # 30% of requests send null
    _log(client, rows)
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
