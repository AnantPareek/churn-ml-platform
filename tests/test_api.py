import json
import logging
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app, request_to_frame
from api.schemas import PredictRequest
from src import config, registry
from tests.conftest import VALID_REQUEST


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
