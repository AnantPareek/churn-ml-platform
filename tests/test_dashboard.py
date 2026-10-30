"""Dashboard tests: pure helpers, plus the Streamlit page via AppTest against the real API app."""

import re
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import create_app
from monitoring import drift_view
from src import config, data
from tests.conftest import log_predictions, make_synthetic_df

DASHBOARD = str(Path(__file__).resolve().parent.parent / "monitoring" / "dashboard.py")


def _rows(n: int, seed: int) -> pd.DataFrame:
    return data.clean(make_synthetic_df(n=n, seed=seed)).drop(columns=[config.TARGET])


def _shifted(rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["MonthlyCharges"] = out["MonthlyCharges"] + 40
    out["Contract"] = "Month-to-month"
    return out


def _routed_fetch(client: TestClient):
    """drift_view.fetch replacement that sends requests to an in-process API app."""

    def fetch(base_url: str, path: str, params: dict | None = None) -> drift_view.ApiResult:
        response = client.get(path, params=params)
        return drift_view.ApiResult(response.status_code, response.json(), None)

    return fetch


def _run_page(monkeypatch, fetch) -> AppTest:
    monkeypatch.setattr(drift_view, "fetch", fetch)
    at = AppTest.from_file(DASHBOARD, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def _texts(at: AppTest) -> str:
    parts = [
        e.value
        for kind in ("markdown", "caption", "error", "warning", "info", "success")
        for e in getattr(at, kind)
    ]
    return "\n".join(str(p) for p in parts)


# ---------- pure helpers ----------


def _report(client: TestClient, rows: pd.DataFrame) -> dict:
    log_predictions(client, rows)
    return client.get("/drift", params={"window": len(rows)}).json()


def test_check_rows_rank_by_psi_over_threshold(client) -> None:
    report = _report(client, _shifted(_rows(600, seed=2)))
    table = drift_view.check_rows(report)
    n_checks = len(report["features"]) + len(report["missing"]) + 1
    assert len(table) == report["n_checks"] == n_checks
    assert list(table["ratio"]) == sorted(table["ratio"], reverse=True)
    top = table.iloc[0]
    assert top["ratio"] == pytest.approx(top["psi"] / top["moderate"])
    assert set(table["kind"]) == {"feature", "missing values", "model score"}
    assert "TotalCharges (missing)" in set(table["check"]) and "Model score" in set(table["check"])
    assert drift_view.flagged_count(table) == int((table["status"] != "stable").sum()) >= 2


def test_bins_lookup_matches_each_check(client) -> None:
    report = _report(client, _rows(600, seed=2))
    table = drift_view.check_rows(report)
    for _, row in table.iterrows():
        bins = drift_view.bins_for(report, row["key"])
        assert len(bins["labels"]) == len(bins["reference"]) == len(bins["current"])
    assert drift_view.bins_for(report, "missing:TotalCharges")["labels"] == ["present", "missing"]


def test_charts_build_from_a_real_report(client) -> None:
    report = _report(client, _shifted(_rows(600, seed=2)))
    table = drift_view.check_rows(report)
    ratio = drift_view.ratio_chart(table).to_dict()
    bars = ratio["layer"][0]["encoding"]
    assert bars["x"]["scale"]["type"] == "log"
    # Bars on a log axis must not start at zero, or Vega-Lite drops them ("domain includes zero").
    assert bars["x"]["scale"]["zero"] is False
    assert bars["x"]["scale"]["domainMin"] > 0 and "x2" in bars
    assert bars["y"]["axis"]["labelLimit"] >= 180  # long names like "TotalCharges (missing)"
    assert bars["y"]["axis"]["labelOverlap"] is False  # every row keeps its label
    bins = drift_view.bins_chart(drift_view.bins_for(report, "feature:Contract")).to_dict()
    assert "data" in bins or "datasets" in bins
    assert bins["encoding"]["x"]["axis"]["labelOverlap"] is False  # every bin keeps its label


HEALTH_OK = {
    "status": "ok",
    "model_loaded": True,
    "model_name": "mlp",
    "model_version": "abcd1234",
    "prediction_log": "ok",
    "log_write_failures": 0,
}
INSUFFICIENT = {
    "status": "insufficient_data",
    "n_samples": 3,
    "min_samples": 500,
    "window": 500,
    "model_name": "mlp",
    "model_version": "abcd1234",
    "n_checks": 0,
    "features": {},
    "missing": {},
    "probability": None,
}
OK = drift_view.ApiResult(200, HEALTH_OK, None)


@pytest.mark.parametrize(
    ("health", "drift_result", "state"),
    [
        (drift_view.ApiResult(None, None, "refused"), None, "unreachable"),
        (drift_view.ApiResult(503, {"model_loaded": False}, None), None, "model_not_loaded"),
        (
            OK,
            drift_view.ApiResult(503, {"detail": "Drift reference stats not available"}, None),
            "drift_unavailable",
        ),
        (OK, drift_view.ApiResult(None, None, "timed out"), "drift_failed"),
        (OK, drift_view.ApiResult(200, INSUFFICIENT, None), "insufficient_data"),
        (OK, drift_view.ApiResult(200, {**INSUFFICIENT, "status": "stable"}, None), "ok"),
        (OK, drift_view.ApiResult(200, {"status": "stable"}, None), "bad_response"),
        (OK, drift_view.ApiResult(200, None, None), "bad_response"),
        (drift_view.ApiResult(200, {"model_loaded": True}, None), None, "bad_response"),
        (drift_view.ApiResult(200, None, None), None, "bad_response"),
    ],
)
def test_page_state(health, drift_result, state) -> None:
    assert drift_view.page_state(health, drift_result) == state


def test_fetch_reports_an_unreachable_api() -> None:
    result = drift_view.fetch("http://127.0.0.1:9", "/health")
    assert result.status is None and result.body is None and result.error


def test_api_url_comes_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("CHURN_API_URL", "http://example.test:1234/")
    assert drift_view.default_api_url() == "http://example.test:1234"
    monkeypatch.delenv("CHURN_API_URL")
    assert drift_view.default_api_url() == "http://127.0.0.1:8000"


# ---------- the Streamlit page ----------


def test_page_shows_significant_drift_and_the_worst_check(client, monkeypatch) -> None:
    rows = _rows(600, seed=2)
    log_predictions(client, rows)
    log_predictions(client, _shifted(rows))
    at = _run_page(monkeypatch, _routed_fetch(client))
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Service"] == "ok"
    assert metrics["Rows in window"] == "500"
    # The overall status is a full-width banner, colored by severity, not a metric tile.
    assert len(at.error) == 1 and "Drift status: significant" in at.error[0].value
    assert "of 22 checks flagged" in at.error[0].value
    inspect = at.selectbox(key="inspect")
    assert (
        inspect.value
        == drift_view.check_rows(client.get("/drift", params={"window": 500}).json()).iloc[0][
            "check"
        ]
    )
    assert "supporting" in _texts(at).lower()


def test_page_can_switch_the_inspected_check(client, monkeypatch) -> None:
    log_predictions(client, _rows(600, seed=2))
    at = _run_page(monkeypatch, _routed_fetch(client))
    assert len(at.success) == 1 and "Drift status: stable" in at.success[0].value
    at.selectbox(key="inspect").set_value("Contract").run()
    assert not at.exception
    assert "Contract" in _texts(at)


def test_page_with_too_few_rows_shows_progress(client, monkeypatch) -> None:
    log_predictions(client, _rows(600, seed=2).head(120))
    at = _run_page(monkeypatch, _routed_fetch(client))
    assert "120 of 500" in _texts(at)
    assert len(at.get("progress")) == 1


def test_window_cannot_go_below_the_drift_minimum(client, monkeypatch) -> None:
    at = _run_page(monkeypatch, _routed_fetch(client))
    assert at.number_input[0].min == config.DRIFT_MIN_SAMPLES


def test_page_says_when_it_last_checked(client, monkeypatch) -> None:
    at = _run_page(monkeypatch, _routed_fetch(client))
    assert re.search(r"Last checked \d\d:\d\d:\d\d", _texts(at))


def test_page_when_api_is_down(monkeypatch) -> None:
    at = _run_page(monkeypatch, lambda *a, **k: drift_view.ApiResult(None, None, "refused"))
    assert "can't reach the api" in _texts(at).lower()


def test_page_when_model_is_not_loaded(tmp_path, monkeypatch) -> None:
    with TestClient(create_app(tmp_path / "empty", tmp_path / "p.db")) as c:
        at = _run_page(monkeypatch, _routed_fetch(c))
    assert "model isn't loaded" in _texts(at).lower()


def test_page_when_reference_stats_are_missing(trained_artifacts, tmp_path, monkeypatch) -> None:
    import shutil

    art = tmp_path / "art"
    shutil.copytree(trained_artifacts["artifact_dir"], art)
    (art / "reference_stats.json").unlink()
    with TestClient(create_app(art, tmp_path / "p.db")) as c:
        at = _run_page(monkeypatch, _routed_fetch(c))
    assert "retrain" in _texts(at).lower()


@pytest.fixture
def local_server():
    """Real HTTP server on a free port: /ok 200 JSON, /down 503 JSON, /broken 500 text,
    /html 200 non-JSON."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server API)
            routes = {
                "/ok": (200, json.dumps({"path": self.path}).encode()),
                "/down": (503, b'{"detail": "Model not loaded"}'),
                "/broken": (500, b"Internal Server Error"),
                "/html": (200, b"<html>not the API</html>"),
            }
            code, body = routes.get(self.path.split("?")[0], (404, b"{}"))
            self.send_response(code)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep test output quiet
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_fetch_against_a_real_http_server(local_server) -> None:
    ok = drift_view.fetch(local_server + "/", "/ok", params={"window": 500})
    assert ok.status == 200 and ok.body == {"path": "/ok?window=500"} and ok.error is None
    down = drift_view.fetch(local_server, "/down")
    assert down.status == 503 and down.body == {"detail": "Model not loaded"}
    broken = drift_view.fetch(local_server, "/broken")
    assert broken.status == 500 and broken.body is None


# ---------- unexpected API responses (bug-hunt C2) ----------


def _fixed_fetch(health: dict | list | None, drift_body, drift_status: int = 200, error=None):
    def fetch(base_url: str, path: str, params: dict | None = None) -> drift_view.ApiResult:
        if path == "/health":
            return drift_view.ApiResult(200, health, None)
        return drift_view.ApiResult(drift_status if error is None else None, drift_body, error)

    return fetch


def _real_report(client) -> dict:
    log_predictions(client, _shifted(_rows(600, seed=2)))
    return client.get("/drift", params={"window": 500}).json()


def _mutated(report: dict, kind: str):
    import copy

    r = copy.deepcopy(report)
    if kind == "list":
        return []
    if kind == "missing_features":
        r.pop("features")
    elif kind == "missing_status":
        r.pop("status")
    elif kind == "null_psi":
        r["features"]["Contract"]["psi"] = None
    elif kind == "null_thresholds":
        r["features"]["tenure"]["thresholds"] = None
    elif kind == "no_bins":  # an API from before the dashboard existed
        r["features"]["Contract"].pop("bins")
    elif kind == "unknown_status":
        r["status"] = "catastrophic"
    return r


@pytest.mark.parametrize(
    ("kind", "field"),
    [
        ("list", "body"),
        ("missing_features", "features"),
        ("missing_status", "status"),
        ("null_psi", "features.Contract.psi"),
        ("null_thresholds", "features.tenure.thresholds"),
        ("no_bins", "features.Contract.bins"),
        ("unknown_status", "status"),
    ],
)
def test_page_explains_an_unexpected_drift_response(client, monkeypatch, kind, field) -> None:
    report = _real_report(client)
    at = _run_page(monkeypatch, _fixed_fetch(HEALTH_OK, _mutated(report, kind)))
    errors = " ".join(e.value for e in at.error)
    assert "unexpected /drift response" in errors and field in errors


def test_page_explains_an_unexpected_health_response(monkeypatch) -> None:
    health = {k: v for k, v in HEALTH_OK.items() if k != "model_name"}
    at = _run_page(monkeypatch, _fixed_fetch(health, INSUFFICIENT))
    errors = " ".join(e.value for e in at.error)
    assert "unexpected /health response" in errors and "model_name" in errors


def test_page_explains_a_non_json_drift_response(monkeypatch) -> None:
    at = _run_page(monkeypatch, _fixed_fetch(HEALTH_OK, None))
    assert "not JSON" in " ".join(e.value for e in at.error)


def test_page_explains_a_failed_drift_request(monkeypatch) -> None:
    at = _run_page(monkeypatch, _fixed_fetch(HEALTH_OK, None, error="timed out"))
    text = " ".join(e.value for e in at.error)
    assert "/drift request failed" in text and "timed out" in text
    assert "retrain" not in text


def test_page_with_a_report_without_checks(monkeypatch) -> None:
    at = _run_page(monkeypatch, _fixed_fetch(HEALTH_OK, {**INSUFFICIENT, "status": "stable"}))
    assert "no checks" in _texts(at)


def test_page_with_zero_minimum_samples(monkeypatch) -> None:
    body = {**INSUFFICIENT, "n_samples": 0, "min_samples": 0}
    at = _run_page(monkeypatch, _fixed_fetch(HEALTH_OK, body))
    assert len(at.get("progress")) == 1


def test_page_warns_when_the_prediction_log_is_failing(monkeypatch) -> None:
    health = {**HEALTH_OK, "prediction_log": "failing", "log_write_failures": 7}
    at = _run_page(monkeypatch, _fixed_fetch(health, INSUFFICIENT))
    warning = " ".join(w.value for w in at.warning)
    assert "prediction log" in warning and "7" in warning


def test_page_reports_skipped_log_rows(client, monkeypatch) -> None:
    report = {**_real_report(client), "n_skipped": 4}
    at = _run_page(monkeypatch, _fixed_fetch(HEALTH_OK, report))
    assert "4 unreadable" in " ".join(w.value for w in at.warning)


def test_page_accepts_an_api_without_log_health_fields(client, monkeypatch) -> None:
    # An API from before these fields existed (e.g. an older Docker image) still works.
    health = {
        k: v for k, v in HEALTH_OK.items() if k not in {"prediction_log", "log_write_failures"}
    }
    report = _real_report(client)
    report.pop("n_skipped")
    at = _run_page(monkeypatch, _fixed_fetch(health, report))
    assert len(at.error) == 1 and "Drift status" in at.error[0].value


def test_ratio_chart_is_readable_in_both_themes_and_shows_zero_psi(client) -> None:
    report = _real_report(client)
    report["missing"]["tenure"]["psi"] = 0.0  # a check that never fires
    chart = drift_view.ratio_chart(drift_view.check_rows(report))
    bars, rule = chart.layer
    assert (bars.data["plotted"] > bars.data["base"]).all()  # every check gets a visible bar
    assert bars.to_dict()["encoding"]["x"]["scale"]["domainMin"] == drift_view.BAR_BASE
    # The default rule color is black, invisible on Streamlit's dark theme (bug-hunt B4).
    assert rule.mark.color == drift_view.RULE_COLOR


def test_fetch_keeps_the_status_of_a_non_json_200(local_server) -> None:
    result = drift_view.fetch(local_server, "/html")
    assert result.status == 200 and result.body is None and result.error is None


def test_page_explains_a_non_json_health_response(monkeypatch) -> None:
    at = _run_page(monkeypatch, _fixed_fetch(None, INSUFFICIENT))
    errors = " ".join(e.value for e in at.error)
    assert "/health response is not JSON" in errors and "can't reach" not in errors.lower()


def test_drift_error_without_a_reference_problem_does_not_say_retrain(monkeypatch) -> None:
    at = _run_page(monkeypatch, _fixed_fetch(HEALTH_OK, None, drift_status=500))
    text = " ".join(w.value for w in at.warning)
    assert "HTTP 500" in text and "retrain" not in text
