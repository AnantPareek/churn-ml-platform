from fastapi.testclient import TestClient

from api.main import create_app
from monitoring import simulate_drift as sim
from scripts import check_drift
from src import config, data, registry
from tests.conftest import make_synthetic_df


def _rows(n: int, seed: int):
    return data.clean(make_synthetic_df(n=n, seed=seed)).drop(columns=[config.TARGET])


def _client_factory(art, tmp_path):
    def make(seed: int) -> TestClient:
        return TestClient(create_app(art, tmp_path / f"seed{seed}.db"))

    return make


def test_check_seeds_passes_on_clean_and_shifted(trained_artifacts, tmp_path) -> None:
    make = _client_factory(trained_artifacts["artifact_dir"], tmp_path)
    results = check_drift.check_seeds(make, _rows(2000, seed=8), seeds=[0, 1], n=600)
    assert [r["seed"] for r in results] == [0, 1]
    assert all(r["baseline"] == "stable" and r["shifted"] == "significant" for r in results)
    assert all(r["ok"] for r in results)


def test_check_seeds_fails_when_shift_is_not_detected(
    trained_artifacts, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(sim, "shift", lambda rows, seed: rows)  # "shifted" traffic is clean
    make = _client_factory(trained_artifacts["artifact_dir"], tmp_path)
    results = check_drift.check_seeds(make, _rows(2000, seed=8), seeds=[0], n=600)
    assert results[0]["shifted"] == "stable" and not results[0]["ok"]


def test_sensitivity_grid_has_a_clean_row_and_named_shifts(trained_artifacts) -> None:
    art = trained_artifacts["artifact_dir"]
    meta = registry.load_meta(art)
    rows = check_drift.sensitivity(
        registry.load_reference(art),
        registry.load_preprocessor(art),
        registry.load_model(art, meta["model_name"], meta),
        meta["model_name"],
        _rows(2000, seed=8),
        n=600,
        seeds=[0, 1],
    )
    names = [r["shift"] for r in rows]
    assert names[0] == "none" and "MonthlyCharges x1.10" in names and "tenure -20%" in names
    assert rows[0]["statuses"] == ["stable", "stable"]
    assert all(len(r["statuses"]) == 2 and r["top"] for r in rows)
