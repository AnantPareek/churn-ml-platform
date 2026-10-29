import pytest

from monitoring import simulate_drift as sim
from scripts import check_drift
from src import config, data, registry
from tests.conftest import make_synthetic_df


def _rows(n: int, seed: int):
    return data.clean(make_synthetic_df(n=n, seed=seed)).drop(columns=[config.TARGET])


def _model_parts(art):
    meta = registry.load_meta(art)
    name = meta["model_name"]
    return (
        registry.load_reference(art),
        registry.load_preprocessor(art),
        registry.load_model(art, name, meta),
        name,
    )


class _NullClient:
    """Stands in for the API client; check_seeds only needs a context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_run(baseline_status: str, shifted_status: str):
    def run(client, baseline, shifted):
        assert len(baseline) == len(shifted) == 500
        return [{"status": baseline_status}, {"status": shifted_status}]

    return run


@pytest.mark.parametrize(
    ("baseline", "shifted", "ok"),
    [
        ("stable", "significant", True),
        ("stable", "stable", False),  # shift not detected
        ("moderate", "significant", False),  # false alarm on clean traffic
    ],
)
def test_check_seeds_requires_stable_then_significant(monkeypatch, baseline, shifted, ok) -> None:
    monkeypatch.setattr(sim, "run", _fake_run(baseline, shifted))
    clients = []
    results = check_drift.check_seeds(
        lambda seed: clients.append(seed) or _NullClient(), _rows(2000, seed=8), [3, 4], n=500
    )
    assert clients == [3, 4]  # one fresh API (and log) per seed
    assert [r["seed"] for r in results] == [3, 4]
    assert all(r["ok"] is ok and r["baseline"] == baseline for r in results)


def test_sensitivity_grid_has_a_clean_row_and_named_shifts(trained_artifacts) -> None:
    rows = check_drift.sensitivity(
        *_model_parts(trained_artifacts["artifact_dir"]), _rows(2000, seed=8), n=600, seeds=[0, 1]
    )
    names = [r["shift"] for r in rows]
    assert names[0] == "none" and "MonthlyCharges x1.10" in names and "tenure -20%" in names
    assert rows[0]["statuses"] == ["stable", "stable"]
    assert all(len(r["statuses"]) == 2 and r["top"] for r in rows)


def test_false_alarm_rate_counts_flagged_clean_windows(trained_artifacts) -> None:
    result = check_drift.false_alarm_rate(
        *_model_parts(trained_artifacts["artifact_dir"]), _rows(2000, seed=8), n=500, windows=20
    )
    assert result["windows"] == 20
    assert 0.0 <= result["significant"] <= result["flagged"] <= 1.0


def _synthetic_project(trained_artifacts, tmp_path, monkeypatch) -> None:
    csv = tmp_path / "telco_churn.csv"
    make_synthetic_df(n=4000, seed=12).to_csv(csv, index=False)
    monkeypatch.setattr(config, "RAW_DATA_PATH", csv)
    monkeypatch.setattr(config, "ARTIFACT_DIR", trained_artifacts["artifact_dir"])


@pytest.mark.slow
def test_main_runs_end_to_end_on_synthetic_data(
    trained_artifacts, tmp_path, monkeypatch, capsys
) -> None:
    _synthetic_project(trained_artifacts, tmp_path, monkeypatch)
    code = check_drift.main(["--seeds", "1", "--n", "500", "--windows", "20"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "seed 0:" in out and "Sensitivity" in out and "False alarms" in out
    assert "All checks passed." in out


def test_main_fails_when_false_alarms_exceed_the_limit(
    trained_artifacts, tmp_path, monkeypatch, capsys
) -> None:
    _synthetic_project(trained_artifacts, tmp_path, monkeypatch)
    ok = [{"seed": 0, "baseline": "stable", "shifted": "significant", "ok": True}]
    monkeypatch.setattr(check_drift, "check_seeds", lambda *a, **k: ok)
    monkeypatch.setattr(check_drift, "sensitivity", lambda *a, **k: [])
    noisy = {"windows": 20, "flagged": 0.5, "significant": 0.1}
    monkeypatch.setattr(check_drift, "false_alarm_rate", lambda *a, **k: noisy)
    assert check_drift.main(["--seeds", "1", "--n", "500"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_main_without_dataset_returns_1(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(config, "RAW_DATA_PATH", tmp_path / "missing.csv")
    assert check_drift.main([]) == 1
    assert "missing.csv" in capsys.readouterr().err
