import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from monitoring import simulate_drift as sim
from src import config, data
from tests.conftest import make_synthetic_df


def _rows(n: int, seed: int):
    return data.clean(make_synthetic_df(n=n, seed=seed)).drop(columns=[config.TARGET])


def test_shift_raises_charges_and_month_to_month_share() -> None:
    rows = _rows(400, seed=6)
    shifted = sim.shift(rows, seed=0)
    assert len(shifted) == len(rows) and shifted.index.equals(rows.index)
    assert shifted["MonthlyCharges"].mean() > rows["MonthlyCharges"].mean() * 1.2
    m2m = lambda df: (df["Contract"] == "Month-to-month").mean()  # noqa: E731
    assert m2m(shifted) > m2m(rows) + 0.2
    assert (shifted["MonthlyCharges"] >= 0).all()
    assert sim.shift(rows, seed=0).equals(shifted)  # deterministic
    np.testing.assert_array_equal(shifted["tenure"], rows["tenure"])  # untouched columns


@pytest.mark.slow
def test_run_moves_from_not_significant_to_significant(trained_artifacts, tmp_path, capsys) -> None:
    app = create_app(trained_artifacts["artifact_dir"], tmp_path / "p.db")
    baseline = _rows(config.DRIFT_MIN_SAMPLES, seed=2)
    with TestClient(app) as c:
        reports = sim.run(c, baseline, sim.shift(baseline, seed=0))
    assert [r["n_samples"] for r in reports] == [config.DRIFT_MIN_SAMPLES] * 2
    assert reports[0]["status"] == "stable"
    assert reports[1]["status"] == "significant"
    out = capsys.readouterr().out
    assert "baseline" in out and "shifted" in out and "significant" in out


def test_main_without_running_api_exits_with_clear_message(tmp_path, monkeypatch) -> None:
    import pytest

    csv = tmp_path / "telco_churn.csv"
    make_synthetic_df(n=300, seed=1).to_csv(csv, index=False)
    monkeypatch.setattr(config, "RAW_DATA_PATH", csv)
    with pytest.raises(SystemExit, match="no API at http://127.0.0.1:9"):
        sim.main(["--url", "http://127.0.0.1:9", "--n", "10"])


def test_main_without_dataset_exits_with_clear_message(tmp_path, monkeypatch) -> None:
    import pytest

    monkeypatch.setattr(config, "RAW_DATA_PATH", tmp_path / "missing.csv")
    with pytest.raises(SystemExit, match="missing.csv"):
        sim.main([])


def test_sample_baseline_is_seeded() -> None:
    rows = _rows(1000, seed=6)
    a, b, c = (sim.sample_baseline(rows, 300, seed=s) for s in (3, 3, 4))
    assert a.index.equals(b.index) and not a.index.equals(c.index) and len(a) == 300
    assert len(sim.sample_baseline(rows, 5000, seed=0)) == len(rows)


def test_main_accepts_seed(tmp_path, monkeypatch) -> None:
    import pytest

    csv = tmp_path / "telco_churn.csv"
    make_synthetic_df(n=300, seed=1).to_csv(csv, index=False)
    monkeypatch.setattr(config, "RAW_DATA_PATH", csv)
    with pytest.raises(SystemExit, match="no API"):
        sim.main(["--url", "http://127.0.0.1:9", "--seed", "7"])
