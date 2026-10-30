import json

import numpy as np
import pytest

from src import config, data, evaluate, features, registry, train
from tests.conftest import TEST_LATENCY_CALLS, TEST_MLP_EPOCHS, make_synthetic_df

EXPECTED_FILES = [
    "preprocessor.joblib",
    "logreg.joblib",
    "hgb.joblib",
    "mlp.pt",
    "model_meta.json",
    "reference_stats.json",
]
SPLIT_METRICS = {"roc_auc", "pr_auc", "f1", "precision", "recall"}


def test_training_writes_all_artifacts(trained_artifacts) -> None:
    for name in EXPECTED_FILES:
        assert (trained_artifacts["artifact_dir"] / name).is_file(), name


def test_metrics_json_matches_schema(trained_artifacts) -> None:
    m = json.loads(trained_artifacts["metrics_path"].read_text())
    assert m == trained_artifacts["metrics"]
    assert m["seed"] == config.SEED
    n = len(trained_artifacts["raw"])
    assert m["n_train"] + m["n_val"] + m["n_test"] == n
    assert 0.0 < m["positive_rate"] < 1.0
    assert m["serving_model"] in config.SERVING_CANDIDATES
    assert 0.0 <= m["threshold"] <= 1.0
    assert set(m["models"]) == {"dummy", "logreg", "hgb", "mlp"}
    for entry in m["models"].values():
        assert set(entry["val"]) == SPLIT_METRICS and set(entry["test"]) == SPLIT_METRICS
        assert 0.0 <= entry["latency_ms"]["p50"] <= entry["latency_ms"]["p95"]
        assert all(0.0 <= v <= 1.0 for v in [*entry["val"].values(), *entry["test"].values()])


def test_serving_model_has_best_val_pr_auc(trained_artifacts) -> None:
    m = trained_artifacts["metrics"]
    best = max(config.SERVING_CANDIDATES, key=lambda k: m["models"][k]["val"]["pr_auc"])
    assert m["serving_model"] == best


def test_model_meta_contents(trained_artifacts) -> None:
    meta = registry.load_meta(trained_artifacts["artifact_dir"])
    m = trained_artifacts["metrics"]
    assert meta["model_name"] == m["serving_model"]
    assert meta["threshold"] == m["threshold"]
    assert meta["model_version"] == meta["versions"][meta["model_name"]]
    assert meta["seed"] == config.SEED
    assert meta["mlp_args"]["in_dim"] == len(meta["feature_names"])
    assert {"python", "numpy", "pandas", "sklearn", "torch"} <= set(meta["library_versions"])
    assert "trained_at" in meta
    art = trained_artifacts["artifact_dir"]
    assert meta["reference_version"] == registry.model_version([art / registry.REFERENCE_FILE])
    for name in config.SERVING_CANDIDATES:
        registry.verify_model(art, name, meta)


def test_threshold_comes_from_validation_not_test(trained_artifacts) -> None:
    artifact_dir = trained_artifacts["artifact_dir"]
    meta = registry.load_meta(artifact_dir)
    pre = registry.load_preprocessor(artifact_dir)
    model = registry.load_model(artifact_dir, meta["model_name"], meta)
    _, (X_val, y_val), _ = data.split(data.clean(trained_artifacts["raw"]))
    p_val = model.predict_proba(pre.transform(X_val))
    expected = evaluate.select_threshold(y_val.to_numpy(), p_val)
    assert meta["threshold"] == pytest.approx(expected)


def test_preprocessor_is_fitted_on_the_training_split_only(trained_artifacts) -> None:
    def numeric_means(pre) -> np.ndarray:
        return pre.named_transformers_["num"].named_steps["scaler"].mean_

    df = data.clean(trained_artifacts["raw"])
    (X_tr, _), _, _ = data.split(df)
    saved = numeric_means(registry.load_preprocessor(trained_artifacts["artifact_dir"]))
    assert saved == pytest.approx(numeric_means(features.build_preprocessor().fit(X_tr)))
    all_rows = df.drop(columns=[config.TARGET])
    assert saved != pytest.approx(numeric_means(features.build_preprocessor().fit(all_rows)))


def test_metrics_file_is_written_atomically(tmp_path, monkeypatch) -> None:
    written = []
    monkeypatch.setattr(
        train.registry, "write_text_atomic", lambda path, text: written.append((path, text))
    )
    metrics_path = tmp_path / "reports" / "metrics.json"
    train.run_training(
        make_synthetic_df(n=300, seed=2),
        artifact_dir=tmp_path / "artifacts",
        metrics_path=metrics_path,
        mlp_max_epochs=1,
        latency_calls=2,
    )
    assert [path for path, _ in written] == [metrics_path]
    assert not metrics_path.exists()


def test_loaded_models_reproduce_val_metrics(trained_artifacts) -> None:
    artifact_dir = trained_artifacts["artifact_dir"]
    meta = registry.load_meta(artifact_dir)
    pre = registry.load_preprocessor(artifact_dir)
    _, (X_val, y_val), _ = data.split(data.clean(trained_artifacts["raw"]))
    for name in config.SERVING_CANDIDATES:
        p = registry.load_model(artifact_dir, name, meta).predict_proba(pre.transform(X_val))
        got = evaluate.compute_metrics(y_val.to_numpy(), p, meta["thresholds"][name])
        want = trained_artifacts["metrics"]["models"][name]["val"]
        assert got == pytest.approx(want, abs=1e-6)


def test_choose_serving_model() -> None:
    scores = {"logreg": 0.6, "hgb": 0.7, "mlp": 0.65}
    assert train.choose_serving_model(scores) == "hgb"
    assert train.choose_serving_model(scores, override="mlp") == "mlp"
    with pytest.raises(ValueError, match="CHURN_MODEL"):
        train.choose_serving_model(scores, override="dummy")


def test_main_without_dataset_exits_with_clear_message(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(config, "RAW_DATA_PATH", tmp_path / "telco_churn.csv")
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 1
    assert "telco_churn.csv" in capsys.readouterr().err


def test_run_training_honours_model_override(trained_artifacts, tmp_path, monkeypatch) -> None:
    natural = trained_artifacts["metrics"]["serving_model"]
    override = next(n for n in config.SERVING_CANDIDATES if n != natural)
    monkeypatch.setenv(config.MODEL_ENV_VAR, override)
    metrics = train.run_training(
        trained_artifacts["raw"],
        artifact_dir=tmp_path / "artifacts",
        metrics_path=tmp_path / "metrics.json",
        mlp_max_epochs=TEST_MLP_EPOCHS,
        latency_calls=TEST_LATENCY_CALLS,
    )
    meta = registry.load_meta(tmp_path / "artifacts")
    assert metrics["serving_model"] == meta["model_name"] == override
    assert meta["threshold"] == meta["thresholds"][override]
    assert meta["model_version"] == meta["versions"][override]


def test_reference_stats_come_from_train_and_val(trained_artifacts) -> None:
    art = trained_artifacts["artifact_dir"]
    ref = registry.load_reference(art)
    meta = registry.load_meta(art)
    (X_tr, _), (X_val, _), (X_te, _) = data.split(data.clean(trained_artifacts["raw"]))
    assert ref["n_train"] == len(X_tr)
    for col in config.NUMERIC_FEATURES:
        assert set(ref["numeric"][col]["sample"]) <= set(X_tr[col].dropna().tolist())
    pre = registry.load_preprocessor(art)
    for name in config.SERVING_CANDIDATES:
        p_val = registry.load_model(art, name, meta).predict_proba(pre.transform(X_val))
        p_test = registry.load_model(art, name, meta).predict_proba(pre.transform(X_te))
        sample = ref["probability"][name]["sample"]
        assert set(np.round(sample, 10)) <= set(np.round(p_val, 10))
        assert not set(np.round(sample, 10)) <= set(np.round(p_test, 10))


def _bad_csv(kind: str, path) -> None:
    from tests.conftest import make_synthetic_df

    df = make_synthetic_df(n=300, seed=3)
    if kind == "empty":
        path.write_bytes(b"")
    elif kind == "latin1":
        df.loc[0, "Partner"] = "Jé"
        df.to_csv(path, index=False, encoding="latin-1")
    elif kind == "text_in_tenure":
        df.astype({"tenure": object}).assign(tenure="ten").to_csv(path, index=False)
    elif kind == "one_class":
        df.assign(Churn="No").to_csv(path, index=False)
    elif kind == "one_row":
        df.head(1).to_csv(path, index=False)
    elif kind == "header_only":
        df.head(0).to_csv(path, index=False)


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("empty", "empty"),
        ("latin1", "UTF-8"),
        ("text_in_tenure", "tenure"),
        ("one_class", "churned and not-churned"),
        ("one_row", "at least"),
        ("header_only", "at least"),
    ],
)
def test_main_bad_dataset_exits_with_clear_message(
    tmp_path, monkeypatch, capsys, kind, message
) -> None:
    path = tmp_path / "telco_churn.csv"
    _bad_csv(kind, path)
    monkeypatch.setattr(config, "RAW_DATA_PATH", path)
    monkeypatch.setattr(config, "ARTIFACT_DIR", tmp_path / "artifacts")
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err and "Traceback" not in err
    assert not (tmp_path / "artifacts").exists()


def test_metrics_include_senior_citizen_subgroups(trained_artifacts) -> None:
    art, m = trained_artifacts["artifact_dir"], trained_artifacts["metrics"]
    groups = m["subgroups"]["SeniorCitizen"]
    assert set(groups) == set(config.SERVING_CANDIDATES)
    meta = registry.load_meta(art)
    pre = registry.load_preprocessor(art)
    _, _, (X_te, y_te) = data.split(data.clean(trained_artifacts["raw"]))
    for name in config.SERVING_CANDIDATES:
        by_group = groups[name]
        assert set(by_group) == {"0", "1"}
        assert sum(e["n"] for e in by_group.values()) == m["n_test"]
        p = registry.load_model(art, name, meta).predict_proba(pre.transform(X_te))
        seniors = (X_te["SeniorCitizen"] == 1).to_numpy()
        want = evaluate.compute_metrics(
            y_te.to_numpy()[seniors], p[seniors], meta["thresholds"][name]
        )
        assert by_group["1"]["recall"] == pytest.approx(want["recall"], abs=1e-6)
        diff = m["subgroup_differences"]["SeniorCitizen"][name]
        assert diff["groups"] == ["0", "1"]
        want = by_group["1"]["roc_auc"] - by_group["0"]["roc_auc"]
        assert diff["roc_auc"]["difference"] == pytest.approx(want)
