import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from src import data, features, models, registry
from src.evaluate import compute_metrics
from tests.conftest import make_synthetic_df


@pytest.fixture(scope="module")
def arrays():
    (X_tr, y_tr), (X_va, y_va), _ = data.split(data.clean(make_synthetic_df()))
    pre = features.build_preprocessor().fit(X_tr)
    return pre.transform(X_tr), y_tr.to_numpy(), pre.transform(X_va), y_va.to_numpy()


def _check_proba(p: np.ndarray, n: int) -> None:
    assert p.shape == (n,)
    assert np.all((p >= 0) & (p <= 1))


@pytest.mark.parametrize("name", models.SKLEARN_MODELS)
def test_sklearn_models_return_probabilities(arrays, name: str) -> None:
    X_tr, y_tr, X_va, _ = arrays
    model = models.fit_sklearn(name, X_tr, y_tr)
    _check_proba(model.predict_proba(X_va), len(X_va))


def test_unknown_model_name_raises() -> None:
    with pytest.raises(ValueError, match="unknown"):
        models.make_sklearn_estimator("unknown")


def test_mlp_architecture_matches_spec() -> None:
    net = models.MLP(in_dim=10)
    layers = [type(m).__name__ for m in net.net]
    assert layers == ["Linear", "ReLU", "Dropout", "Linear", "ReLU", "Dropout", "Linear"]
    assert [m.out_features for m in net.net if isinstance(m, torch.nn.Linear)] == [64, 32, 1]
    assert net.init_args == {"in_dim": 10, "hidden": [64, 32], "dropout": 0.3}


def test_mlp_returns_probabilities(arrays) -> None:
    X_tr, y_tr, X_va, y_va = arrays
    model, _ = models.train_mlp(X_tr, y_tr, X_va, y_va, max_epochs=3)
    _check_proba(model.predict_proba(X_va), len(X_va))
    assert not model.net.training


def test_mlp_loss_decreases_on_tiny_batch(arrays) -> None:
    X_tr, y_tr, _, _ = arrays
    X, y = X_tr[:32], y_tr[:32]
    _, history = models.train_mlp(X, y, X, y, max_epochs=40, patience=40)
    assert len(history["train_loss"]) == 40
    assert history["train_loss"][-1] < history["train_loss"][0]


def test_mlp_early_stopping_restores_best_weights(arrays) -> None:
    X_tr, y_tr, X_va, y_va = arrays
    model, history = models.train_mlp(X_tr, y_tr, X_va, y_va, max_epochs=60, patience=3)
    assert len(history["val_pr_auc"]) < 60  # stopped early
    restored = compute_metrics(y_va, model.predict_proba(X_va), 0.5)["pr_auc"]
    assert restored == pytest.approx(max(history["val_pr_auc"]), abs=1e-6)


@pytest.mark.parametrize("name", [*models.SKLEARN_MODELS, "mlp"])
def test_same_seed_gives_same_predictions(arrays, name: str) -> None:
    X_tr, y_tr, X_va, y_va = arrays

    def fit():
        if name == "mlp":
            return models.train_mlp(X_tr, y_tr, X_va, y_va, max_epochs=5)[0]
        return models.fit_sklearn(name, X_tr, y_tr)

    np.testing.assert_allclose(fit().predict_proba(X_va), fit().predict_proba(X_va), atol=1e-4)


def test_mlp_state_dict_round_trips(arrays, tmp_path) -> None:
    X_tr, y_tr, X_va, y_va = arrays
    model, _ = models.train_mlp(X_tr, y_tr, X_va, y_va, max_epochs=3)
    registry.save_mlp(model, tmp_path / "mlp.pt")
    loaded = registry.load_mlp(tmp_path / "mlp.pt", model.net.init_args)
    np.testing.assert_allclose(loaded.predict_proba(X_va), model.predict_proba(X_va), atol=1e-6)


def test_hgb_uses_early_stopping() -> None:
    # Default "auto" only enables early stopping above 10k rows; Telco has ~7k.
    est = models.make_sklearn_estimator("hgb")
    assert est.early_stopping is True
    assert est.random_state == 42


def _separable(seed: int = 0):
    """Churners are exactly the rows with a positive first column."""
    X = np.random.default_rng(seed).normal(size=(400, 4))
    y = (X[:, 0] > 0).astype(int)
    return X[:300], y[:300], X[300:], y[300:]


@pytest.mark.parametrize("name", ["logreg", "hgb"])
def test_sklearn_scores_rise_with_churn(name: str) -> None:
    X_tr, y_tr, X_te, y_te = _separable()
    assert roc_auc_score(y_te, models.fit_sklearn(name, X_tr, y_tr).predict_proba(X_te)) > 0.9


def test_mlp_scores_rise_with_churn() -> None:
    X_tr, y_tr, X_te, y_te = _separable()
    model, _ = models.train_mlp(X_tr, y_tr, X_te, y_te, max_epochs=30)
    assert roc_auc_score(y_te, model.predict_proba(X_te)) > 0.9
