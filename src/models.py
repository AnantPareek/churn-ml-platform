"""Model definitions. Every model exposes predict_proba(X) -> (n,) probabilities of class 1."""

import copy

import numpy as np
import torch
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn

from src import config

SKLEARN_MODELS = ("dummy", "logreg", "hgb")


def make_sklearn_estimator(name: str, seed: int = config.SEED) -> ClassifierMixin:
    """Return an unfitted sklearn classifier by name."""
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    if name == "hgb":
        # Early stopping holds out part of the training data; "auto" would skip it below 10k rows.
        return HistGradientBoostingClassifier(early_stopping=True, random_state=seed)
    raise ValueError(f"Model name {name!r} is unknown; expected one of {SKLEARN_MODELS}")


class SklearnModel:
    """Wraps a fitted sklearn classifier."""

    def __init__(self, estimator: ClassifierMixin) -> None:
        self.estimator = estimator

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]


def fit_sklearn(name: str, X: np.ndarray, y: np.ndarray, seed: int = config.SEED) -> SklearnModel:
    """Fit a named sklearn model."""
    return SklearnModel(make_sklearn_estimator(name, seed).fit(X, y))


class MLP(nn.Module):
    """Linear-ReLU-Dropout blocks ending in a single logit."""

    def __init__(
        self,
        in_dim: int,
        hidden: tuple[int, ...] | list[int] = config.MLP_HIDDEN,
        dropout: float = config.MLP_DROPOUT,
    ) -> None:
        super().__init__()
        self.init_args = {"in_dim": in_dim, "hidden": list(hidden), "dropout": dropout}
        layers: list[nn.Module] = []
        prev = in_dim
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(dropout)]
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TorchModel:
    """Wraps a trained MLP for CPU inference."""

    def __init__(self, net: MLP) -> None:
        self.net = net.eval()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = self.net(torch.as_tensor(X, dtype=torch.float32))
        return torch.sigmoid(logits).numpy().astype(np.float64)


def _set_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    max_epochs: int = config.MLP_MAX_EPOCHS,
    patience: int = config.MLP_PATIENCE,
    seed: int = config.SEED,
) -> tuple[TorchModel, dict[str, list[float]]]:
    """Train the MLP with early stopping on validation PR-AUC; restore the best weights."""
    _set_seeds(seed)
    X = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.float32)
    n_pos = float(y.sum())
    pos_weight = torch.tensor((len(y) - n_pos) / max(n_pos, 1.0))

    net = MLP(in_dim=X.shape[1])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        net.parameters(), lr=config.MLP_LR, weight_decay=config.MLP_WEIGHT_DECAY
    )
    generator = torch.Generator().manual_seed(seed)

    history: dict[str, list[float]] = {"train_loss": [], "val_pr_auc": []}
    best_score, best_state, stale = -np.inf, copy.deepcopy(net.state_dict()), 0
    for _ in range(max_epochs):
        net.train()
        total = 0.0
        for idx in torch.randperm(len(X), generator=generator).split(config.MLP_BATCH_SIZE):
            optimizer.zero_grad()
            loss = loss_fn(net(X[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history["train_loss"].append(total / len(X))

        score = float(average_precision_score(y_val, TorchModel(net).predict_proba(X_val)))
        history["val_pr_auc"].append(score)
        if score > best_score:
            best_score, best_state, stale = score, copy.deepcopy(net.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break

    net.load_state_dict(best_state)
    return TorchModel(net), history
