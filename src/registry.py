"""Save and load training artifacts plus model_meta.json."""

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import torch
from sklearn.compose import ColumnTransformer

from src.models import MLP, SklearnModel, TorchModel

PREPROCESSOR_FILE = "preprocessor.joblib"
META_FILE = "model_meta.json"
REFERENCE_FILE = "reference_stats.json"
Model = SklearnModel | TorchModel


def model_file(name: str) -> str:
    """Artifact filename for a model name."""
    return "mlp.pt" if name == "mlp" else f"{name}.joblib"


def model_version(paths: list[Path]) -> str:
    """First 8 hex chars of a SHA-256 over the files' bytes, in the given order."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:8]


def save_mlp(model: TorchModel, path: Path) -> None:
    torch.save(model.net.state_dict(), path)


def load_mlp(path: Path, init_args: dict[str, Any]) -> TorchModel:
    net = MLP(**init_args)
    net.load_state_dict(torch.load(path, weights_only=True))
    return TorchModel(net)


def save_artifacts(
    artifact_dir: Path,
    preprocessor: ColumnTransformer,
    models: dict[str, Model],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Write the preprocessor, models and meta; return meta with per-model versions added.

    A model's version hashes the preprocessor bytes plus its own model file.
    """
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    pre_path = artifact_dir / PREPROCESSOR_FILE
    joblib.dump(preprocessor, pre_path)

    versions = {}
    for name, model in models.items():
        path = artifact_dir / model_file(name)
        if isinstance(model, TorchModel):
            save_mlp(model, path)
        else:
            joblib.dump(model.estimator, path)
        versions[name] = model_version([pre_path, path])

    meta = {**meta, "versions": versions, "model_version": versions[meta["model_name"]]}
    (artifact_dir / META_FILE).write_text(json.dumps(meta, indent=2))
    return meta


def save_reference(artifact_dir: Path, reference: dict[str, Any]) -> None:
    """Write the drift reference stats (not part of any model version hash)."""
    (Path(artifact_dir) / REFERENCE_FILE).write_text(json.dumps(reference))


def load_reference(artifact_dir: Path) -> dict[str, Any]:
    return json.loads((Path(artifact_dir) / REFERENCE_FILE).read_text())


def load_meta(artifact_dir: Path) -> dict[str, Any]:
    return json.loads((Path(artifact_dir) / META_FILE).read_text())


def load_preprocessor(artifact_dir: Path) -> ColumnTransformer:
    return joblib.load(Path(artifact_dir) / PREPROCESSOR_FILE)


def load_model(artifact_dir: Path, name: str, meta: dict[str, Any]) -> Model:
    """Load a saved model by name; the MLP is rebuilt from `meta["mlp_args"]`."""
    path = Path(artifact_dir) / model_file(name)
    if name == "mlp":
        return load_mlp(path, meta["mlp_args"])
    return SklearnModel(joblib.load(path))
