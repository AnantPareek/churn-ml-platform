"""Save and load training artifacts plus model_meta.json."""

import hashlib
import json
import os
import shutil
import tempfile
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


class ArtifactMismatchError(ValueError):
    """Artifact files on disk are not the ones model_meta.json was written for."""


def model_file(name: str) -> str:
    """Artifact filename for a model name."""
    return "mlp.pt" if name == "mlp" else f"{name}.joblib"


def model_version(paths: list[Path]) -> str:
    """First 8 hex chars of a SHA-256 over the files' bytes, in the given order."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:8]


def write_text_atomic(path: Path, text: str) -> None:
    """Write through a temporary file, so readers see the old file or the new one, never half."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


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
    reference: dict[str, Any],
) -> dict[str, Any]:
    """Write the preprocessor, models, reference stats and meta; return meta with versions.

    A model's version hashes the preprocessor bytes plus its own model file, and
    `reference_version` hashes the reference stats. Everything is written to a staging
    directory first, so a crash while writing leaves the previous artifacts untouched; the
    files are then moved into place with model_meta.json last. If that final move is
    interrupted, the versions no longer match and loading refuses the mixed set until the
    next save. A killed run cannot remove its staging directory, so each save clears old ones.
    """
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for stale in artifact_dir.glob(".staging-*"):
        shutil.rmtree(stale, ignore_errors=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=artifact_dir))
    try:
        pre_path = staging / PREPROCESSOR_FILE
        joblib.dump(preprocessor, pre_path)
        versions = {}
        for name, model in models.items():
            path = staging / model_file(name)
            if isinstance(model, TorchModel):
                save_mlp(model, path)
            else:
                joblib.dump(model.estimator, path)
            versions[name] = model_version([pre_path, path])
        (staging / REFERENCE_FILE).write_text(json.dumps(reference))
        meta = {
            **meta,
            "versions": versions,
            "model_version": versions[meta["model_name"]],
            "reference_version": model_version([staging / REFERENCE_FILE]),
        }
        (staging / META_FILE).write_text(json.dumps(meta, indent=2))
        files = [PREPROCESSOR_FILE, *(model_file(n) for n in models), REFERENCE_FILE, META_FILE]
        for name in files:
            os.replace(staging / name, artifact_dir / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return meta


def verify_model(artifact_dir: Path, name: str, meta: dict[str, Any]) -> None:
    """Raise ArtifactMismatchError unless the files hash to the version meta records."""
    artifact_dir = Path(artifact_dir)
    actual = model_version([artifact_dir / PREPROCESSOR_FILE, artifact_dir / model_file(name)])
    expected = meta["versions"][name]
    if actual != expected:
        raise ArtifactMismatchError(
            f"{PREPROCESSOR_FILE} and {model_file(name)} do not match {META_FILE} "
            f"(version {actual}, expected {expected}); retrain to rebuild the artifacts"
        )


def load_reference(artifact_dir: Path, expected_version: str | None = None) -> dict[str, Any]:
    """Load the drift reference stats, checking their hash when a version is given."""
    path = Path(artifact_dir) / REFERENCE_FILE
    if expected_version is not None and model_version([path]) != expected_version:
        raise ArtifactMismatchError(
            f"{REFERENCE_FILE} does not match {META_FILE}; retrain to rebuild the artifacts"
        )
    return json.loads(path.read_text())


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
