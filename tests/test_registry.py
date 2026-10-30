import re
import signal
import subprocess
import sys

import pytest

from src import config, registry


def test_model_version_is_short_sha256_of_bytes(tmp_path) -> None:
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"hello")
    b.write_bytes(b"world")
    v1 = registry.model_version([a, b])
    assert re.fullmatch(r"[0-9a-f]{8}", v1)
    assert registry.model_version([a, b]) == v1
    b.write_bytes(b"world!")
    assert registry.model_version([a, b]) != v1


def _saved_parts(art):
    """Preprocessor, models, meta (without versions) and reference as training produces them."""
    meta = registry.load_meta(art)
    models = {name: registry.load_model(art, name, meta) for name in meta["versions"]}
    models["logreg"].estimator.coef_ = models["logreg"].estimator.coef_ * 1.5  # a "new" model
    base = {k: v for k, v in meta.items() if k not in {"versions", "model_version"}}
    return registry.load_preprocessor(art), models, base, registry.load_reference(art)


def _snapshot(art) -> dict:
    return {p.name: p.read_bytes() for p in art.iterdir() if p.is_file()}


def _copy(trained_artifacts, tmp_path):
    import shutil

    art = tmp_path / "art"
    shutil.copytree(trained_artifacts["artifact_dir"], art)
    return art


def test_save_artifacts_round_trip_records_versions(trained_artifacts, tmp_path) -> None:
    art = _copy(trained_artifacts, tmp_path)
    pre, models, meta, reference = _saved_parts(art)
    saved = registry.save_artifacts(art, pre, models, meta, reference)
    assert saved == registry.load_meta(art)
    for name in models:
        registry.verify_model(art, name, saved)  # does not raise
    assert registry.load_reference(art, saved["reference_version"]) == reference
    assert not [p for p in art.iterdir() if p.name.startswith(".staging")]


def test_crash_while_saving_leaves_previous_artifacts(trained_artifacts, tmp_path, monkeypatch):
    import joblib

    art = _copy(trained_artifacts, tmp_path)
    before = _snapshot(art)
    pre, models, meta, reference = _saved_parts(art)
    real_dump = joblib.dump

    def crash_on_hgb(obj, path, *args, **kwargs):
        if str(path).endswith("hgb.joblib"):
            raise KeyboardInterrupt("simulated crash")
        return real_dump(obj, path, *args, **kwargs)

    monkeypatch.setattr(registry.joblib, "dump", crash_on_hgb)
    with pytest.raises(KeyboardInterrupt):
        registry.save_artifacts(art, pre, models, meta, reference)
    assert _snapshot(art) == before
    assert not [p for p in art.iterdir() if p.name.startswith(".staging")]


def test_interrupted_swap_is_refused_at_load(trained_artifacts, tmp_path, monkeypatch) -> None:
    import os

    art = _copy(trained_artifacts, tmp_path)
    pre, models, meta, reference = _saved_parts(art)
    real_replace, calls = os.replace, []

    def crash_after_first(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise KeyboardInterrupt("simulated crash")
        return real_replace(src, dst)

    monkeypatch.setattr(registry.os, "replace", crash_after_first)
    with pytest.raises(KeyboardInterrupt):
        registry.save_artifacts(art, pre, models, meta, reference)
    old_meta = registry.load_meta(art)
    assert str(calls[0]).endswith(registry.PREPROCESSOR_FILE)  # the new preprocessor landed
    for name in old_meta["versions"]:
        with pytest.raises(registry.ArtifactMismatchError, match="do not match"):
            registry.verify_model(art, name, old_meta)


KILL_DURING_SWAP = """
import os, signal, sys
from pathlib import Path
from src import registry
from tests.test_registry import _saved_parts

art, kill_at = Path(sys.argv[1]), int(sys.argv[2])
parts = _saved_parts(art)
real_replace, calls = os.replace, []

def replace(src, dst):
    calls.append(dst)
    if len(calls) == kill_at:
        os.kill(os.getpid(), signal.SIGKILL)
    return real_replace(src, dst)

registry.os.replace = replace
registry.save_artifacts(art, *parts)
"""


@pytest.mark.slow
@pytest.mark.parametrize("kill_at", [1, 2, 6])
def test_process_killed_during_swap_is_refused_then_recovers(
    trained_artifacts, tmp_path, kill_at: int
) -> None:
    art = _copy(trained_artifacts, tmp_path)
    before = _snapshot(art)
    done = subprocess.run(
        [sys.executable, "-c", KILL_DURING_SWAP, str(art), str(kill_at)],
        cwd=config.ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == -signal.SIGKILL, done.stderr
    assert [p for p in art.iterdir() if p.name.startswith(".staging")]

    old_meta = registry.load_meta(art)
    if kill_at == 1:  # nothing had moved yet
        assert _snapshot(art) == before
    else:
        for name in old_meta["versions"]:
            with pytest.raises(registry.ArtifactMismatchError, match="do not match"):
                registry.verify_model(art, name, old_meta)

    saved = registry.save_artifacts(art, *_saved_parts(art))  # the next training run
    assert not [p for p in art.iterdir() if p.name.startswith(".staging")]
    for name in saved["versions"]:
        registry.verify_model(art, name, saved)  # does not raise


def test_write_text_atomic_replaces_the_whole_file(tmp_path) -> None:
    path = tmp_path / "metrics.json"
    path.write_text("old")
    registry.write_text_atomic(path, "new")
    assert path.read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["metrics.json"]


def test_interrupted_atomic_write_keeps_the_old_file(tmp_path, monkeypatch) -> None:
    path = tmp_path / "metrics.json"
    path.write_text("old")

    def crash(src, dst):
        raise KeyboardInterrupt("simulated crash")

    monkeypatch.setattr(registry.os, "replace", crash)
    with pytest.raises(KeyboardInterrupt):
        registry.write_text_atomic(path, "new")
    assert path.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["metrics.json"]


def test_reference_version_mismatch_raises(trained_artifacts, tmp_path) -> None:
    art = _copy(trained_artifacts, tmp_path)
    with pytest.raises(registry.ArtifactMismatchError, match="retrain"):
        registry.load_reference(art, "00000000")
