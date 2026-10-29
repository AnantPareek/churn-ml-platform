"""Static checks on the Docker/Makefile packaging (Docker itself is not needed)."""

import re

from src import config


def _read(name: str) -> str:
    return (config.ROOT / name).read_text()


def test_torch_pin_is_consistent() -> None:
    pins = {
        name: re.findall(r"torch==([\w.]+)", _read(name))
        for name in ("requirements.txt", "Dockerfile", "Makefile")
    }
    versions = {v for found in pins.values() for v in found}
    assert all(pins.values()) and len(versions) == 1, pins


def test_image_matches_project_python() -> None:
    base = re.search(r"^FROM python:(\d+\.\d+)", _read("Dockerfile"), re.M)
    assert base and base.group(1) == "3.11"


def test_dockerfile_copies_only_runtime_code_and_runs_as_non_root() -> None:
    dockerfile = _read("Dockerfile")
    copied = re.findall(r"^COPY (\S+)", dockerfile, re.M)
    assert copied == ["requirements.txt", "src/", "api/", "artifacts/"]
    assert re.search(r"^USER (?!root)\w+", dockerfile, re.M)
    assert "HEALTHCHECK" in dockerfile and "/health" in dockerfile
    assert "PIP_ROOT_USER_ACTION=ignore" in dockerfile


def test_dockerignore_keeps_data_and_logs_out_of_the_context() -> None:
    ignored = set(_read(".dockerignore").split())
    assert {"data/", "logs/", ".venv/", "*.db", ".git/"} <= ignored
    assert "artifacts/" not in ignored


def test_make_train_regenerates_the_readme_table() -> None:
    # Retraining changes the latency numbers, so `make train` must refresh the README table
    # or `make readme-check` and the README test fail after every retrain (bug-hunt R3).
    target = re.search(r"^train:\n((?:\t.*\n)+)", _read("Makefile"), re.M)
    assert target and "src.train" in target.group(1)
    assert "scripts.make_readme_table" in target.group(1)


def test_dashboard_hides_tracebacks_in_the_browser() -> None:
    import tomllib

    settings = tomllib.loads(_read(".streamlit/config.toml"))
    assert settings["client"]["showErrorDetails"] == "none"
    assert settings["server"]["address"] == "127.0.0.1"
    assert settings["browser"]["gatherUsageStats"] is False
