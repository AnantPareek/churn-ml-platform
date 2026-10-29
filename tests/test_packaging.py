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
    assert re.search(r"^COPY requirements\.txt constraints\.txt \./$", dockerfile, re.M)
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


def _pins(name: str) -> dict[str, str]:
    pins = {}
    for line in _read(name).splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)==([\w.+]+)", line.strip())
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


def test_constraints_pin_every_requirement_at_the_same_version() -> None:
    locked = _pins("constraints.txt")
    for name in ("requirements.txt", "requirements-dev.txt"):
        for package, version in _pins(name).items():
            assert locked.get(package) == version, (name, package, version, locked.get(package))


def test_install_and_image_use_the_constraints() -> None:
    assert _read("Makefile").count("-c constraints.txt") == 2
    assert "-r requirements.txt -c constraints.txt" in _read("Dockerfile")


def test_docker_run_checks_the_host_port_first() -> None:
    # Colima starts the container even when the host port is taken (bug-hunt R4).
    target = re.search(r"^docker-run:\n((?:\t.*\n)+)", _read("Makefile"), re.M)
    assert target
    body = target.group(1)
    assert body.index("lsof") < body.index("docker run")
    assert "127.0.0.1:$(PORT):8000" in body


def test_ci_runs_lint_readme_check_and_tests_without_the_dataset() -> None:
    ci = _read(".github/workflows/ci.yml")
    steps = [line.split("run:", 1)[1].strip() for line in ci.splitlines() if "run:" in line]
    for command in ("make install", "make lint", "make readme-check", "make test"):
        assert command in steps, command
    assert steps.index("make install") < steps.index("make lint") < steps.index("make test")
    assert "telco_churn" not in ci and "secrets." not in ci  # no dataset, no credentials
    assert re.search(r"^permissions:\n  contents: read$", ci, re.M)
    # Third-party actions are pinned to a full commit SHA, not a movable tag.
    uses = re.findall(r"uses: (\S+)", ci)
    assert uses and all(re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40}", u) for u in uses), uses
