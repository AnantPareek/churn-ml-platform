import json

import pytest

from scripts import make_readme_table as mrt
from src import config

SPLIT = {
    "roc_auc": 0.85714,
    "pr_auc": 0.65528,
    "f1": 0.62815,
    "precision": 0.53671,
    "recall": 0.75714,
}
METRICS = {
    "seed": 42,
    "n_train": 4929,
    "n_val": 1057,
    "n_test": 1057,
    "positive_rate": 0.26537,
    "serving_model": "logreg",
    "threshold": 0.56012,
    "models": {
        "dummy": {
            "val": {**SPLIT, "pr_auc": 0.26585},
            "test": {**SPLIT, "roc_auc": 0.5, "pr_auc": 0.2649},
            "threshold": 0.26537,
            "latency_ms": {"p50": 2.0396, "p95": 2.2075},
        },
        "logreg": {
            "val": {**SPLIT, "pr_auc": 0.64268},
            "test": SPLIT,
            "threshold": 0.56012,
            "latency_ms": {"p50": 2.1142, "p95": 2.3477},
        },
    },
}
README = f"# Title\n\nintro\n\n{mrt.START_MARKER}\nold table\n{mrt.END_MARKER}\n\nafter\n"


def test_render_table_formats_values_from_metrics() -> None:
    table = mrt.render_table(METRICS)
    lines = table.splitlines()
    header = "| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 | Test precision"
    assert lines[0].startswith(header)
    assert "| dummy | 0.266 | 0.265 | 0.500 | 0.628 | 0.537 | 0.757 | 0.265 | 2.0 | 2.2 |" in lines
    serving_row = "| **logreg** (serving) | 0.643 | 0.655 | 0.857 | 0.628 | 0.537 | 0.757 | 0.560 "
    assert serving_row + "| 2.1 | 2.3 |" in lines
    assert "4929 / 1057 / 1057" in table and "26.5%" in table and "seed 42" in table


def test_render_keeps_model_order() -> None:
    table = mrt.render_table(METRICS)
    assert table.index("| dummy |") < table.index("logreg")


def test_replace_between_markers_is_idempotent() -> None:
    table = mrt.render_table(METRICS)
    once = mrt.replace_table(README, table)
    assert "old table" not in once and table in once
    assert once.startswith("# Title") and once.endswith("after\n")
    assert mrt.replace_table(once, table) == once


def test_missing_markers_raise() -> None:
    with pytest.raises(ValueError, match="marker"):
        mrt.replace_table("# no markers\n", "table")


def test_main_writes_then_check_passes(tmp_path, capsys) -> None:
    metrics, readme = tmp_path / "metrics.json", tmp_path / "README.md"
    metrics.write_text(json.dumps(METRICS))
    readme.write_text(README)
    args = ["--metrics", str(metrics), "--readme", str(readme)]

    with pytest.raises(SystemExit) as stale:
        mrt.main([*args, "--check"])
    assert stale.value.code == 1
    assert "out of date" in capsys.readouterr().err

    mrt.main(args)
    assert mrt.render_table(METRICS) in readme.read_text()
    mrt.main([*args, "--check"])  # no SystemExit


def test_repo_readme_table_matches_committed_metrics() -> None:
    """README numbers must come from reports/metrics.json (MVP rule)."""
    readme = (config.ROOT / "README.md").read_text()
    metrics = json.loads(config.METRICS_PATH.read_text())
    assert mrt.render_table(metrics) in readme
