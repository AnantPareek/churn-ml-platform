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
GROUP = {
    "n": 900,
    "n_positive": 220,
    "positive_rate": 0.2444,
    "flagged_rate": 0.35,
    "roc_auc": 0.85,
    "pr_auc": 0.62,
    "f1": 0.6,
    "precision": 0.55,
    "recall": 0.71,
    "ci95": {"pr_auc": [0.57, 0.68], "recall": [0.65, 0.77], "precision": [0.5, 0.6]},
}
METRICS["subgroups"] = {
    "SeniorCitizen": {
        name: {
            "0": GROUP,
            "1": {
                **GROUP,
                "n": 157,
                "recall": 0.83,
                "ci95": {**GROUP["ci95"], "recall": [0.75, 0.9]},
            },
        }
        for name in METRICS["models"]
    }
}
METRICS["subgroup_bootstrap"] = 1000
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
    card = tmp_path / "card.md"
    card.write_text(CARD)
    args = ["--metrics", str(metrics), "--readme", str(readme), "--model-card", str(card)]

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


CARD = (
    f"# Card\n\n{mrt.START_MARKER}\nold\n{mrt.END_MARKER}\n\n"
    f"{mrt.SUBGROUP_START}\nold\n{mrt.SUBGROUP_END}\n"
)


def test_subgroup_table_lists_serving_candidates_by_group() -> None:
    table = mrt.render_subgroup_table(METRICS)
    assert table.splitlines()[0].startswith("| Model | SeniorCitizen | Test rows | Churners |")
    assert (
        "| **logreg** (serving) | No (0) | 900 | 220 | 24.4% | 35.0% | 0.620 (0.570-0.680) |"
        in table
    )
    assert "| **logreg** (serving) | Yes (1) | 157 |" in table and "0.830 (0.750-0.900)" in table
    assert "dummy" not in table  # the floor model has no meaningful subgroup results


def test_main_updates_and_checks_the_model_card(tmp_path, capsys) -> None:
    metrics, readme, card = tmp_path / "metrics.json", tmp_path / "README.md", tmp_path / "card.md"
    metrics.write_text(json.dumps(METRICS))
    readme.write_text(README)
    card.write_text(CARD)
    args = ["--metrics", str(metrics), "--readme", str(readme), "--model-card", str(card)]
    mrt.main(args)
    text = card.read_text()
    assert mrt.render_table(METRICS) in text and mrt.render_subgroup_table(METRICS) in text
    mrt.main([*args, "--check"])
    card.write_text(text.replace("0.830", "0.999"))
    with pytest.raises(SystemExit):
        mrt.main([*args, "--check"])
    assert "card.md" in capsys.readouterr().err


def test_repo_model_card_matches_committed_metrics() -> None:
    card = (config.ROOT / "docs" / "MODEL_CARD.md").read_text()
    metrics = json.loads(config.METRICS_PATH.read_text())
    assert mrt.render_table(metrics) in card
    assert mrt.render_subgroup_table(metrics) in card
