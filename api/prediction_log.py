"""SQLite prediction log (TDD section 10). Stores features only, never identifiers."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    model_version TEXT NOT NULL,
    features_json TEXT NOT NULL,
    probability REAL NOT NULL,
    prediction INTEGER NOT NULL,
    latency_ms REAL NOT NULL
)
"""
INDEX = "CREATE INDEX IF NOT EXISTS idx_predictions_version_id ON predictions (model_version, id)"


class PredictionLog:
    """Append-only log; opens a fresh connection per write so it is thread-safe."""

    RECENT_QUERY = (
        "SELECT features_json, probability FROM predictions"
        " WHERE model_version = ? ORDER BY id DESC LIMIT ?"
    )

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def recent(self, limit: int, model_version: str) -> list[tuple[dict[str, Any], float]]:
        """Features and probability of the latest `limit` predictions by `model_version`."""
        if not self.db_path.exists():
            return []
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(self.RECENT_QUERY, (model_version, limit)).fetchall()
        finally:
            conn.close()
        return [(json.loads(features), probability) for features, probability in rows]

    def write(
        self,
        model_version: str,
        features: dict[str, Any],
        probability: float,
        prediction: bool,
        latency_ms: float,
    ) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.execute(SCHEMA)
                conn.execute(INDEX)
                conn.execute(
                    "INSERT INTO predictions (ts, model_version, features_json, probability,"
                    " prediction, latency_ms) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        datetime.now(UTC).isoformat(),
                        model_version,
                        json.dumps(features),
                        probability,
                        int(prediction),
                        latency_ms,
                    ),
                )
        finally:
            conn.close()
