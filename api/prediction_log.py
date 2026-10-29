"""SQLite prediction log (TDD section 10). Stores features only, never identifiers."""

import json
import math
import os
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from api.schemas import PredictRequest
from src import config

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


def _parse_row(features_json: str, probability: Any) -> dict[str, Any] | None:
    """The row's features if they are a valid request and the score is in [0, 1], else None."""
    try:
        features = PredictRequest.model_validate(json.loads(features_json)).model_dump()
    except (ValueError, ValidationError):  # bad JSON, or JSON that is not a valid request
        return None
    if not isinstance(probability, float) or not math.isfinite(probability):
        return None
    return features if 0.0 <= probability <= 1.0 else None


class PredictionLog:
    """Append-only log; opens a fresh connection per write so it is thread-safe.

    A write that cannot finish (for example, the database stays locked for longer than
    config.LOG_TIMEOUT_S) raises, and is counted in `write_failures`; /health reports it.
    """

    RECENT_QUERY = (
        "SELECT features_json, probability FROM predictions"
        " WHERE model_version = ? ORDER BY id DESC LIMIT ?"
    )

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.write_failures = 0
        self._last_write_failed = False
        self._lock = threading.Lock()

    def recent(self, limit: int, model_version: str) -> tuple[list[tuple[dict, float]], int]:
        """Features and probability of the latest `limit` predictions by `model_version`.

        Also returns how many of those rows were skipped because they could not be read
        (invalid JSON, a value the API would reject, or a score outside [0, 1]).
        """
        if not self.db_path.exists():
            return [], 0
        conn = sqlite3.connect(self.db_path, timeout=config.LOG_TIMEOUT_S)
        try:
            rows = conn.execute(self.RECENT_QUERY, (model_version, limit)).fetchall()
        finally:
            conn.close()
        parsed = [
            (_parse_row(features, probability), probability) for features, probability in rows
        ]
        good = [(features, probability) for features, probability in parsed if features is not None]
        return good, len(rows) - len(good)

    def write(
        self,
        model_version: str,
        features: dict[str, Any],
        probability: float,
        prediction: bool,
        latency_ms: float,
    ) -> None:
        try:
            self._write(model_version, features, probability, prediction, latency_ms)
        except (sqlite3.Error, OSError):
            with self._lock:
                self.write_failures += 1
                self._last_write_failed = True
            raise
        with self._lock:
            self._last_write_failed = False

    def _write(
        self,
        model_version: str,
        features: dict[str, Any],
        probability: float,
        prediction: bool,
        latency_ms: float,
    ) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=config.LOG_TIMEOUT_S)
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

    def status(self) -> str:
        """ "failing" if the last write failed or the log cannot be written, else "ok".

        Checks file permissions only, so it never creates the log.
        """
        with self._lock:
            if self._last_write_failed:
                return "failing"
        if self.db_path.exists():
            writable = self.db_path.is_file() and os.access(self.db_path, os.W_OK)
            return "ok" if writable and os.access(self.db_path.parent, os.W_OK) else "failing"
        parent = self.db_path.parent
        while not parent.exists():
            parent = parent.parent
        return "ok" if parent.is_dir() and os.access(parent, os.W_OK) else "failing"
