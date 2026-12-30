# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""SQLite persistence for reproducible simulation runs."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path

from sionna_link_lab.models import SimulationRun, SimulationSummary

DEFAULT_DB_PATH = Path("data/link_lab.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS simulation_runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    label TEXT,
    modulation TEXT NOT NULL,
    coding TEXT NOT NULL,
    channel TEXT NOT NULL,
    ebno_db_start REAL NOT NULL,
    ebno_db_stop REAL NOT NULL,
    ebno_db_step REAL NOT NULL,
    bit_count INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    runtime_seconds REAL NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_simulation_runs_created_at
    ON simulation_runs (created_at DESC);
"""


class RunStore:
    """Lightweight local SQLite store for simulation runs."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        if not self._initialized:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            conn.executescript(_SCHEMA)
            self._initialized = True
            return conn
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, run: SimulationRun) -> SimulationRun:
        payload = run.model_dump(mode="json")
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO simulation_runs (
                        id, created_at, label, modulation, coding, channel,
                        ebno_db_start, ebno_db_stop, ebno_db_step, bit_count,
                        seed, runtime_seconds, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run.id,
                        run.created_at.isoformat(),
                        run.label,
                        run.request.modulation,
                        run.coding,
                        run.channel,
                        run.request.ebno_db_start,
                        run.request.ebno_db_stop,
                        run.request.ebno_db_step,
                        run.request.bit_count,
                        run.request.seed,
                        run.runtime_seconds,
                        json.dumps(payload),
                    ),
                )
        return run

    def get(self, run_id: str) -> SimulationRun | None:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT payload_json FROM simulation_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return SimulationRun.model_validate_json(row["payload_json"])

    def list(self, limit: int = 50) -> list[SimulationSummary]:
        clamped = max(1, min(limit, 200))
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, label, modulation, coding, channel,
                       ebno_db_start, ebno_db_stop, ebno_db_step, bit_count,
                       seed, runtime_seconds
                FROM simulation_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (clamped,),
            ).fetchall()
        return [SimulationSummary.model_validate(dict(row)) for row in rows]

    def delete(self, run_id: str) -> bool:
        with contextlib.closing(self._connect()) as conn:
            with conn:
                cur = conn.execute("DELETE FROM simulation_runs WHERE id = ?", (run_id,))
        return cur.rowcount > 0
