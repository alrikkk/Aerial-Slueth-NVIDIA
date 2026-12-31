# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Tests for CLI --config loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("sionna")

from sionna_link_lab.cli import main


def test_cli_config_runs_from_exported_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "sweep.json"
    cfg.write_text(
        json.dumps(
            {
                "request": {
                    "modulation": "qpsk",
                    "coding": "uncoded",
                    "channel": "awgn",
                    "ebno_db_start": 0.0,
                    "ebno_db_stop": 2.0,
                    "ebno_db_step": 2.0,
                    "bit_count": 10000,
                    "seed": 42,
                }
            }
        ),
        encoding="utf-8",
    )
    rc = main(["--config", str(cfg), "--no-save", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["request"]["modulation"] == "qpsk"
    assert len(out["points"]) == 2
