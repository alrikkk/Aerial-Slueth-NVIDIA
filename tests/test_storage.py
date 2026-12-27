"""Tests for SQLite run storage."""

from datetime import datetime, timezone
from pathlib import Path

from sionna_link_lab.models import SimulationRequest, SimulationRun, SweepPoint
from sionna_link_lab.storage import RunStore


def _sample_run(run_id: str = "run-1", label: str = "baseline") -> SimulationRun:
    req = SimulationRequest(
        modulation="qpsk",
        ebno_db_start=0.0,
        ebno_db_stop=2.0,
        ebno_db_step=2.0,
        bit_count=10_000,
        seed=42,
        label=label,
    )
    return SimulationRun(
        id=run_id,
        created_at=datetime.now(timezone.utc),
        label=label,
        request=req,
        points=[
            SweepPoint(
                ebno_db=0.0,
                bit_count=10_000,
                error_count=786,
                observed_ber=0.0786,
                theoretical_ber=0.07865,
                theoretical_sigma=0.00269,
            )
        ],
        package_versions={"python": "3.12.16"},
        runtime_seconds=0.12,
    )


def test_save_get_and_list_runs(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "test.db")
    saved = store.save(_sample_run("run-1", "first"))
    store.save(_sample_run("run-2", "second"))

    loaded = store.get("run-1")
    assert loaded is not None
    assert loaded.id == saved.id
    assert loaded.request.seed == 42
    assert loaded.points[0].error_count == 786

    summaries = store.list(limit=10)
    assert len(summaries) == 2
    assert {s.id for s in summaries} == {"run-1", "run-2"}
    assert store.get("does-not-exist") is None


def test_store_does_not_create_db_on_init(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "lazy.db"
    store = RunStore(db_file)
    assert not db_file.exists()
    assert store.list() == []
    assert db_file.exists()


def test_delete_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "delete.db")
    store.save(_sample_run("to-delete", "temp"))
    assert store.delete("to-delete") is True
    assert store.delete("to-delete") is False
    assert store.get("to-delete") is None
