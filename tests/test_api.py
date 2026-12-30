"""Tests for FastAPI endpoints and validation."""

from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from sionna_link_lab.api import create_app
from sionna_link_lab.config import sha256_hex
from sionna_link_lab.models import SimulationRequest, SimulationRun, SweepPoint
from sionna_link_lab.theory import binomial_std, theoretical_ber


def _fake_runner(request: SimulationRequest) -> SimulationRun:
    points = []
    for ebno_db in request.ebno_points():
        theory = theoretical_ber(request.modulation, ebno_db)
        errors = int(round(theory * request.bit_count))
        points.append(
            SweepPoint(
                ebno_db=ebno_db,
                bit_count=request.bit_count,
                error_count=errors,
                observed_ber=errors / request.bit_count,
                theoretical_ber=theory,
                theoretical_sigma=binomial_std(theory, request.bit_count),
            )
        )
    return SimulationRun(
        id="fake-run-123",
        created_at=datetime.now(timezone.utc),
        label=request.label,
        request=request,
        points=points,
        package_versions={"python": "3.12.16"},
        runtime_seconds=0.01,
    )


def test_api_health_and_round_trip(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api.db", runner=_fake_runner)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    create = client.post(
        "/api/simulations",
        json={
            "modulation": "qpsk",
            "ebno_db_start": 0.0,
            "ebno_db_stop": 6.0,
            "ebno_db_step": 2.0,
            "bit_count": 100_000,
            "seed": 42,
            "label": "demo",
        },
    )
    assert create.status_code == 201
    created = create.json()
    assert created["id"] == "fake-run-123"
    assert len(created["points"]) == 4

    listing = client.get("/api/simulations")
    assert listing.status_code == 200
    assert len(listing.json()) == 1
    assert listing.json()[0]["label"] == "demo"

    fetched = client.get("/api/simulations/fake-run-123")
    assert fetched.status_code == 200
    assert fetched.json()["request"]["seed"] == 42

    missing = client.get("/api/simulations/missing-id")
    assert missing.status_code == 404

    deleted = client.delete("/api/simulations/fake-run-123")
    assert deleted.status_code == 204
    assert client.get("/api/simulations/fake-run-123").status_code == 404
    assert client.delete("/api/simulations/fake-run-123").status_code == 404


def test_api_rejects_invalid_inputs(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api.db", runner=_fake_runner)
    client = TestClient(app)

    resp = client.post(
        "/api/simulations",
        json={
            "modulation": "16qam",
            "ebno_db_start": 8.0,
            "ebno_db_stop": 0.0,
            "bit_count": 1002,
        },
    )
    assert resp.status_code == 422


def test_api_enforces_sha256_api_key_when_configured(tmp_path: Path) -> None:
    secret = "super-secret-local-key"
    app = create_app(
        db_path=tmp_path / "api.db",
        runner=_fake_runner,
        api_key_hash=sha256_hex(secret),
    )
    client = TestClient(app)

    # Health check stays accessible
    assert client.get("/health").status_code == 200

    # Missing or wrong API key rejected
    assert client.get("/api/simulations").status_code == 401
    assert (
        client.get("/api/simulations", headers={"X-API-Key": "wrong-key"}).status_code == 401
    )

    # Correct API key succeeds
    ok = client.get("/api/simulations", headers={"X-API-Key": secret})
    assert ok.status_code == 200
    assert ok.json() == []


def test_load_dotenv_file_respects_existing_env(tmp_path: Path, monkeypatch) -> None:
    from sionna_link_lab.config import load_dotenv_file

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "LINK_LAB_TEST_NEW=\"hello\"\n"
        "LINK_LAB_TEST_EXISTING=from-file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LINK_LAB_TEST_NEW", raising=False)
    monkeypatch.setenv("LINK_LAB_TEST_EXISTING", "from-env")

    load_dotenv_file(env_file)

    import os

    assert os.environ["LINK_LAB_TEST_NEW"] == "hello"
    assert os.environ["LINK_LAB_TEST_EXISTING"] == "from-env"


def test_experiment_endpoints_smoke(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "exp.db", runner=_fake_runner)
    client = TestClient(app)

    ofdm = client.post(
        "/api/experiments/ofdm",
        json={
            "modulation": "qpsk",
            "tdl_model": "A",
            "ebno_db_start": 0.0,
            "ebno_db_stop": 6.0,
            "ebno_db_step": 6.0,
            "batch_size": 8,
            "seed": 42,
        },
    )
    assert ofdm.status_code == 200
    assert len(ofdm.json()["points"]) == 2

    neural = client.post(
        "/api/experiments/neural-demapper",
        json={
            "modulation": "qpsk",
            "ebno_db_start": 0.0,
            "ebno_db_stop": 4.0,
            "ebno_db_step": 4.0,
            "train_steps": 25,
            "eval_bits": 6_000,
            "seed": 42,
        },
    )
    assert neural.status_code == 200
    assert neural.json()["parameter_count"] > 0

    imp = client.post(
        "/api/experiments/impairments",
        json={
            "modulation": "16qam",
            "ebno_db_start": 4.0,
            "ebno_db_stop": 8.0,
            "ebno_db_step": 4.0,
            "bit_count": 12_000,
            "phase_noise_std_rad": 0.1,
            "adc_bits": 4,
            "seed": 42,
        },
    )
    assert imp.status_code == 200
    assert len(imp.json()["points"]) == 2
    assert len(imp.json()["constellation"]) == 400

    mimo = client.post(
        "/api/experiments/mimo",
        json={
            "modulation": "qpsk",
            "ebno_db_start": 0.0,
            "ebno_db_stop": 9.0,
            "ebno_db_step": 9.0,
            "bit_count": 24_000,
            "seed": 42,
        },
    )
    assert mimo.status_code == 200
    assert len(mimo.json()["points"]) == 2

    # All 4 experiments are now persisted in SQLite and listed under /api/simulations.
    saved_ids = {row["id"] for row in client.get("/api/simulations").json()}
    for resp in (ofdm, neural, imp, mimo):
        assert resp.json()["run_id"] in saved_ids
