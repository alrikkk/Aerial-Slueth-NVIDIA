# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""End-to-end API smoke test covering all 14 endpoints and metadata contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("sionna")

from sionna_link_lab.api import create_app


def test_all_14_endpoints_smoke(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "smoke.db")
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    for body in (
        {"modulation": "qpsk", "coding": "polar", "polar_decoder_type": "SCL", "ebno_db_start": 0, "ebno_db_stop": 2, "ebno_db_step": 2, "bit_count": 2000, "seed": 42},
        {"modulation": "qpsk", "coding": "ldpc", "ldpc_k": 200, "harq_max_tx": 2, "ebno_db_start": 0, "ebno_db_stop": 0, "ebno_db_step": 1, "bit_count": 2000, "seed": 42},
        {"modulation": "256qam", "ebno_db_start": 12, "ebno_db_stop": 12, "ebno_db_step": 1, "bit_count": 8000, "seed": 42},
        {"modulation": "1024qam", "ebno_db_start": 16, "ebno_db_stop": 16, "ebno_db_step": 1, "bit_count": 10000, "seed": 42},
    ):
        assert client.post("/api/simulations", json=body).status_code == 201

    assert client.post(
        "/api/experiments/ofdm",
        json={"modulation": "qpsk", "tdl_model": "A", "ebno_db_start": 0, "ebno_db_stop": 4, "ebno_db_step": 4, "batch_size": 4, "speed_mps": 120, "scs_khz": 60, "cp_length": 8, "csi_mode": "lmmse", "seed": 42},
    ).status_code == 200

    rf = client.post(
        "/api/experiments/impairments",
        json={"modulation": "16qam", "ebno_db_start": 4, "ebno_db_stop": 8, "ebno_db_step": 4, "bit_count": 6000, "phase_noise_std_rad": 0.05, "adc_bits": 4, "pa_backoff_db": 3.0, "cfo_rad_per_sym": 0.01, "iq_phase_deg": 5.0, "seed": 42},
    )
    assert rf.status_code == 200
    rf_json = rf.json()
    for key in ("pa_backoff_db", "cfo_rad_per_sym", "iq_amp_db", "iq_phase_deg"):
        assert key in rf_json
    assert rf_json["points"][0]["evm_pct"] > 0.0
    saved_rf = client.get(f"/api/simulations/{rf_json['run_id']}").json()
    assert saved_rf["package_versions"]["pa_backoff_db"] == "3.0"
    assert saved_rf["package_versions"]["cfo_rad_per_sym"] == "0.01"

    mimo = client.post(
        "/api/experiments/mimo",
        json={"modulation": "qpsk", "ebno_db_start": 0, "ebno_db_stop": 6, "ebno_db_step": 6, "bit_count": 12000, "seed": 42},
    )
    assert mimo.status_code == 200
    mimo_json = mimo.json()
    assert mimo_json["mean_cond_number"] > 1.0
    assert "lmmse_mux_2x2_ber" in mimo_json["points"][0]

    assert client.post("/api/experiments/papr", json={"modulation": "16qam", "fft_size": 64, "num_symbols": 128, "seed": 42}).status_code == 200
    assert client.post("/api/experiments/otfs", json={"modulation": "qpsk", "ebno_db_start": 0, "ebno_db_stop": 8, "ebno_db_step": 8, "speed_mps": 120, "seed": 42}).status_code == 200
    assert client.post("/api/experiments/cdl", json={"modulation": "qpsk", "cdl_model": "A", "ebno_db_start": 0, "ebno_db_stop": 8, "ebno_db_step": 8, "batch_size": 4, "speed_mps": 30, "seed": 42}).status_code == 200
    assert client.post("/api/experiments/ris", json={"modulation": "qpsk", "num_elements": 16, "ebno_db_start": -5, "ebno_db_stop": 5, "ebno_db_step": 10, "bit_count": 6000, "seed": 42}).status_code == 200
    assert client.post("/api/experiments/mu-mimo", json={"snr_db_start": 0, "snr_db_stop": 15, "snr_db_step": 5, "num_trials": 200, "seed": 42}).status_code == 200
    assert client.post("/api/experiments/shaping", json={"ebno_db": 10, "train_steps": 30, "seed": 42}).status_code == 200
