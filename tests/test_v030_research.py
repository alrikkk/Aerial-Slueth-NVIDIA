# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Precision tests for v0.3.0 research additions."""

from __future__ import annotations

import pytest

pytest.importorskip("sionna")

from sionna_link_lab.advanced_phy import (
    compute_papr_ccdf,
    run_cdl_mimo_sweep,
    run_geometric_shaping_benchmark,
    run_mu_mimo_sweep,
    run_otfs_sweep,
    run_ris_sweep,
)
from sionna_link_lab.impairments import compare_impairments_with_constellation
from sionna_link_lab.mimo import run_alamouti_2x2_sweep
from sionna_link_lab.models import SimulationRequest
from sionna_link_lab.simulator import run_simulation
from sionna_link_lab.theory import theoretical_ber


def test_256qam_and_1024qam_theory_and_sim() -> None:
    for mod in ("256qam", "1024qam"):
        low = theoretical_ber(mod, 10.0, "awgn")
        high = theoretical_ber(mod, 20.0, "awgn")
        assert 0.0 < high < low < 0.5
        assert theoretical_ber(mod, 15.0, "rayleigh") > theoretical_ber(mod, 15.0, "awgn")

    req = SimulationRequest(
        modulation="256qam",
        ebno_db_start=12.0,
        ebno_db_stop=12.0,
        bit_count=80_000,
        seed=42,
    )
    run = run_simulation(req)
    pt = run.points[0]
    assert abs(pt.observed_ber - pt.theoretical_ber) < 5 * pt.theoretical_sigma


def test_polar_codes_and_harq_chase_combining() -> None:
    req_polar = SimulationRequest(
        modulation="qpsk",
        coding="polar",
        polar_decoder_type="SCL",
        ebno_db_start=2.0,
        ebno_db_stop=2.0,
        bit_count=2_000,
        seed=42,
    )
    run_polar = run_simulation(req_polar)
    assert run_polar.points[0].block_count == 20
    assert run_polar.points[0].observed_bler is not None

    req_no_harq = SimulationRequest(
        modulation="qpsk",
        coding="ldpc",
        ldpc_k=200,
        ldpc_iterations=10,
        harq_max_tx=1,
        ebno_db_start=0.0,
        ebno_db_stop=0.0,
        bit_count=4_000,
        seed=42,
    )
    req_harq = req_no_harq.model_copy(update={"harq_max_tx": 3})
    r1 = run_simulation(req_no_harq)
    r3 = run_simulation(req_harq)
    assert r3.points[0].observed_ber <= r1.points[0].observed_ber


def test_rf_evm_pa_cfo_and_iq_imbalance() -> None:
    pts, const = compare_impairments_with_constellation(
        modulation="16qam",
        ebno_db_values=[10.0],
        bit_count=20_000,
        phase_noise_std_rad=0.05,
        pa_backoff_db=2.0,
        cfo_rad_per_sym=0.01,
        iq_amp_db=1.0,
        iq_phase_deg=5.0,
        seed=42,
    )
    assert pts[0].evm_pct > 0.0
    assert pts[0].evm_db > -100.0
    assert len(const) == 400


def test_mimo_lmmse_and_cond_number() -> None:
    res = run_alamouti_2x2_sweep(
        modulation="qpsk",
        ebno_db_values=[0.0, 9.0],
        bit_count=40_000,
        seed=42,
    )
    assert res.mean_cond_number > 1.0
    assert res.points[1].lmmse_mux_2x2_ber < res.points[0].lmmse_mux_2x2_ber


def test_papr_dfts_lower_than_ofdm() -> None:
    res = compute_papr_ccdf(modulation="16qam", fft_size=64, num_symbols=256, seed=42)
    assert res.dfts_median_papr_db < res.ofdm_median_papr_db


def test_otfs_cdl_ris_mumimo_shaping() -> None:
    otfs = run_otfs_sweep(ebno_db_values=[0.0, 12.0], num_frames=10, speed_mps=120.0, seed=42)
    assert otfs.points[1].otfs_ber < otfs.points[0].otfs_ber

    cdl = run_cdl_mimo_sweep(cdl_model="A", ebno_db_values=[0.0, 12.0], batch_size=4, seed=42)
    assert cdl.points[1].ber < cdl.points[0].ber

    ris = run_ris_sweep(num_elements=32, ebno_db_values=[0.0], bit_count=20_000, seed=42)
    assert ris.points[0].coherent_ris_ber < ris.points[0].random_ris_ber

    mu = run_mu_mimo_sweep(snr_db_values=[0.0, 20.0], num_trials=400, seed=42)
    assert mu.points[0].mmse_sum_rate_bps_hz >= mu.points[0].zf_sum_rate_bps_hz
    assert mu.points[1].mmse_sum_rate_bps_hz > mu.points[0].mmse_sum_rate_bps_hz

    shaping = run_geometric_shaping_benchmark(ebno_db=10.0, train_steps=40, eval_symbols=2000, seed=42)
    assert len(shaping.learned_constellation) == 16
