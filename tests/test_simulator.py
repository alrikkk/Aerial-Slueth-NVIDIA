"""Integration tests for the Sionna PHY CPU simulator."""

import pytest

from sionna_link_lab.models import SimulationRequest
from sionna_link_lab.simulator import run_simulation

pytest.importorskip("sionna")


def test_qpsk_baseline_matches_theory_and_decreases() -> None:
    req = SimulationRequest(
        modulation="qpsk",
        ebno_db_start=0.0,
        ebno_db_stop=6.0,
        ebno_db_step=6.0,
        bit_count=100_000,
        seed=42,
    )
    run = run_simulation(req)
    assert len(run.points) == 2

    p0, p6 = run.points
    assert abs(p0.observed_ber - p0.theoretical_ber) < 5 * p0.theoretical_sigma
    assert abs(p6.observed_ber - p6.theoretical_ber) < 5 * p6.theoretical_sigma
    assert p6.observed_ber < p0.observed_ber


def test_seeded_repeatability() -> None:
    req = SimulationRequest(
        modulation="qpsk",
        ebno_db_start=0.0,
        ebno_db_stop=4.0,
        ebno_db_step=2.0,
        bit_count=20_000,
        seed=123,
    )
    first = run_simulation(req)
    second = run_simulation(req)
    assert [p.error_count for p in first.points] == [p.error_count for p in second.points]


def test_16qam_matches_theory() -> None:
    req = SimulationRequest(
        modulation="16qam",
        ebno_db_start=4.0,
        ebno_db_stop=8.0,
        ebno_db_step=4.0,
        bit_count=100_000,
        seed=42,
    )
    run = run_simulation(req)
    for pt in run.points:
        assert abs(pt.observed_ber - pt.theoretical_ber) < 5 * pt.theoretical_sigma


def test_ldpc_qpsk_shows_coding_gain_over_uncoded() -> None:
    req_uncoded = SimulationRequest(
        modulation="qpsk",
        coding="uncoded",
        ebno_db_start=3.0,
        ebno_db_stop=3.0,
        bit_count=10_000,
        seed=42,
    )
    req_ldpc = SimulationRequest(
        modulation="qpsk",
        coding="ldpc",
        ebno_db_start=3.0,
        ebno_db_stop=3.0,
        bit_count=10_000,
        seed=42,
    )
    uncoded = run_simulation(req_uncoded)
    ldpc = run_simulation(req_ldpc)

    assert ldpc.coding == "ldpc"
    assert ldpc.coderate == 0.5
    assert ldpc.points[0].observed_ber < uncoded.points[0].observed_ber


def test_concurrent_runs_match_sequential_runs() -> None:
    from concurrent.futures import ThreadPoolExecutor

    req_qpsk = SimulationRequest(
        modulation="qpsk",
        ebno_db_start=0.0,
        ebno_db_stop=4.0,
        ebno_db_step=2.0,
        bit_count=20_000,
        seed=42,
    )
    req_qam16 = SimulationRequest(
        modulation="16qam",
        ebno_db_start=0.0,
        ebno_db_stop=4.0,
        ebno_db_step=2.0,
        bit_count=20_000,
        seed=42,
    )

    seq_qpsk = [p.error_count for p in run_simulation(req_qpsk).points]
    seq_qam16 = [p.error_count for p in run_simulation(req_qam16).points]

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_qpsk = pool.submit(run_simulation, req_qpsk)
        fut_qam16 = pool.submit(run_simulation, req_qam16)
        conc_qpsk = [p.error_count for p in fut_qpsk.result().points]
        conc_qam16 = [p.error_count for p in fut_qam16.result().points]

    assert conc_qpsk == seq_qpsk
    assert conc_qam16 == seq_qam16


def test_rayleigh_qpsk_matches_theory() -> None:
    req = SimulationRequest(
        modulation="qpsk",
        channel="rayleigh",
        ebno_db_start=0.0,
        ebno_db_stop=10.0,
        ebno_db_step=5.0,
        bit_count=100_000,
        seed=42,
    )
    run = run_simulation(req)
    assert run.channel == "rayleigh"
    for pt in run.points:
        assert abs(pt.observed_ber - pt.theoretical_ber) < 5 * pt.theoretical_sigma
    assert run.points[-1].observed_ber < run.points[0].observed_ber


def test_adaptive_target_errors_accumulates_batches() -> None:
    req = SimulationRequest(
        modulation="qpsk",
        channel="awgn",
        ebno_db_start=8.0,
        ebno_db_stop=8.0,
        bit_count=10_000,
        target_errors=30,
        max_bits=500_000,
        seed=42,
    )
    run = run_simulation(req)
    pt = run.points[0]
    assert pt.error_count >= 30
    assert pt.bit_count >= 10_000
    assert pt.bit_count % 10_000 == 0


def test_64qam_matches_theory_awgn_and_rayleigh() -> None:
    # 120,000 is divisible by 6 bits/symbol
    for channel in ("awgn", "rayleigh"):
        req = SimulationRequest(
            modulation="64qam",
            channel=channel,
            ebno_db_start=6.0,
            ebno_db_stop=12.0,
            ebno_db_step=6.0,
            bit_count=120_000,
            seed=42,
        )
        run = run_simulation(req)
        for pt in run.points:
            assert abs(pt.observed_ber - pt.theoretical_ber) < 5 * pt.theoretical_sigma
        assert run.points[-1].observed_ber < run.points[0].observed_ber


def test_rician_qpsk_matches_theory() -> None:
    req = SimulationRequest(
        modulation="qpsk",
        channel="rician",
        rician_k_db=6.0,
        ebno_db_start=0.0,
        ebno_db_stop=8.0,
        ebno_db_step=4.0,
        bit_count=100_000,
        seed=42,
    )
    run = run_simulation(req)
    assert run.channel == "rician"
    for pt in run.points:
        assert abs(pt.observed_ber - pt.theoretical_ber) < 5 * pt.theoretical_sigma
    assert run.points[-1].observed_ber < run.points[0].observed_ber


def test_ldpc_tracks_bler_and_supports_code_rates() -> None:
    req_half = SimulationRequest(
        modulation="qpsk",
        coding="ldpc",
        code_rate=0.5,
        ebno_db_start=0.0,
        ebno_db_stop=0.0,
        bit_count=5_000,
        seed=42,
    )
    run_half = run_simulation(req_half)
    assert run_half.coderate == 0.5
    pt = run_half.points[0]
    assert pt.block_count == 10
    assert pt.block_error_count is not None and 0 <= pt.block_error_count <= 10
    assert pt.observed_bler is not None and 0.0 <= pt.observed_bler <= 1.0

    req_34 = SimulationRequest(
        modulation="qpsk",
        coding="ldpc",
        code_rate=0.75,
        ebno_db_start=1.0,
        ebno_db_stop=1.0,
        bit_count=5_000,
        seed=42,
    )
    run_34 = run_simulation(req_34)
    assert abs(run_34.coderate - 0.75) < 0.01
    assert run_34.points[0].block_count == 10
