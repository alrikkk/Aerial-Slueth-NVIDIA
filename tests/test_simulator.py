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
