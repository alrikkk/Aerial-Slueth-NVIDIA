"""Tests for Pydantic request validation and input bounds."""

import pytest
from pydantic import ValidationError

from sionna_link_lab.models import SimulationRequest


def test_default_request_and_ebno_points() -> None:
    req = SimulationRequest()
    assert req.modulation == "qpsk"
    assert req.ebno_points() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]


def test_single_point_sweep() -> None:
    req = SimulationRequest(ebno_db_start=4.0, ebno_db_stop=4.0, ebno_db_step=1.0)
    assert req.ebno_points() == [4.0]


def test_rejects_stop_below_start() -> None:
    with pytest.raises(ValidationError, match="ebno_db_stop"):
        SimulationRequest(ebno_db_start=6.0, ebno_db_stop=2.0)


def test_rejects_too_many_points() -> None:
    with pytest.raises(ValidationError, match="maximum allowed"):
        SimulationRequest(ebno_db_start=0.0, ebno_db_stop=20.0, ebno_db_step=0.1)


def test_rejects_bit_count_not_multiple_of_bits_per_symbol() -> None:
    with pytest.raises(ValidationError, match="multiple of 4"):
        SimulationRequest(modulation="16qam", bit_count=1002)


def test_rejects_out_of_range_bit_count_and_seed() -> None:
    with pytest.raises(ValidationError):
        SimulationRequest(bit_count=100)
    with pytest.raises(ValidationError):
        SimulationRequest(bit_count=2_000_000)
    with pytest.raises(ValidationError):
        SimulationRequest(seed=-1)
    with pytest.raises(ValidationError):
        SimulationRequest(modulation="qpsk", extra_field="nope")  # type: ignore[call-arg]


def test_ldpc_requires_multiple_of_info_bits() -> None:
    ok = SimulationRequest(coding="ldpc", bit_count=10_000)
    assert ok.coding == "ldpc"
    with pytest.raises(ValidationError, match="multiple of 500"):
        SimulationRequest(coding="ldpc", bit_count=10_200)
