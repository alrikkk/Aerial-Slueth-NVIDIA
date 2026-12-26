"""Tests for theoretical AWGN BER calculations."""

import math

import pytest

from sionna_link_lab.theory import binomial_std, bits_per_symbol, theoretical_ber


def test_bits_per_symbol() -> None:
    assert bits_per_symbol("qpsk") == 2
    assert bits_per_symbol("16qam") == 4
    with pytest.raises(ValueError, match="Unsupported modulation"):
        bits_per_symbol("64qam")


def test_qpsk_reference_values() -> None:
    # Values match the verified M5 CPU baseline in README.md.
    assert math.isclose(theoretical_ber("qpsk", 0.0), 0.0786496, rel_tol=1e-5)
    assert math.isclose(theoretical_ber("qpsk", 6.0), 0.0023883, rel_tol=1e-5)


def test_ber_decreases_with_ebno_and_16qam_exceeds_qpsk() -> None:
    ebno_values = [0.0, 2.0, 4.0, 6.0, 8.0]
    qpsk = [theoretical_ber("qpsk", x) for x in ebno_values]
    qam16 = [theoretical_ber("16qam", x) for x in ebno_values]

    assert all(b < a for a, b in zip(qpsk, qpsk[1:]))
    assert all(b < a for a, b in zip(qam16, qam16[1:]))
    assert all(q16 > q for q16, q in zip(qam16, qpsk))


def test_binomial_std() -> None:
    std = binomial_std(0.07865, 100_000)
    assert math.isclose(std, 0.00085126, rel_tol=1e-4)
    with pytest.raises(ValueError):
        binomial_std(0.1, 0)
