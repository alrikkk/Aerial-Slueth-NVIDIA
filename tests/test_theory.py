"""Tests for theoretical AWGN BER calculations."""

import math

import pytest

from sionna_link_lab.theory import binomial_std, bits_per_symbol, theoretical_ber


def test_bits_per_symbol() -> None:
    assert bits_per_symbol("qpsk") == 2
    assert bits_per_symbol("16qam") == 4
    assert bits_per_symbol("64qam") == 6
    assert bits_per_symbol("256qam") == 8
    assert bits_per_symbol("1024qam") == 10
    with pytest.raises(ValueError, match="Unsupported modulation"):
        bits_per_symbol("4096qam")


def test_qpsk_reference_values() -> None:
    # Values match the verified M5 CPU baseline in README.md.
    assert math.isclose(theoretical_ber("qpsk", 0.0), 0.0786496, rel_tol=1e-5)
    assert math.isclose(theoretical_ber("qpsk", 6.0), 0.0023883, rel_tol=1e-5)


def test_ber_decreases_with_ebno_and_higher_order_exceeds_lower() -> None:
    ebno_values = [0.0, 2.0, 4.0, 6.0, 8.0]
    qpsk = [theoretical_ber("qpsk", x) for x in ebno_values]
    qam16 = [theoretical_ber("16qam", x) for x in ebno_values]
    qam64 = [theoretical_ber("64qam", x) for x in ebno_values]

    assert all(b < a for a, b in zip(qpsk, qpsk[1:]))
    assert all(b < a for a, b in zip(qam16, qam16[1:]))
    assert all(b < a for a, b in zip(qam64, qam64[1:]))
    assert all(q16 > q for q16, q in zip(qam16, qpsk))
    assert all(q64 > q16 for q64, q16 in zip(qam64, qam16))


def test_binomial_std() -> None:
    std = binomial_std(0.07865, 100_000)
    assert math.isclose(std, 0.00085126, rel_tol=1e-4)
    with pytest.raises(ValueError):
        binomial_std(0.1, 0)


def test_rayleigh_ber_exceeds_awgn_and_decreases() -> None:
    ebno = [0.0, 5.0, 10.0, 15.0]
    ray_qpsk = [theoretical_ber("qpsk", x, channel="rayleigh") for x in ebno]
    awgn_qpsk = [theoretical_ber("qpsk", x, channel="awgn") for x in ebno]
    assert all(b < a for a, b in zip(ray_qpsk, ray_qpsk[1:]))
    assert all(r > a for r, a in zip(ray_qpsk, awgn_qpsk))

    # Exact QPSK Rayleigh BER at 0 dB (gamma=1): 0.5 * (1 - 1/sqrt(2))
    assert math.isclose(ray_qpsk[0], 0.5 * (1.0 - 1.0 / math.sqrt(2.0)), rel_tol=1e-6)

    with pytest.raises(ValueError, match="Unsupported channel"):
        theoretical_ber("qpsk", 0.0, channel="nakagami")


def test_rician_ber_lies_between_awgn_and_rayleigh() -> None:
    for ebno in (0.0, 5.0, 10.0):
        awgn = theoretical_ber("qpsk", ebno, channel="awgn")
        rician = theoretical_ber("qpsk", ebno, channel="rician", rician_k_db=6.0)
        rayleigh = theoretical_ber("qpsk", ebno, channel="rayleigh")
        assert awgn < rician < rayleigh
