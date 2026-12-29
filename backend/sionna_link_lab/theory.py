# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Theoretical uncoded BER formulas for AWGN channels."""

from __future__ import annotations

import math

MODULATION_BITS_PER_SYMBOL: dict[str, int] = {
    "qpsk": 2,
    "16qam": 4,
    "64qam": 6,
}


def bits_per_symbol(modulation: str) -> int:
    """Return the number of bits per constellation symbol."""
    key = modulation.lower()
    if key not in MODULATION_BITS_PER_SYMBOL:
        supported = ", ".join(sorted(MODULATION_BITS_PER_SYMBOL))
        raise ValueError(f"Unsupported modulation '{modulation}'. Supported: {supported}.")
    return MODULATION_BITS_PER_SYMBOL[key]


def theoretical_ber(
    modulation: str,
    ebno_db: float,
    channel: str = "awgn",
    rician_k_db: float = 6.0,
) -> float:
    """Return theoretical BER for uncoded Gray-coded QAM.

    Parameters
    ----------
    modulation:
        One of ``"qpsk"``, ``"16qam"``, or ``"64qam"``.
    ebno_db:
        Signal energy per bit relative to noise power spectral density, in dB.
    channel:
        One of ``"awgn"``, ``"rayleigh"``, or ``"rician"`` (flat fading, perfect CSI).
    rician_k_db:
        Rician K-factor in dB (ratio of LOS to NLOS power). Used when ``channel="rician"``.
    """
    key = modulation.lower()
    ch = channel.lower()
    ebno_linear = 10.0 ** (ebno_db / 10.0)

    if ch == "awgn":
        if key == "qpsk":
            # Pb = 0.5 * erfc(sqrt(Eb/N0))
            return 0.5 * math.erfc(math.sqrt(ebno_linear))

        if key == "16qam":
            # Exact BER for Gray-coded square 16-QAM in AWGN:
            # alpha = sqrt((2/5) * Eb/N0)
            # Pb = (3/8)*erfc(alpha) + (2/8)*erfc(3*alpha) - (1/8)*erfc(5*alpha)
            alpha = math.sqrt(0.4 * ebno_linear)
            return (
                3.0 * math.erfc(alpha)
                + 2.0 * math.erfc(3.0 * alpha)
                - math.erfc(5.0 * alpha)
            ) / 8.0

        if key == "64qam":
            # Exact BER for Gray-coded square 64-QAM in AWGN:
            # alpha = sqrt((1/7) * Eb/N0)
            alpha = math.sqrt(ebno_linear / 7.0)
            return (
                7.0 * math.erfc(alpha)
                + 6.0 * math.erfc(3.0 * alpha)
                - math.erfc(5.0 * alpha)
                + math.erfc(9.0 * alpha)
                - math.erfc(13.0 * alpha)
            ) / 24.0

    elif ch == "rayleigh":
        def _rayleigh_erfc_avg(scale: float) -> float:
            # E[erfc(sqrt(scale * gamma))] = 1 - sqrt((scale * g) / (1 + scale * g))
            term = scale * ebno_linear
            return 1.0 - math.sqrt(term / (1.0 + term))

        if key == "qpsk":
            return 0.5 * _rayleigh_erfc_avg(1.0)

        if key == "16qam":
            # Exact expectation of the Gray-coded 16-QAM AWGN BER over Rayleigh fading.
            return (
                3.0 * _rayleigh_erfc_avg(0.4)
                + 2.0 * _rayleigh_erfc_avg(3.6)
                - _rayleigh_erfc_avg(10.0)
            ) / 8.0

        if key == "64qam":
            # Exact expectation of the Gray-coded 64-QAM AWGN BER over Rayleigh fading.
            return (
                7.0 * _rayleigh_erfc_avg(1.0 / 7.0)
                + 6.0 * _rayleigh_erfc_avg(9.0 / 7.0)
                - _rayleigh_erfc_avg(25.0 / 7.0)
                + _rayleigh_erfc_avg(81.0 / 7.0)
                - _rayleigh_erfc_avg(169.0 / 7.0)
            ) / 24.0

    elif ch == "rician":
        # MGF-based Craig integral for E[erfc(sqrt(scale * gamma))] in Rician fading.
        k_lin = 10.0 ** (rician_k_db / 10.0)

        def _rician_erfc_avg(scale: float) -> float:
            n = 128
            dtheta = (0.5 * math.pi) / n
            total = 0.0
            for idx in range(n):
                theta = (idx + 0.5) * dtheta
                s = scale / (math.sin(theta) ** 2)
                sg = s * ebno_linear
                denom = 1.0 + k_lin + sg
                mgf = ((1.0 + k_lin) / denom) * math.exp(-k_lin * sg / denom)
                total += mgf
            return (2.0 / math.pi) * total * dtheta

        if key == "qpsk":
            return 0.5 * _rician_erfc_avg(1.0)

        if key == "16qam":
            return (
                3.0 * _rician_erfc_avg(0.4)
                + 2.0 * _rician_erfc_avg(3.6)
                - _rician_erfc_avg(10.0)
            ) / 8.0

        if key == "64qam":
            return (
                7.0 * _rician_erfc_avg(1.0 / 7.0)
                + 6.0 * _rician_erfc_avg(9.0 / 7.0)
                - _rician_erfc_avg(25.0 / 7.0)
                + _rician_erfc_avg(81.0 / 7.0)
                - _rician_erfc_avg(169.0 / 7.0)
            ) / 24.0
    else:
        raise ValueError(f"Unsupported channel '{channel}'. Supported: awgn, rayleigh, rician.")

    supported = ", ".join(sorted(MODULATION_BITS_PER_SYMBOL))
    raise ValueError(f"Unsupported modulation '{modulation}'. Supported: {supported}.")


def binomial_std(prob: float, sample_count: int) -> float:
    """Return standard deviation of sample error rate for independent bit trials."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    clamped = min(max(prob, 0.0), 1.0)
    return math.sqrt(clamped * (1.0 - clamped) / sample_count)
