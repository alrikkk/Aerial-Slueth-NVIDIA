# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Theoretical uncoded BER formulas for AWGN channels."""

from __future__ import annotations

import math

MODULATION_BITS_PER_SYMBOL: dict[str, int] = {
    "qpsk": 2,
    "16qam": 4,
    "64qam": 6,
    "256qam": 8,
    "1024qam": 10,
}


def _square_qam_ber_terms(bits_per_sym: int) -> tuple[float, list[tuple[float, float]]]:
    """Exact Gray-coded square M-QAM coefficients (Cho & Yoon, IEEE TCOM 2002).

    Returns ``(base_scale, [(coeff, odd_mult), ...])`` such that for AWGN:
    ``Pb = sum(coeff * erfc(odd_mult * sqrt(base_scale * Eb/N0)))``.
    """
    m = bits_per_sym // 2
    levels = 2**m
    base_scale = (3.0 * m) / (levels * levels - 1.0)
    accum: dict[int, float] = {}
    for j in range(1, m + 1):
        upper = int((1.0 - 2.0 ** (-j)) * levels)
        two_jm1 = 2 ** (j - 1)
        for i in range(upper):
            sign = -1.0 if ((i * two_jm1) // levels) % 2 == 1 else 1.0
            weight = two_jm1 - math.floor((i * two_jm1) / levels + 0.5)
            mult = 2 * i + 1
            accum[mult] = accum.get(mult, 0.0) + sign * weight / (m * levels)
    return base_scale, [(coeff, float(mult)) for mult, coeff in sorted(accum.items()) if coeff != 0.0]


_QAM_TERMS_CACHE: dict[str, tuple[float, list[tuple[float, float]]]] = {
    mod: _square_qam_ber_terms(k) for mod, k in MODULATION_BITS_PER_SYMBOL.items()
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
    """Return exact theoretical BER for uncoded Gray-coded square QAM.

    Supports ``qpsk``, ``16qam``, ``64qam``, ``256qam``, and ``1024qam`` over
    ``awgn``, ``rayleigh``, or ``rician`` (flat fading, perfect CSI).
    """
    key = modulation.lower()
    ch = channel.lower()
    if key not in _QAM_TERMS_CACHE:
        supported = ", ".join(sorted(MODULATION_BITS_PER_SYMBOL))
        raise ValueError(f"Unsupported modulation '{modulation}'. Supported: {supported}.")

    base_scale, terms = _QAM_TERMS_CACHE[key]
    ebno_linear = 10.0 ** (ebno_db / 10.0)

    if ch == "awgn":
        alpha = math.sqrt(base_scale * ebno_linear)
        return max(0.0, sum(coeff * math.erfc(mult * alpha) for coeff, mult in terms))

    if ch == "rayleigh":
        total = 0.0
        for coeff, mult in terms:
            g = (mult * mult * base_scale) * ebno_linear
            total += coeff * (1.0 - math.sqrt(g / (1.0 + g)))
        return max(0.0, total)

    if ch == "rician":
        k_lin = 10.0 ** (rician_k_db / 10.0)
        n = 128
        dtheta = (0.5 * math.pi) / n
        total = 0.0
        for coeff, mult in terms:
            scale = mult * mult * base_scale
            integral = 0.0
            for idx in range(n):
                theta = (idx + 0.5) * dtheta
                s = scale / (math.sin(theta) ** 2)
                sg = s * ebno_linear
                denom = 1.0 + k_lin + sg
                integral += ((1.0 + k_lin) / denom) * math.exp(-k_lin * sg / denom)
            total += coeff * ((2.0 / math.pi) * integral * dtheta)
        return max(0.0, total)

    raise ValueError(f"Unsupported channel '{channel}'. Supported: awgn, rayleigh, rician.")


def binomial_std(prob: float, sample_count: int) -> float:
    """Return standard deviation of sample error rate for independent bit trials."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    clamped = min(max(prob, 0.0), 1.0)
    return math.sqrt(clamped * (1.0 - clamped) / sample_count)
