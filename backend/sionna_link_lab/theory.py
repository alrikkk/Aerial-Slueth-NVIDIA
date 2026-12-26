"""Theoretical uncoded BER formulas for AWGN channels."""

from __future__ import annotations

import math

MODULATION_BITS_PER_SYMBOL: dict[str, int] = {
    "qpsk": 2,
    "16qam": 4,
}


def bits_per_symbol(modulation: str) -> int:
    """Return the number of bits per constellation symbol."""
    key = modulation.lower()
    if key not in MODULATION_BITS_PER_SYMBOL:
        supported = ", ".join(sorted(MODULATION_BITS_PER_SYMBOL))
        raise ValueError(f"Unsupported modulation '{modulation}'. Supported: {supported}.")
    return MODULATION_BITS_PER_SYMBOL[key]


def theoretical_ber(modulation: str, ebno_db: float) -> float:
    """Return exact theoretical BER for uncoded Gray-coded QAM in AWGN.

    Parameters
    ----------
    modulation:
        One of ``"qpsk"`` or ``"16qam"``.
    ebno_db:
        Signal energy per bit relative to noise power spectral density, in dB.
    """
    key = modulation.lower()
    ebno_linear = 10.0 ** (ebno_db / 10.0)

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

    supported = ", ".join(sorted(MODULATION_BITS_PER_SYMBOL))
    raise ValueError(f"Unsupported modulation '{modulation}'. Supported: {supported}.")


def binomial_std(prob: float, sample_count: int) -> float:
    """Return standard deviation of sample error rate for independent bit trials."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    clamped = min(max(prob, 0.0), 1.0)
    return math.sqrt(clamped * (1.0 - clamped) / sample_count)
