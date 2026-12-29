# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""RF hardware-impairment helpers (phase noise and finite-bit ADC quantization)."""

from __future__ import annotations

from dataclasses import dataclass

from sionna_link_lab.theory import bits_per_symbol


def apply_phase_noise(symbols, std_rad: float):
    """Apply i.i.d. multiplicative phase noise x * exp(j * phi), phi ~ N(0, std_rad^2)."""
    import torch

    if std_rad < 0.0:
        raise ValueError("std_rad must be non-negative.")
    if std_rad == 0.0:
        return symbols
    phi = torch.randn(symbols.shape, device=symbols.device, dtype=symbols.real.dtype) * std_rad
    rot = torch.complex(torch.cos(phi), torch.sin(phi))
    return symbols * rot


def apply_adc_quantization(symbols, num_bits: int, clip_sigma: float = 3.0):
    """Apply symmetric uniform mid-rise ADC quantization independently on I and Q rails."""
    import torch

    if num_bits < 1 or num_bits > 16:
        raise ValueError("num_bits must be between 1 and 16.")
    levels = float(2**num_bits)
    # Normalize step size to clip_sigma * std on each rail.
    real_std = torch.clamp(symbols.real.std(), min=1e-6)
    imag_std = torch.clamp(symbols.imag.std(), min=1e-6)

    def _quant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        clip = clip_sigma * scale
        step = (2.0 * clip) / levels
        clamped = torch.clamp(x, -clip, clip)
        idx = torch.floor((clamped + clip) / step)
        idx = torch.clamp(idx, 0.0, levels - 1.0)
        return -clip + (idx + 0.5) * step

    return torch.complex(_quant(symbols.real, real_std), _quant(symbols.imag, imag_std))


@dataclass(frozen=True)
class ImpairmentPoint:
    ebno_db: float
    ideal_ber: float
    impaired_ber: float


def compare_impairments(
    modulation: str = "qpsk",
    ebno_db_values: list[float] | None = None,
    bit_count: int = 100_000,
    phase_noise_std_rad: float = 0.0,
    adc_bits: int | None = None,
    seed: int = 42,
    constellation_sample_size: int = 0,
) -> list[ImpairmentPoint]:
    """Compare ideal AWGN BER against phase-noise and/or ADC-impaired BER."""
    points, _ = compare_impairments_with_constellation(
        modulation=modulation,
        ebno_db_values=ebno_db_values,
        bit_count=bit_count,
        phase_noise_std_rad=phase_noise_std_rad,
        adc_bits=adc_bits,
        seed=seed,
        constellation_sample_size=constellation_sample_size,
    )
    return points


def compare_impairments_with_constellation(
    modulation: str = "qpsk",
    ebno_db_values: list[float] | None = None,
    bit_count: int = 100_000,
    phase_noise_std_rad: float = 0.0,
    adc_bits: int | None = None,
    seed: int = 42,
    constellation_sample_size: int = 400,
) -> tuple[list[ImpairmentPoint], list[dict[str, float]]]:
    """Return impairment BER sweep points plus a sample of impaired I/Q symbols."""
    from sionna.phy import config
    from sionna.phy.channel import AWGN
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.utils import ebnodb2no

    ebno_list = ebno_db_values if ebno_db_values is not None else [0.0, 2.0, 4.0, 6.0, 8.0]
    k = bits_per_symbol(modulation)
    if bit_count % k != 0:
        raise ValueError(f"bit_count ({bit_count}) must be a multiple of {k}.")

    config.device = "cpu"
    config.seed = seed

    source = BinarySource(device="cpu")
    mapper = Mapper("qam", k, device="cpu")
    channel = AWGN(device="cpu")
    demapper = Demapper("app", "qam", k, hard_out=True, device="cpu")

    bits = source([1, bit_count])
    syms = mapper(bits)

    points: list[ImpairmentPoint] = []
    constellation: list[dict[str, float]] = []
    for idx, ebno_db in enumerate(ebno_list):
        no = ebnodb2no(ebno_db, k, 1.0, device="cpu")
        rx = channel(syms, no)
        ideal_dec = demapper(rx, no)
        ideal_ber = float((bits != ideal_dec).float().mean().item())

        imp_rx = rx
        if phase_noise_std_rad > 0.0:
            imp_rx = apply_phase_noise(imp_rx, phase_noise_std_rad)
        if adc_bits is not None:
            imp_rx = apply_adc_quantization(imp_rx, adc_bits)
        imp_dec = demapper(imp_rx, no)
        imp_ber = float((bits != imp_dec).float().mean().item())

        if constellation_sample_size > 0 and idx == len(ebno_list) - 1:
            flat = imp_rx.reshape(-1)[:constellation_sample_size]
            constellation = [
                {"i": round(float(re), 4), "q": round(float(im), 4)}
                for re, im in zip(flat.real.tolist(), flat.imag.tolist())
            ]

        points.append(
            ImpairmentPoint(
                ebno_db=float(ebno_db),
                ideal_ber=ideal_ber,
                impaired_ber=imp_ber,
            )
        )
    return points, constellation
