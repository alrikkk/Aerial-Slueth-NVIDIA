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


def apply_pa_rapp(symbols, smoothness: float = 2.0, input_backoff_db: float = 3.0):
    """Apply Rapp solid-state power amplifier AM/AM nonlinearity.

    g(A) = A / (1 + (A / A_sat)^(2p))^(1 / (2p)), normalized to unit RMS input.
    """
    import torch

    if smoothness <= 0.0:
        raise ValueError("smoothness must be positive.")
    rms = torch.clamp(torch.sqrt((symbols.abs().square()).mean()), min=1e-6)
    a_sat = rms * (10.0 ** (input_backoff_db / 20.0))
    amp = symbols.abs()
    denom = (1.0 + (amp / a_sat).pow(2.0 * smoothness)).pow(1.0 / (2.0 * smoothness))
    gain = 1.0 / denom
    return symbols * gain


def apply_cfo(symbols, cfo_rad_per_sym: float):
    """Apply linear Carrier Frequency Offset phase ramp exp(j * n * cfo_rad_per_sym)."""
    import torch

    if cfo_rad_per_sym == 0.0:
        return symbols
    flat_n = torch.arange(symbols.shape[-1], device=symbols.device, dtype=symbols.real.dtype)
    phase = flat_n * cfo_rad_per_sym
    rot = torch.complex(torch.cos(phase), torch.sin(phase))
    return symbols * rot


def apply_iq_imbalance(symbols, amp_imbalance_db: float = 0.0, phase_imbalance_deg: float = 0.0):
    """Apply receiver I/Q gain and quadrature phase mismatch."""
    import math
    import torch

    if amp_imbalance_db == 0.0 and phase_imbalance_deg == 0.0:
        return symbols
    g = 10.0 ** (amp_imbalance_db / 20.0)
    phi = math.radians(phase_imbalance_deg)
    re = symbols.real
    im = symbols.imag
    y_re = re * (1.0 + g) * 0.5
    y_im = im * (1.0 - 0.5 * (1.0 - g)) * math.cos(phi) + re * math.sin(phi) * 0.5
    return torch.complex(y_re / max(1e-6, (1.0 + g) * 0.5), y_im)


def compute_evm(ideal_symbols, impaired_symbols) -> tuple[float, float]:
    """Return ``(evm_rms_pct, evm_db)`` between ideal and impaired symbols."""
    import math
    import torch

    err_pow = (impaired_symbols - ideal_symbols).abs().square().mean().item()
    ref_pow = max(1e-12, ideal_symbols.abs().square().mean().item())
    evm_rms = math.sqrt(max(0.0, err_pow / ref_pow))
    evm_db = 20.0 * math.log10(max(evm_rms, 1e-12))
    return round(evm_rms * 100.0, 3), round(evm_db, 3)


@dataclass(frozen=True)
class ImpairmentPoint:
    ebno_db: float
    ideal_ber: float
    impaired_ber: float
    evm_pct: float = 0.0
    evm_db: float = -100.0


def compare_impairments(
    modulation: str = "qpsk",
    ebno_db_values: list[float] | None = None,
    bit_count: int = 100_000,
    phase_noise_std_rad: float = 0.0,
    adc_bits: int | None = None,
    pa_backoff_db: float | None = None,
    pa_smoothness: float = 2.0,
    cfo_rad_per_sym: float = 0.0,
    iq_amp_db: float = 0.0,
    iq_phase_deg: float = 0.0,
    seed: int = 42,
    constellation_sample_size: int = 0,
) -> list[ImpairmentPoint]:
    """Compare ideal AWGN BER against RF hardware impairments."""
    points, _ = compare_impairments_with_constellation(
        modulation=modulation,
        ebno_db_values=ebno_db_values,
        bit_count=bit_count,
        phase_noise_std_rad=phase_noise_std_rad,
        adc_bits=adc_bits,
        pa_backoff_db=pa_backoff_db,
        pa_smoothness=pa_smoothness,
        cfo_rad_per_sym=cfo_rad_per_sym,
        iq_amp_db=iq_amp_db,
        iq_phase_deg=iq_phase_deg,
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
    pa_backoff_db: float | None = None,
    pa_smoothness: float = 2.0,
    cfo_rad_per_sym: float = 0.0,
    iq_amp_db: float = 0.0,
    iq_phase_deg: float = 0.0,
    seed: int = 42,
    constellation_sample_size: int = 400,
) -> tuple[list[ImpairmentPoint], list[dict[str, float]]]:
    """Return impairment BER/EVM sweep points plus a sample of impaired I/Q symbols."""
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
    tx_syms = apply_pa_rapp(syms, smoothness=pa_smoothness, input_backoff_db=pa_backoff_db) if pa_backoff_db is not None else syms

    points: list[ImpairmentPoint] = []
    constellation: list[dict[str, float]] = []
    for idx, ebno_db in enumerate(ebno_list):
        no = ebnodb2no(ebno_db, k, 1.0, device="cpu")
        rx = channel(syms, no)
        ideal_dec = demapper(rx, no)
        ideal_ber = float((bits != ideal_dec).float().mean().item())

        imp_rx = channel(tx_syms, no) if pa_backoff_db is not None else rx
        if cfo_rad_per_sym != 0.0:
            imp_rx = apply_cfo(imp_rx, cfo_rad_per_sym)
        if phase_noise_std_rad > 0.0:
            imp_rx = apply_phase_noise(imp_rx, phase_noise_std_rad)
        if iq_amp_db != 0.0 or iq_phase_deg != 0.0:
            imp_rx = apply_iq_imbalance(imp_rx, iq_amp_db, iq_phase_deg)
        if adc_bits is not None:
            imp_rx = apply_adc_quantization(imp_rx, adc_bits)
        evm_pct, evm_db = compute_evm(syms, imp_rx)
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
                evm_pct=evm_pct,
                evm_db=evm_db,
            )
        )
    return points, constellation
