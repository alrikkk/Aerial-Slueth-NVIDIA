# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""OFDM + 3GPP TR 38.901 TDL multipath link simulator (CPU)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Literal

from sionna_link_lab.theory import bits_per_symbol

TdlModel = Literal["A", "B", "C"]
CsiMode = Literal["perfect", "ls", "lmmse"]

_OFDM_LOCK = threading.Lock()


@dataclass(frozen=True)
class OfdmPoint:
    ebno_db: float
    bit_count: int
    error_count: int
    ber: float


@dataclass(frozen=True)
class OfdmSweepResult:
    modulation: str
    tdl_model: TdlModel
    delay_spread_ns: float
    carrier_frequency_ghz: float
    speed_mps: float
    perfect_csi: bool
    seed: int
    points: list[OfdmPoint]
    runtime_seconds: float
    csi_mode: CsiMode = "perfect"


def run_ofdm_tdl_sweep(
    modulation: str = "qpsk",
    tdl_model: TdlModel = "A",
    ebno_db_values: list[float] | None = None,
    batch_size: int = 32,
    delay_spread_ns: float = 100.0,
    carrier_frequency_ghz: float = 3.5,
    speed_mps: float = 3.0,
    perfect_csi: bool = True,
    csi_mode: CsiMode | None = None,
    scs_khz: float = 30.0,
    cp_length: int = 6,
    seed: int = 42,
) -> OfdmSweepResult:
    """Run a seeded SISO OFDM sweep over a 3GPP TDL-A/B/C multipath channel.

    Uses a compact 64-subcarrier, 14-symbol NR-like slot grid so sweeps run
    comfortably on laptop CPUs while exercising real frequency-selective fading,
    cyclic prefix, pilots, and LMMSE equalization.
    """
    import numpy as np
    from sionna.phy import config
    from sionna.phy.channel import OFDMChannel
    from sionna.phy.channel.tr38901 import TDL
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.mimo import StreamManagement
    from sionna.phy.ofdm import (
        LMMSEEqualizer,
        LSChannelEstimator,
        RemoveNulledSubcarriers,
        ResourceGrid,
        ResourceGridMapper,
    )
    from sionna.phy.utils import ebnodb2no

    if tdl_model not in ("A", "B", "C"):
        raise ValueError(f"Unsupported TDL model '{tdl_model}'. Choose A, B, or C.")

    resolved_csi: CsiMode = (
        csi_mode if csi_mode is not None else ("perfect" if perfect_csi else "ls")
    )
    if resolved_csi not in ("perfect", "ls", "lmmse"):
        raise ValueError(f"Unsupported csi_mode '{resolved_csi}'. Choose perfect, ls, or lmmse.")
    is_perfect = resolved_csi == "perfect"

    ebno_list = ebno_db_values if ebno_db_values is not None else [0.0, 5.0, 10.0, 15.0]
    k = bits_per_symbol(modulation)
    device = "cpu"
    t0 = time.perf_counter()

    with _OFDM_LOCK:
        config.device = device
        config.seed = seed

        rg = ResourceGrid(
            num_ofdm_symbols=14,
            fft_size=64,
            subcarrier_spacing=scs_khz * 1e3,
            num_tx=1,
            num_streams_per_tx=1,
            cyclic_prefix_length=cp_length,
            num_guard_carriers=(5, 6),
            dc_null=True,
            pilot_pattern="kronecker",
            pilot_ofdm_symbol_indices=[2, 11],
            device=device,
        )
        source = BinarySource(device=device)
        mapper = Mapper("qam", k, device=device)
        rg_mapper = ResourceGridMapper(rg, device=device)
        tdl = TDL(
            model=tdl_model,
            delay_spread=delay_spread_ns * 1e-9,
            carrier_frequency=carrier_frequency_ghz * 1e9,
            min_speed=speed_mps,
            max_speed=speed_mps,
            device=device,
        )
        channel = OFDMChannel(
            tdl,
            rg,
            normalize_channel=True,
            return_channel=True,
            device=device,
        )
        remove_nulled = RemoveNulledSubcarriers(rg, device=device)
        sm = StreamManagement(np.array([[1]]), 1)
        interp_type = "lin_time_avg" if resolved_csi == "lmmse" else "nn"
        ls_est = LSChannelEstimator(rg, interpolation_type=interp_type, device=device)
        lmmse_eq = LMMSEEqualizer(rg, sm, device=device)
        demapper = Demapper("app", "qam", k, hard_out=True, device=device)

        num_data_bits = int(rg.num_data_symbols) * k
        bits = source([batch_size, 1, 1, num_data_bits])
        x_rg = rg_mapper(mapper(bits))
        total_bits = int(bits.numel())

        points: list[OfdmPoint] = []
        for ebno_db in ebno_list:
            no = ebnodb2no(ebno_db, k, 1.0, resource_grid=rg, device=device)
            y, h_freq = channel(x_rg, no)
            if is_perfect:
                h_hat = remove_nulled(h_freq)
                err_var = 0.0
            else:
                h_hat, err_var = ls_est(y, no)
            x_hat, no_eff = lmmse_eq(y, h_hat, err_var, no)
            decoded = demapper(x_hat, no_eff)
            errors = int((bits != decoded).sum().item())
            points.append(
                OfdmPoint(
                    ebno_db=float(ebno_db),
                    bit_count=total_bits,
                    error_count=errors,
                    ber=errors / total_bits,
                )
            )

    return OfdmSweepResult(
        modulation=modulation.lower(),
        tdl_model=tdl_model,
        delay_spread_ns=delay_spread_ns,
        carrier_frequency_ghz=carrier_frequency_ghz,
        speed_mps=speed_mps,
        perfect_csi=is_perfect,
        csi_mode=resolved_csi,
        seed=seed,
        points=points,
        runtime_seconds=round(time.perf_counter() - t0, 4),
    )
