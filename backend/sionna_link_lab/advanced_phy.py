# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""6G Lab advanced PHY experiments: PAPR, OTFS, CDL MIMO, RIS, MU-MIMO, and Shaping."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

from sionna_link_lab.theory import bits_per_symbol

_ADV_LOCK = threading.Lock()


@dataclass(frozen=True)
class PaprPoint:
    threshold_db: float
    ofdm_ccdf: float
    dfts_ofdm_ccdf: float


@dataclass(frozen=True)
class PaprResult:
    fft_size: int
    modulation: str
    num_symbols: int
    ofdm_median_papr_db: float
    dfts_median_papr_db: float
    points: list[PaprPoint]


def compute_papr_ccdf(
    modulation: str = "16qam",
    fft_size: int = 64,
    num_symbols: int = 512,
    oversample: int = 4,
    seed: int = 42,
) -> PaprResult:
    """Compute exact time-domain PAPR CCDF for OFDM vs. DFT-s-OFDM."""
    import torch
    from sionna.phy import config
    from sionna.phy.mapping import BinarySource, Mapper

    k = bits_per_symbol(modulation)
    n_ifft = fft_size * oversample

    with _ADV_LOCK:
        config.device = "cpu"
        config.seed = seed
        source = BinarySource(device="cpu")
        mapper = Mapper("qam", k, device="cpu")
        bits = source([num_symbols, fft_size * k])
        syms = mapper(bits)

        def _papr_db(freq_syms: torch.Tensor) -> torch.Tensor:
            pad = torch.zeros(
                (num_symbols, n_ifft), dtype=freq_syms.dtype, device=freq_syms.device
            )
            pad[:, :fft_size] = freq_syms
            td = torch.fft.ifft(pad, dim=-1)
            power = td.abs().square()
            peak = power.max(dim=-1).values
            mean = torch.clamp(power.mean(dim=-1), min=1e-12)
            return 10.0 * torch.log10(torch.clamp(peak / mean, min=1e-12))

        ofdm_papr = _papr_db(syms)
        dfts_syms = torch.fft.fft(syms, dim=-1) / math.sqrt(fft_size)
        dfts_papr = _papr_db(dfts_syms)

    thresholds = [round(2.0 + 0.5 * i, 2) for i in range(21)]
    points = [
        PaprPoint(
            threshold_db=t,
            ofdm_ccdf=float((ofdm_papr > t).float().mean().item()),
            dfts_ofdm_ccdf=float((dfts_papr > t).float().mean().item()),
        )
        for t in thresholds
    ]
    return PaprResult(
        fft_size=fft_size,
        modulation=modulation.lower(),
        num_symbols=num_symbols,
        ofdm_median_papr_db=round(float(ofdm_papr.median().item()), 3),
        dfts_median_papr_db=round(float(dfts_papr.median().item()), 3),
        points=points,
    )


@dataclass(frozen=True)
class OtfsPoint:
    ebno_db: float
    otfs_ber: float
    ofdm_ber: float


@dataclass(frozen=True)
class OtfsResult:
    modulation: str
    m_subcarriers: int
    n_slots: int
    speed_mps: float
    runtime_seconds: float
    points: list[OtfsPoint]


def run_otfs_sweep(
    modulation: str = "qpsk",
    ebno_db_values: list[float] | None = None,
    m_subcarriers: int = 32,
    n_slots: int = 8,
    num_frames: int = 40,
    speed_mps: float = 120.0,
    seed: int = 42,
) -> OtfsResult:
    """Compare OTFS (2D ISFFT/SFFT) vs. OFDM over a doubly-selective Rayleigh channel."""
    import torch
    from sionna.phy import config
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.utils import ebnodb2no

    ebno_list = ebno_db_values or [0.0, 4.0, 8.0, 12.0, 16.0]
    k = bits_per_symbol(modulation)
    t0 = time.perf_counter()

    with _ADV_LOCK:
        config.device = "cpu"
        config.seed = seed
        source = BinarySource(device="cpu")
        mapper = Mapper("qam", k, device="cpu")
        demapper = Demapper("app", "qam", k, hard_out=True, device="cpu")
        bits = source([num_frames, m_subcarriers * n_slots * k])
        syms = mapper(bits).reshape(num_frames, m_subcarriers, n_slots)
        # OTFS ISFFT: delay-Doppler -> time-frequency
        x_tf_otfs = torch.fft.ifft(torch.fft.fft(syms, dim=1), dim=2) * math.sqrt(n_slots / m_subcarriers)
        inv_s2 = 1.0 / math.sqrt(2.0)

        def _cgauss(shape):
            return torch.complex(torch.randn(shape), torch.randn(shape)) * inv_s2

        # Doubly-selective time-frequency channel with Doppler drift proportional to speed_mps
        doppler_phase = torch.linspace(0.0, 0.015 * speed_mps, n_slots).reshape(1, 1, n_slots)
        h_base = _cgauss((num_frames, m_subcarriers, 1))
        h_tf = h_base * torch.complex(torch.cos(doppler_phase), torch.sin(doppler_phase))
        h_pow = torch.clamp(h_tf.abs().square(), min=1e-12)

        points: list[OtfsPoint] = []
        for ebno_db in ebno_list:
            no = ebnodb2no(ebno_db, k, 1.0, device="cpu")
            n_std = torch.sqrt(no)
            # OFDM baseline
            y_ofdm = h_tf * syms + _cgauss(syms.shape) * n_std
            eq_ofdm = (y_ofdm / h_tf).reshape(num_frames, -1)
            no_ofdm = (no / h_pow).reshape(num_frames, -1)
            ber_ofdm = float((bits != demapper(eq_ofdm, no_ofdm)).float().mean().item())
            # OTFS path
            y_otfs = h_tf * x_tf_otfs + _cgauss(x_tf_otfs.shape) * n_std
            eq_tf = y_otfs / h_tf
            x_dd = torch.fft.ifft(torch.fft.fft(eq_tf, dim=2), dim=1) * math.sqrt(m_subcarriers / n_slots)
            no_otfs = (no / h_pow).mean(dim=(1, 2), keepdim=True).expand_as(x_dd).reshape(num_frames, -1)
            ber_otfs = float((bits != demapper(x_dd.reshape(num_frames, -1), no_otfs)).float().mean().item())
            points.append(OtfsPoint(ebno_db=float(ebno_db), otfs_ber=ber_otfs, ofdm_ber=ber_ofdm))

    return OtfsResult(
        modulation=modulation.lower(),
        m_subcarriers=m_subcarriers,
        n_slots=n_slots,
        speed_mps=speed_mps,
        runtime_seconds=round(time.perf_counter() - t0, 4),
        points=points,
    )


@dataclass(frozen=True)
class CdlPoint:
    ebno_db: float
    ber: float


@dataclass(frozen=True)
class CdlResult:
    cdl_model: str
    modulation: str
    speed_mps: float
    runtime_seconds: float
    points: list[CdlPoint]


def run_cdl_mimo_sweep(
    modulation: str = "qpsk",
    cdl_model: str = "A",
    ebno_db_values: list[float] | None = None,
    batch_size: int = 8,
    speed_mps: float = 3.0,
    seed: int = 42,
) -> CdlResult:
    """Run a 3GPP TR 38.901 CDL (A-E) spatial 1x2 SIMO-OFDM sweep with Sionna."""
    import numpy as np
    from sionna.phy import config
    from sionna.phy.channel import OFDMChannel
    from sionna.phy.channel.tr38901 import CDL, PanelArray
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.mimo import StreamManagement
    from sionna.phy.ofdm import (
        LMMSEEqualizer,
        RemoveNulledSubcarriers,
        ResourceGrid,
        ResourceGridMapper,
    )
    from sionna.phy.utils import ebnodb2no

    if cdl_model not in ("A", "B", "C", "D", "E"):
        raise ValueError("cdl_model must be one of A, B, C, D, E.")
    ebno_list = ebno_db_values or [0.0, 5.0, 10.0, 15.0]
    k = bits_per_symbol(modulation)
    t0 = time.perf_counter()

    with _ADV_LOCK:
        config.device = "cpu"
        config.seed = seed
        rg = ResourceGrid(
            num_ofdm_symbols=14,
            fft_size=64,
            subcarrier_spacing=30e3,
            num_tx=1,
            num_streams_per_tx=1,
            cyclic_prefix_length=6,
            num_guard_carriers=(5, 6),
            dc_null=True,
            pilot_pattern="kronecker",
            pilot_ofdm_symbol_indices=[2, 11],
            device="cpu",
        )
        ut_array = PanelArray(
            num_rows_per_panel=1, num_cols_per_panel=1,
            polarization="single", polarization_type="V",
            antenna_pattern="omni", carrier_frequency=3.5e9, device="cpu",
        )
        bs_array = PanelArray(
            num_rows_per_panel=1, num_cols_per_panel=2,
            polarization="single", polarization_type="V",
            antenna_pattern="omni", carrier_frequency=3.5e9, device="cpu",
        )
        cdl = CDL(
            model=cdl_model,
            delay_spread=100e-9,
            carrier_frequency=3.5e9,
            ut_array=ut_array,
            bs_array=bs_array,
            direction="uplink",
            min_speed=speed_mps,
            max_speed=speed_mps,
            device="cpu",
        )
        channel = OFDMChannel(cdl, rg, normalize_channel=True, return_channel=True, device="cpu")
        source = BinarySource(device="cpu")
        mapper = Mapper("qam", k, device="cpu")
        rg_mapper = ResourceGridMapper(rg, device="cpu")
        remove_nulled = RemoveNulledSubcarriers(rg, device="cpu")
        sm = StreamManagement(np.array([[1]]), 1)
        lmmse_eq = LMMSEEqualizer(rg, sm, device="cpu")
        demapper = Demapper("app", "qam", k, hard_out=True, device="cpu")

        num_bits = int(rg.num_data_symbols) * k
        bits = source([batch_size, 1, 1, num_bits])
        x_rg = rg_mapper(mapper(bits))
        points: list[CdlPoint] = []
        for ebno_db in ebno_list:
            no = ebnodb2no(ebno_db, k, 1.0, resource_grid=rg, device="cpu")
            y, h_freq = channel(x_rg, no)
            x_hat, no_eff = lmmse_eq(y, remove_nulled(h_freq), 0.0, no)
            ber = float((bits != demapper(x_hat, no_eff)).float().mean().item())
            points.append(CdlPoint(ebno_db=float(ebno_db), ber=ber))

    return CdlResult(
        cdl_model=cdl_model,
        modulation=modulation.lower(),
        speed_mps=speed_mps,
        runtime_seconds=round(time.perf_counter() - t0, 4),
        points=points,
    )


@dataclass(frozen=True)
class RisPoint:
    ebno_db: float
    random_ris_ber: float
    coherent_ris_ber: float


@dataclass(frozen=True)
class RisResult:
    num_elements: int
    modulation: str
    points: list[RisPoint]


def run_ris_sweep(
    modulation: str = "qpsk",
    num_elements: int = 32,
    ebno_db_values: list[float] | None = None,
    bit_count: int = 60_000,
    seed: int = 42,
) -> RisResult:
    """Compare random vs. coherently phase-aligned RIS (BS -> RIS -> UE)."""
    import torch
    from sionna.phy import config
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.utils import ebnodb2no

    ebno_list = ebno_db_values or [-10.0, -5.0, 0.0, 5.0, 10.0]
    k = bits_per_symbol(modulation)
    if bit_count % k != 0:
        raise ValueError(f"bit_count ({bit_count}) must be a multiple of {k}.")
    inv_s2 = 1.0 / math.sqrt(2.0)

    with _ADV_LOCK:
        config.device = "cpu"
        config.seed = seed
        source = BinarySource(device="cpu")
        mapper = Mapper("qam", k, device="cpu")
        demapper = Demapper("app", "qam", k, hard_out=True, device="cpu")
        bits = source([1, bit_count])
        syms = mapper(bits).reshape(-1)
        n_sym = syms.shape[0]

        def _cg(shape):
            return torch.complex(torch.randn(shape), torch.randn(shape)) * inv_s2

        # Normalized cascaded channels normalized by 1/sqrt(N)
        g = _cg((n_sym, num_elements))
        h = _cg((n_sym, num_elements))
        prod = g * h
        h_coherent = prod.abs().sum(dim=-1) / math.sqrt(num_elements)
        rand_phi = torch.rand(prod.shape) * (2.0 * math.pi)
        h_random = (prod * torch.complex(torch.cos(rand_phi), torch.sin(rand_phi))).sum(dim=-1) / math.sqrt(num_elements)

        points: list[RisPoint] = []
        for ebno_db in ebno_list:
            no = ebnodb2no(ebno_db, k, 1.0, device="cpu")
            n_std = torch.sqrt(no)
            # Random RIS
            y_r = h_random * syms + _cg((n_sym,)) * n_std
            no_r = no / torch.clamp(h_random.abs().square(), min=1e-12)
            ber_r = float((bits != demapper((y_r / h_random).reshape(1, -1), no_r.reshape(1, -1))).float().mean().item())
            # Coherent RIS
            y_c = h_coherent * syms + _cg((n_sym,)) * n_std
            no_c = no / torch.clamp(h_coherent.abs().square(), min=1e-12)
            ber_c = float((bits != demapper((y_c / h_coherent).reshape(1, -1), no_c.reshape(1, -1))).float().mean().item())
            points.append(RisPoint(ebno_db=float(ebno_db), random_ris_ber=ber_r, coherent_ris_ber=ber_c))

    return RisResult(num_elements=num_elements, modulation=modulation.lower(), points=points)


@dataclass(frozen=True)
class MuMimoPoint:
    snr_db: float
    zf_sum_rate_bps_hz: float
    mmse_sum_rate_bps_hz: float


@dataclass(frozen=True)
class MuMimoResult:
    num_users: int
    seed: int
    points: list[MuMimoPoint]


def run_mu_mimo_sweep(
    snr_db_values: list[float] | None = None,
    num_trials: int = 2000,
    seed: int = 42,
) -> MuMimoResult:
    """Compare 2-user MU-MIMO ZF vs. regularized MMSE downlink sum-rate (bps/Hz)."""
    import torch

    snr_list = snr_db_values or [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    g = torch.Generator().manual_seed(seed)
    inv_s2 = 1.0 / math.sqrt(2.0)
    h = torch.complex(
        torch.randn((num_trials, 2, 2), generator=g),
        torch.randn((num_trials, 2, 2), generator=g),
    ) * inv_s2
    h_h = h.conj().transpose(-2, -1)
    eye = torch.eye(2, dtype=h.dtype)

    points: list[MuMimoPoint] = []
    for snr_db in snr_list:
        p = 10.0 ** (snr_db / 10.0)
        # ZF precoder W = H^H (H H^H)^{-1}, unit total TX power
        hh = torch.matmul(h, h_h)
        w_zf = torch.matmul(h_h, torch.linalg.inv(hh + 1e-6 * eye))
        w_zf = w_zf / torch.clamp(torch.linalg.matrix_norm(w_zf, ord="fro", keepdim=True), min=1e-6)
        hw_zf = torch.matmul(h, w_zf)
        sig_zf = hw_zf.diagonal(dim1=-2, dim2=-1).abs().square() * p
        tot_zf = hw_zf.abs().square().sum(dim=-1) * p
        int_zf = torch.clamp(tot_zf - sig_zf, min=0.0)
        rate_zf = float(torch.log2(1.0 + sig_zf / (1.0 + int_zf)).sum(dim=-1).mean().item())

        # MMSE (RZF) precoder W = H^H (H H^H + (K/P) I)^{-1}
        reg = (2.0 / p) * eye
        w_mmse = torch.matmul(h_h, torch.linalg.inv(hh + reg))
        w_mmse = w_mmse / torch.clamp(torch.linalg.matrix_norm(w_mmse, ord="fro", keepdim=True), min=1e-6)
        hw_mm = torch.matmul(h, w_mmse)
        sig_mm = hw_mm.diagonal(dim1=-2, dim2=-1).abs().square() * p
        tot_mm = hw_mm.abs().square().sum(dim=-1) * p
        int_mm = torch.clamp(tot_mm - sig_mm, min=0.0)
        rate_mm = float(torch.log2(1.0 + sig_mm / (1.0 + int_mm)).sum(dim=-1).mean().item())

        points.append(
            MuMimoPoint(
                snr_db=float(snr_db),
                zf_sum_rate_bps_hz=round(rate_zf, 4),
                mmse_sum_rate_bps_hz=round(rate_mm, 4),
            )
        )

    return MuMimoResult(num_users=2, seed=seed, points=points)


@dataclass(frozen=True)
class ShapingResult:
    train_steps: int
    uniform_ber_at_ebno: float
    shaped_ber_at_ebno: float
    ebno_db: float
    learned_constellation: list[dict[str, float]]


def run_geometric_shaping_benchmark(
    ebno_db: float = 10.0,
    train_steps: int = 120,
    eval_symbols: int = 8000,
    seed: int = 42,
) -> ShapingResult:
    """Train a 16-point geometric constellation on AWGN vs. uniform 16-QAM."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    m = 16
    bits_per_sym = 4
    no = 10.0 ** (-ebno_db / 10.0) / bits_per_sym
    n_std = math.sqrt(no / 2.0)

    # Gray-coded uniform 16-QAM baseline
    pam = torch.tensor([-3.0, -1.0, 1.0, 3.0]) / math.sqrt(10.0)
    grid = torch.stack(
        [torch.stack([a, b]) for a in pam for b in pam], dim=0
    )

    # Trainable 16-point constellation + compact MLP detector
    pts_param = nn.Parameter(grid.clone() + 0.05 * torch.randn_like(grid))
    det = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, m))
    opt = torch.optim.Adam([pts_param, *det.parameters()], lr=0.02)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(train_steps):
        idx = torch.randint(0, m, (512,))
        norm_pts = pts_param / torch.clamp(torch.sqrt(pts_param.square().sum(dim=-1).mean()), min=1e-6)
        tx = norm_pts[idx]
        rx = tx + torch.randn_like(tx) * n_std
        loss = loss_fn(det(rx), idx)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        idx = torch.randint(0, m, (eval_symbols,))
        # Uniform 16-QAM ML SER/approx-BER
        tx_u = grid[idx]
        rx_u = tx_u + torch.randn_like(tx_u) * n_std
        d_u = torch.cdist(rx_u, grid)
        pred_u = d_u.argmin(dim=-1)
        uniform_ser = float((pred_u != idx).float().mean().item())

        # Learned shaped constellation ML SER/approx-BER
        norm_pts = pts_param / torch.clamp(torch.sqrt(pts_param.square().sum(dim=-1).mean()), min=1e-6)
        tx_s = norm_pts[idx]
        rx_s = tx_s + torch.randn_like(tx_s) * n_std
        pred_s = det(rx_s).argmax(dim=-1)
        shaped_ser = float((pred_s != idx).float().mean().item())

        constellation = [
            {"i": round(float(p[0]), 4), "q": round(float(p[1]), 4)} for p in norm_pts.tolist()
        ]

    return ShapingResult(
        train_steps=train_steps,
        uniform_ber_at_ebno=round(uniform_ser / bits_per_sym, 6),
        shaped_ber_at_ebno=round(shaped_ser / bits_per_sym, 6),
        ebno_db=ebno_db,
        learned_constellation=constellation,
    )
