# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""2x2 MIMO Alamouti STBC vs. SISO Rayleigh diversity simulator (CPU)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from sionna_link_lab.theory import bits_per_symbol

_MIMO_LOCK = threading.Lock()


@dataclass(frozen=True)
class MimoPoint:
    ebno_db: float
    siso_ber: float
    alamouti_2x2_ber: float
    spatial_mux_2x2_ber: float = 0.0
    lmmse_mux_2x2_ber: float = 0.0


@dataclass(frozen=True)
class MimoSweepResult:
    modulation: str
    bit_count: int
    seed: int
    runtime_seconds: float
    points: list[MimoPoint]
    mean_cond_number: float = 1.0


def run_alamouti_2x2_sweep(
    modulation: str = "qpsk",
    ebno_db_values: list[float] | None = None,
    bit_count: int = 80_000,
    seed: int = 42,
) -> MimoSweepResult:
    """Compare SISO Rayleigh flat fading against 2x2 Alamouti STBC (MRC).

    Uses unit total transmit power across the two TX antennas (each symbol scaled
    by ``1/sqrt(2)``) so the BER improvement reflects pure spatial diversity gain
    (diversity order 4 vs. 1) at equal total ``Eb/N0``.
    """
    import torch
    from sionna.phy import config
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.utils import ebnodb2no

    ebno_list = ebno_db_values if ebno_db_values is not None else [0.0, 3.0, 6.0, 9.0, 12.0]
    k = bits_per_symbol(modulation)
    if bit_count % (2 * k) != 0:
        raise ValueError(f"bit_count ({bit_count}) must be a multiple of {2 * k} for 2x2 Alamouti.")

    device = "cpu"
    t0 = time.perf_counter()

    with _MIMO_LOCK:
        config.device = device
        config.seed = seed

        source = BinarySource(device=device)
        mapper = Mapper("qam", k, device=device)
        demapper = Demapper("app", "qam", k, hard_out=True, device=device)

        bits = source([1, bit_count])
        syms = mapper(bits).reshape(-1)
        # Pair consecutive symbols for Alamouti 2-slot space-time encoding: [s0, s1]
        s0 = syms[0::2]
        s1 = syms[1::2]
        num_pairs = s0.shape[0]
        inv_sqrt2 = 1.0 / (2.0**0.5)

        def _cgauss(shape: tuple[int, ...]) -> torch.Tensor:
            r = torch.randn(shape, device=device, dtype=s0.real.dtype)
            i = torch.randn(shape, device=device, dtype=s0.real.dtype)
            return torch.complex(r, i) * inv_sqrt2

        # Complex Rayleigh channels (constant over each 2-slot Alamouti block):
        # 2 RX x 2 TX
        h11 = _cgauss((num_pairs,))
        h12 = _cgauss((num_pairs,))
        h21 = _cgauss((num_pairs,))
        h22 = _cgauss((num_pairs,))

        # Effective gain squared summed across all 4 independent paths
        h_norm_sq = torch.clamp(
            h11.abs().square() + h12.abs().square() + h21.abs().square() + h22.abs().square(),
            min=1e-12,
        )
        h_siso_sq = torch.clamp(h11.abs().square(), min=1e-12)
        h_mat = torch.stack(
            [torch.stack([h11, h12], dim=-1), torch.stack([h21, h22], dim=-1)],
            dim=-2,
        )
        svals = torch.linalg.svdvals(h_mat)
        cond_nums = svals[:, 0] / torch.clamp(svals[:, 1], min=1e-6)
        mean_cond = round(float(torch.clamp(cond_nums, max=1e3).mean().item()), 3)

        points: list[MimoPoint] = []
        for ebno_db in ebno_list:
            no = ebnodb2no(ebno_db, k, 1.0, device=device)
            noise_std = torch.sqrt(no)

            # SISO baseline (TX1 -> RX1)
            n_siso = _cgauss((syms.shape[0],)) * noise_std
            h_siso_sym = h11.repeat_interleave(2)
            y_siso = h_siso_sym * syms + n_siso
            eq_siso = (y_siso / h_siso_sym).reshape(1, -1)
            no_siso = (no / h_siso_sq.repeat_interleave(2)).reshape(1, -1)
            dec_siso = demapper(eq_siso, no_siso)
            siso_ber = float((bits != dec_siso).float().mean().item())

            # 2x2 Alamouti STBC (each TX sends at half power: inv_sqrt2)
            r1_t1 = (h11 * s0 + h12 * s1) * inv_sqrt2 + _cgauss((num_pairs,)) * noise_std
            r1_t2 = (-h11 * s1.conj() + h12 * s0.conj()) * inv_sqrt2 + _cgauss((num_pairs,)) * noise_std
            r2_t1 = (h21 * s0 + h22 * s1) * inv_sqrt2 + _cgauss((num_pairs,)) * noise_std
            r2_t2 = (-h21 * s1.conj() + h22 * s0.conj()) * inv_sqrt2 + _cgauss((num_pairs,)) * noise_std

            # Maximum-ratio Alamouti combining
            z0 = (
                h11.conj() * r1_t1
                + h12 * r1_t2.conj()
                + h21.conj() * r2_t1
                + h22 * r2_t2.conj()
            ) * (2.0**0.5) / h_norm_sq
            z1 = (
                h12.conj() * r1_t1
                - h11 * r1_t2.conj()
                + h22.conj() * r2_t1
                - h21 * r2_t2.conj()
            ) * (2.0**0.5) / h_norm_sq

            combined = torch.empty_like(syms)
            combined[0::2] = z0
            combined[1::2] = z1
            # Effective noise variance after combining with half TX power per antenna:
            # no_eff = 2 * no / sum(|h_ij|^2)
            no_eff = (2.0 * no / h_norm_sq).repeat_interleave(2).reshape(1, -1)
            dec_mimo = demapper(combined.reshape(1, -1), no_eff)
            mimo_ber = float((bits != dec_mimo).float().mean().item())

            # 2x2 Spatial Multiplexing with ZF equalization (2x rate, lower diversity)
            y1_sm = (h11 * s0 + h12 * s1) * inv_sqrt2 + _cgauss((num_pairs,)) * noise_std
            y2_sm = (h21 * s0 + h22 * s1) * inv_sqrt2 + _cgauss((num_pairs,)) * noise_std
            det = h11 * h22 - h12 * h21
            det_safe = torch.where(det.abs() < 1e-6, torch.full_like(det, 1e-6), det)
            # Effective H^{-1} scaled for inv_sqrt2 transmit power per antenna
            sqrt2 = 2.0**0.5
            x0_hat = (h22 * y1_sm - h12 * y2_sm) * (sqrt2 / det_safe)
            x1_hat = (-h21 * y1_sm + h11 * y2_sm) * (sqrt2 / det_safe)
            det_sq = torch.clamp(det_safe.abs().square(), min=1e-12)
            no_sm0 = (2.0 * no * (h22.abs().square() + h12.abs().square())) / det_sq
            no_sm1 = (2.0 * no * (h21.abs().square() + h11.abs().square())) / det_sq
            sm_syms = torch.empty_like(syms)
            sm_syms[0::2] = x0_hat
            sm_syms[1::2] = x1_hat
            no_sm = torch.empty_like(no_sm0.repeat_interleave(2))
            no_sm[0::2] = no_sm0
            no_sm[1::2] = no_sm1
            dec_sm = demapper(sm_syms.reshape(1, -1), no_sm.reshape(1, -1))
            spatial_mux_ber = float((bits != dec_sm).float().mean().item())

            # 2x2 Spatial Multiplexing with LMMSE equalization:
            # W = (H_eff^H H_eff + no * I)^{-1} H_eff^H, H_eff = H / sqrt(2)
            h_eff = h_mat * inv_sqrt2
            h_eff_h = h_eff.conj().transpose(-2, -1)
            gram = torch.matmul(h_eff_h, h_eff) + no * torch.eye(2, device=device, dtype=h_eff.dtype)
            w_lmmse = torch.linalg.solve(gram, h_eff_h)
            y_vec = torch.stack([y1_sm, y2_sm], dim=-1).unsqueeze(-1)
            x_lmmse = torch.matmul(w_lmmse, y_vec).squeeze(-1)
            w_gain = torch.matmul(w_lmmse, h_eff).diagonal(dim1=-2, dim2=-1).real
            w_gain = torch.clamp(w_gain, min=1e-6)
            x_lmmse_unb = x_lmmse / w_gain
            w_noise = w_lmmse.abs().square().sum(dim=-1)
            no_lmmse = (no * w_noise) / w_gain.square()
            lm_syms = torch.empty_like(syms)
            lm_syms[0::2] = x_lmmse_unb[:, 0]
            lm_syms[1::2] = x_lmmse_unb[:, 1]
            no_lm = torch.empty_like(no_lmmse.reshape(-1))
            no_lm[0::2] = no_lmmse[:, 0]
            no_lm[1::2] = no_lmmse[:, 1]
            dec_lm = demapper(lm_syms.reshape(1, -1), no_lm.reshape(1, -1))
            lmmse_mux_ber = float((bits != dec_lm).float().mean().item())

            points.append(
                MimoPoint(
                    ebno_db=float(ebno_db),
                    siso_ber=siso_ber,
                    alamouti_2x2_ber=mimo_ber,
                    spatial_mux_2x2_ber=spatial_mux_ber,
                    lmmse_mux_2x2_ber=lmmse_mux_ber,
                )
            )

    return MimoSweepResult(
        modulation=modulation.lower(),
        bit_count=bit_count,
        seed=seed,
        runtime_seconds=round(time.perf_counter() - t0, 4),
        points=points,
        mean_cond_number=mean_cond,
    )
