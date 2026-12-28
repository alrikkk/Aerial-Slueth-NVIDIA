# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""CUDA / NVIDIA GPU simulation runner for Windows/Linux CUDA hosts.

Kept separate from ``simulator.py`` so Mac CPU runs remain isolated and
reproducible. On non-CUDA machines, ``run_with_fallback`` delegates to the
CPU simulator while ``run_gpu_simulation`` fails loudly with setup guidance.
"""

from __future__ import annotations

import importlib.util
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from sionna_link_lab.models import (
    LDPC_CODE_BITS,
    LDPC_CODE_RATE,
    LDPC_INFO_BITS,
    MAX_ADAPTIVE_BITS,
    SimulationRequest,
    SimulationRun,
    SweepPoint,
)
from sionna_link_lab.simulator import _error_warning, collect_package_versions, run_simulation
from sionna_link_lab.theory import binomial_std, bits_per_symbol, theoretical_ber

_GPU_LOCK = threading.Lock()


@dataclass(frozen=True)
class NvidiaEnvironment:
    """Snapshot of optional NVIDIA/CUDA capabilities on the current host."""

    cuda_available: bool
    torch_cuda_version: str | None
    gpu_name: str | None
    gpu_memory_gb: float | None
    sionna_rt_installed: bool
    pyaerial_installed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def probe_nvidia_environment() -> NvidiaEnvironment:
    """Inspect CUDA, Sionna RT, and pyAerial availability without crashing."""
    cuda_available = False
    torch_cuda_version: str | None = None
    gpu_name: str | None = None
    gpu_memory_gb: float | None = None

    if importlib.util.find_spec("torch") is not None:
        import torch

        torch_cuda_version = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_memory_gb = round(props.total_memory / (1024**3), 2)

    return NvidiaEnvironment(
        cuda_available=cuda_available,
        torch_cuda_version=torch_cuda_version,
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_memory_gb,
        sionna_rt_installed=importlib.util.find_spec("sionna.rt") is not None,
        pyaerial_installed=importlib.util.find_spec("aerial") is not None,
    )


def run_gpu_simulation(request: SimulationRequest, device: str = "cuda") -> SimulationRun:
    """Execute a seeded Sionna PHY sweep on a CUDA-enabled NVIDIA GPU.

    Raises
    ------
    RuntimeError
        If CUDA is not available in the current PyTorch environment.
    """
    import torch
    from sionna.phy import config
    from sionna.phy.channel import AWGN
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.utils import ebnodb2no

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available on this host. "
            "Use windows_gpu_setup.md to install CUDA-enabled PyTorch on Windows/Linux, "
            "or call run_with_fallback(request) to execute on CPU."
        )

    start_time = time.perf_counter()
    k = bits_per_symbol(request.modulation)
    is_ldpc = request.coding == "ldpc"
    is_rayleigh = request.channel == "rayleigh"

    max_bits_cap = (
        request.max_bits
        if request.max_bits is not None
        else min(request.bit_count * 10, MAX_ADAPTIVE_BITS)
    )

    with _GPU_LOCK:
        config.device = device
        config.seed = request.seed

        source = BinarySource(device=device)
        mapper = Mapper("qam", k, device=device)
        awgn = AWGN(device=device)

        if is_ldpc:
            from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder

            coderate = LDPC_CODE_RATE
            num_codewords = request.bit_count // LDPC_INFO_BITS
            encoder = LDPC5GEncoder(
                k=LDPC_INFO_BITS,
                n=LDPC_CODE_BITS,
                num_bits_per_symbol=k,
                device=device,
            )
            decoder = LDPC5GDecoder(
                encoder,
                hard_out=True,
                return_infobits=True,
                num_iter=20,
                device=device,
            )
            demapper = Demapper("app", "qam", k, hard_out=False, device=device)

            def _make_batch() -> tuple[torch.Tensor, torch.Tensor]:
                b = source([num_codewords, LDPC_INFO_BITS])
                return b, mapper(encoder(b))

        else:
            coderate = 1.0
            demapper = Demapper("app", "qam", k, hard_out=True, device=device)

            def _make_batch() -> tuple[torch.Tensor, torch.Tensor]:
                b = source([1, request.bit_count])
                return b, mapper(b)

        def _transmit_and_decode(
            symbols: torch.Tensor, no: torch.Tensor
        ) -> torch.Tensor:
            if is_rayleigh:
                real = torch.randn(symbols.shape, device=device, dtype=symbols.real.dtype)
                imag = torch.randn(symbols.shape, device=device, dtype=symbols.real.dtype)
                h = torch.complex(real, imag) / (2.0**0.5)
                faded = h * symbols
                received = awgn(faded, no)
                h_power = torch.clamp(h.real.square() + h.imag.square(), min=1e-12)
                equalized = received / h
                no_eff = no / h_power
            else:
                equalized = awgn(symbols, no)
                no_eff = no

            if is_ldpc:
                return decoder(demapper(equalized, no_eff))
            return demapper(equalized, no_eff)

        fixed_batch = _make_batch() if request.target_errors is None else None
        points: list[SweepPoint] = []
        warnings: list[str] = []

        for ebno_db in request.ebno_points():
            no = ebnodb2no(ebno_db, k, coderate, device=device)
            total_bits = 0
            total_errors = 0

            if fixed_batch is not None:
                bits, symbols = fixed_batch
                decoded = _transmit_and_decode(symbols, no)
                total_bits = int(bits.numel())
                total_errors = int((bits != decoded).sum().item())
            else:
                assert request.target_errors is not None
                while total_errors < request.target_errors and total_bits < max_bits_cap:
                    bits, symbols = _make_batch()
                    decoded = _transmit_and_decode(symbols, no)
                    total_bits += int(bits.numel())
                    total_errors += int((bits != decoded).sum().item())

            observed = total_errors / total_bits
            theory = theoretical_ber(request.modulation, ebno_db, channel=request.channel)
            sigma = binomial_std(theory, total_bits)
            warning = _error_warning(total_errors, ebno_db)
            if warning:
                warnings.append(warning)

            points.append(
                SweepPoint(
                    ebno_db=ebno_db,
                    bit_count=total_bits,
                    error_count=total_errors,
                    observed_ber=observed,
                    theoretical_ber=theory,
                    theoretical_sigma=sigma,
                    low_error_warning=warning,
                )
            )

        torch.cuda.synchronize()

    runtime_seconds = round(time.perf_counter() - start_time, 4)
    versions = collect_package_versions()
    if torch.version.cuda:
        versions["cuda"] = torch.version.cuda

    return SimulationRun(
        id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc),
        label=request.label,
        coding=request.coding,
        coderate=coderate,
        channel=request.channel,
        device=device,
        request=request,
        points=points,
        package_versions=versions,
        runtime_seconds=runtime_seconds,
        warnings=warnings,
    )


def run_with_fallback(
    request: SimulationRequest, prefer_gpu: bool = True
) -> SimulationRun:
    """Run on CUDA GPU when available; otherwise fall back to CPU ``run_simulation``."""
    if prefer_gpu and probe_nvidia_environment().cuda_available:
        return run_gpu_simulation(request)
    return run_simulation(request)
