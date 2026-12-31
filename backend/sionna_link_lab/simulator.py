# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Reproducible Sionna PHY AWGN link simulation runner (CPU)."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone

_SIMULATION_LOCK = threading.Lock()

from sionna_link_lab.models import (
    LDPC_CODE_BITS,
    LDPC_CODE_RATE,
    LDPC_INFO_BITS,
    MIN_RELIABLE_ERRORS,
    POLAR_INFO_BITS,
    SimulationRequest,
    SimulationRun,
    SweepPoint,
)
from sionna_link_lab.theory import binomial_std, bits_per_symbol, theoretical_ber


def _get_git_sha() -> str | None:
    """Return short git commit SHA (with -dirty if working tree has changes)."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        ).stdout.strip()
        if not sha:
            return None
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return None


def collect_package_versions() -> dict[str, str]:
    """Capture runtime and library versions for reproducibility."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
    }
    git_sha = _get_git_sha()
    if git_sha:
        versions["git_sha"] = git_sha
    for pkg in ("sionna-no-rt", "torch", "numpy", "pydantic", "fastapi"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _error_warning(error_count: int, ebno_db: float) -> str | None:
    if error_count == 0:
        return (
            f"At {ebno_db:g} dB, 0 bit errors were observed; "
            "increase bit_count to estimate BER reliably."
        )
    if error_count < MIN_RELIABLE_ERRORS:
        return (
            f"At {ebno_db:g} dB, only {error_count} bit errors were observed "
            f"(< {MIN_RELIABLE_ERRORS}); Monte Carlo estimate has high relative variance."
        )
    return None


def run_simulation(request: SimulationRequest) -> SimulationRun:
    """Execute a seeded link sweep (AWGN or Rayleigh, uncoded or 5G LDPC r=1/2) on CPU.

    When ``request.target_errors`` is set, each Eb/N0 point runs additional batches
    of ``bit_count`` bits until at least ``target_errors`` bit errors are observed
    or ``max_bits`` (defaulting to ``min(bit_count * 10, 5_000_000)``) is reached.

    Sionna is imported lazily so schema validation, theory checks, and storage
    tests stay fast and decoupled from PyTorch startup.
    """
    import torch
    from sionna.phy import config
    from sionna.phy.channel import AWGN
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.utils import ebnodb2no

    from sionna_link_lab.models import MAX_ADAPTIVE_BITS

    start_time = time.perf_counter()
    device = "cpu"
    k = bits_per_symbol(request.modulation)
    is_ldpc = request.coding == "ldpc"
    is_polar = request.coding == "polar"
    is_coded = is_ldpc or is_polar
    is_rayleigh = request.channel == "rayleigh"
    is_rician = request.channel == "rician"
    k_lin = 10.0 ** (request.rician_k_db / 10.0) if is_rician else 0.0
    los_scale = (k_lin / (k_lin + 1.0)) ** 0.5
    nlos_scale = (1.0 / (k_lin + 1.0)) ** 0.5

    max_bits_cap = (
        request.max_bits
        if request.max_bits is not None
        else min(request.bit_count * 10, MAX_ADAPTIVE_BITS)
    )

    # Sionna's global config.seed / PyTorch RNG state is process-wide, so
    # serialize simulation execution to guarantee bit-exact reproducibility
    # even when FastAPI handles concurrent requests in worker threads.
    with _SIMULATION_LOCK:
        config.device = device
        config.seed = request.seed

        source = BinarySource(device=device)
        mapper = Mapper("qam", k, device=device)
        awgn = AWGN(device=device)

        if is_ldpc:
            from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder

            info_k = request.ldpc_k
            n_raw = max(
                info_k + 1,
                int(round(info_k / request.code_rate)),
            )
            coded_n = n_raw if n_raw % k == 0 else n_raw + (k - (n_raw % k))
            coderate = info_k / coded_n
            num_codewords = request.bit_count // info_k
            encoder = LDPC5GEncoder(
                k=info_k,
                n=coded_n,
                num_bits_per_symbol=k,
                device=device,
            )
            decoder = LDPC5GDecoder(
                encoder,
                hard_out=True,
                return_infobits=True,
                num_iter=request.ldpc_iterations,
                device=device,
            )
            demapper = Demapper("app", "qam", k, hard_out=False, device=device)

            def _make_batch() -> tuple[torch.Tensor, torch.Tensor]:
                b = source([num_codewords, info_k])
                return b, mapper(encoder(b))

        elif is_polar:
            from sionna.phy.fec.polar import Polar5GDecoder, Polar5GEncoder

            info_k = POLAR_INFO_BITS
            n_raw = max(info_k + 1, int(round(info_k / request.code_rate)))
            coded_n = n_raw if n_raw % k == 0 else n_raw + (k - (n_raw % k))
            coderate = info_k / coded_n
            num_codewords = request.bit_count // info_k
            encoder = Polar5GEncoder(k=info_k, n=coded_n, device=device)
            decoder = Polar5GDecoder(
                encoder,
                dec_type=request.polar_decoder_type,
                list_size=8,
                device=device,
            )
            demapper = Demapper("app", "qam", k, hard_out=False, device=device)

            def _make_batch() -> tuple[torch.Tensor, torch.Tensor]:
                b = source([num_codewords, info_k])
                return b, mapper(encoder(b))

        else:
            coderate = 1.0
            demapper = Demapper("app", "qam", k, hard_out=True, device=device)

            def _make_batch() -> tuple[torch.Tensor, torch.Tensor]:
                b = source([1, request.bit_count])
                return b, mapper(b)

        def _channel_llrs_or_bits(
            symbols: torch.Tensor, no: torch.Tensor
        ) -> torch.Tensor:
            if is_rayleigh or is_rician:
                # Complex circular Gaussian NLOS component: E[|h_nlos|^2] = 1
                real = torch.randn(symbols.shape, device=device, dtype=symbols.real.dtype)
                imag = torch.randn(symbols.shape, device=device, dtype=symbols.real.dtype)
                h_nlos = torch.complex(real, imag) / (2.0**0.5)
                if is_rician:
                    h = los_scale + nlos_scale * h_nlos
                else:
                    h = h_nlos
                faded = h * symbols
                received = awgn(faded, no)
                # Perfect CSI zero-forcing equalization + effective per-symbol noise variance
                h_power = torch.clamp(h.real.square() + h.imag.square(), min=1e-12)
                equalized = received / h
                no_eff = no / h_power
            else:
                equalized = awgn(symbols, no)
                no_eff = no
            return demapper(equalized, no_eff)

        def _transmit_and_decode(
            bits: torch.Tensor, symbols: torch.Tensor, no: torch.Tensor
        ) -> torch.Tensor:
            if not is_coded:
                return _channel_llrs_or_bits(symbols, no)
            # First transmission
            llr_acc = _channel_llrs_or_bits(symbols, no)
            decoded = decoder(llr_acc)
            # HARQ Chase Combining: retransmit and soft-combine LLRs for failed blocks
            if request.harq_max_tx > 1:
                for _ in range(1, request.harq_max_tx):
                    failed = (bits != decoded).any(dim=-1)
                    if not bool(failed.any().item()):
                        break
                    extra_llr = _channel_llrs_or_bits(symbols, no)
                    mask = failed.unsqueeze(-1)
                    llr_acc = torch.where(mask, llr_acc + extra_llr, llr_acc)
                    redecoded = decoder(llr_acc)
                    decoded = torch.where(mask, redecoded, decoded)
            return decoded

        # In fixed-bit mode, reuse one source/symbol batch across Eb/N0 points
        # (preserves exact reproducibility with earlier uncoded AWGN baselines).
        fixed_batch = _make_batch() if request.target_errors is None else None

        points: list[SweepPoint] = []
        warnings: list[str] = []

        for ebno_db in request.ebno_points():
            no = ebnodb2no(ebno_db, k, coderate, device=device)
            total_bits = 0
            total_errors = 0
            total_blocks = 0
            total_block_errors = 0

            if fixed_batch is not None:
                bits, symbols = fixed_batch
                decoded = _transmit_and_decode(bits, symbols, no)
                bit_errs = bits != decoded
                total_bits = int(bits.numel())
                total_errors = int(bit_errs.sum().item())
                if is_coded:
                    total_blocks = int(bits.shape[0])
                    total_block_errors = int(bit_errs.any(dim=-1).sum().item())
            else:
                assert request.target_errors is not None
                while total_errors < request.target_errors and total_bits < max_bits_cap:
                    bits, symbols = _make_batch()
                    decoded = _transmit_and_decode(bits, symbols, no)
                    bit_errs = bits != decoded
                    total_bits += int(bits.numel())
                    total_errors += int(bit_errs.sum().item())
                    if is_coded:
                        total_blocks += int(bits.shape[0])
                        total_block_errors += int(bit_errs.any(dim=-1).sum().item())

            observed = total_errors / total_bits
            # Reference curve is always the uncoded analytical BER for the chosen channel.
            theory = theoretical_ber(
                request.modulation,
                ebno_db,
                channel=request.channel,
                rician_k_db=request.rician_k_db,
            )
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
                    block_count=total_blocks if is_coded else None,
                    block_error_count=total_block_errors if is_coded else None,
                    observed_bler=(
                        total_block_errors / total_blocks
                        if is_coded and total_blocks > 0
                        else None
                    ),
                )
            )

    runtime_seconds = round(time.perf_counter() - start_time, 4)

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
        package_versions=collect_package_versions(),
        runtime_seconds=runtime_seconds,
        warnings=warnings,
    )
