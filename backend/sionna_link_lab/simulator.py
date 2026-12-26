"""Reproducible Sionna PHY AWGN link simulation runner (CPU)."""

from __future__ import annotations

import importlib.metadata
import platform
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
    SimulationRequest,
    SimulationRun,
    SweepPoint,
)
from sionna_link_lab.theory import binomial_std, bits_per_symbol, theoretical_ber


def collect_package_versions() -> dict[str, str]:
    """Capture runtime and library versions for reproducibility."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
    }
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
    """Execute a seeded AWGN sweep (uncoded or 5G LDPC rate 1/2) on CPU.

    Sionna is imported lazily so schema validation, theory checks, and storage
    tests stay fast and decoupled from PyTorch startup.
    """
    from sionna.phy import config
    from sionna.phy.channel import AWGN
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.utils import ebnodb2no

    start_time = time.perf_counter()
    device = "cpu"
    k = bits_per_symbol(request.modulation)
    is_ldpc = request.coding == "ldpc"

    # Sionna's global config.seed / PyTorch RNG state is process-wide, so
    # serialize simulation execution to guarantee bit-exact reproducibility
    # even when FastAPI handles concurrent requests in worker threads.
    with _SIMULATION_LOCK:
        config.device = device
        config.seed = request.seed

        source = BinarySource(device=device)
        mapper = Mapper("qam", k, device=device)
        channel = AWGN(device=device)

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
            bits = source([num_codewords, LDPC_INFO_BITS])
            coded_bits = encoder(bits)
            symbols = mapper(coded_bits)
            actual_bit_count = int(bits.numel())
        else:
            coderate = 1.0
            demapper = Demapper("app", "qam", k, hard_out=True, device=device)
            bits = source([1, request.bit_count])
            symbols = mapper(bits)
            actual_bit_count = int(bits.numel())

        points: list[SweepPoint] = []
        warnings: list[str] = []

        for ebno_db in request.ebno_points():
            no = ebnodb2no(ebno_db, k, coderate, device=device)
            received = channel(symbols, no)
            if is_ldpc:
                llrs = demapper(received, no)
                decoded = decoder(llrs)
            else:
                decoded = demapper(received, no)

            errors = int((bits != decoded).sum().item())
            observed = errors / actual_bit_count
            # Reference curve is always the uncoded AWGN analytical BER.
            theory = theoretical_ber(request.modulation, ebno_db)
            sigma = binomial_std(theory, actual_bit_count)
            warning = _error_warning(errors, ebno_db)
            if warning:
                warnings.append(warning)

            points.append(
                SweepPoint(
                    ebno_db=ebno_db,
                    bit_count=actual_bit_count,
                    error_count=errors,
                    observed_ber=observed,
                    theoretical_ber=theory,
                    theoretical_sigma=sigma,
                    low_error_warning=warning,
                )
            )

    runtime_seconds = round(time.perf_counter() - start_time, 4)

    return SimulationRun(
        id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc),
        label=request.label,
        coding=request.coding,
        coderate=coderate,
        channel="awgn",
        device=device,
        request=request,
        points=points,
        package_versions=collect_package_versions(),
        runtime_seconds=runtime_seconds,
        warnings=warnings,
    )
