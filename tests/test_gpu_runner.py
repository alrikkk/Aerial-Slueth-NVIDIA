"""Tests for the isolated CUDA/GPU runner module."""

import pytest

from sionna_link_lab.gpu_runner import (
    probe_nvidia_environment,
    run_gpu_simulation,
    run_with_fallback,
)
from sionna_link_lab.models import SimulationRequest


def test_probe_nvidia_environment_returns_snapshot() -> None:
    env = probe_nvidia_environment()
    data = env.to_dict()
    assert isinstance(data["cuda_available"], bool)
    assert isinstance(data["sionna_rt_installed"], bool)
    assert isinstance(data["pyaerial_installed"], bool)


def test_gpu_runner_errors_clearly_without_cuda() -> None:
    env = probe_nvidia_environment()
    if env.cuda_available:
        pytest.skip("CUDA is available on this host")

    req = SimulationRequest(
        modulation="qpsk",
        ebno_db_start=0.0,
        ebno_db_stop=0.0,
        bit_count=10_000,
        seed=42,
    )
    with pytest.raises(RuntimeError, match="CUDA GPU not available"):
        run_gpu_simulation(req)


def test_run_with_fallback_executes_on_available_device() -> None:
    pytest.importorskip("sionna")
    req = SimulationRequest(
        modulation="qpsk",
        ebno_db_start=0.0,
        ebno_db_stop=0.0,
        bit_count=10_000,
        seed=42,
    )
    run = run_with_fallback(req, prefer_gpu=True)
    assert len(run.points) == 1
    assert run.device in ("cpu", "cuda")
