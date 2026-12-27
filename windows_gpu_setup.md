# Windows / NVIDIA GPU Setup (`alternate_windows` branch)

This branch adds `backend/sionna_link_lab/gpu_runner.py` alongside the existing Mac CPU `simulator.py` so the two paths do not conflict.

## What `gpu_runner.py` provides

- `probe_nvidia_environment()` — reports CUDA availability, GPU model/VRAM, PyTorch CUDA version, `sionna.rt`, and `pyAerial` (`aerial`) install status.
- `run_gpu_simulation(request)` — executes the same AWGN / Rayleigh, uncoded / 5G LDPC, and adaptive `target_errors` sweeps on CUDA (`torch.cuda.synchronize()` before timing).
- `run_with_fallback(request)` — uses CUDA when available and falls back to `simulator.run_simulation(request)` on CPU-only machines.

## Setup on Windows / Linux with an NVIDIA GPU

1. Install a CUDA-enabled PyTorch build matching your driver (Python 3.11 or 3.12):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Install CUDA PyTorch from https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"
```

2. Verify the GPU environment:

```bash
python -c "from sionna_link_lab.gpu_runner import probe_nvidia_environment; print(probe_nvidia_environment())"
```

3. Optional GPU extensions (not bundled in `pyproject.toml`):
   - **Sionna RT (ray tracing):** install `sionna==2.2.1` instead of `sionna-no-rt==2.2.1`.
   - **Aerial CUDA-Accelerated RAN / `pyAerial` / AODT:** requires supported Linux + NVIDIA GPU environments and NGC access; see [aerial-verdict.md](aerial-verdict.md) for the verified hardware matrix.
