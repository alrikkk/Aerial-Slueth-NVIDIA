# Sionna Link Lab (`alternate_windows` branch)

A local web app and CLI for running reproducible wireless-link BER simulations using [Sionna PHY](https://nvlabs.github.io/sionna/). This branch adds an isolated CUDA/NVIDIA GPU runner (`gpu_runner.py`) for Windows and Linux GPU machines while keeping the original CPU simulator (`simulator.py`) untouched so nothing clashes with `master`.

For the macOS CPU baseline, see the `master` branch. Hardware notes, forum findings, and Aerial/AODT requirements are in [aerial-verdict.md](aerial-verdict.md). Full CUDA installation notes live in [windows_gpu_setup.md](windows_gpu_setup.md).

## What is in here

- `backend/sionna_link_lab/gpu_runner.py` — CUDA-accelerated Sionna PHY runner (`probe_nvidia_environment`, `run_gpu_simulation`, `run_with_fallback`).
- `backend/sionna_link_lab/` — FastAPI backend, CPU fallback simulator (AWGN & Rayleigh flat fading, adaptive `target_errors` batching, 5G LDPC r=1/2), exact analytical BER formulas, Pydantic validation, lazy SQLite store, Matplotlib PNG export, and CLI.
- `frontend/` — zero-dependency Node.js static server + reverse proxy (`server.js`) and browser dashboard (`public/`) with an interactive log-scale SVG chart (zoom/pan, hover tooltips, low-error warnings, saved runs, light/dark mode).
- `tests/` — `pytest` suite including `test_gpu_runner.py` (environment probe, no-CUDA error guard, and CPU fallback).

## Setup (Windows / NVIDIA GPU)

Python 3.11 or 3.12, Node.js 20+, and an NVIDIA driver compatible with your CUDA PyTorch build.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"
```

Verify CUDA detection:

```powershell
python -c "from sionna_link_lab.gpu_runner import probe_nvidia_environment; print(probe_nvidia_environment())"
```

The frontend has no npm dependencies to install.

## Running it

Backend (FastAPI on `127.0.0.1:8000`):

```powershell
.venv\Scripts\uvicorn sionna_link_lab.api:app --reload
```

Frontend (Node.js proxy and dashboard on `127.0.0.1:3000`):

```powershell
cd frontend
npm start
```

Open `http://127.0.0.1:3000`. Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### Optional environment config

Copy `.env.example` to `.env` (gitignored) to override defaults without touching code:

- `LINK_LAB_DB_PATH` — SQLite file path (default: `data/link_lab.db`)
- `LINK_LAB_CORS_ORIGINS` — comma-separated allowed origins
- `LINK_LAB_API_KEY_HASH` — optional one-way SHA-256 hex digest required on `/api/*` via `X-API-Key` (leave blank for open local dev; `/health` stays open)
- `HOST`, `PORT`, `API_ORIGIN`, `LINK_LAB_API_KEY` — Node.js proxy settings; `LINK_LAB_API_KEY` is injected server-side only and never sent to the browser

## Optional GPU extensions

These are not bundled in `pyproject.toml`:

- **Sionna RT (ray tracing):** install `sionna==2.2.1` instead of `sionna-no-rt==2.2.1`.
- **Aerial CUDA-Accelerated RAN / `pyAerial` / AODT:** requires supported Linux + NVIDIA GPU environments and NGC access (see [aerial-verdict.md](aerial-verdict.md)).

## CLI & Tests

```powershell
.venv\Scripts\sionna-link-lab --modulation qpsk --channel rayleigh --start 0 --stop 12 --step 3 --bits 50000 --target-errors 100 --seed 42 --plot qpsk_rayleigh.png
.venv\Scripts\pytest -v
```

## Notes & limitations

- `run_gpu_simulation()` requires CUDA and raises a `RuntimeError` with setup guidance when CUDA is unavailable; `run_with_fallback()` uses CUDA when present and falls back to the CPU simulator otherwise.
- FastAPI endpoints currently invoke the CPU simulator by default for cross-platform consistency; call `gpu_runner.run_gpu_simulation` or `gpu_runner.run_with_fallback` directly for CUDA sweeps.
- Supports AWGN and Rayleigh flat fading (perfect CSI), uncoded and 5G LDPC (r=1/2, `k=500`, `n=1000`). Dashed reference curves always show the *uncoded* analytical BER for the chosen channel.
- This is a local PHY simulation for learning and reproducibility, not a claim of 5G or 6G system performance.
