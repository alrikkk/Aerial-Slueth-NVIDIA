# Sionna Link Lab (`alternate_windows` branch)

> Local, reproducible 5G/6G physical-layer (PHY) link simulation lab built on NVIDIA Sionna, FastAPI, SQLite, and a zero-dependency Node.js dashboard — with an isolated CUDA/NVIDIA GPU runner for Windows and Linux.

[![CI](https://github.com/alrikkk/sionna-link-lab-NVIDIA/actions/workflows/ci.yml/badge.svg?branch=alternate_windows)](https://github.com/alrikkk/sionna-link-lab-NVIDIA/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![Sionna](https://img.shields.io/badge/sionna--no--rt-2.2.1-76b900)
![CUDA](https://img.shields.io/badge/CUDA-NVIDIA%20GPU-76b900)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![Node.js](https://img.shields.io/badge/node-20%2B-339933)

For the macOS CPU baseline, see the `alternate_macos` branch. Full hardware notes and Aerial/AODT requirements live in [aerial-verdict.md](aerial-verdict.md), and CUDA setup details are in [windows_gpu_setup.md](windows_gpu_setup.md).

![Sionna Link Lab dark-mode dashboard](docs/dashboard.png)

## What is in here

- `backend/sionna_link_lab/gpu_runner.py` — CUDA-accelerated Sionna PHY runner (`probe_nvidia_environment`, `run_gpu_simulation`, `run_with_fallback`). FastAPI defaults to `run_with_fallback` on this branch (uses CUDA when available, falls back to CPU otherwise).
- `backend/sionna_link_lab/` — FastAPI backend (with security headers & tightened CORS), CPU fallback simulator (QPSK / 16-QAM / 64-QAM, AWGN, Rayleigh & Rician flat fading, adaptive `target_errors`, 5G LDPC `r=1/2, 2/3, 3/4, 5/6` with BLER tracking, `git_sha` provenance), OFDM + 3GPP TDL-A/B/C with Doppler `speed_mps` & `perfect`/`ls`/`lmmse` CSI (`ofdm.py`), PyTorch neural LLR demapper benchmark (`neural_demapper.py`), phase-noise & finite-bit ADC quantization with I/Q constellation (`impairments.py`), 2×2 MIMO Alamouti STBC & ZF spatial multiplexing (`mimo.py`), exact/MGF analytical BER formulas, lazy SQLite store (explicitly closed connections, delete), Matplotlib PNG export, and CLI (`--config` replay, `--code-rate`, BLER output).
- `frontend/` — zero-dependency Node.js static server + reverse proxy (`server.js`, hardened with CSP, security headers, 1 MB body cap, 120s timeout, and path-traversal check) and browser dashboard (`public/`) with mode tabs (**Link**, **OFDM**, **Neural**, **RF**, **MIMO**), interactive chart with **`BER | BLER | Goodput`** toggle (zoom/pan, 95% Wilson CI whiskers, tooltips), I/Q constellation scatter plot, light/dark mode, **Compare QPSK vs 16-QAM**, **Compare LDPC vs Uncoded**, **Overlay** any saved runs, **Load into form**, **CSV/JSON/SVG/2× PNG/Copy LaTeX** export, and delete.
- `notebooks/` — Google Colab T4 notebook (`sionna_link_lab_colab.ipynb`) to run this branch on a free CUDA GPU.
- `experiments/` — optional standalone Sionna RT LLVM smoke test (`sionna_rt_llvm_demo.py`).
- `tests/` — `pytest` suite (**42 tests**) including `test_gpu_runner.py`, `test_mimo.py` (Alamouti + ZF mux), `test_ofdm.py` (Doppler + LMMSE), `test_cli_config.py`, and LDPC BLER/code-rate checks.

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

Backend (`127.0.0.1:8000`):

```powershell
.venv\Scripts\uvicorn sionna_link_lab.api:app --reload
```

Frontend (`127.0.0.1:3000`):

```powershell
cd frontend
npm start
```

Open `http://127.0.0.1:3000`. OpenAPI docs are at `http://127.0.0.1:8000/docs`.

> **Custom header font (optional):** The title falls back to **Fredoka** (Google Fonts) by default. If you want to use a local font such as *Butter Squishy*, place it at `frontend/public/fonts/ButterSquishy.otf` — that directory is gitignored so personal-use fonts stay strictly local.

### Optional `.env` configuration

Copy `.env.example` to `.env` (gitignored). Both Python (`config.py`) and Node.js (`server.js`) load `.env` automatically without overriding already-exported environment variables:

- `LINK_LAB_DB_PATH` — SQLite path (default: `data/link_lab.db`)
- `LINK_LAB_CORS_ORIGINS` — comma-separated allowed origins
- `LINK_LAB_API_KEY_HASH` — optional one-way SHA-256 hex digest required on `/api/*` via `X-API-Key` (leave blank for open local dev; `/health` stays open)
- `HOST`, `PORT`, `API_ORIGIN`, `LINK_LAB_API_KEY` — Node.js proxy settings; `LINK_LAB_API_KEY` is injected server-side only and never sent to the browser

## Optional GPU extensions

Not bundled in `pyproject.toml`:

- **Sionna RT (ray tracing):** install `sionna==2.2.1` instead of `sionna-no-rt==2.2.1`.
- **Aerial CUDA-Accelerated RAN / `pyAerial` / AODT:** requires supported Linux + NVIDIA GPU environments and NGC access (see [aerial-verdict.md](aerial-verdict.md)).

## CLI & Tests

```powershell
.venv\Scripts\sionna-link-lab --modulation 64qam --channel rayleigh --start 0 --stop 16 --step 4 --bits 120000 --target-errors 100 --seed 42 --plot 64qam_rayleigh.png
.venv\Scripts\pytest -v
node --check frontend/server.js frontend/public/app.js
```

## Notes & limitations

- `run_gpu_simulation()` requires CUDA and raises a `RuntimeError` with setup guidance when CUDA is unavailable; `run_with_fallback()` uses CUDA when present and falls back to the CPU simulator otherwise.
- FastAPI endpoints on this branch default to `gpu_runner.run_with_fallback`.
- Supports QPSK, 16-QAM, and 64-QAM, AWGN, Rayleigh & Rician flat fading (perfect CSI), uncoded and 5G LDPC (`k=500`, `r=1/2, 2/3, 3/4, 5/6`, with BLER tracking), OFDM + TDL (`perfect`/`ls`/`lmmse` CSI + Doppler), and 2×2 Alamouti STBC & ZF spatial multiplexing. Dashed reference curves always show the *uncoded* analytical BER for the chosen channel.
- This is a local PHY simulation for learning and reproducibility, not a claim of 5G or 6G system performance.

## License & citation

Licensed under the [Apache License 2.0](LICENSE). Original attribution notices are in [NOTICE](NOTICE), and GitHub citation metadata is in [CITATION.cff](CITATION.cff). Contributor and provenance notes live in [AGENTS.md](AGENTS.md).
