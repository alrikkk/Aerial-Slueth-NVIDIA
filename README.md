# Sionna Link Lab

> Local, reproducible 5G/6G physical-layer (PHY) link simulation lab built on NVIDIA Sionna, FastAPI, SQLite, and a zero-dependency Node.js dashboard.

[![CI](https://github.com/alrikkk/sionna-link-lab-NVIDIA/actions/workflows/ci.yml/badge.svg?branch=alternate_macos)](https://github.com/alrikkk/sionna-link-lab-NVIDIA/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![Python](https://img.shields.io/badge/python-3.12-3776ab)
![Sionna](https://img.shields.io/badge/sionna--no--rt-2.2.1-76b900)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![Node.js](https://img.shields.io/badge/node-20%2B-339933)

Runs on CPU on macOS (`alternate_macos`) and supports CUDA/NVIDIA GPUs via an isolated runner on Windows/Linux (`alternate_windows`) or Google Colab.

## Quickstart (macOS CPU)

Python 3.12 and Node.js 20+ were used during development. The frontend has no npm dependencies.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/uvicorn sionna_link_lab.api:app --reload
```

In a second terminal:

```bash
cd frontend && npm start
```

Open `http://127.0.0.1:3000`. OpenAPI docs are at `http://127.0.0.1:8000/docs`. For exact versions tested in this repo, install from `requirements.txt`.

> **Custom header font (optional):** The title falls back to **Fredoka** (Google Fonts) by default. If you want to use a local font such as *Butter Squishy*, place it at `frontend/public/fonts/ButterSquishy.otf` — that directory is gitignored so personal-use fonts stay strictly local.

## Preview

![Sionna Link Lab dark-mode dashboard comparing QPSK and 16-QAM over AWGN](docs/dashboard.png)

*Live dark-mode dashboard showing an uncoded QPSK vs. 16-QAM AWGN sweep (`0–8 dB`, `100,000` bits/batch, `seed=42`), saved runs with overlay checkboxes, and `< 100`-error variance warnings at `7–8 dB`. To regenerate the standalone Matplotlib BER plot (`docs/ber_comparison.png`), run `.venv/bin/python scripts/generate_ber_plot.py`.*

## What is Sionna Link Lab?

**The problem:** Most Sionna PHY workflows live inside ad-hoc notebooks or one-off scripts where seeds, package versions, and statistical error counts are easy to lose — and setting up heavy multi-service stacks or CUDA hardware just to run link-level sweeps adds friction on a laptop.

**The approach:** A lightweight local app (Python + SQLite + zero-dependency Node.js) that runs seeded Sionna simulations, validates every sweep against exact closed-form analytical BER curves, flags low-error points with high variance, and saves full reproducibility metadata locally.

**Who it is for:** Students, wireless engineers, and NVIDIA 6G Developer Program members prototyping and verifying PHY-layer behavior on macOS CPU or Windows/Linux CUDA machines.

**What stands out:**
- **Verified physics & repeatability:** process-locked RNG seed, adaptive `target_errors` batching, and automated 5σ checks against exact analytical BER for QPSK, 16-QAM, and 64-QAM across AWGN and Rayleigh flat fading.
- **Beyond flat-fading baselines:** includes 5G LDPC (r=1/2), OFDM + 3GPP TDL-A/B/C multipath, a compact PyTorch neural LLR demapper benchmarked against classical APP, and RF phase-noise / finite-bit ADC impairments.
- **Zero bloat:** no Docker, Java, PostgreSQL, or npm runtime dependencies — starts locally in seconds.
- **Clean Mac / CUDA split:** `alternate_macos` stays CPU-only and verified; `alternate_windows` isolates CUDA/NVIDIA GPU execution and pairs with a Colab T4 notebook.

## Capabilities

| Mode | What it runs | Reference / Output |
| --- | --- | --- |
| **Link Sweep** (`POST /api/simulations`) | Uncoded, 5G LDPC (`k=200–2000`, `r=1/2, 2/3, 3/4, 5/6`, `1–60` iter), or **5G Polar (`SC`/`SCL`)** with **HARQ Chase Combining (1–4 TX)** and BLER tracking for **QPSK, 16-QAM, 64-QAM, 256-QAM, 1024-QAM** over AWGN, Rayleigh, or Rician. | Exact Cho & Yoon analytical BER, 95% Wilson CIs, `< 100`-error flag, `git_sha` provenance |
| **OFDM + 3GPP TDL** (`POST /api/experiments/ofdm`) | 64-subcarrier, 14-symbol slot over TDL-A/B/C with configurable `scs_khz`, `cp_length`, Doppler `speed_mps` (`0–300 m/s` incl. NTN), and `perfect` / `ls` / `lmmse` CSI modes. | Simulated BER vs. `Eb/N0` |
| **Neural Demapper** (`POST /api/experiments/neural-demapper`) | Compact PyTorch MLP trained on-the-fly on AWGN symbols. | Side-by-side BER vs. exact classical APP demapper + parameter count and train time |
| **RF Impairments** (`POST /api/experiments/impairments`) | Phase noise, finite-bit ADC quantization, **Rapp PA nonlinearity**, **CFO**, and **I/Q imbalance**. | Ideal vs. impaired BER + **EVM (% / dB)** + 400-sample I/Q constellation |
| **2×2 MIMO** (`POST /api/experiments/mimo`) | 2×2 Alamouti STBC (MRC), 2×2 ZF Mux, and **2×2 LMMSE Mux** at equal total `Eb/N0` + channel condition number. | SISO vs. Alamouti vs. ZF/LMMSE BER curves |
| **6G Lab** (`/api/experiments/{papr,otfs,cdl,ris,mu-mimo,shaping}`) | **PAPR CCDF** (OFDM vs. DFT-s-OFDM), **OTFS vs. OFDM** high-Doppler, **3GPP CDL (A–E)** spatial SIMO, **RIS** phase alignment, **2-user MU-MIMO** ZF vs. MMSE sum-rate, and **learned 16-QAM geometric shaping**. | Research-ready curves & learned constellation |
| **Dashboard Tools** | Interactive chart with **`BER | BLER | Goodput`** & **`Eb/N0 ↔ Es/N0`** toggles, 95% Wilson CI whiskers, parameter diff & Δ dB gain readout, **Load into form**, **CSV/JSON/`.py`/MCS/SVG/2× PNG/Copy LaTeX** export, and delete. | Zero npm dependencies, CSP + security headers |
| **Optional RT Experiment** | Standalone Apple Silicon smoke test in `experiments/sionna_rt_llvm_demo.py` using Mitsuba/Dr.Jit's CPU LLVM backend. | Kept out of the main `sionna-no-rt` install |

## Measured M5 CPU timing

Single-point runs measured locally on Apple M5 (macOS arm64, Python 3.12.16, `sionna-no-rt==2.2.1`, PyTorch 2.16.0):

| Workload | Time / point |
| --- | --- |
| Uncoded QPSK AWGN, `100,000` bits | `3.39 ms` |
| Uncoded QPSK AWGN, `1,000,000` bits | `15.32 ms` |
| 5G LDPC QPSK AWGN, `50,000` bits (20 iter) | `82.25 ms` |

Sionna 2.2.1 rejects `device="mps"` (`ValueError: Invalid device: mps`), so `alternate_macos` runs on CPU. For CUDA acceleration, use the `alternate_windows` branch or [notebooks/sionna_link_lab_colab.ipynb](notebooks/sionna_link_lab_colab.ipynb).

## Branches & layout

- **`alternate_macos`** — CPU baseline (default).
- **`alternate_windows`** — adds isolated `gpu_runner.py` (`probe_nvidia_environment`, `run_gpu_simulation`, `run_with_fallback`) and `windows_gpu_setup.md` without modifying the CPU simulator.
- `backend/sionna_link_lab/` — FastAPI app, simulation modules, exact analytical BER formulas, lazy SQLite store, Matplotlib PNG export, and CLI.
- `frontend/` — zero-dependency Node.js static server + reverse proxy (`server.js`) and static dashboard (`public/`).
- `tests/` — `pytest` suite (**47 tests**) covering theory bounds (`QPSK–1024-QAM`), input limits, SQLite storage, delete/auth API routes, `.env` precedence, concurrency determinism, CLI `--config` replay, 5G Polar & HARQ Chase Combining, LDPC BLER/code-rate/k/iter sweeps, OFDM/TDL (incl. Doppler & LMMSE), neural demapper, RF impairments (EVM/PA/CFO/IQ), 2×2 Alamouti/ZF/LMMSE MIMO, 6G Lab (`PAPR`, `OTFS`, `CDL`, `RIS`, `MU-MIMO`, `Shaping`), 14-endpoint smoke test, and plot export.
- `aerial-verdict.md` — original hardware feasibility analysis, forum notes, and NVIDIA Aerial/AODT requirements.

### Optional `.env` configuration

Copy `.env.example` to `.env` (gitignored). Both Python (`config.py`) and Node.js (`server.js`) load `.env` automatically without overriding already-exported environment variables:

- `LINK_LAB_DB_PATH` — SQLite path (default: `data/link_lab.db`)
- `LINK_LAB_CORS_ORIGINS` — comma-separated allowed origins
- `LINK_LAB_API_KEY_HASH` — optional one-way SHA-256 hex digest required on `/api/*` via `X-API-Key` (leave blank for open local dev; `/health` stays open)
- `HOST`, `PORT`, `API_ORIGIN`, `LINK_LAB_API_KEY` — Node.js proxy settings; `LINK_LAB_API_KEY` is injected server-side only and never sent to the browser

Generate a hash for `LINK_LAB_API_KEY_HASH`:

```bash
python3 -c "import hashlib; print(hashlib.sha256(b'your-key-here').hexdigest())"
```

## CLI

```bash
.venv/bin/sionna-link-lab --modulation qpsk --start 0 --stop 6 --step 2 --bits 100000 --seed 42 --plot qpsk.png
.venv/bin/sionna-link-lab --modulation 64qam --channel rayleigh --start 0 --stop 16 --step 4 --bits 120000 --target-errors 100 --seed 42
.venv/bin/sionna-link-lab --modulation qpsk --coding ldpc --code-rate 0.75 --start 0 --stop 4 --step 1 --bits 50000 --seed 42 --plot qpsk_ldpc.png
.venv/bin/sionna-link-lab --config exported_run.json --no-save --json
```

Use `--no-save` to skip SQLite, or `--json` for raw JSON output.

## API endpoints

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/health` | Status, version, author, license, and source URL |
| `POST` | `/api/simulations` | Validate params, run link sweep, save and return full run |
| `GET` | `/api/simulations?limit=50` | List saved run summaries (newest first) |
| `GET` | `/api/simulations/{run_id}` | Fetch full saved run with points, seed, and package versions |
| `DELETE` | `/api/simulations/{run_id}` | Delete a saved run (`204` or `404`) |
| `POST` | `/api/experiments/ofdm` | OFDM + 3GPP TDL-A/B/C multipath sweep |
| `POST` | `/api/experiments/neural-demapper` | Train and benchmark compact MLP vs. classical APP demapper |
| `POST` | `/api/experiments/impairments` | Ideal vs. phase-noise / ADC-quantized BER + 400-sample I/Q constellation |
| `POST` | `/api/experiments/mimo` | SISO Rayleigh vs. 2×2 Alamouti STBC diversity sweep |

Link sweep input bounds (`models.py`):

- `modulation`: `qpsk`, `16qam`, or `64qam`
- `coding`: `uncoded` or `ldpc` (5G LDPC, `k=500`, optional `code_rate` in `0.2–0.95`, default `0.5`)
- `channel`: `awgn`, `rayleigh`, or `rician` (flat fading with perfect CSI)
- `rician_k_db` (optional): `-10` to `30` dB (default `6.0`, used when `channel="rician"`)
- `ebno_db_start` / `ebno_db_stop`: `-10` to `30` dB (max 41 points, step `0.1` to `10`)
- `bit_count`: `1,000` to `1,000,000` (multiple of bits/symbol for `uncoded`, multiple of `500` for `ldpc`)
- `target_errors` (optional): `1` to `10,000` (accumulates batches up to `max_bits`, max `5,000,000`)
- `seed`: `0` to `2^32 - 1`

## Tests & CI

```bash
.venv/bin/pytest -v
node --check frontend/server.js frontend/public/app.js
```

GitHub Actions (`.github/workflows/ci.yml`) runs both checks on every push and pull request to `alternate_macos` and `alternate_windows`.

## How to use it

1. Start the backend and frontend, then open `http://127.0.0.1:3000`.
2. In the **Link** tab, use the defaults (`0` to `8` dB, step `1`, `100,000` bits, seed `42`) and click **Run Simulation**.
3. Use **Compare QPSK vs 16-QAM** or **Compare LDPC vs Uncoded**, or check any 2+ entries in **Saved Runs** and click **Overlay**.
4. Switch tabs to try **OFDM** (TDL-A/B/C), **Neural** (MLP vs. classical APP), and **RF** (phase noise / ADC quantization).
5. Scroll to zoom, drag to pan, double-click or press **Reset** to zoom out, use **Load into form** to clone any saved run, and export results as **CSV**, **JSON**, **SVG**, **PNG**, or **Copy LaTeX**.

## Limitations

- Does not run NVIDIA's CUDA-only Aerial RAN stack (`cuPHY`/`cuMAC`/`pyAerial`) or Omniverse AODT service locally on macOS (see [aerial-verdict.md](aerial-verdict.md)).
- This is a local PHY simulation for learning and reproducibility, not a claim of 5G or 6G system performance.
- In fixed-bit mode, high `Eb/N0` points may produce very few or zero bit errors. Use `target_errors` (`--target-errors`) or check the `< 100`-error flag.
- For `ldpc` runs, the dashed reference curve is the *uncoded* analytical BER for the chosen channel so coding gain is clear; finite-length 5G LDPC under BP decoding has no simple closed-form curve.
- Runs execute synchronously under a process lock to preserve bit-exact seeded reproducibility across concurrent requests.

## License & citation

Licensed under the [Apache License 2.0](LICENSE). Original attribution notices are in [NOTICE](NOTICE), and GitHub citation metadata is in [CITATION.cff](CITATION.cff). Contributor and provenance notes live in [AGENTS.md](AGENTS.md).
