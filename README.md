# Sionna Link Lab

A small local web app and CLI for running reproducible wireless-link BER simulations on CPU using [Sionna PHY](https://nvlabs.github.io/sionna/). Pick a modulation (`qpsk`, `16qam`, or `64qam`), coding (`uncoded` or 5G `ldpc` rate 1/2), channel (`awgn` or `rayleigh` flat fading), an `Eb/N0` range in dB, a bit count (with optional adaptive `target_errors`), and a random seed. Each run is saved to SQLite with its parameters and package versions so it can be reopened and reproduced later.

This repo started from a hardware feasibility check for the NVIDIA 6G Developer Program on an Apple M5 Mac. The full platform breakdown, forum notes, and GPU/AODT requirements are kept in [aerial-verdict.md](aerial-verdict.md). For CUDA/NVIDIA GPU hosts, the separate `alternate_windows` branch adds an isolated `gpu_runner.py` module and setup guide.

![Sionna Link Lab AWGN BER Comparison](docs/ber_comparison.png)

## What is in here

- `backend/sionna_link_lab/` — FastAPI backend, Sionna PHY CPU simulator (AWGN & Rayleigh flat fading, adaptive target-error batching), OFDM + 3GPP TDL-A/B/C (`ofdm.py`), PyTorch neural LLR demapper benchmark (`neural_demapper.py`), phase-noise & ADC quantization helpers (`impairments.py`), exact analytical BER formulas, Pydantic validation, lazy SQLite store, Matplotlib PNG export, and CLI.
- `frontend/` — zero-dependency Node.js static server + reverse proxy (`server.js`) and browser dashboard (`public/`) with an interactive log-scale SVG chart (zoom/pan, hover tooltips, low-error warnings, saved runs, light/dark mode).
- `experiments/` — optional standalone Sionna RT CPU/LLVM smoke test (`sionna_rt_llvm_demo.py`) kept separate from the lightweight `sionna-no-rt` install.
- `notebooks/` — Google Colab T4 notebook (`sionna_link_lab_colab.ipynb`) to run `alternate_windows` on a CUDA GPU.
- `tests/` — `pytest` suite covering theory checks, input bounds, SQLite storage, API endpoints, SHA-256 API key enforcement, `.env` loading, plot export, concurrency determinism, OFDM/TDL, neural demapper, RF impairments, and real Sionna simulations (LDPC coding gain, Rayleigh fading, 64-QAM, adaptive sampling).

## Setup

Python 3.12 and Node.js 20+ were used during development.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

The frontend has no npm dependencies to install.

## Running it

Backend (FastAPI on `127.0.0.1:8000`):

```bash
.venv/bin/uvicorn sionna_link_lab.api:app --reload
```

Frontend (Node.js proxy and dashboard on `127.0.0.1:3000`):

```bash
cd frontend && npm start
```

Open `http://127.0.0.1:3000`. Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### Optional environment config

Copy `.env.example` to `.env` (gitignored) to override defaults without touching code:

- `LINK_LAB_DB_PATH` — SQLite file path (default: `data/link_lab.db`)
- `LINK_LAB_CORS_ORIGINS` — comma-separated allowed origins
- `LINK_LAB_API_KEY_HASH` — optional one-way SHA-256 hex digest required on `/api/*` via `X-API-Key` (leave blank for open local dev; `/health` stays open)
- `HOST`, `PORT`, `API_ORIGIN`, `LINK_LAB_API_KEY` — Node.js proxy settings; `LINK_LAB_API_KEY` is injected server-side only and never sent to the browser

Generate a SHA-256 hash for `LINK_LAB_API_KEY_HASH`:

```bash
python3 -c "import hashlib; print(hashlib.sha256(b'your-key-here').hexdigest())"
```

## CLI

Run sweeps without the browser, and optionally export a PNG plot:

```bash
.venv/bin/sionna-link-lab --modulation qpsk --start 0 --stop 6 --step 2 --bits 100000 --seed 42 --plot qpsk.png
.venv/bin/sionna-link-lab --modulation qpsk --coding ldpc --start 0 --stop 4 --step 1 --bits 50000 --seed 42 --plot qpsk_ldpc.png
.venv/bin/sionna-link-lab --modulation qpsk --channel rayleigh --start 0 --stop 12 --step 3 --bits 50000 --target-errors 100 --seed 42
```

Use `--no-save` to skip writing to SQLite, or `--json` for raw JSON output.

## Tests

```bash
.venv/bin/pytest -v
```

## API endpoints

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/health` | Returns status and package version |
| `POST` | `/api/simulations` | Validates params, runs sweep on CPU, saves and returns full run |
| `GET` | `/api/simulations?limit=50` | Lists saved run summaries (newest first) |
| `GET` | `/api/simulations/{run_id}` | Returns full saved run including points, seed, and package versions |

Input bounds in `models.py`:

- `modulation`: `qpsk`, `16qam`, or `64qam`
- `coding`: `uncoded` or `ldpc` (5G LDPC, `k=500`, `n=1000`, rate `1/2`)
- `channel`: `awgn` or `rayleigh` (flat fading with perfect CSI equalization)
- `ebno_db_start` / `ebno_db_stop`: `-10` to `30` dB (max 41 sweep points, step `0.1` to `10`)
- `bit_count`: `1,000` to `1,000,000` (multiple of bits/symbol for `uncoded`, multiple of `500` for `ldpc`)
- `target_errors` (optional): `1` to `10,000` — keeps sending batches of `bit_count` until this many errors are seen or `max_bits` (up to `5,000,000`) is hit
- `seed`: `0` to `2^32 - 1`

## How to use it

1. Start the backend and frontend, then open `http://127.0.0.1:3000`.
2. Use the default parameters (`0` to `8` dB, step `1`, `100,000` bits, seed `42`) and click **Run Simulation** for uncoded QPSK. The simulated curve tracks the dashed theoretical line downward as `Eb/N0` increases.
3. Click **Compare QPSK vs 16-QAM** to overlay both modulations at equal `Eb/N0` (16-QAM carries twice the bits per symbol and needs higher `Eb/N0` for the same BER).
4. Scroll to zoom into the curve or drag to pan; double-click or click **Reset** to return to the full view.
5. Select an earlier entry under **Saved Runs** to reopen its curve, seed, bit count, and recorded package versions.
6. Switch **Coding** to `5G LDPC (r=1/2)` to compare a coded run against the uncoded analytical baseline, or switch **Channel** to `Rayleigh fading` (optionally setting **Target errors** for higher `Eb/N0` points).

## Limitations

- Supports AWGN and Rayleigh flat fading (with perfect CSI). No multipath/frequency-selective fading, MIMO, synchronization errors, RF impairments, or real cellular stack (no pyAerial/CUDA/AODT on macOS — see the `alternate_windows` branch for the separate GPU runner module).
- This is a local PHY simulation for learning and reproducibility, not a claim of 5G or 6G system performance.
- In fixed-bit mode, high `Eb/N0` points produce very few or zero bit errors. Pass `target_errors` (UI or `--target-errors`) to accumulate additional batches up to `max_bits`, or inspect the `< 100` error flag.
- For `ldpc` runs, the dashed reference line is still the *uncoded* analytical BER for the chosen channel so coding gain is visually clear; finite-length 5G LDPC under BP decoding has no simple closed-form BER curve.
- Runs execute synchronously on CPU. Input bounds keep individual sweeps quick and safe on a laptop.
