# AGENTS.md

Guidelines for coding agents and contributors working in this repository.

## Project Origin & Attribution (Apache-2.0)

This repository is **Sionna Link Lab**, originally created by `alrikkk` at
https://github.com/alrikkk/sionna-link-lab-NVIDIA under the **Apache License 2.0**.

When modifying or redistributing code from this repository:

- Preserve `LICENSE`, `NOTICE`, `CITATION.cff`, and existing `SPDX-License-Identifier: Apache-2.0` / `Copyright` headers (required by Apache-2.0 Section 4).
- Per Apache-2.0 Section 4(b), note significant changes in modified files or in the provenance table below rather than removing the original author's attribution.

## Origin & Contributors Log

| Date | Author / Handle | Role | Notes |
| --- | --- | --- | --- |
| 2026-12 | `alrikkk` | Original author | Created Sionna Link Lab (`alternate_macos` and `alternate_windows` branches), code review, testing, and agent orchestration |
| 2026-12 | Claude | Research | Assisted with research and feedback |
| 2026-12 | Antigravity (Gemini) | Code writer | Implemented backend, frontend, tests, documentation, and git workflow |

## Repository Conventions

- Backend: Python 3.11/3.12 (`backend/sionna_link_lab/`), FastAPI, Pydantic v2, Sionna PHY (CUDA via `gpu_runner.py` with CPU fallback on `alternate_windows`).
- Frontend: zero-dependency Node.js proxy (`frontend/server.js`) and static browser dashboard (`frontend/public/`).
- Verification: run `.venv\Scripts\pytest -v` (or `.venv/bin/pytest -v`) and `node --check frontend/server.js frontend/public/app.js` before committing.
- Do not commit `.env` files or secrets; document new env vars in `.env.example`.

## Safe Areas vs. Do Not Break

### Safe to extend
- New modulation/channel formulas in `backend/sionna_link_lab/theory.py` (add matching 5σ tests in `tests/test_theory.py`).
- CLI flags and plot styling in `backend/sionna_link_lab/cli.py` and `backend/sionna_link_lab/plotting.py`.
- Dashboard layout, themes, and export helpers in `frontend/public/`.
- Additional tests under `tests/`.

### Handle carefully / avoid breaking
- **`_SIMULATION_LOCK` in `simulator.py`:** Sionna's global `config.seed` and PyTorch RNG state are process-wide. Removing the lock breaks bit-exact reproducibility under concurrent FastAPI requests.
- **Lazy SQLite init in `storage.py`:** Do not create `data/link_lab.db` inside `RunStore.__init__`; importing `sionna_link_lab.api` should have no filesystem side effects.
- **Proxy isolation in `frontend/server.js`:** Keep `LINK_LAB_API_KEY` server-side only, never forward browser-supplied `x-api-key`, strip `server` / `x-powered-by` / `x-api-key` headers, and do not leak `API_ORIGIN` in error payloads.
- **`.env` precedence (`config.py` and `server.js`):** Always preserve existing exported environment variables (`setdefault` / `!(key in process.env)`).
- **Input validation in `models.py` and `frontend/public/index.html`:** Keep `#ebno-step` at `step="0.1"` with `min="0.1"` (using `step="0.5"` blocks `value="1"` in HTML5 validation). Keep `bit_count` divisibility checks aligned with `bits_per_symbol` (uncoded) and `LDPC_INFO_BITS = 500` (LDPC).
- **Branch separation:** Keep macOS CPU changes on `alternate_macos` and CUDA/NVIDIA GPU code in `gpu_runner.py` on `alternate_windows` so the two branches do not conflict.
