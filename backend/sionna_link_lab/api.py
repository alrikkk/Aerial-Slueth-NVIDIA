# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""FastAPI service for Sionna Link Lab."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from sionna_link_lab import __author__, __license__, __source__, __version__
from sionna_link_lab.config import (
    API_KEY_HASH_ENV,
    DEFAULT_CORS_ORIGINS,
    DEFAULT_DB_PATH,
    verify_api_key,
)
from sionna_link_lab.models import SimulationRequest, SimulationRun, SimulationSummary
from sionna_link_lab.simulator import run_simulation
from sionna_link_lab.storage import RunStore

RunnerFn = Callable[[SimulationRequest], SimulationRun]


def create_app(
    db_path: str | Path | None = None,
    runner: RunnerFn | None = None,
    api_key_hash: str | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_db = Path(db_path or os.environ.get("LINK_LAB_DB_PATH", DEFAULT_DB_PATH))
    resolved_origins = cors_origins if cors_origins is not None else DEFAULT_CORS_ORIGINS
    resolved_key_hash = (
        api_key_hash
        if api_key_hash is not None
        else os.environ.get(API_KEY_HASH_ENV, "").strip() or None
    )
    store = RunStore(resolved_db)
    sim_runner = runner or run_simulation

    app = FastAPI(
        title="Sionna Link Lab API",
        version=__version__,
        description=(
            "Run reproducible uncoded QPSK/16-QAM AWGN link simulations on CPU "
            "using Sionna PHY and store results locally in SQLite."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    def get_store() -> RunStore:
        return store

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if not verify_api_key(x_api_key, resolved_key_hash):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "author": __author__,
            "license": __license__,
            "source": __source__,
        }

    @app.post(
        "/api/simulations",
        response_model=SimulationRun,
        status_code=201,
        dependencies=[Depends(require_api_key)],
    )
    def create_simulation(
        request: SimulationRequest,
        run_store: RunStore = Depends(get_store),
    ) -> SimulationRun:
        run = sim_runner(request)
        return run_store.save(run)

    @app.get(
        "/api/simulations",
        response_model=list[SimulationSummary],
        dependencies=[Depends(require_api_key)],
    )
    def list_simulations(
        limit: int = Query(default=50, ge=1, le=200),
        run_store: RunStore = Depends(get_store),
    ) -> list[SimulationSummary]:
        return run_store.list(limit=limit)

    @app.get(
        "/api/simulations/{run_id}",
        response_model=SimulationRun,
        dependencies=[Depends(require_api_key)],
    )
    def get_simulation(
        run_id: str,
        run_store: RunStore = Depends(get_store),
    ) -> SimulationRun:
        run = run_store.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Simulation run '{run_id}' not found.")
        return run

    @app.delete(
        "/api/simulations/{run_id}",
        status_code=204,
        dependencies=[Depends(require_api_key)],
    )
    def delete_simulation(
        run_id: str,
        run_store: RunStore = Depends(get_store),
    ) -> None:
        if not run_store.delete(run_id):
            raise HTTPException(status_code=404, detail=f"Simulation run '{run_id}' not found.")

    return app


app = create_app()
