"""FastAPI service for Sionna Link Lab."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from sionna_link_lab import __version__
from sionna_link_lab.models import SimulationRequest, SimulationRun, SimulationSummary
from sionna_link_lab.simulator import run_simulation
from sionna_link_lab.storage import DEFAULT_DB_PATH, RunStore

RunnerFn = Callable[[SimulationRequest], SimulationRun]


def create_app(
    db_path: str | Path | None = None,
    runner: RunnerFn | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_db = Path(db_path or os.environ.get("LINK_LAB_DB_PATH", DEFAULT_DB_PATH))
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
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def get_store() -> RunStore:
        return store

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/api/simulations", response_model=SimulationRun, status_code=201)
    def create_simulation(
        request: SimulationRequest,
        run_store: RunStore = Depends(get_store),
    ) -> SimulationRun:
        run = sim_runner(request)
        return run_store.save(run)

    @app.get("/api/simulations", response_model=list[SimulationSummary])
    def list_simulations(
        limit: int = Query(default=50, ge=1, le=200),
        run_store: RunStore = Depends(get_store),
    ) -> list[SimulationSummary]:
        return run_store.list(limit=limit)

    @app.get("/api/simulations/{run_id}", response_model=SimulationRun)
    def get_simulation(
        run_id: str,
        run_store: RunStore = Depends(get_store),
    ) -> SimulationRun:
        run = run_store.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Simulation run '{run_id}' not found.")
        return run

    return app


app = create_app()
