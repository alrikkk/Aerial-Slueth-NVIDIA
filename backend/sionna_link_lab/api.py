# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""FastAPI service for Sionna Link Lab."""

from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from typing import Callable, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from sionna_link_lab import __author__, __license__, __source__, __version__
from sionna_link_lab.config import (
    API_KEY_HASH_ENV,
    DEFAULT_CORS_ORIGINS,
    DEFAULT_DB_PATH,
    verify_api_key,
)
from sionna_link_lab.impairments import compare_impairments_with_constellation
from sionna_link_lab.mimo import run_alamouti_2x2_sweep
from sionna_link_lab.models import (
    Modulation,
    SimulationRequest,
    SimulationRun,
    SimulationSummary,
)
from sionna_link_lab.neural_demapper import benchmark_neural_demapper
from sionna_link_lab.ofdm import TdlModel, run_ofdm_tdl_sweep
from sionna_link_lab.simulator import run_simulation
from sionna_link_lab.storage import RunStore

RunnerFn = Callable[[SimulationRequest], SimulationRun]


class OfdmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modulation: Modulation = "qpsk"
    tdl_model: TdlModel = "A"
    ebno_db_start: float = Field(default=0.0, ge=-10.0, le=30.0)
    ebno_db_stop: float = Field(default=12.0, ge=-10.0, le=30.0)
    ebno_db_step: float = Field(default=3.0, ge=0.5, le=10.0)
    batch_size: int = Field(default=16, ge=4, le=128)
    delay_spread_ns: float = Field(default=100.0, ge=10.0, le=1000.0)
    perfect_csi: bool = True
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class NeuralDemapperRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modulation: Modulation = "qpsk"
    ebno_db_start: float = Field(default=0.0, ge=-10.0, le=20.0)
    ebno_db_stop: float = Field(default=8.0, ge=-10.0, le=20.0)
    ebno_db_step: float = Field(default=2.0, ge=0.5, le=10.0)
    train_steps: int = Field(default=150, ge=20, le=500)
    eval_bits: int = Field(default=60_000, ge=6_000, le=240_000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class ImpairmentsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modulation: Modulation = "16qam"
    ebno_db_start: float = Field(default=0.0, ge=-10.0, le=24.0)
    ebno_db_stop: float = Field(default=12.0, ge=-10.0, le=24.0)
    ebno_db_step: float = Field(default=2.0, ge=0.5, le=10.0)
    bit_count: int = Field(default=60_000, ge=6_000, le=300_000)
    phase_noise_std_rad: float = Field(default=0.1, ge=0.0, le=0.5)
    adc_bits: int | None = Field(default=4, ge=1, le=12)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class MimoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modulation: Modulation = "qpsk"
    ebno_db_start: float = Field(default=0.0, ge=-10.0, le=24.0)
    ebno_db_stop: float = Field(default=12.0, ge=-10.0, le=24.0)
    ebno_db_step: float = Field(default=3.0, ge=0.5, le=10.0)
    bit_count: int = Field(default=60_000, ge=6_000, le=240_000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


def _sweep_values(start: float, stop: float, step: float) -> list[float]:
    if stop < start:
        raise HTTPException(status_code=422, detail="ebno_db_stop must be >= ebno_db_start.")
    count = int(round((stop - start) / step)) + 1 if stop > start else 1
    if count > 25:
        raise HTTPException(status_code=422, detail="Experiment sweep limited to 25 Eb/N0 points.")
    vals = [round(start + i * step, 4) for i in range(count)]
    return [v for v in vals if v <= stop + 1e-9] or [round(start, 4)]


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

    @app.post("/api/experiments/ofdm", dependencies=[Depends(require_api_key)])
    def run_ofdm_experiment(request: OfdmRequest) -> dict[str, object]:
        ebnos = _sweep_values(request.ebno_db_start, request.ebno_db_stop, request.ebno_db_step)
        res = run_ofdm_tdl_sweep(
            modulation=request.modulation,
            tdl_model=request.tdl_model,
            ebno_db_values=ebnos,
            batch_size=request.batch_size,
            delay_spread_ns=request.delay_spread_ns,
            perfect_csi=request.perfect_csi,
            seed=request.seed,
        )
        return asdict(res)

    @app.post("/api/experiments/neural-demapper", dependencies=[Depends(require_api_key)])
    def run_neural_demapper_experiment(request: NeuralDemapperRequest) -> dict[str, object]:
        ebnos = _sweep_values(request.ebno_db_start, request.ebno_db_stop, request.ebno_db_step)
        try:
            res = benchmark_neural_demapper(
                modulation=request.modulation,
                ebno_db_values=ebnos,
                train_steps=request.train_steps,
                eval_bits=request.eval_bits,
                seed=request.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return asdict(res)

    @app.post("/api/experiments/impairments", dependencies=[Depends(require_api_key)])
    def run_impairments_experiment(request: ImpairmentsRequest) -> dict[str, object]:
        ebnos = _sweep_values(request.ebno_db_start, request.ebno_db_stop, request.ebno_db_step)
        try:
            pts, constellation = compare_impairments_with_constellation(
                modulation=request.modulation,
                ebno_db_values=ebnos,
                bit_count=request.bit_count,
                phase_noise_std_rad=request.phase_noise_std_rad,
                adc_bits=request.adc_bits,
                seed=request.seed,
                constellation_sample_size=400,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "modulation": request.modulation,
            "phase_noise_std_rad": request.phase_noise_std_rad,
            "adc_bits": request.adc_bits,
            "seed": request.seed,
            "constellation_ebno_db": ebnos[-1],
            "constellation": constellation,
            "points": [asdict(p) for p in pts],
        }

    @app.post("/api/experiments/mimo", dependencies=[Depends(require_api_key)])
    def run_mimo_experiment(request: MimoRequest) -> dict[str, object]:
        ebnos = _sweep_values(request.ebno_db_start, request.ebno_db_stop, request.ebno_db_step)
        try:
            res = run_alamouti_2x2_sweep(
                modulation=request.modulation,
                ebno_db_values=ebnos,
                bit_count=request.bit_count,
                seed=request.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return asdict(res)

    return app


app = create_app()
