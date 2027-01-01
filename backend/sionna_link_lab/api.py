# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""FastAPI service for Sionna Link Lab."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Callable, Literal
import uuid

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
from sionna_link_lab.advanced_phy import (
    compute_papr_ccdf,
    run_cdl_mimo_sweep,
    run_geometric_shaping_benchmark,
    run_mu_mimo_sweep,
    run_otfs_sweep,
    run_ris_sweep,
)
from sionna_link_lab.impairments import compare_impairments_with_constellation
from sionna_link_lab.mimo import run_alamouti_2x2_sweep
from sionna_link_lab.models import (
    Modulation,
    SimulationRequest,
    SimulationRun,
    SimulationSummary,
    SweepPoint,
)
from sionna_link_lab.neural_demapper import benchmark_neural_demapper
from sionna_link_lab.ofdm import CsiMode, TdlModel, run_ofdm_tdl_sweep
from sionna_link_lab.simulator import collect_package_versions, run_simulation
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
    speed_mps: float = Field(default=3.0, ge=0.0, le=300.0)
    scs_khz: float = Field(default=30.0, ge=15.0, le=240.0)
    cp_length: int = Field(default=6, ge=1, le=32)
    perfect_csi: bool = True
    csi_mode: CsiMode | None = None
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
    pa_backoff_db: float | None = Field(default=None, ge=-6.0, le=20.0)
    cfo_rad_per_sym: float = Field(default=0.0, ge=-0.2, le=0.2)
    iq_amp_db: float = Field(default=0.0, ge=-6.0, le=6.0)
    iq_phase_deg: float = Field(default=0.0, ge=-30.0, le=30.0)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class MimoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modulation: Modulation = "qpsk"
    ebno_db_start: float = Field(default=0.0, ge=-10.0, le=24.0)
    ebno_db_stop: float = Field(default=12.0, ge=-10.0, le=24.0)
    ebno_db_step: float = Field(default=3.0, ge=0.5, le=10.0)
    bit_count: int = Field(default=60_000, ge=6_000, le=240_000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class PaprRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modulation: Modulation = "16qam"
    fft_size: int = Field(default=64, ge=16, le=256)
    num_symbols: int = Field(default=512, ge=64, le=2048)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class OtfsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modulation: Modulation = "qpsk"
    ebno_db_start: float = Field(default=0.0, ge=-10.0, le=24.0)
    ebno_db_stop: float = Field(default=12.0, ge=-10.0, le=24.0)
    ebno_db_step: float = Field(default=4.0, ge=0.5, le=10.0)
    speed_mps: float = Field(default=120.0, ge=0.0, le=500.0)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class CdlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modulation: Modulation = "qpsk"
    cdl_model: Literal["A", "B", "C", "D", "E"] = "A"
    ebno_db_start: float = Field(default=0.0, ge=-10.0, le=24.0)
    ebno_db_stop: float = Field(default=12.0, ge=-10.0, le=24.0)
    ebno_db_step: float = Field(default=4.0, ge=0.5, le=10.0)
    batch_size: int = Field(default=8, ge=4, le=32)
    speed_mps: float = Field(default=3.0, ge=0.0, le=300.0)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class RisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modulation: Modulation = "qpsk"
    num_elements: int = Field(default=32, ge=4, le=128)
    ebno_db_start: float = Field(default=-10.0, ge=-20.0, le=20.0)
    ebno_db_stop: float = Field(default=10.0, ge=-20.0, le=24.0)
    ebno_db_step: float = Field(default=5.0, ge=0.5, le=10.0)
    bit_count: int = Field(default=60_000, ge=6_000, le=240_000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class MuMimoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    snr_db_start: float = Field(default=0.0, ge=-10.0, le=30.0)
    snr_db_stop: float = Field(default=25.0, ge=-10.0, le=40.0)
    snr_db_step: float = Field(default=5.0, ge=1.0, le=10.0)
    num_trials: int = Field(default=2000, ge=200, le=5000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class ShapingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ebno_db: float = Field(default=10.0, ge=0.0, le=24.0)
    train_steps: int = Field(default=120, ge=20, le=400)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


def _sweep_values(start: float, stop: float, step: float) -> list[float]:
    if stop < start:
        raise HTTPException(status_code=422, detail="ebno_db_stop must be >= ebno_db_start.")
    count = int(round((stop - start) / step)) + 1 if stop > start else 1
    if count > 25:
        raise HTTPException(status_code=422, detail="Experiment sweep limited to 25 Eb/N0 points.")
    vals = [round(start + i * step, 4) for i in range(count)]
    return [v for v in vals if v <= stop + 1e-9] or [round(start, 4)]


def _save_experiment_run(
    run_store: RunStore,
    *,
    modulation: Modulation,
    channel_tag: str,
    label: str,
    ebno_db_start: float,
    ebno_db_stop: float,
    ebno_db_step: float,
    bit_count: int,
    seed: int,
    runtime_seconds: float,
    points: list[SweepPoint],
    extra_metadata: dict[str, str] | None = None,
) -> SimulationRun:
    # Clamp bit_count for the embedded SimulationRequest summary record.
    safe_bits = max(1_000, min(bit_count, 1_000_000))
    req = SimulationRequest(
        modulation=modulation,
        coding="uncoded",
        channel="awgn",
        ebno_db_start=ebno_db_start,
        ebno_db_stop=ebno_db_stop,
        ebno_db_step=max(0.1, ebno_db_step),
        bit_count=safe_bits - (safe_bits % 6),
        seed=seed,
        label=label,
    )
    versions = collect_package_versions()
    if extra_metadata:
        versions.update(extra_metadata)
    run = SimulationRun(
        id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc),
        label=label,
        coding="uncoded",
        coderate=1.0,
        channel=channel_tag,
        device="cpu",
        request=req,
        points=points,
        package_versions=versions,
        runtime_seconds=runtime_seconds,
        warnings=[p.low_error_warning for p in points if p.low_error_warning],
    )
    return run_store.save(run)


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
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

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
    def run_ofdm_experiment(
        request: OfdmRequest,
        run_store: RunStore = Depends(get_store),
    ) -> dict[str, object]:
        ebnos = _sweep_values(request.ebno_db_start, request.ebno_db_stop, request.ebno_db_step)
        res = run_ofdm_tdl_sweep(
            modulation=request.modulation,
            tdl_model=request.tdl_model,
            ebno_db_values=ebnos,
            batch_size=request.batch_size,
            delay_spread_ns=request.delay_spread_ns,
            speed_mps=request.speed_mps,
            scs_khz=request.scs_khz,
            cp_length=request.cp_length,
            perfect_csi=request.perfect_csi,
            csi_mode=request.csi_mode,
            seed=request.seed,
        )
        csi_tag = res.csi_mode.upper()
        saved = _save_experiment_run(
            run_store,
            modulation=request.modulation,
            channel_tag=f"tdl-{request.tdl_model.lower()}",
            label=f"OFDM TDL-{request.tdl_model} ({csi_tag}, {request.speed_mps:g} m/s)",
            ebno_db_start=request.ebno_db_start,
            ebno_db_stop=request.ebno_db_stop,
            ebno_db_step=request.ebno_db_step,
            bit_count=res.points[0].bit_count if res.points else 12_000,
            seed=request.seed,
            runtime_seconds=res.runtime_seconds,
            extra_metadata={
                "experiment": "ofdm",
                "tdl_model": request.tdl_model,
                "delay_spread_ns": str(request.delay_spread_ns),
                "speed_mps": str(request.speed_mps),
                "batch_size": str(request.batch_size),
                "perfect_csi": str(res.perfect_csi).lower(),
                "csi_mode": res.csi_mode,
            },
            points=[
                SweepPoint(
                    ebno_db=p.ebno_db,
                    bit_count=p.bit_count,
                    error_count=p.error_count,
                    observed_ber=p.ber,
                    theoretical_ber=0.0,
                    theoretical_sigma=0.0,
                    low_error_warning="low errors (< 100)" if p.error_count < 100 else None,
                )
                for p in res.points
            ],
        )
        payload = asdict(res)
        payload["run_id"] = saved.id
        return payload

    @app.post("/api/experiments/neural-demapper", dependencies=[Depends(require_api_key)])
    def run_neural_demapper_experiment(
        request: NeuralDemapperRequest,
        run_store: RunStore = Depends(get_store),
    ) -> dict[str, object]:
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
        saved = _save_experiment_run(
            run_store,
            modulation=request.modulation,
            channel_tag="neural-mlp",
            label=f"Neural MLP ({res.parameter_count}p)",
            ebno_db_start=request.ebno_db_start,
            ebno_db_stop=request.ebno_db_stop,
            ebno_db_step=request.ebno_db_step,
            bit_count=request.eval_bits,
            seed=request.seed,
            runtime_seconds=res.train_seconds,
            extra_metadata={
                "experiment": "neural-demapper",
                "train_steps": str(request.train_steps),
                "parameter_count": str(res.parameter_count),
                "eval_bits": str(request.eval_bits),
            },
            points=[
                SweepPoint(
                    ebno_db=p.ebno_db,
                    bit_count=request.eval_bits,
                    error_count=int(round(p.neural_ber * request.eval_bits)),
                    observed_ber=p.neural_ber,
                    theoretical_ber=p.classical_ber,
                    theoretical_sigma=0.0,
                )
                for p in res.points
            ],
        )
        payload = asdict(res)
        payload["run_id"] = saved.id
        return payload

    @app.post("/api/experiments/impairments", dependencies=[Depends(require_api_key)])
    def run_impairments_experiment(
        request: ImpairmentsRequest,
        run_store: RunStore = Depends(get_store),
    ) -> dict[str, object]:
        ebnos = _sweep_values(request.ebno_db_start, request.ebno_db_stop, request.ebno_db_step)
        try:
            pts, constellation = compare_impairments_with_constellation(
                modulation=request.modulation,
                ebno_db_values=ebnos,
                bit_count=request.bit_count,
                phase_noise_std_rad=request.phase_noise_std_rad,
                adc_bits=request.adc_bits,
                pa_backoff_db=request.pa_backoff_db,
                cfo_rad_per_sym=request.cfo_rad_per_sym,
                iq_amp_db=request.iq_amp_db,
                iq_phase_deg=request.iq_phase_deg,
                seed=request.seed,
                constellation_sample_size=400,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        tags = []
        if request.phase_noise_std_rad > 0:
            tags.append(f"pn={request.phase_noise_std_rad}")
        if request.adc_bits is not None:
            tags.append(f"{request.adc_bits}b-adc")
        if request.pa_backoff_db is not None:
            tags.append(f"pa={request.pa_backoff_db}dB")
        if request.cfo_rad_per_sym != 0:
            tags.append(f"cfo={request.cfo_rad_per_sym}")
        if request.iq_amp_db != 0 or request.iq_phase_deg != 0:
            tags.append(f"iq={request.iq_amp_db}dB/{request.iq_phase_deg}deg")
        saved = _save_experiment_run(
            run_store,
            modulation=request.modulation,
            channel_tag="rf-impaired",
            label=f"RF ({', '.join(tags) or 'ideal'})",
            ebno_db_start=request.ebno_db_start,
            ebno_db_stop=request.ebno_db_stop,
            ebno_db_step=request.ebno_db_step,
            bit_count=request.bit_count,
            seed=request.seed,
            runtime_seconds=0.0,
            extra_metadata={
                "experiment": "rf-impairments",
                "phase_noise_std_rad": str(request.phase_noise_std_rad),
                "adc_bits": str(request.adc_bits) if request.adc_bits is not None else "none",
                "pa_backoff_db": str(request.pa_backoff_db) if request.pa_backoff_db is not None else "none",
                "cfo_rad_per_sym": str(request.cfo_rad_per_sym),
                "iq_amp_db": str(request.iq_amp_db),
                "iq_phase_deg": str(request.iq_phase_deg),
            },
            points=[
                SweepPoint(
                    ebno_db=p.ebno_db,
                    bit_count=request.bit_count,
                    error_count=int(round(p.impaired_ber * request.bit_count)),
                    observed_ber=p.impaired_ber,
                    theoretical_ber=p.ideal_ber,
                    theoretical_sigma=0.0,
                )
                for p in pts
            ],
        )
        return {
            "run_id": saved.id,
            "modulation": request.modulation,
            "phase_noise_std_rad": request.phase_noise_std_rad,
            "adc_bits": request.adc_bits,
            "pa_backoff_db": request.pa_backoff_db,
            "cfo_rad_per_sym": request.cfo_rad_per_sym,
            "iq_amp_db": request.iq_amp_db,
            "iq_phase_deg": request.iq_phase_deg,
            "seed": request.seed,
            "constellation_ebno_db": ebnos[-1],
            "constellation": constellation,
            "points": [asdict(p) for p in pts],
        }

    @app.post("/api/experiments/mimo", dependencies=[Depends(require_api_key)])
    def run_mimo_experiment(
        request: MimoRequest,
        run_store: RunStore = Depends(get_store),
    ) -> dict[str, object]:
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
        saved = _save_experiment_run(
            run_store,
            modulation=request.modulation,
            channel_tag="mimo-2x2",
            label="2x2 Alamouti STBC",
            ebno_db_start=request.ebno_db_start,
            ebno_db_stop=request.ebno_db_stop,
            ebno_db_step=request.ebno_db_step,
            bit_count=request.bit_count,
            seed=request.seed,
            runtime_seconds=res.runtime_seconds,
            extra_metadata={
                "experiment": "mimo",
                "scheme": "alamouti-2x2",
            },
            points=[
                SweepPoint(
                    ebno_db=p.ebno_db,
                    bit_count=request.bit_count,
                    error_count=int(round(p.alamouti_2x2_ber * request.bit_count)),
                    observed_ber=p.alamouti_2x2_ber,
                    theoretical_ber=p.siso_ber,
                    theoretical_sigma=0.0,
                )
                for p in res.points
            ],
        )
        payload = asdict(res)
        payload["run_id"] = saved.id
        return payload

    @app.post("/api/experiments/papr", dependencies=[Depends(require_api_key)])
    def run_papr_experiment(request: PaprRequest) -> dict[str, object]:
        return asdict(
            compute_papr_ccdf(
                modulation=request.modulation,
                fft_size=request.fft_size,
                num_symbols=request.num_symbols,
                seed=request.seed,
            )
        )

    @app.post("/api/experiments/otfs", dependencies=[Depends(require_api_key)])
    def run_otfs_experiment(request: OtfsRequest) -> dict[str, object]:
        ebnos = _sweep_values(request.ebno_db_start, request.ebno_db_stop, request.ebno_db_step)
        return asdict(
            run_otfs_sweep(
                modulation=request.modulation,
                ebno_db_values=ebnos,
                speed_mps=request.speed_mps,
                seed=request.seed,
            )
        )

    @app.post("/api/experiments/cdl", dependencies=[Depends(require_api_key)])
    def run_cdl_experiment(request: CdlRequest) -> dict[str, object]:
        ebnos = _sweep_values(request.ebno_db_start, request.ebno_db_stop, request.ebno_db_step)
        return asdict(
            run_cdl_mimo_sweep(
                modulation=request.modulation,
                cdl_model=request.cdl_model,
                ebno_db_values=ebnos,
                batch_size=request.batch_size,
                speed_mps=request.speed_mps,
                seed=request.seed,
            )
        )

    @app.post("/api/experiments/ris", dependencies=[Depends(require_api_key)])
    def run_ris_experiment(request: RisRequest) -> dict[str, object]:
        ebnos = _sweep_values(request.ebno_db_start, request.ebno_db_stop, request.ebno_db_step)
        return asdict(
            run_ris_sweep(
                modulation=request.modulation,
                num_elements=request.num_elements,
                ebno_db_values=ebnos,
                bit_count=request.bit_count,
                seed=request.seed,
            )
        )

    @app.post("/api/experiments/mu-mimo", dependencies=[Depends(require_api_key)])
    def run_mu_mimo_experiment(request: MuMimoRequest) -> dict[str, object]:
        snrs = _sweep_values(request.snr_db_start, request.snr_db_stop, request.snr_db_step)
        return asdict(
            run_mu_mimo_sweep(
                snr_db_values=snrs,
                num_trials=request.num_trials,
                seed=request.seed,
            )
        )

    @app.post("/api/experiments/shaping", dependencies=[Depends(require_api_key)])
    def run_shaping_experiment(request: ShapingRequest) -> dict[str, object]:
        return asdict(
            run_geometric_shaping_benchmark(
                ebno_db=request.ebno_db,
                train_steps=request.train_steps,
                seed=request.seed,
            )
        )

    return app


app = create_app()
