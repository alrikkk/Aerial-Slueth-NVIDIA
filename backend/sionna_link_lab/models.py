# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Pydantic schemas and input bounds for Sionna Link Lab."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sionna_link_lab.theory import bits_per_symbol

Modulation = Literal["qpsk", "16qam", "64qam", "256qam", "1024qam"]
Coding = Literal["uncoded", "ldpc", "polar"]
Channel = Literal["awgn", "rayleigh", "rician"]
PolarDecoderType = Literal["SC", "SCL"]

LDPC_INFO_BITS = 500
LDPC_CODE_BITS = 1_000
LDPC_CODE_RATE = LDPC_INFO_BITS / LDPC_CODE_BITS
POLAR_INFO_BITS = 100

MIN_EBNO_DB = -10.0
MAX_EBNO_DB = 30.0
MIN_STEP_DB = 0.1
MAX_STEP_DB = 10.0
MAX_SWEEP_POINTS = 41
MIN_BIT_COUNT = 1_000
MAX_BIT_COUNT = 1_000_000
MAX_ADAPTIVE_BITS = 5_000_000
MIN_RELIABLE_ERRORS = 100


class SimulationRequest(BaseModel):
    """Validated parameters for a link sweep."""

    model_config = ConfigDict(extra="forbid")

    modulation: Modulation = Field(
        default="qpsk",
        description="Modulation scheme (Gray-mapped QAM).",
    )
    coding: Coding = Field(
        default="uncoded",
        description="Channel coding: uncoded (rate 1.0) or 5G LDPC.",
    )
    code_rate: float = Field(
        default=LDPC_CODE_RATE,
        ge=0.2,
        le=0.95,
        description=(
            "Target 5G LDPC / Polar code rate (e.g., 0.5, 0.6667, 0.75, 0.8333). "
            "Ignored when coding='uncoded'."
        ),
    )
    ldpc_iterations: int = Field(
        default=20,
        ge=1,
        le=60,
        description="Belief-propagation iterations for 5G LDPC decoding.",
    )
    ldpc_k: int = Field(
        default=LDPC_INFO_BITS,
        ge=100,
        le=2000,
        description="Information block length k for 5G LDPC (default 500).",
    )
    polar_decoder_type: PolarDecoderType = Field(
        default="SCL",
        description="5G Polar decoder type: SC or SCL (list_size=8).",
    )
    harq_max_tx: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Max HARQ Chase Combining transmissions per code block (1 = no HARQ).",
    )
    channel: Channel = Field(
        default="awgn",
        description="Channel model: awgn, rayleigh, or rician (flat fading with perfect CSI).",
    )
    rician_k_db: float = Field(
        default=6.0,
        ge=-10.0,
        le=30.0,
        description="Rician K-factor in dB (LOS/NLOS power ratio). Used when channel='rician'.",
    )
    target_errors: int | None = Field(
        default=None,
        ge=1,
        le=10_000,
        description=(
            "Optional adaptive stopping target: keep sending batches of bit_count "
            "until at least target_errors bit errors are observed or max_bits is reached."
        ),
    )
    max_bits: int | None = Field(
        default=None,
        ge=MIN_BIT_COUNT,
        le=MAX_ADAPTIVE_BITS,
        description="Upper bound on transmitted bits per Eb/N0 point in adaptive mode.",
    )
    ebno_db_start: float = Field(
        default=0.0,
        ge=MIN_EBNO_DB,
        le=MAX_EBNO_DB,
        description="Starting Eb/N0 value in dB.",
    )
    ebno_db_stop: float = Field(
        default=8.0,
        ge=MIN_EBNO_DB,
        le=MAX_EBNO_DB,
        description="Ending Eb/N0 value in dB (inclusive when aligned with step).",
    )
    ebno_db_step: float = Field(
        default=1.0,
        ge=MIN_STEP_DB,
        le=MAX_STEP_DB,
        description="Step size between Eb/N0 points in dB.",
    )
    bit_count: int = Field(
        default=100_000,
        ge=MIN_BIT_COUNT,
        le=MAX_BIT_COUNT,
        description="Number of transmitted bits per Eb/N0 point.",
    )
    seed: int = Field(
        default=42,
        ge=0,
        le=2**32 - 1,
        description="Random seed for reproducible simulation results.",
    )
    label: str | None = Field(
        default=None,
        max_length=120,
        description="Optional human-readable label for the saved run.",
    )

    @model_validator(mode="after")
    def validate_sweep(self) -> SimulationRequest:
        if self.ebno_db_stop < self.ebno_db_start:
            raise ValueError("ebno_db_stop must be greater than or equal to ebno_db_start.")

        points = self.ebno_points()
        if len(points) > MAX_SWEEP_POINTS:
            raise ValueError(
                f"Sweep produces {len(points)} Eb/N0 points; maximum allowed is {MAX_SWEEP_POINTS}."
            )

        k = bits_per_symbol(self.modulation)
        if self.coding == "ldpc":
            if self.bit_count % self.ldpc_k != 0:
                raise ValueError(
                    f"bit_count ({self.bit_count}) must be a multiple of "
                    f"{self.ldpc_k} for 5G LDPC coding."
                )
        elif self.coding == "polar":
            if self.bit_count % POLAR_INFO_BITS != 0:
                raise ValueError(
                    f"bit_count ({self.bit_count}) must be a multiple of "
                    f"{POLAR_INFO_BITS} for 5G Polar coding."
                )
        elif self.bit_count % k != 0:
            raise ValueError(
                f"bit_count ({self.bit_count}) must be a multiple of {k} for {self.modulation}."
            )
        if self.target_errors is not None and self.max_bits is not None:
            if self.max_bits < self.bit_count:
                raise ValueError(
                    f"max_bits ({self.max_bits}) must be >= bit_count ({self.bit_count})."
                )
        return self

    def ebno_points(self) -> list[float]:
        """Generate ordered Eb/N0 values in dB, rounded to avoid float drift."""
        span = self.ebno_db_stop - self.ebno_db_start
        steps = int(round(span / self.ebno_db_step)) if span > 0 else 0
        # Ensure we don't overshoot stop due to rounding.
        values: list[float] = []
        for idx in range(steps + 1):
            val = round(self.ebno_db_start + idx * self.ebno_db_step, 6)
            if val <= self.ebno_db_stop + 1e-9:
                values.append(val)
        return values or [round(self.ebno_db_start, 6)]


class SweepPoint(BaseModel):
    """Simulation and theoretical results at a single Eb/N0 value."""

    ebno_db: float
    bit_count: int
    error_count: int
    observed_ber: float
    theoretical_ber: float
    theoretical_sigma: float
    low_error_warning: str | None = None
    block_count: int | None = None
    block_error_count: int | None = None
    observed_bler: float | None = None


class SimulationRun(BaseModel):
    """Complete record of a reproducible simulation run."""

    id: str
    created_at: datetime
    label: str | None = None
    coding: Coding = "uncoded"
    coderate: float = 1.0
    channel: str = "awgn"
    device: str = "cpu"
    request: SimulationRequest
    points: list[SweepPoint]
    package_versions: dict[str, str]
    runtime_seconds: float
    warnings: list[str] = Field(default_factory=list)


class SimulationSummary(BaseModel):
    """Lightweight metadata returned when listing saved runs."""

    id: str
    created_at: datetime
    label: str | None = None
    modulation: Modulation
    coding: Coding = "uncoded"
    channel: str = "awgn"
    ebno_db_start: float
    ebno_db_stop: float
    ebno_db_step: float
    bit_count: int
    seed: int
    runtime_seconds: float
