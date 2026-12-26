"""Command-line runner for Sionna Link Lab sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sionna_link_lab.models import SimulationRequest
from sionna_link_lab.simulator import run_simulation
from sionna_link_lab.storage import DEFAULT_DB_PATH, RunStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sionna-link-lab",
        description="Run a reproducible uncoded AWGN BER sweep with Sionna PHY on CPU.",
    )
    parser.add_argument("--modulation", choices=["qpsk", "16qam"], default="qpsk")
    parser.add_argument("--start", type=float, default=0.0, help="Start Eb/N0 (dB)")
    parser.add_argument("--stop", type=float, default=8.0, help="Stop Eb/N0 (dB)")
    parser.add_argument("--step", type=float, default=2.0, help="Step Eb/N0 (dB)")
    parser.add_argument("--bits", type=int, default=100_000, help="Bits per Eb/N0 point")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--label", type=str, default=None, help="Optional run label")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--no-save", action="store_true", help="Do not persist the run to SQLite")
    parser.add_argument("--json", action="store_true", help="Print full JSON result")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    request = SimulationRequest(
        modulation=args.modulation,
        ebno_db_start=args.start,
        ebno_db_stop=args.stop,
        ebno_db_step=args.step,
        bit_count=args.bits,
        seed=args.seed,
        label=args.label,
    )
    run = run_simulation(request)
    if not args.no_save:
        RunStore(args.db).save(run)

    if args.json:
        print(json.dumps(run.model_dump(mode="json"), indent=2))
        return 0

    print(
        f"Run {run.id} | {request.modulation.upper()} uncoded/AWGN | "
        f"bits={request.bit_count:,} | seed={request.seed} | {run.runtime_seconds:.3f}s"
    )
    print(f"{'Eb/N0 (dB)':>10} {'Errors':>10} {'Observed BER':>14} {'Theory BER':>14} {'Note'}")
    for pt in run.points:
        note = "low errors" if pt.low_error_warning else ""
        print(
            f"{pt.ebno_db:>10.2f} {pt.error_count:>10,} "
            f"{pt.observed_ber:>14.6f} {pt.theoretical_ber:>14.6f} {note}"
        )
    if not args.no_save:
        print(f"Saved to {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
