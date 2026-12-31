# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Command-line runner for Sionna Link Lab sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sionna_link_lab.models import SimulationRequest
from sionna_link_lab.plotting import save_ber_plot
from sionna_link_lab.simulator import run_simulation
from sionna_link_lab.storage import DEFAULT_DB_PATH, RunStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sionna-link-lab",
        description="Run a reproducible AWGN BER sweep (uncoded or 5G LDPC) with Sionna PHY on CPU.",
    )
    parser.add_argument("--modulation", choices=["qpsk", "16qam", "64qam"], default="qpsk")
    parser.add_argument("--coding", choices=["uncoded", "ldpc"], default="uncoded")
    parser.add_argument("--code-rate", type=float, default=0.5, help="Target LDPC code rate (0.2-0.95)")
    parser.add_argument("--channel", choices=["awgn", "rayleigh", "rician"], default="awgn")
    parser.add_argument("--rician-k-db", type=float, default=6.0, help="Rician K-factor (dB)")
    parser.add_argument("--start", type=float, default=0.0, help="Start Eb/N0 (dB)")
    parser.add_argument("--stop", type=float, default=8.0, help="Stop Eb/N0 (dB)")
    parser.add_argument("--step", type=float, default=2.0, help="Step Eb/N0 (dB)")
    parser.add_argument("--bits", type=int, default=100_000, help="Info bits per batch / point")
    parser.add_argument(
        "--target-errors",
        type=int,
        default=None,
        help="Optional adaptive mode: stop each point once this many errors are observed",
    )
    parser.add_argument(
        "--max-bits",
        type=int,
        default=None,
        help="Optional max bits per point in adaptive mode (up to 5,000,000)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--label", type=str, default=None, help="Optional run label")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--config", type=Path, default=None, help="Load SimulationRequest from exported run/config JSON")
    parser.add_argument("--plot", type=Path, default=None, help="Optional output PNG chart path")
    parser.add_argument("--no-save", action="store_true", help="Do not persist the run to SQLite")
    parser.add_argument("--json", action="store_true", help="Print full JSON result")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.config is not None:
        raw = json.loads(args.config.read_text(encoding="utf-8"))
        req_data = raw["request"] if isinstance(raw, dict) and "request" in raw else raw
        request = SimulationRequest.model_validate(req_data)
    else:
        request = SimulationRequest(
            modulation=args.modulation,
            coding=args.coding,
            code_rate=args.code_rate,
            channel=args.channel,
            rician_k_db=args.rician_k_db,
            ebno_db_start=args.start,
            ebno_db_stop=args.stop,
            ebno_db_step=args.step,
            bit_count=args.bits,
            target_errors=args.target_errors,
            max_bits=args.max_bits,
            seed=args.seed,
            label=args.label,
        )
    run = run_simulation(request)
    if not args.no_save:
        RunStore(args.db).save(run)

    plot_path = save_ber_plot(run, args.plot) if args.plot else None

    if args.json:
        print(json.dumps(run.model_dump(mode="json"), indent=2))
        return 0

    coding_tag = f"LDPC r={run.coderate:.2f}" if run.coding == "ldpc" else "uncoded"
    channel_tag = run.channel.upper()
    print(
        f"Run {run.id} | {request.modulation.upper()} {coding_tag}/{channel_tag} | "
        f"batch={request.bit_count:,} | seed={request.seed} | {run.runtime_seconds:.3f}s"
    )
    theory_col = "Uncoded Thry" if run.coding == "ldpc" else "Theory BER"
    bler_hdr = f" {'BLER':>10}" if run.coding == "ldpc" else ""
    print(f"{'Eb/N0 (dB)':>10} {'Bits':>10} {'Errors':>10} {'Observed BER':>14}{bler_hdr} {theory_col:>14} {'Note'}")
    for pt in run.points:
        note = "low errors" if pt.low_error_warning else ""
        bler_col = f" {pt.observed_bler:>10.5f}" if run.coding == "ldpc" and pt.observed_bler is not None else ""
        print(
            f"{pt.ebno_db:>10.2f} {pt.bit_count:>10,} {pt.error_count:>10,} "
            f"{pt.observed_ber:>14.6f}{bler_col} {pt.theoretical_ber:>14.6f} {note}"
        )
    if not args.no_save:
        print(f"Saved to {args.db}")
    if plot_path:
        print(f"Plot saved to {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
