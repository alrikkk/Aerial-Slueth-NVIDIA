# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Reproduce docs/ber_comparison.png using Sionna Link Lab on CPU."""

from __future__ import annotations

from pathlib import Path

from sionna_link_lab.models import SimulationRequest
from sionna_link_lab.simulator import run_simulation

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "docs" / "ber_comparison.png"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    configs = [
        ("qpsk", "uncoded", "awgn", "QPSK uncoded (AWGN)", "#0066cc", "o"),
        ("16qam", "uncoded", "awgn", "16-QAM uncoded (AWGN)", "#d97706", "s"),
        ("64qam", "uncoded", "awgn", "64-QAM uncoded (AWGN)", "#1a7f37", "^"),
        ("qpsk", "ldpc", "awgn", "QPSK 5G LDPC r=1/2 (AWGN)", "#111827", "D"),
    ]

    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=160)
    for mod, coding, channel, label, color, marker in configs:
        if coding == "ldpc":
            stop, step, bits = 4.0, 1.0, 50_000
        else:
            stop, step = 12.0, 2.0
            bits = 120_000 if mod == "64qam" else 100_000

        req = SimulationRequest(
            modulation=mod,
            coding=coding,
            channel=channel,
            ebno_db_start=0.0,
            ebno_db_stop=stop,
            ebno_db_step=step,
            bit_count=bits,
            seed=42,
        )
        run = run_simulation(req)
        obs_x = [p.ebno_db for p in run.points if p.observed_ber > 0]
        obs_y = [p.observed_ber for p in run.points if p.observed_ber > 0]

        if coding == "uncoded":
            th_x = [p.ebno_db for p in run.points if p.theoretical_ber > 0]
            th_y = [p.theoretical_ber for p in run.points if p.theoretical_ber > 0]
            ax.semilogy(th_x, th_y, linestyle="--", linewidth=1.25, color=color, alpha=0.65)
        if obs_x:
            ax.semilogy(
                obs_x,
                obs_y,
                marker=marker,
                linewidth=1.9,
                markersize=5,
                color=color,
                label=label,
            )

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#6b7280", linestyle="--", linewidth=1.25))
    labels.append("Dashed = exact uncoded theory")

    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit-Error Rate (log scale)")
    ax.set_title("Sionna Link Lab — AWGN BER Comparison (M5 CPU, seed=42)")
    ax.set_ylim(1e-4, 0.5)
    ax.grid(True, which="major", linestyle=":", alpha=0.6)
    ax.legend(handles, labels, loc="lower left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH)
    plt.close(fig)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
