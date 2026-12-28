# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Static Matplotlib BER plot export for CLI runs."""

from __future__ import annotations

import math
from pathlib import Path

from sionna_link_lab.models import SimulationRun


def save_ber_plot(run: SimulationRun, output_path: str | Path) -> Path:
    """Save a log-scale BER vs Eb/N0 PNG chart for a completed simulation run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    xs = [p.ebno_db for p in run.points]
    obs_x = [p.ebno_db for p in run.points if p.observed_ber > 0]
    obs_y = [p.observed_ber for p in run.points if p.observed_ber > 0]
    theory_x = [p.ebno_db for p in run.points if p.theoretical_ber > 0]
    theory_y = [p.theoretical_ber for p in run.points if p.theoretical_ber > 0]
    warn_x = [p.ebno_db for p in run.points if p.low_error_warning and p.observed_ber > 0]
    warn_y = [p.observed_ber for p in run.points if p.low_error_warning and p.observed_ber > 0]

    coding_label = "5G LDPC (r=1/2)" if run.coding == "ldpc" else "uncoded"
    channel_label = "Rayleigh" if run.channel == "rayleigh" else "AWGN"
    mod_label = run.request.modulation.upper()

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)

    if theory_x:
        theory_label = (
            f"{mod_label} uncoded theory"
            if run.coding == "ldpc"
            else f"{mod_label} theory"
        )
        ax.semilogy(
            theory_x,
            theory_y,
            linestyle="--",
            linewidth=1.6,
            color="#38bdf8",
            label=theory_label,
        )

    if obs_x:
        ax.semilogy(
            obs_x,
            obs_y,
            marker="o",
            linewidth=2.0,
            color="#0284c7",
            label=f"{mod_label} {coding_label} (simulated)",
        )

    if warn_x:
        ax.scatter(
            warn_x,
            warn_y,
            s=110,
            facecolors="none",
            edgecolors="#eab308",
            linewidths=1.5,
            linestyles="--",
            zorder=5,
            label="< 100 errors (high variance)",
        )

    # Cap log-decade ticks to at most ~8 labels so high-SNR sweeps stay legible.
    pos_vals = obs_y + theory_y
    if pos_vals:
        min_exp = min(-4, math.floor(math.log10(min(pos_vals))))
        max_exp = max(-0.5, math.ceil(math.log10(max(pos_vals))))
        step = max(1, math.ceil((max_exp - min_exp) / 8))
        ticks = [10.0**exp for exp in range(int(math.ceil(min_exp)), int(math.floor(max_exp)) + 1, step)]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"1e{int(round(math.log10(y)))}"))
        ax.set_ylim(10.0**min_exp, 10.0**max_exp)

    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit-Error Rate (log scale)")
    ax.set_title(
        f"{mod_label} ({coding_label}, {channel_label}) — seed {run.request.seed}"
    )
    ax.grid(True, which="major", linestyle=":", alpha=0.6)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)
    return dest
