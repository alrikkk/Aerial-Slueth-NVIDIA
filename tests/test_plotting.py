"""Tests for static Matplotlib PNG chart export."""

from datetime import datetime, timezone
from pathlib import Path

from sionna_link_lab.models import SimulationRequest, SimulationRun, SweepPoint
from sionna_link_lab.plotting import save_ber_plot


def test_save_ber_plot_creates_png(tmp_path: Path) -> None:
    req = SimulationRequest(
        modulation="qpsk",
        ebno_db_start=0.0,
        ebno_db_stop=6.0,
        ebno_db_step=6.0,
        bit_count=100_000,
        seed=42,
    )
    run = SimulationRun(
        id="plot-test",
        created_at=datetime.now(timezone.utc),
        request=req,
        points=[
            SweepPoint(
                ebno_db=0.0,
                bit_count=100_000,
                error_count=7903,
                observed_ber=0.07903,
                theoretical_ber=0.07865,
                theoretical_sigma=0.00085,
            ),
            SweepPoint(
                ebno_db=6.0,
                bit_count=100_000,
                error_count=50,
                observed_ber=0.0005,
                theoretical_ber=0.002388,
                theoretical_sigma=0.00015,
                low_error_warning="low errors",
            ),
        ],
        package_versions={"python": "3.12.16"},
        runtime_seconds=0.01,
    )
    out = tmp_path / "charts" / "qpsk.png"
    result = save_ber_plot(run, out)
    assert result == out
    assert out.exists()
    assert out.read_bytes().startswith(b"\x89PNG")
