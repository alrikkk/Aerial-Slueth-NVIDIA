# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Integration tests for 2x2 MIMO Alamouti STBC diversity simulation."""

import pytest

pytest.importorskip("sionna")

from sionna_link_lab.mimo import run_alamouti_2x2_sweep


def test_alamouti_2x2_beats_siso_rayleigh() -> None:
    res = run_alamouti_2x2_sweep(
        modulation="qpsk",
        ebno_db_values=[0.0, 9.0],
        bit_count=60_000,
        seed=42,
    )
    assert len(res.points) == 2
    # Spatial diversity (order 4 vs 1) should strongly lower BER at 9 dB.
    assert res.points[1].alamouti_2x2_ber < res.points[1].siso_ber
    assert res.points[1].alamouti_2x2_ber < res.points[0].alamouti_2x2_ber
    assert 0.0 <= res.points[0].spatial_mux_2x2_ber <= 1.0
    assert res.points[1].spatial_mux_2x2_ber < res.points[0].spatial_mux_2x2_ber
