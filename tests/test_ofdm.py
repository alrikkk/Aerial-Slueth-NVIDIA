# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Integration tests for OFDM + 3GPP TDL multipath simulation."""

import pytest

pytest.importorskip("sionna")

from sionna_link_lab.ofdm import run_ofdm_tdl_sweep


def test_ofdm_tdl_a_decreases_with_ebno() -> None:
    res = run_ofdm_tdl_sweep(
        modulation="qpsk",
        tdl_model="A",
        ebno_db_values=[0.0, 12.0],
        batch_size=16,
        perfect_csi=True,
        seed=42,
    )
    assert res.tdl_model == "A"
    assert len(res.points) == 2
    assert res.points[1].ber < res.points[0].ber
    assert all(p.bit_count > 0 for p in res.points)


def test_ofdm_rejects_invalid_tdl_model() -> None:
    with pytest.raises(ValueError, match="Unsupported TDL model"):
        run_ofdm_tdl_sweep(tdl_model="Z")  # type: ignore[arg-type]


def test_ofdm_lmmse_and_mobility_speed() -> None:
    res = run_ofdm_tdl_sweep(
        modulation="qpsk",
        tdl_model="A",
        ebno_db_values=[0.0, 12.0],
        batch_size=8,
        speed_mps=30.0,
        csi_mode="lmmse",
        seed=42,
    )
    assert res.csi_mode == "lmmse"
    assert res.perfect_csi is False
    assert res.speed_mps == 30.0
    assert res.points[1].ber < res.points[0].ber
