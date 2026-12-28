# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Integration test for the PyTorch neural LLR demapper benchmark."""

import pytest

pytest.importorskip("sionna")

from sionna_link_lab.neural_demapper import benchmark_neural_demapper


def test_neural_demapper_trains_and_tracks_classical_qpsk() -> None:
    res = benchmark_neural_demapper(
        modulation="qpsk",
        ebno_db_values=[0.0, 6.0],
        train_steps=120,
        train_batch_size=512,
        eval_bits=20_000,
        hidden_dim=32,
        seed=42,
    )
    assert res.parameter_count > 0
    assert res.points[1].neural_ber < res.points[0].neural_ber
    # Trained tiny MLP should land close to exact APP demapper BER at 0 dB
    assert abs(res.points[0].neural_ber - res.points[0].classical_ber) < 0.03
