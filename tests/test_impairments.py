# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Tests for RF hardware impairments (phase noise and ADC quantization)."""

import pytest

pytest.importorskip("sionna")

from sionna_link_lab.impairments import (
    apply_adc_quantization,
    apply_phase_noise,
    compare_impairments,
)


def test_impairments_degrade_ber_at_moderate_ebno() -> None:
    pts = compare_impairments(
        modulation="16qam",
        ebno_db_values=[10.0],
        bit_count=60_000,
        phase_noise_std_rad=0.15,
        adc_bits=3,
        seed=42,
    )
    assert len(pts) == 1
    assert pts[0].impaired_ber > pts[0].ideal_ber


def test_impairment_input_validation() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        apply_phase_noise(None, -0.1)
    with pytest.raises(ValueError, match="between 1 and 16"):
        apply_adc_quantization(None, 0)
