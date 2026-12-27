"""Tests for real-scroll and synthetic evaluation metrics."""

import numpy as np

from vesuvius_sheet_isolator import (
    IsolationConfig,
    evaluate_real_volume,
    evaluate_synthetic_benchmark,
    generate_synthetic_surface_volume,
    isolate_sheet,
    multi_peak_fraction,
)


def test_multi_peak_fraction_drops_after_isolation():
    vol, gt = generate_synthetic_surface_volume(shape=(28, 80, 80), seed=31)
    mp_raw = multi_peak_fraction(vol)
    assert mp_raw > 0.40

    res = isolate_sheet(vol, IsolationConfig(method="regularized_3d"))
    mp_clean = multi_peak_fraction(res.volume)
    assert mp_clean < mp_raw * 0.25

    real_m = evaluate_real_volume(vol, res.volume, res.z_center, res.z_lo, res.z_hi)
    assert real_m["off_sheet_suppression_pct"] > 80.0
    assert real_m["core_correlation"] > 0.99

    syn_m = evaluate_synthetic_benchmark(res.volume, res.z_center, res.z_lo, res.z_hi, gt)
    assert syn_m["adj_residual_energy_pct"] < 30.0
    assert syn_m["target_signal_retention_pct"] > 90.0
    assert syn_m["center_mae_vox"] < 1.5
