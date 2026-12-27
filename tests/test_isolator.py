"""Tests for sheet isolation methods, dtype/shape preservation, and edge cases."""

import numpy as np
import pytest

from vesuvius_sheet_isolator import (
    IsolationConfig,
    generate_synthetic_surface_volume,
    isolate_sheet,
)


@pytest.mark.parametrize("method", ["raw", "fixed_slab", "naive_1d", "regularized_3d"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_shape_and_dtype_preserved(method, dtype):
    vol_u8, _ = generate_synthetic_surface_volume(shape=(24, 48, 48), seed=1)
    vol = vol_u8.astype(dtype)
    res = isolate_sheet(vol, IsolationConfig(method=method))
    assert res.volume.shape == vol.shape
    assert res.volume.dtype == dtype
    assert res.z_center.shape == (48, 48)
    assert res.z_lo.shape == (48, 48)
    assert res.z_hi.shape == (48, 48)
    assert np.all(res.z_lo <= res.z_hi)
    assert np.all((res.mask >= 0.0) & (res.mask <= 1.0))


def test_regularized_3d_beats_naive_1d_on_jumps_and_tracking():
    vol, gt = generate_synthetic_surface_volume(shape=(28, 96, 96), seed=123)
    res_naive = isolate_sheet(vol, IsolationConfig(method="naive_1d"))
    res_reg = isolate_sheet(vol, IsolationConfig(method="regularized_3d"))

    mae_naive = float(np.mean(np.abs(res_naive.z_center - gt["z_center_gt"])))
    mae_reg = float(np.mean(np.abs(res_reg.z_center - gt["z_center_gt"])))
    assert mae_reg < mae_naive * 0.5

    tv_naive = float(np.mean(np.abs(np.diff(res_naive.z_lo, axis=1))))
    tv_reg = float(np.mean(np.abs(np.diff(res_reg.z_lo, axis=1))))
    assert tv_reg < tv_naive * 0.25


def test_zero_fill_mode_and_validation():
    vol, _ = generate_synthetic_surface_volume(shape=(20, 32, 32), seed=5)
    res = isolate_sheet(vol, IsolationConfig(method="regularized_3d", fill_mode="zero"))
    assert float(res.background_floor.max()) == 0.0
    assert res.volume.min() == 0

    with pytest.raises(ValueError):
        isolate_sheet(np.zeros((16, 16), dtype=np.uint8))
    with pytest.raises(ValueError):
        isolate_sheet(np.zeros((3, 16, 16), dtype=np.uint8))
