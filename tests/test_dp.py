"""Tests for 1D and 2D alternating Viterbi dynamic programming."""

import numpy as np
import pytest

from vesuvius_sheet_isolator.dp import solve_2d_surface_dp, viterbi_1d_batch


def test_viterbi_1d_tracks_smooth_ramp():
    S, B, L = 20, 4, 32
    unary = np.ones((S, B, L), dtype=np.float32) * 5.0
    true_z = np.clip(np.linspace(4, 15, L).round().astype(int), 0, S - 1)
    for t, z in enumerate(true_z):
        unary[z, :, t] = 0.0
    # Inject a single-column outlier impulse that DP should ignore
    unary[0, :, 12] = -0.2
    path, mm = viterbi_1d_batch(unary, smooth_weight=0.5, max_step=2)
    assert path.shape == (B, L)
    assert mm.shape == (S, B, L)
    assert np.all(np.abs(np.diff(path, axis=1)) <= 2)
    assert np.mean(np.abs(path[0] - true_z)) < 0.25


def test_solve_2d_surface_dp_suppresses_salt_and_pepper():
    rng = np.random.default_rng(7)
    S, Y, X = 16, 24, 24
    unary = rng.uniform(0.5, 1.0, size=(S, Y, X)).astype(np.float32)
    unary[8, :, :] = 0.0
    # Corrupt 10% of pixels with a misleading low cost at z=1
    corrupt = rng.random((Y, X)) < 0.10
    unary[1, corrupt] = -0.1
    surf = solve_2d_surface_dp(unary, smooth_weight=0.4, max_step=2, iterations=2)
    assert surf.shape == (Y, X)
    assert np.mean(surf == 8) > 0.95


def test_solve_2d_surface_dp_validates_ndim():
    with pytest.raises(ValueError):
        solve_2d_surface_dp(np.zeros((10, 10), dtype=np.float32), smooth_weight=0.2)
