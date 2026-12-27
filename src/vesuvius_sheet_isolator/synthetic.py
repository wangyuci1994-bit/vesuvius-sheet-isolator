"""Reproducible synthetic multi-wrap Herculaneum CT surface volume benchmark."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def generate_synthetic_surface_volume(
    shape: tuple[int, int, int] = (32, 256, 256),
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generate a realistic 3D synthetic CT surface volume with known ground truth.

    Includes:
    - Smoothly drifting target papyrus sheet (simulating segmentation drift)
    - Variable sheet thickness + horizontal/vertical papyrus fiber texture
    - Simulated bright carbon-ink strokes on the target sheet surface
    - Tightly compressed upper and lower adjacent wraps that meander close to
      the target sheet (creating severe multi-peak bleed-through)
    - Localized papyrus crack/void regions (stress-testing naive 1D jump errors)
    - Realistic CT speckle noise over an air/void background floor
    """
    rng = np.random.default_rng(seed)
    Z, Y, X = shape
    z_mid = 0.5 * (Z - 1)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, Y, dtype=np.float32),
        np.linspace(0.0, 1.0, X, dtype=np.float32),
        indexing="ij",
    )

    # Smoothly meandering target sheet centerline (drifts +/- 14% of Z)
    drift_amp = 0.14 * Z
    z_center_gt = (
        z_mid
        + drift_amp * np.sin(2.0 * np.pi * xx * 0.8 + 0.4) * np.cos(np.pi * yy * 0.9)
        + 0.05 * Z * np.cos(2.0 * np.pi * yy * 1.1)
    ).astype(np.float32)

    # Slightly varying target sheet sigma (~7-9% of Z)
    sheet_sigma = (0.075 * Z + 0.015 * Z * np.sin(2.0 * np.pi * (xx + yy))).astype(np.float32)

    # Adjacent wraps above and below with spatially varying gaps (tight compression zones!)
    gap_lo = (0.28 * Z + 0.06 * Z * np.cos(2.0 * np.pi * xx * 1.2)).astype(np.float32)
    gap_hi = (0.27 * Z + 0.06 * Z * np.sin(2.0 * np.pi * yy * 1.3 + 0.7)).astype(np.float32)
    z_adj_lo = z_center_gt - gap_lo
    z_adj_hi = z_center_gt + gap_hi

    # True inter-sheet valleys (midpoints between target and adjacent wraps)
    z_lo_gt = np.clip(0.5 * (z_center_gt + z_adj_lo), 0.0, float(Z - 1)).astype(np.float32)
    z_hi_gt = np.clip(0.5 * (z_center_gt + z_adj_hi), 0.0, float(Z - 1)).astype(np.float32)

    # Papyrus fiber texture (anisotropic stripes)
    fiber_h = gaussian_filter(rng.normal(0, 1, (Y, X)).astype(np.float32), sigma=(1.2, 8.0))
    fiber_v = gaussian_filter(rng.normal(0, 1, (Y, X)).astype(np.float32), sigma=(8.0, 1.2))
    fibers = 12.0 * (fiber_h / (np.std(fiber_h) + 1e-6)) + 8.0 * (fiber_v / (np.std(fiber_v) + 1e-6))

    # Simulated Greek-like ink strokes on target sheet
    ink_mask = np.zeros((Y, X), dtype=bool)
    m_y = min(32, max(4, Y // 6))
    m_x = min(28, max(4, X // 6))
    step_y = min(48, max(16, Y // 4))
    step_x = min(36, max(16, X // 4))
    for row in range(m_y, max(m_y + 1, Y - m_y), step_y):
        for col in range(m_x, max(m_x + 1, X - m_x), step_x):
            h_s = min(22, max(6, Y - row - 1))
            w_s = min(16, max(6, X - col - 1))
            ink_mask[row : row + h_s, col : col + max(2, w_s // 4)] = True
            ink_mask[row + h_s // 2 - 1 : row + h_s // 2 + 2, col : col + w_s] = True
            ink_mask[row : row + h_s, col + w_s - max(2, w_s // 4) : col + w_s] = True
    ink_signal_2d = gaussian_filter(ink_mask.astype(np.float32), sigma=0.8) * 38.0

    # Localized crack/void patch where target papyrus density drops (tests 1D jumping)
    crack = np.exp(-(((xx - 0.55) / 0.03) ** 2 + ((yy - 0.45) / 0.12) ** 2)).astype(np.float32)
    target_amp = np.clip(95.0 + fibers - 55.0 * crack, 25.0, 160.0)

    # Adjacent wrap amplitudes (bright distracting ghosts, including fake high-density spots)
    adj_lo_amp = (90.0 + 35.0 * np.sin(4.0 * np.pi * xx) * np.cos(3.0 * np.pi * yy)).astype(np.float32)
    adj_hi_amp = (95.0 + 40.0 * np.cos(3.0 * np.pi * xx + 1.0) * np.sin(4.0 * np.pi * yy)).astype(np.float32)

    z_grid = np.arange(Z, dtype=np.float32)[:, None, None]
    target_prof = np.exp(-0.5 * ((z_grid - z_center_gt[None]) / sheet_sigma[None]) ** 2)
    ink_prof = np.exp(-0.5 * ((z_grid - (z_center_gt[None] + 0.5)) / (0.55 * sheet_sigma[None])) ** 2)
    target_signal = target_amp[None] * target_prof + ink_signal_2d[None] * ink_prof

    adj_lo_prof = np.exp(-0.5 * ((z_grid - z_adj_lo[None]) / (0.9 * sheet_sigma[None])) ** 2)
    adj_hi_prof = np.exp(-0.5 * ((z_grid - z_adj_hi[None]) / (0.9 * sheet_sigma[None])) ** 2)
    # Adjacent wraps present across ~80% of the tile
    adj_lo_mask = (xx > 0.12).astype(np.float32)
    adj_hi_mask = (xx < 0.88).astype(np.float32)
    adjacent_signal = (
        adj_lo_mask[None] * adj_lo_amp[None] * adj_lo_prof
        + adj_hi_mask[None] * adj_hi_amp[None] * adj_hi_prof
    )

    bg_level = 24.0
    noise = rng.normal(0.0, 9.0, size=shape).astype(np.float32)
    raw = np.clip(np.rint(bg_level + target_signal + adjacent_signal + noise), 0, 255).astype(np.uint8)

    ground_truth = {
        "target_signal": target_signal.astype(np.float32),
        "adjacent_signal": adjacent_signal.astype(np.float32),
        "bg_level": np.array(bg_level, dtype=np.float32),
        "z_center_gt": z_center_gt,
        "z_lo_gt": z_lo_gt,
        "z_hi_gt": z_hi_gt,
        "ink_mask_2d": ink_mask,
    }
    return raw, ground_truth
