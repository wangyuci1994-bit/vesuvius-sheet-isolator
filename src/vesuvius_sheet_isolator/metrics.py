"""Quantitative evaluation metrics for real scrolls and synthetic benchmarks."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, laplace


def multi_peak_fraction(
    volume: np.ndarray,
    sigma_z: float | None = None,
    prominence_ratio: float = 0.15,
    min_peak_sep: int | None = None,
) -> float:
    """Fraction of (y, x) depth profiles exhibiting >= 2 prominent density peaks.

    Measures adjacent-wrap / back-side bleed-through prevalence in a surface volume.
    """
    Z, Y, X = volume.shape
    sz = sigma_z if sigma_z is not None else max(0.8, 0.035 * Z)
    sep = min_peak_sep if min_peak_sep is not None else max(3, int(round(0.12 * Z)))

    vol_f = volume.astype(np.float32, copy=False)
    smooth = gaussian_filter1d(vol_f, sigma=sz, axis=0)

    # Global dynamic range threshold so flat background air is not counted as peaks
    g_lo = float(np.percentile(smooth, 10))
    g_hi = float(np.percentile(smooth, 95))
    min_prom = prominence_ratio * max(g_hi - g_lo, 1e-5)

    # Local maxima along Z
    is_max = np.zeros_like(smooth, dtype=bool)
    is_max[1:-1] = (smooth[1:-1] >= smooth[:-2]) & (smooth[1:-1] > smooth[2:])

    # Sample up to 16,384 columns deterministically for fast exact-ish stats on huge tiles
    step_y = max(1, Y // 128)
    step_x = max(1, X // 128)
    sub_s = smooth[:, ::step_y, ::step_x].reshape(Z, -1)
    sub_m = is_max[:, ::step_y, ::step_x].reshape(Z, -1)

    multi = 0
    total = sub_s.shape[1]
    for i in range(total):
        peaks = np.flatnonzero(sub_m[:, i])
        if peaks.size < 2:
            continue
        prof = sub_s[:, i]
        # Keep peaks above g_lo + min_prom that are separated by a valley >= min_prom
        strong = [int(p) for p in peaks if prof[p] >= g_lo + min_prom]
        if len(strong) < 2:
            continue
        # Greedy separation check from highest peak down
        strong.sort(key=lambda p: prof[p], reverse=True)
        accepted = [strong[0]]
        for p in strong[1:]:
            ok = True
            for q in accepted:
                if abs(p - q) < sep:
                    ok = False
                    break
                lo_i, hi_i = (p, q) if p < q else (q, p)
                valley = float(np.min(prof[lo_i : hi_i + 1]))
                if min(prof[p], prof[q]) - valley < min_prom:
                    ok = False
                    break
            if ok:
                accepted.append(p)
                break
        if len(accepted) >= 2:
            multi += 1
    return float(multi / max(total, 1))


def boundary_smoothness_metrics(
    z_center: np.ndarray,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    jump_threshold: float = 2.0,
) -> dict[str, float]:
    """Compute spatial total variation (TV) and abrupt jump rate of tracked surfaces."""
    def _tv_and_jump(surf: np.ndarray) -> tuple[float, float]:
        dy = np.abs(np.diff(surf, axis=0))
        dx = np.abs(np.diff(surf, axis=1))
        tv = 0.5 * (float(np.mean(dy)) + float(np.mean(dx)))
        jumps = 0.5 * (
            float(np.mean(dy >= jump_threshold)) + float(np.mean(dx >= jump_threshold))
        )
        return tv, jumps

    c_tv, c_jmp = _tv_and_jump(z_center)
    lo_tv, lo_jmp = _tv_and_jump(z_lo)
    hi_tv, hi_jmp = _tv_and_jump(z_hi)
    return {
        "center_tv": c_tv,
        "center_jump_rate": c_jmp,
        "boundary_tv": 0.5 * (lo_tv + hi_tv),
        "boundary_jump_rate": 0.5 * (lo_jmp + hi_jmp),
    }


def evaluate_real_volume(
    raw_volume: np.ndarray,
    cleaned_volume: np.ndarray,
    z_center: np.ndarray,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    ref_z_lo: np.ndarray | None = None,
    ref_z_hi: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute reference-free + envelope-based metrics on a real scroll surface volume.

    When ref_z_lo / ref_z_hi (e.g., from regularized_3d) are passed, off-sheet
    energy suppression and target-sheet fiber clarity are measured on the exact
    same spatial regions for apples-to-apples comparison across methods.
    """
    Z, Y, X = raw_volume.shape
    raw_f = raw_volume.astype(np.float32)
    cln_f = cleaned_volume.astype(np.float32)
    floor = float(np.percentile(raw_f, 15))

    eval_lo = ref_z_lo if ref_z_lo is not None else z_lo
    eval_hi = ref_z_hi if ref_z_hi is not None else z_hi
    z_grid = np.arange(Z, dtype=np.float32)[:, None, None]
    on_sheet = (z_grid >= eval_lo[None, :, :]) & (z_grid <= eval_hi[None, :, :])
    off_sheet = ~on_sheet

    # Off-sheet excess energy above air floor
    raw_off = np.maximum(raw_f[off_sheet] - floor, 0.0)
    cln_off = np.maximum(cln_f[off_sheet] - floor, 0.0)
    raw_off_e = float(np.mean(raw_off ** 2)) + 1e-8
    cln_off_e = float(np.mean(cln_off ** 2))
    off_suppression_pct = 100.0 * (1.0 - cln_off_e / raw_off_e)

    # Target-sheet core fiber micro-contrast retention (2D Laplacian std on core projection)
    core_lo = eval_lo + 0.15 * np.maximum(eval_hi - eval_lo, 1.0)
    core_hi = eval_hi - 0.15 * np.maximum(eval_hi - eval_lo, 1.0)
    in_core = (z_grid >= core_lo[None, :, :]) & (z_grid <= core_hi[None, :, :])
    core_cnt = np.maximum(np.sum(in_core, axis=0), 1)
    raw_core_proj = np.sum(raw_f * in_core, axis=0) / core_cnt
    cln_core_proj = np.sum(cln_f * in_core, axis=0) / core_cnt

    raw_clarity = float(np.std(laplace(raw_core_proj))) + 1e-8
    cln_clarity = float(np.std(laplace(cln_core_proj)))
    fiber_clarity_retention_pct = 100.0 * (cln_clarity / raw_clarity)

    # Target-sheet Pearson correlation (checks lossless fidelity inside core)
    r_c = raw_core_proj - np.mean(raw_core_proj)
    c_c = cln_core_proj - np.mean(cln_core_proj)
    denom = float(np.linalg.norm(r_c) * np.linalg.norm(c_c)) + 1e-8
    core_corr = float(np.sum(r_c * c_c) / denom)

    mp_raw = multi_peak_fraction(raw_volume)
    mp_cln = multi_peak_fraction(cleaned_volume)
    smooth_stats = boundary_smoothness_metrics(z_center, z_lo, z_hi)

    return {
        "multi_peak_raw": mp_raw,
        "multi_peak_clean": mp_cln,
        "multi_peak_reduction_pct": 100.0 * (1.0 - mp_cln / max(mp_raw, 1e-8)),
        "off_sheet_suppression_pct": off_suppression_pct,
        "fiber_clarity_retention_pct": fiber_clarity_retention_pct,
        "core_correlation": core_corr,
        **smooth_stats,
    }


def evaluate_synthetic_benchmark(
    cleaned_volume: np.ndarray,
    z_center: np.ndarray,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    ground_truth: dict[str, np.ndarray],
) -> dict[str, float]:
    """Evaluate against known ground truth on the synthetic multi-wrap CT benchmark."""
    cln_f = cleaned_volume.astype(np.float32)
    target_gt = ground_truth["target_signal"].astype(np.float32)
    adj_gt = ground_truth["adjacent_signal"].astype(np.float32)
    bg_level = float(ground_truth["bg_level"])
    gt_zc = ground_truth["z_center_gt"].astype(np.float32)
    gt_lo = ground_truth["z_lo_gt"].astype(np.float32)
    gt_hi = ground_truth["z_hi_gt"].astype(np.float32)
    ink_mask = ground_truth["ink_mask_2d"].astype(bool)

    Z = cln_f.shape[0]
    z_grid = np.arange(Z, dtype=np.float32)[:, None, None]
    on_target = (z_grid >= gt_lo[None, :, :]) & (z_grid <= gt_hi[None, :, :])
    on_adj = adj_gt > 15.0

    # 1. Adjacent-wrap residual energy (%)
    adj_energy_raw = float(np.mean(adj_gt[on_adj] ** 2)) + 1e-8
    adj_residual = np.maximum(cln_f[on_adj] - bg_level, 0.0)
    adj_residual_pct = 100.0 * (float(np.mean(adj_residual ** 2)) / adj_energy_raw)

    # 2. Target-sheet signal retention (%)
    target_excess_gt = np.maximum(target_gt[on_target], 0.0)
    target_excess_cln = np.maximum(cln_f[on_target] - bg_level, 0.0)
    target_retention_pct = 100.0 * (
        1.0
        - float(np.mean((target_excess_cln - target_excess_gt) ** 2))
        / (float(np.mean(target_excess_gt ** 2)) + 1e-8)
    )

    # 3. Boundary & centerline MAE (voxels)
    center_mae = float(np.mean(np.abs(z_center - gt_zc)))
    boundary_mae = 0.5 * (
        float(np.mean(np.abs(z_lo - gt_lo))) + float(np.mean(np.abs(z_hi - gt_hi)))
    )

    # 4. Ink contrast-to-noise ratio (CNR) on max-intensity projection (MIP)
    # Adjacent wraps create bright false-positive ghosts in MIP; isolating the
    # target sheet restores true ink CNR on the target papyrus!
    mip = np.max(cln_f, axis=0)
    ink_vals = mip[ink_mask]
    non_ink_vals = mip[~ink_mask]
    cnr = float(
        (np.mean(ink_vals) - np.mean(non_ink_vals))
        / (np.std(non_ink_vals) + 1e-6)
    )

    smooth_stats = boundary_smoothness_metrics(z_center, z_lo, z_hi)
    return {
        "adj_residual_energy_pct": adj_residual_pct,
        "target_signal_retention_pct": target_retention_pct,
        "center_mae_vox": center_mae,
        "boundary_mae_vox": boundary_mae,
        "ink_mip_cnr": cnr,
        **smooth_stats,
    }
