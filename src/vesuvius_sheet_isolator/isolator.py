"""Core 3D papyrus sheet isolation algorithms and baselines."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from .config import IsolationConfig, ResolvedConfig
from .dp import solve_2d_surface_dp


@dataclass
class IsolationResult:
    """Output of sheet isolation on a 3D surface volume."""

    volume: np.ndarray
    z_center: np.ndarray
    z_lo: np.ndarray
    z_hi: np.ndarray
    mask: np.ndarray
    background_floor: np.ndarray
    method: str


def _normalize_density(smooth: np.ndarray) -> np.ndarray:
    """Robustly normalize smoothed 3D density to [0, 1] using global quantiles."""
    p05 = float(np.percentile(smooth, 5))
    p95 = float(np.percentile(smooth, 95))
    scale = max(p95 - p05, 1e-5)
    return np.clip((smooth - p05) / scale, 0.0, 1.5).astype(np.float32)


def _compute_background_floor(
    vol_f: np.ndarray,
    percentile: float,
    fill_mode: str,
) -> np.ndarray:
    """Estimate local air/void background intensity per (y, x) column."""
    if fill_mode == "zero":
        return np.zeros(vol_f.shape[1:], dtype=np.float32)
    floor = np.percentile(vol_f, percentile, axis=0).astype(np.float32)
    floor = gaussian_filter(floor, sigma=3.0)
    return floor


def _build_taper_mask(
    depth_z: int,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    taper_width: float,
) -> np.ndarray:
    """Construct a smooth Tukey / cosine-tapered 3D weight mask in [0, 1].

    Inside [z_lo + t, z_hi - t] the weight is identically 1.0 so that
    target-sheet papyrus fibers and ink micro-contrast are preserved losslessly.
    """
    z_grid = np.arange(depth_z, dtype=np.float32)[:, None, None]
    lo = z_lo[None, :, :].astype(np.float32)
    hi = z_hi[None, :, :].astype(np.float32)
    tw = max(float(taper_width), 0.5)

    u_lo = np.clip((z_grid - lo) / tw, 0.0, 1.0)
    w_lo = 0.5 * (1.0 - np.cos(np.pi * u_lo))

    u_hi = np.clip((hi - z_grid) / tw, 0.0, 1.0)
    w_hi = 0.5 * (1.0 - np.cos(np.pi * u_hi))

    return (w_lo * w_hi).astype(np.float32)


def _apply_mask_and_cast(
    volume: np.ndarray,
    vol_f: np.ndarray,
    mask: np.ndarray,
    bg_floor: np.ndarray,
) -> np.ndarray:
    """Blend isolated sheet with background floor and cast back to input dtype."""
    blended = mask * vol_f + (1.0 - mask) * bg_floor[None, :, :]
    orig_dtype = volume.dtype
    if np.issubdtype(orig_dtype, np.integer):
        info = np.iinfo(orig_dtype)
        return np.clip(np.rint(blended), info.min, info.max).astype(orig_dtype)
    return blended.astype(orig_dtype)


def _isolate_fixed_slab(
    volume: np.ndarray,
    vol_f: np.ndarray,
    cfg: ResolvedConfig,
) -> IsolationResult:
    Z, Y, X = volume.shape
    z_mid = 0.5 * (Z - 1)
    z_center = np.full((Y, X), z_mid, dtype=np.float32)
    z_lo = np.full((Y, X), max(0.0, z_mid - cfg.fixed_half_width), dtype=np.float32)
    z_hi = np.full((Y, X), min(float(Z - 1), z_mid + cfg.fixed_half_width), dtype=np.float32)
    bg = _compute_background_floor(vol_f, cfg.background_percentile, cfg.fill_mode)
    mask = _build_taper_mask(Z, z_lo, z_hi, cfg.taper_width)
    out = _apply_mask_and_cast(volume, vol_f, mask, bg)
    return IsolationResult(out, z_center, z_lo, z_hi, mask, bg, "fixed_slab")


def _isolate_naive_1d(
    volume: np.ndarray,
    vol_f: np.ndarray,
    cfg: ResolvedConfig,
) -> IsolationResult:
    """Per-pixel 1D peak-and-valley sheet isolation (no spatial regularization)."""
    Z, Y, X = volume.shape
    z_mid = 0.5 * (Z - 1)
    smooth_z = gaussian_filter1d(vol_f, sigma=cfg.sigma_z, axis=0)
    s_norm = _normalize_density(smooth_z)

    is_peak = np.zeros_like(s_norm, dtype=bool)
    is_peak[1:-1] = (s_norm[1:-1] >= s_norm[:-2]) & (s_norm[1:-1] > s_norm[2:])

    z_idx = np.arange(Z, dtype=np.float32)[:, None, None]
    dist_penalty = cfg.center_prior_weight * (((z_idx - z_mid) / max(0.5 * Z, 1.0)) ** 2)
    peak_score = np.where(is_peak, s_norm - dist_penalty, -1e6)
    has_peak = np.any(is_peak, axis=0)
    zc_peak = np.argmax(peak_score, axis=0)
    zc_fallback = np.argmax(s_norm - dist_penalty, axis=0)
    zc_int = np.where(has_peak, zc_peak, zc_fallback).astype(np.int32)

    offsets = np.arange(cfg.min_half_thickness, cfg.max_half_thickness + 1, dtype=np.int32)
    yy, xx = np.ogrid[:Y, :X]

    z_lo_cand = np.clip(zc_int[None, :, :] - offsets[:, None, None], 0, Z - 1)
    val_lo = s_norm[z_lo_cand, yy, xx] + cfg.valley_distance_weight * (
        offsets[:, None, None].astype(np.float32) / cfg.max_half_thickness
    )
    h_lo = offsets[np.argmin(val_lo, axis=0)]

    z_hi_cand = np.clip(zc_int[None, :, :] + offsets[:, None, None], 0, Z - 1)
    val_hi = s_norm[z_hi_cand, yy, xx] + cfg.valley_distance_weight * (
        offsets[:, None, None].astype(np.float32) / cfg.max_half_thickness
    )
    h_hi = offsets[np.argmin(val_hi, axis=0)]

    z_center = zc_int.astype(np.float32)
    z_lo = np.clip(z_center - h_lo, 0.0, float(Z - 1))
    z_hi = np.clip(z_center + h_hi, 0.0, float(Z - 1))

    bg = _compute_background_floor(vol_f, cfg.background_percentile, cfg.fill_mode)
    mask = _build_taper_mask(Z, z_lo, z_hi, cfg.taper_width)
    out = _apply_mask_and_cast(volume, vol_f, mask, bg)
    return IsolationResult(out, z_center, z_lo, z_hi, mask, bg, "naive_1d")


def _isolate_regularized_3d(
    volume: np.ndarray,
    vol_f: np.ndarray,
    cfg: ResolvedConfig,
) -> IsolationResult:
    """Spatially regularized 3D sheet isolation via alternating 2D Viterbi DP."""
    Z, Y, X = volume.shape
    z_mid = 0.5 * (Z - 1)

    smooth = gaussian_filter(vol_f, sigma=(cfg.sigma_z, cfg.sigma_xy, cfg.sigma_xy))
    s_norm = _normalize_density(smooth)

    d2z = np.zeros_like(s_norm)
    d2z[1:-1] = s_norm[2:] - 2.0 * s_norm[1:-1] + s_norm[:-2]
    ridge_bonus = np.clip(-d2z, 0.0, 1.0)
    valley_bonus = np.clip(d2z, 0.0, 1.0)

    z_idx = np.arange(Z, dtype=np.float32)[:, None, None]
    center_prior = cfg.center_prior_weight * (((z_idx - z_mid) / max(0.5 * Z, 1.0)) ** 2)
    unary_center = (-s_norm - cfg.ridge_weight * ridge_bonus + center_prior).astype(np.float32)

    zc_int = solve_2d_surface_dp(
        unary_center,
        smooth_weight=cfg.center_smooth_weight,
        max_step=cfg.max_step,
        iterations=cfg.dp_iterations,
    )

    zc_f = zc_int.astype(np.float32)
    interior = (zc_int > 0) & (zc_int < Z - 1)
    if np.any(interior):
        iy, ix = np.where(interior)
        iz = zc_int[iy, ix]
        y_m = s_norm[iz - 1, iy, ix]
        y_0 = s_norm[iz, iy, ix]
        y_p = s_norm[iz + 1, iy, ix]
        denom = y_m - 2.0 * y_0 + y_p
        safe_denom = np.where(denom < -1e-5, denom, -1.0)
        delta = np.where(denom < -1e-5, 0.5 * (y_m - y_p) / safe_denom, 0.0)
        zc_f[iy, ix] += np.clip(delta, -0.5, 0.5)

    if cfg.surface_post_sigma > 0:
        zc_f = gaussian_filter(zc_f, sigma=cfg.surface_post_sigma).astype(np.float32)
    zc_f = np.clip(zc_f, 0.0, float(Z - 1))
    zc_round = np.rint(zc_f).astype(np.int32)

    offsets = np.arange(cfg.min_half_thickness, cfg.max_half_thickness + 1, dtype=np.int32)
    n_off = len(offsets)
    yy, xx = np.ogrid[:Y, :X]
    dist_reg = cfg.valley_distance_weight * (
        offsets[:, None, None].astype(np.float32) / max(cfg.max_half_thickness, 1)
    )

    def _valley_unary(z_cand: np.ndarray) -> np.ndarray:
        dens = s_norm[z_cand, yy, xx]
        # Cumulative barrier prevents jumping over an adjacent wrap into outer air
        run_min = np.minimum.accumulate(dens, axis=0)
        barrier = np.maximum.accumulate(np.maximum(dens - run_min, 0.0), axis=0)
        return (
            dens
            + cfg.valley_barrier_weight * barrier
            - cfg.valley_curvature_weight * valley_bonus[z_cand, yy, xx]
            + dist_reg
        ).astype(np.float32)

    z_lo_cand = np.clip(zc_round[None, :, :] - offsets[:, None, None], 0, Z - 1)
    unary_lo = _valley_unary(z_lo_cand)

    z_hi_cand = np.clip(zc_round[None, :, :] + offsets[:, None, None], 0, Z - 1)
    unary_hi = _valley_unary(z_hi_cand)

    v_step = max(1, min(3, n_off - 1))
    h_lo_idx = solve_2d_surface_dp(
        unary_lo,
        smooth_weight=cfg.valley_smooth_weight,
        max_step=v_step,
        iterations=cfg.dp_iterations,
    )
    h_hi_idx = solve_2d_surface_dp(
        unary_hi,
        smooth_weight=cfg.valley_smooth_weight,
        max_step=v_step,
        iterations=cfg.dp_iterations,
    )

    h_lo = offsets[h_lo_idx].astype(np.float32)
    h_hi = offsets[h_hi_idx].astype(np.float32)
    if cfg.surface_post_sigma > 0:
        h_lo = gaussian_filter(h_lo, sigma=cfg.surface_post_sigma).astype(np.float32)
        h_hi = gaussian_filter(h_hi, sigma=cfg.surface_post_sigma).astype(np.float32)

    z_lo = np.clip(zc_f - h_lo, 0.0, float(Z - 1))
    z_hi = np.clip(zc_f + h_hi, 0.0, float(Z - 1))

    bg = _compute_background_floor(vol_f, cfg.background_percentile, cfg.fill_mode)
    mask = _build_taper_mask(Z, z_lo, z_hi, cfg.taper_width)
    out = _apply_mask_and_cast(volume, vol_f, mask, bg)
    return IsolationResult(out, zc_f, z_lo, z_hi, mask, bg, "regularized_3d")


def isolate_sheet(
    volume: np.ndarray,
    config: IsolationConfig | None = None,
) -> IsolationResult:
    """Isolate the central target papyrus sheet from a 3D surface volume."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D surface volume (Z, Y, X), got shape {volume.shape}")

    cfg_in = config if config is not None else IsolationConfig()
    cfg = cfg_in.resolve(volume.shape[0])
    vol_f = volume.astype(np.float32, copy=False)

    if cfg.method == "raw":
        Z, Y, X = volume.shape
        z_mid = 0.5 * (Z - 1)
        return IsolationResult(
            volume=volume.copy(),
            z_center=np.full((Y, X), z_mid, dtype=np.float32),
            z_lo=np.zeros((Y, X), dtype=np.float32),
            z_hi=np.full((Y, X), float(Z - 1), dtype=np.float32),
            mask=np.ones((Z, Y, X), dtype=np.float32),
            background_floor=np.zeros((Y, X), dtype=np.float32),
            method="raw",
        )
    if cfg.method == "fixed_slab":
        return _isolate_fixed_slab(volume, vol_f, cfg)
    if cfg.method == "naive_1d":
        return _isolate_naive_1d(volume, vol_f, cfg)
    if cfg.method == "regularized_3d":
        return _isolate_regularized_3d(volume, vol_f, cfg)
    raise ValueError(f"Unknown isolation method: {cfg.method!r}")
