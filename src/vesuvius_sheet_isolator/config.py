"""Configuration for 3D spatially regularized papyrus sheet isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MethodName = Literal["raw", "fixed_slab", "naive_1d", "regularized_3d"]
FillMode = Literal["background", "zero"]


@dataclass
class IsolationConfig:
    """Parameters controlling sheet tracking, valley isolation, and tapering.

    Any parameter set to None is automatically scaled to the input volume's
    depth Z so the same defaults work seamlessly across 9.36 um (Z~28),
    7.91 um (Z~33), and 2.40 um (Z~109) Vesuvius surface volumes.
    """

    method: MethodName = "regularized_3d"
    sigma_z: float | None = None
    sigma_xy: float = 1.5
    center_prior_weight: float = 0.45
    ridge_weight: float = 0.30
    center_smooth_weight: float = 0.35
    valley_smooth_weight: float = 0.40
    valley_curvature_weight: float = 0.25
    valley_distance_weight: float = 0.08
    valley_barrier_weight: float = 1.50
    dp_iterations: int = 2
    max_step: int | None = None
    min_half_thickness: int | None = None
    max_half_thickness: int | None = None
    taper_width: float | None = None
    fixed_half_width: int | None = None
    fill_mode: FillMode = "background"
    background_percentile: float = 15.0
    surface_post_sigma: float = 1.0

    def resolve(self, depth_z: int) -> ResolvedConfig:
        """Resolve depth-dependent defaults for a surface volume of depth Z."""
        if depth_z < 5:
            raise ValueError(f"Surface volume depth Z must be >= 5, got {depth_z}")

        sigma_z = self.sigma_z if self.sigma_z is not None else max(0.8, 0.035 * depth_z)
        max_step = (
            self.max_step
            if self.max_step is not None
            else max(2, min(6, int(round(0.05 * depth_z))))
        )
        min_h = (
            self.min_half_thickness
            if self.min_half_thickness is not None
            else max(2, int(round(0.07 * depth_z)))
        )
        max_h = (
            self.max_half_thickness
            if self.max_half_thickness is not None
            else max(min_h + 3, int(round(0.32 * depth_z)))
        )
        max_h = min(max_h, max(min_h + 1, depth_z // 2))
        taper = (
            self.taper_width
            if self.taper_width is not None
            else max(1.5, 0.045 * depth_z)
        )
        fixed_hw = (
            self.fixed_half_width
            if self.fixed_half_width is not None
            else max(2, int(round(0.18 * depth_z)))
        )
        return ResolvedConfig(
            method=self.method,
            sigma_z=float(sigma_z),
            sigma_xy=float(self.sigma_xy),
            center_prior_weight=float(self.center_prior_weight),
            ridge_weight=float(self.ridge_weight),
            center_smooth_weight=float(self.center_smooth_weight),
            valley_smooth_weight=float(self.valley_smooth_weight),
            valley_curvature_weight=float(self.valley_curvature_weight),
            valley_distance_weight=float(self.valley_distance_weight),
            valley_barrier_weight=float(self.valley_barrier_weight),
            dp_iterations=max(1, int(self.dp_iterations)),
            max_step=int(max_step),
            min_half_thickness=int(min_h),
            max_half_thickness=int(max_h),
            taper_width=float(taper),
            fixed_half_width=int(fixed_hw),
            fill_mode=self.fill_mode,
            background_percentile=float(self.background_percentile),
            surface_post_sigma=float(self.surface_post_sigma),
        )


@dataclass(frozen=True)
class ResolvedConfig:
    method: MethodName
    sigma_z: float
    sigma_xy: float
    center_prior_weight: float
    ridge_weight: float
    center_smooth_weight: float
    valley_smooth_weight: float
    valley_curvature_weight: float
    valley_distance_weight: float
    valley_barrier_weight: float
    dp_iterations: int
    max_step: int
    min_half_thickness: int
    max_half_thickness: int
    taper_width: float
    fixed_half_width: int
    fill_mode: FillMode
    background_percentile: float
    surface_post_sigma: float
