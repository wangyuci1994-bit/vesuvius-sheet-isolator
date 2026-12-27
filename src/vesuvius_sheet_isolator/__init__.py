"""vesuvius-sheet-isolator: Spatially regularized 3D papyrus sheet isolation."""

from .config import IsolationConfig, ResolvedConfig
from .dp import solve_2d_surface_dp, viterbi_1d_batch
from .io import isolate_volume_tiled, load_surface_volume, save_surface_volume
from .isolator import IsolationResult, isolate_sheet
from .metrics import (
    boundary_smoothness_metrics,
    evaluate_real_volume,
    evaluate_synthetic_benchmark,
    multi_peak_fraction,
)
from .synthetic import generate_synthetic_surface_volume

__version__ = "0.1.0"

__all__ = [
    "IsolationConfig",
    "ResolvedConfig",
    "IsolationResult",
    "isolate_sheet",
    "isolate_volume_tiled",
    "load_surface_volume",
    "save_surface_volume",
    "solve_2d_surface_dp",
    "viterbi_1d_batch",
    "multi_peak_fraction",
    "boundary_smoothness_metrics",
    "evaluate_real_volume",
    "evaluate_synthetic_benchmark",
    "generate_synthetic_surface_volume",
]
