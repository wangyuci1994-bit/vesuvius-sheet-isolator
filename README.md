# vesuvius-sheet-isolator

**Spatially Regularized 3D Papyrus Sheet Isolation for Vesuvius Challenge CT Surface Volumes (Pure CPU, Drop-In Preprocessor)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)

`vesuvius-sheet-isolator` removes adjacent-wrap and back-side papyrus bleed-through from 3D Herculaneum CT surface volumes (`.zarr`, `.tif`/`.tiff` stacks, or numbered slice directories) while **losslessly preserving** target-sheet papyrus fibers and ink micro-contrast. It outputs a drop-in surface volume of the **exact same shape, format, and dtype** ready for existing ink detection models and human inspection.

---

## Why This Matters

In tightly compressed regions of Herculaneum scrolls, rendered 3D surface volumes `(Z, Y, X)` frequently contain intruding neighboring wraps above and below the target papyrus sheet:

- Across four real public Vesuvius Challenge surface volumes spanning **9.36 μm**, **7.91 μm**, and **2.40 μm** scans (`PHerc0139`, `PHerc0172`, `PHerc1667`, `PHercParis4`), **49.8% to 96.2%** of depth profiles exhibit **≥ 2 prominent density peaks** (adjacent-wrap bleed-through).
- **Fixed center-slab cropping** either leaves tightly compressed neighbors intact or clips the target sheet wherever mesh segmentation drifts off-center (dropping target core correlation to **0.37–0.71**).
- **Per-pixel 1D peak/valley detection** suffers catastrophic salt-and-pepper layer jumping at cracks, voids, and near-contact zones (**6.9%–25.8%** boundary jump rate), introducing jagged discontinuities that confuse 3D ink detectors.

`vesuvius-sheet-isolator` solves this on **pure CPU** via **2D Alternating Viterbi Dynamic Programming** with **Cumulative Valley Barrier Regularization** and **Background-Matched Cosine Tapering**.

---

## Visual Side-by-Side Comparisons (Real Public Scrolls)

### 1. Real Scroll XZ Cross-Sections: Raw vs. Fixed Slab vs. Naive 1D vs. Ours
![Real Scroll Cross-Section Comparison](figures/fig1_cross_section_comparison.svg)

*Top: `PHerc0139` (`w035`, 9.362 μm, `Z=28`). Bottom: `PHerc1667` (`w013`, 2.399 μm L1, `Z=109`). Fixed slab clips the drifting papyrus sheet on `PHerc0139`; Naive 1D jumps erratically into the upper wrap on `PHerc1667`; Regularized 3D smoothly tracks the target sheet (`z_center`, cyan dashed) and cleanly isolates it at the inter-sheet valleys (`z_lo`/`z_hi`, green/orange).*

### 2. Multi-Scroll Depth Projections & Removed Bleed-Through Heatmaps
![Multi-Scroll Projection Bleed Removal](figures/fig2_projection_bleed_removal.svg)

*Max-intensity projections (MIP) across `PHerc0139`, `PHerc0172`, and `PHerc1667`. Adjacent-wrap ghosting bands and bright mineral/wrap intrusions are cleanly removed (right column), revealing sharper target-sheet papyrus fiber structure (middle column).*

### 3. Synthetic Ground-Truth Benchmark & Pure-CPU Throughput
![Synthetic Multi-Wrap CT Benchmark](figures/fig3_synthetic_benchmark.svg)

---

## Quantitative Benchmarks

### Real Public Vesuvius Challenge Scrolls (S3 Open Data)

All four crops (`384 × 384 × Z`, `uint8`) were fetched directly from `vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com`:

| Scroll & Segment | Resolution & Shape | Method | Multi-Peak Pixels (↓) | Off-Sheet Energy Suppressed (↑) | Target Core Corr. (↑) | Fiber Clarity Retained | Boundary Jump Rate (↓) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PHerc0139** (`w035`) | 9.36 μm `(28, 384, 384)` | Raw | 49.8% | 0.0% | 1.0000 | 100.0% | — |
| | | Fixed Slab | 8.7% | 89.7% | 0.6123 | 84.8% | 0.00% |
| | | Naive 1D | 8.1% | 67.7% | 0.8275 | 195.6%* | 6.89% |
| | | **Regularized 3D (Ours)** | **1.9%** | **99.3%** | **0.9997** | **100.0%** | **0.23%** |
| **PHerc0172** (`w062`) | 7.91 μm `(33, 384, 384)` | Raw | 77.3% | 0.0% | 1.0000 | 100.0% | — |
| | | Fixed Slab | 14.2% | 87.5% | 0.5245 | 78.9% | 0.00% |
| | | Naive 1D | 8.4% | 67.5% | 0.8190 | 248.2%* | 25.53% |
| | | **Regularized 3D (Ours)** | **7.4%** | **98.1%** | **0.9999** | **99.6%** | **0.57%** |
| **PHerc1667** (`w013`) | 2.40 μm L1 `(109, 384, 384)` | Raw | 77.9% | 0.0% | 1.0000 | 100.0% | — |
| | | Fixed Slab | 13.7% | 92.0% | 0.7051 | 93.5% | 0.00% |
| | | Naive 1D | 17.5% | 67.2% | 0.6848 | 487.4%* | 20.44% |
| | | **Regularized 3D (Ours)** | **3.7%** | **99.3%** | **1.0000** | **99.9%** | **0.34%** |
| **PHercParis4** (`20230702`) | 2.40 μm L1 `(109, 384, 384)` | Raw | 96.2% | 0.0% | 1.0000 | 100.0% | — |
| | | Fixed Slab | 27.2% | 83.4% | 0.3681 | 81.7% | 0.00% |
| | | Naive 1D | 17.0% | 66.5% | 0.6635 | 574.7%* | 25.76% |
| | | **Regularized 3D (Ours)** | **8.0%** | **92.8%** | **0.9996** | **99.4%** | **2.08%** |

**Note: Naive 1D's inflated Laplacian clarity (>195%) is an artifact of jagged salt-and-pepper layer-jump edges injected directly into the target sheet, as confirmed by its degraded core correlation (0.66–0.83) and 7%–26% boundary jump rate. Regularized 3D preserves true fiber clarity at 99.4%–100.0% with ≥0.9996 core correlation.*

### Synthetic Multi-Wrap Ground-Truth Benchmark (`32 × 256 × 256`, Pure CPU)

| Method | Adjacent-Wrap Residual Energy (↓) | Target-Sheet Signal Retention (↑) | Centerline MAE (↓) | Boundary MAE (↓) | Boundary Jump Rate (↓) | Ink MIP CNR (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw | 111.0% | 97.4% | 2.11 vox | 10.94 vox | — | 1.25 |
| Fixed Slab | 21.7% | 91.2% | 2.11 vox | 2.65 vox | 0.00% | 1.68 |
| Naive 1D | 46.9% | 85.2% | 2.97 vox | 4.25 vox | 25.09% | 1.29 |
| **Regularized 3D (Ours)** | **19.6%** | **94.5%** | **0.68 vox** | **1.52 vox** | **0.26%** | **1.51** |

---

## Algorithm Overview

1. **Anisotropic 3D Density & Curvature Estimation**: Separable Gaussian filtering with automatic depth scaling (`σ_z = max(0.8, 0.035·Z)`, `σ_xy = 1.5`) plus analytical Z-ridge (`-∂²S/∂z²`) and Z-valley (`+∂²S/∂z²`) cues.
2. **2D Alternating Viterbi DP Centerline Tracking**: Solves globally coherent 2D surface inference `z_center(y, x)` by alternating exact batched forward-backward 1D min-marginal message passing along rows (X) and columns (Y), followed by sub-voxel parabolic peak refinement.
3. **Offset-Space Valley Tracking with Cumulative Density Barrier**: Tracks lower and upper sheet half-thicknesses `h_lo(y, x)`, `h_hi(y, x)` in offset coordinates relative to `z_center`. A monotonic cumulative barrier `max_acc(max(S - min_acc(S), 0))` mathematically prevents the valley tracker from jumping over an adjacent wrap into outer air voids.
4. **Lossless Core Cosine Taper + Background-Matched Floor**: Preserves `W = 1.0` identically across the target papyrus core and smoothly tapers to the local air/void background floor (preventing artificial hard-zero step edges that mislead downstream 3D ink models).
5. **Tiled Halo Streaming**: `isolate_volume_tiled()` processes arbitrarily large `.zarr` or `.tif` surface volumes in bounded RAM with configurable tile size and overlap halo.

---

## Installation

```bash
git clone https://github.com/wangyuci1994-bit/vesuvius-sheet-isolator.git
cd vesuvius-sheet-isolator
pip install -e ".[dev]"
```

---

## Usage

### Command-Line Interface

```bash
# Inspect a surface volume and measure adjacent-wrap bleed-through prevalence
vesuvius-sheet-isolator info path/to/surface_volume.zarr

# Isolate the central target sheet (drop-in .zarr -> .zarr or .tif -> .tif)
vesuvius-sheet-isolator isolate input.zarr output_isolated.zarr \
    --method regularized_3d \
    --fill-mode background \
    --tile-size 512 --halo 32

# Run the built-in synthetic multi-wrap benchmark
vesuvius-sheet-isolator benchmark --depth 32 --size 256
```

### Python API

```python
from vesuvius_sheet_isolator import (
    IsolationConfig,
    isolate_sheet,
    isolate_volume_tiled,
    load_surface_volume,
    save_surface_volume,
)

vol = load_surface_volume("surface_volume.zarr")
res = isolate_sheet(vol, IsolationConfig(method="regularized_3d", fill_mode="background"))
save_surface_volume(res.volume, "surface_volume_isolated.zarr")

# Or stream large volumes in overlapping tiles on pure CPU:
cleaned = isolate_volume_tiled(vol, tile_size=512, halo=32)
```

---

## Testing

```bash
pytest -v
```

All 21 unit and end-to-end tests verify 1D/2D DP optimality, shape/dtype preservation (`uint8`, `uint16`, `float32`), `.zarr`/`.tif`/slice-dir/`.npy` I/O round-trips, tiled halo consistency, CLI commands, and benchmark metrics.

---

## License

MIT License — Copyright (c) 2026 Yuci Wang.
