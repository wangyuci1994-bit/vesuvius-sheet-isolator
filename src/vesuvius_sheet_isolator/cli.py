"""Command-line interface for vesuvius-sheet-isolator."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import IsolationConfig
from .io import isolate_volume_tiled, load_surface_volume, save_surface_volume
from .isolator import isolate_sheet
from .metrics import evaluate_real_volume, evaluate_synthetic_benchmark, multi_peak_fraction
from .synthetic import generate_synthetic_surface_volume


def _cmd_isolate(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    vol = load_surface_volume(args.input, zarr_level=args.zarr_level)
    cfg = IsolationConfig(
        method=args.method,
        sigma_z=args.sigma_z,
        sigma_xy=args.sigma_xy,
        center_smooth_weight=args.center_smooth,
        valley_smooth_weight=args.valley_smooth,
        taper_width=args.taper_width,
        fill_mode=args.fill_mode,
        dp_iterations=args.dp_iterations,
    )
    cleaned = isolate_volume_tiled(
        vol,
        config=cfg,
        tile_size=args.tile_size,
        halo=args.halo,
    )
    out_path = save_surface_volume(cleaned, args.output, slice_dir=args.slice_dir)
    elapsed = time.perf_counter() - t0
    mvox_s = (vol.size / 1e6) / max(elapsed, 1e-6)
    print(
        f"[vesuvius-sheet-isolator] method={args.method} shape={vol.shape} dtype={vol.dtype} "
        f"-> {out_path} ({elapsed:.2f}s, {mvox_s:.2f} MVox/s)"
    )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    vol = load_surface_volume(args.input, zarr_level=args.zarr_level)
    mp = multi_peak_fraction(vol)
    info = {
        "path": str(args.input),
        "shape": list(vol.shape),
        "dtype": str(vol.dtype),
        "min": float(vol.min()),
        "max": float(vol.max()),
        "mean": float(vol.mean()),
        "multi_peak_pixel_fraction": round(mp, 4),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    raw, gt = generate_synthetic_surface_volume(
        shape=(args.depth, args.size, args.size), seed=args.seed
    )
    results = {}
    for method in ("raw", "fixed_slab", "naive_1d", "regularized_3d"):
        t0 = time.perf_counter()
        res = isolate_sheet(raw, IsolationConfig(method=method))
        dt = time.perf_counter() - t0
        m = evaluate_synthetic_benchmark(res.volume, res.z_center, res.z_lo, res.z_hi, gt)
        m["runtime_sec"] = dt
        m["throughput_mvox_s"] = (raw.size / 1e6) / max(dt, 1e-6)
        results[method] = m
    print(json.dumps(results, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vesuvius-sheet-isolator",
        description="Spatially regularized 3D papyrus sheet isolation for Vesuvius CT surface volumes (pure CPU).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_iso = sub.add_parser("isolate", help="Isolate the central target papyrus sheet from a surface volume.")
    p_iso.add_argument("input", help="Input .zarr store, .tif/.tiff 3D stack, slice directory, or .npy")
    p_iso.add_argument("output", help="Output .zarr store, .tif/.tiff 3D stack, slice directory, or .npy")
    p_iso.add_argument("--method", choices=["raw", "fixed_slab", "naive_1d", "regularized_3d"], default="regularized_3d")
    p_iso.add_argument("--fill-mode", choices=["background", "zero"], default="background")
    p_iso.add_argument("--zarr-level", default=None, help="Zarr pyramid level (default: '0')")
    p_iso.add_argument("--sigma-z", type=float, default=None)
    p_iso.add_argument("--sigma-xy", type=float, default=1.5)
    p_iso.add_argument("--center-smooth", type=float, default=0.35)
    p_iso.add_argument("--valley-smooth", type=float, default=0.40)
    p_iso.add_argument("--taper-width", type=float, default=None)
    p_iso.add_argument("--dp-iterations", type=int, default=2)
    p_iso.add_argument("--tile-size", type=int, default=512)
    p_iso.add_argument("--halo", type=int, default=32)
    p_iso.add_argument("--slice-dir", action="store_true", help="Write numbered 2D .tif slices to output directory")
    p_iso.set_defaults(func=_cmd_isolate)

    p_info = sub.add_parser("info", help="Inspect a surface volume and measure its multi-peak bleed-through fraction.")
    p_info.add_argument("input", help="Input surface volume path")
    p_info.add_argument("--zarr-level", default=None)
    p_info.set_defaults(func=_cmd_info)

    p_bench = sub.add_parser("benchmark", help="Run the built-in synthetic multi-wrap CT benchmark.")
    p_bench.add_argument("--depth", type=int, default=32)
    p_bench.add_argument("--size", type=int, default=256)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.set_defaults(func=_cmd_benchmark)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
