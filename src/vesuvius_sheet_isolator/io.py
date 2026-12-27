"""I/O utilities for Vesuvius surface volumes (.zarr, .tif/.tiff stacks, .npy) and tiled streaming."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import tifffile
import zarr

from .config import IsolationConfig
from .isolator import isolate_sheet


def _open_zarr_array(path: Path, zarr_level: str | None = None):
    """Open a Zarr array or multiscale group (selecting level '0' by default)."""
    store = zarr.open(str(path), mode="r")
    if isinstance(store, zarr.Array):
        return store
    if zarr_level is not None and zarr_level in store:
        return store[zarr_level]
    if "0" in store:
        return store["0"]
    # Fall back to first array key
    for key in store.keys():
        node = store[key]
        if isinstance(node, zarr.Array):
            return node
    raise ValueError(f"No Zarr array found inside {path}")


def load_surface_volume(
    path: str | Path,
    zarr_level: str | None = None,
) -> np.ndarray:
    """Load a 3D surface volume (Z, Y, X) from .zarr, .tif/.tiff stack, slice dir, or .npy."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")

    if p.suffix.lower() == ".npy":
        arr = np.load(str(p))
    elif p.suffix.lower() == ".zarr" or (p.is_dir() and ((p / ".zarray").exists() or (p / ".zgroup").exists() or (p / "zarr.json").exists())):
        arr = np.asarray(_open_zarr_array(p, zarr_level=zarr_level))
    elif p.is_dir():
        tifs = sorted(
            [f for f in p.iterdir() if f.suffix.lower() in (".tif", ".tiff")]
        )
        if not tifs:
            raise ValueError(f"Directory {p} contains no .tif/.tiff slices and is not a .zarr store")
        slices = [tifffile.imread(str(f)) for f in tifs]
        arr = np.stack(slices, axis=0)
    elif p.suffix.lower() in (".tif", ".tiff"):
        arr = tifffile.imread(str(p))
    else:
        raise ValueError(f"Unsupported surface volume format: {p}")

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume (Z, Y, X), got shape {arr.shape} from {p}")
    return arr


def save_surface_volume(
    volume: np.ndarray,
    path: str | Path,
    chunks: tuple[int, int, int] | None = None,
    slice_dir: bool = False,
) -> Path:
    """Save a 3D surface volume (Z, Y, X) to .zarr, .tif/.tiff, slice dir, or .npy."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume (Z, Y, X), got shape {volume.shape}")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    if p.suffix.lower() == ".npy":
        np.save(str(p), volume)
    elif p.suffix.lower() == ".zarr":
        Z, Y, X = volume.shape
        ch = chunks if chunks is not None else (Z, min(128, Y), min(128, X))
        arr = zarr.create_array(
            store=str(p),
            shape=volume.shape,
            chunks=ch,
            dtype=volume.dtype,
            overwrite=True,
        )
        arr[:] = volume
    elif slice_dir or (p.suffix == "" and not p.is_file()):
        p.mkdir(parents=True, exist_ok=True)
        for z in range(volume.shape[0]):
            tifffile.imwrite(str(p / f"{z:02d}.tif"), volume[z])
    elif p.suffix.lower() in (".tif", ".tiff"):
        tifffile.imwrite(str(p), volume)
    else:
        raise ValueError(f"Unsupported output format: {p}")
    return p


def isolate_volume_tiled(
    volume: np.ndarray,
    config: IsolationConfig | None = None,
    tile_size: int = 512,
    halo: int = 32,
) -> np.ndarray:
    """Process a large 3D surface volume in overlapping (Y, X) tiles on CPU.

    Returns an array of the exact same shape and dtype as the input volume.
    Overlap halo guarantees seamless DP surface tracking across tile borders.
    """
    Z, Y, X = volume.shape
    if Y <= tile_size and X <= tile_size:
        return isolate_sheet(volume, config=config).volume

    out = np.empty_like(volume)
    for y0 in range(0, Y, tile_size):
        y1 = min(Y, y0 + tile_size)
        hy0 = max(0, y0 - halo)
        hy1 = min(Y, y1 + halo)
        for x0 in range(0, X, tile_size):
            x1 = min(X, x0 + tile_size)
            hx0 = max(0, x0 - halo)
            hx1 = min(X, x1 + halo)

            tile = np.asarray(volume[:, hy0:hy1, hx0:hx1])
            res = isolate_sheet(tile, config=config).volume
            out[:, y0:y1, x0:x1] = res[:, (y0 - hy0) : (y1 - hy0), (x0 - hx0) : (x1 - hx0)]
    return out
