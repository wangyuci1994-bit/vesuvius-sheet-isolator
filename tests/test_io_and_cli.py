"""End-to-end tests for .zarr, .tif stack, slice dir, tiled streaming, and CLI."""

import json
import numpy as np

from vesuvius_sheet_isolator import (
    IsolationConfig,
    generate_synthetic_surface_volume,
    isolate_sheet,
    isolate_volume_tiled,
    load_surface_volume,
    save_surface_volume,
)
from vesuvius_sheet_isolator.cli import main as cli_main


def test_zarr_tif_slicedir_npy_roundtrip(tmp_path):
    vol, _ = generate_synthetic_surface_volume(shape=(20, 40, 40), seed=9)

    for fname in ("vol.zarr", "vol.tif", "vol.npy"):
        p = tmp_path / fname
        save_surface_volume(vol, p)
        loaded = load_surface_volume(p)
        assert loaded.shape == vol.shape
        assert loaded.dtype == vol.dtype
        assert np.array_equal(loaded, vol)

    sdir = tmp_path / "slices"
    save_surface_volume(vol, sdir, slice_dir=True)
    loaded_dir = load_surface_volume(sdir)
    assert np.array_equal(loaded_dir, vol)


def test_tiled_processing_matches_full_volume():
    vol, _ = generate_synthetic_surface_volume(shape=(20, 80, 80), seed=11)
    cfg = IsolationConfig(method="regularized_3d")
    full = isolate_sheet(vol, cfg).volume
    tiled = isolate_volume_tiled(vol, config=cfg, tile_size=40, halo=16)
    assert tiled.shape == full.shape
    assert tiled.dtype == full.dtype
    # With 16-px halo, tiled output should be nearly identical to full-volume output
    mad = float(np.mean(np.abs(full.astype(np.float32) - tiled.astype(np.float32))))
    assert mad < 1.5


def test_cli_end_to_end(tmp_path, capsys):
    vol, _ = generate_synthetic_surface_volume(shape=(20, 48, 48), seed=17)
    in_zarr = tmp_path / "input.zarr"
    out_zarr = tmp_path / "output.zarr"
    out_tif = tmp_path / "output.tif"
    save_surface_volume(vol, in_zarr)

    assert cli_main(["info", str(in_zarr)]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["shape"] == [20, 48, 48]

    assert cli_main(["isolate", str(in_zarr), str(out_zarr), "--method", "regularized_3d"]) == 0
    _ = capsys.readouterr()
    cleaned = load_surface_volume(out_zarr)
    assert cleaned.shape == vol.shape
    assert cleaned.dtype == vol.dtype

    assert cli_main(["isolate", str(in_zarr), str(out_tif), "--tile-size", "32", "--halo", "8"]) == 0
    _ = capsys.readouterr()
    assert load_surface_volume(out_tif).shape == vol.shape

    assert cli_main(["benchmark", "--depth", "20", "--size", "48"]) == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert "regularized_3d" in bench_out
