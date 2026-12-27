"""Run real-scroll (4 public Vesuvius scrolls) and synthetic benchmarks, and generate figures."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vesuvius_sheet_isolator import (
    IsolationConfig,
    evaluate_real_volume,
    evaluate_synthetic_benchmark,
    generate_synthetic_surface_volume,
    isolate_sheet,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "figures"
BENCH_DIR = REPO_ROOT / "benchmarks"
DATA_DIR = Path("/tmp/vesuvius_real_data")

REAL_SCROLLS = [
    ("PHerc0139", "PHerc0139_w035_9.36um.npy", "PHerc0139 (w035, 9.36 um, Z=28)"),
    ("PHerc0172", "PHerc0172_w062_7.91um.npy", "PHerc0172 (w062, 7.91 um, Z=33)"),
    ("PHerc1667", "PHerc1667_w013_2.40um.npy", "PHerc1667 (w013, 2.40 um L1, Z=109)"),
    ("PHercParis4", "PHercParis4_20230702_2.40um.npy", "PHercParis4 (20230702, 2.40 um L1, Z=109)"),
]

METHODS = ("raw", "fixed_slab", "naive_1d", "regularized_3d")
METHOD_LABELS = {
    "raw": "Raw",
    "fixed_slab": "Fixed Slab",
    "naive_1d": "Naive 1D",
    "regularized_3d": "Regularized 3D (Ours)",
}


def run_all() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    real_results: dict[str, dict] = {}
    cached_outputs: dict[str, dict] = {}

    for key, fname, label in REAL_SCROLLS:
        fpath = DATA_DIR / fname
        if not fpath.exists():
            print(f"[WARN] Missing real crop {fpath}, skipping.")
            continue
        vol = np.load(str(fpath))
        print(f"=== Evaluating real scroll: {label} shape={vol.shape} ===")
        scroll_res = {}
        scroll_outs = {}

        # Run regularized_3d first so all methods can also be evaluated on the exact
        # same target-sheet envelope for apples-to-apples off-sheet suppression
        t0 = time.perf_counter()
        reg_out = isolate_sheet(vol, IsolationConfig(method="regularized_3d"))
        reg_dt = time.perf_counter() - t0
        scroll_outs["regularized_3d"] = reg_out

        for m in METHODS:
            if m == "regularized_3d":
                out, dt = reg_out, reg_dt
            else:
                t0 = time.perf_counter()
                out = isolate_sheet(vol, IsolationConfig(method=m))
                dt = time.perf_counter() - t0
                scroll_outs[m] = out

            metrics = evaluate_real_volume(
                raw_volume=vol,
                cleaned_volume=out.volume,
                z_center=out.z_center,
                z_lo=out.z_lo,
                z_hi=out.z_hi,
                ref_z_lo=reg_out.z_lo,
                ref_z_hi=reg_out.z_hi,
            )
            metrics["runtime_sec"] = round(dt, 4)
            metrics["throughput_mvox_s"] = round((vol.size / 1e6) / max(dt, 1e-6), 2)
            metrics["throughput_mb_s"] = round((vol.nbytes / 1e6) / max(dt, 1e-6), 2)
            scroll_res[m] = metrics
            print(
                f"  {m:15s} | MP: {metrics['multi_peak_raw']*100:5.1f}%->{metrics['multi_peak_clean']*100:4.1f}% "
                f"| OffSupp: {metrics['off_sheet_suppression_pct']:5.1f}% "
                f"| CoreCorr: {metrics['core_correlation']:.4f} "
                f"| ClarityRet: {metrics['fiber_clarity_retention_pct']:5.1f}% "
                f"| BndJump: {metrics['boundary_jump_rate']*100:5.2f}% "
                f"| {metrics['throughput_mvox_s']:5.2f} MVox/s"
            )

        real_results[key] = {
            "label": label,
            "shape": list(vol.shape),
            "dtype": str(vol.dtype),
            "methods": scroll_res,
        }
        cached_outputs[key] = {"raw_vol": vol, "outputs": scroll_outs, "label": label}

    # Synthetic benchmark (256x256x32)
    print("\n=== Evaluating synthetic multi-wrap CT benchmark (32x256x256) ===")
    syn_vol, syn_gt = generate_synthetic_surface_volume(shape=(32, 256, 256), seed=42)
    syn_results = {}
    for m in METHODS:
        t0 = time.perf_counter()
        out = isolate_sheet(syn_vol, IsolationConfig(method=m))
        dt = time.perf_counter() - t0
        sm = evaluate_synthetic_benchmark(out.volume, out.z_center, out.z_lo, out.z_hi, syn_gt)
        sm["runtime_sec"] = round(dt, 4)
        sm["throughput_mvox_s"] = round((syn_vol.size / 1e6) / max(dt, 1e-6), 2)
        sm["throughput_mb_s"] = round((syn_vol.nbytes / 1e6) / max(dt, 1e-6), 2)
        syn_results[m] = sm
        print(
            f"  {m:15s} | AdjRes: {sm['adj_residual_energy_pct']:5.1f}% "
            f"| TargetRet: {sm['target_signal_retention_pct']:5.1f}% "
            f"| CtrMAE: {sm['center_mae_vox']:.2f}v | BndMAE: {sm['boundary_mae_vox']:.2f}v "
            f"| InkCNR: {sm['ink_mip_cnr']:.2f} | BndJump: {sm['boundary_jump_rate']*100:5.2f}%"
        )

    # Throughput scaling across spatial sizes (Z=32)
    scaling = []
    for sz in (128, 256, 384, 512):
        sv, _ = generate_synthetic_surface_volume(shape=(32, sz, sz), seed=42)
        t0 = time.perf_counter()
        _ = isolate_sheet(sv, IsolationConfig(method="regularized_3d"))
        dt = time.perf_counter() - t0
        scaling.append(
            {
                "size": sz,
                "voxels": int(sv.size),
                "runtime_sec": round(dt, 4),
                "throughput_mvox_s": round((sv.size / 1e6) / max(dt, 1e-6), 2),
                "throughput_mb_s": round((sv.nbytes / 1e6) / max(dt, 1e-6), 2),
            }
        )

    summary = {
        "real_scrolls": real_results,
        "synthetic_32x256x256": syn_results,
        "cpu_throughput_scaling": scaling,
    }
    with open(BENCH_DIR / "results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {BENCH_DIR / 'results.json'}")

    # Generate the 3 figures
    _make_fig1_cross_sections(cached_outputs)
    _make_fig2_projections(cached_outputs, real_results)
    _make_fig3_synthetic(syn_results, scaling)
    print("Generated all 3 figures in figures/")


def _make_fig1_cross_sections(cached_outputs: dict) -> None:
    keys = [k for k in ("PHerc0139", "PHerc1667") if k in cached_outputs]
    fig, axes = plt.subplots(len(keys), 4, figsize=(16, 3.8 * len(keys)), dpi=180)
    if len(keys) == 1:
        axes = axes[None, :]

    for r, key in enumerate(keys):
        item = cached_outputs[key]
        raw_vol = item["raw_vol"]
        Z, Y, X = raw_vol.shape
        y_slice = Y // 2
        vmin, vmax = np.percentile(raw_vol, [2, 99.5])

        for c, m in enumerate(METHODS):
            ax = axes[r, c]
            out = item["outputs"][m]
            xz = out.volume[:, y_slice, :]
            ax.imshow(xz, cmap="gray", aspect="auto", vmin=vmin, vmax=vmax)
            xs = np.arange(X)
            if m != "raw":
                ax.plot(xs, out.z_center[y_slice, :], color="#00e5ff", lw=1.2, ls="--", label="z_center")
                ax.plot(xs, out.z_lo[y_slice, :], color="#76ff03", lw=1.1, label="z_lo / z_hi")
                ax.plot(xs, out.z_hi[y_slice, :], color="#ff9100", lw=1.1)
            if r == 0:
                ax.set_title(METHOD_LABELS[m], fontsize=12, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{key}\nDepth z (0..{Z-1})", fontsize=10, fontweight="bold")
            else:
                ax.set_yticks([])
            if r == len(keys) - 1:
                ax.set_xlabel("Horizontal x (px)", fontsize=9)
            if r == 0 and c == 3:
                ax.legend(loc="upper right", fontsize=8, framealpha=0.75)

    fig.suptitle(
        "Real Herculaneum Scroll XZ Cross-Sections: Adjacent-Wrap Bleed Removal & Surface Tracking",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig1_cross_section_comparison.png", dpi=180)
    plt.close(fig)


def _make_fig2_projections(cached_outputs: dict, real_results: dict) -> None:
    keys = [k for k in ("PHerc0139", "PHerc0172", "PHerc1667") if k in cached_outputs]
    fig, axes = plt.subplots(len(keys), 3, figsize=(13.5, 4.0 * len(keys)), dpi=180)
    if len(keys) == 1:
        axes = axes[None, :]

    for r, key in enumerate(keys):
        item = cached_outputs[key]
        raw_vol = item["raw_vol"].astype(np.float32)
        cln_vol = item["outputs"]["regularized_3d"].volume.astype(np.float32)
        mstats = real_results[key]["methods"]["regularized_3d"]

        # Max-intensity projection strongly exposes adjacent-wrap ghosting
        raw_mip = np.max(raw_vol, axis=0)
        cln_mip = np.max(cln_vol, axis=0)
        diff = np.maximum(raw_mip - cln_mip, 0.0)

        vmin, vmax = np.percentile(raw_mip, [2, 99])

        axes[r, 0].imshow(raw_mip, cmap="gray", vmin=vmin, vmax=vmax)
        axes[r, 0].set_ylabel(f"{key}\n({raw_vol.shape[0]}x{raw_vol.shape[1]}x{raw_vol.shape[2]})", fontsize=10, fontweight="bold")
        axes[r, 0].set_title(
            f"Raw MIP (Multi-Peak: {mstats['multi_peak_raw']*100:.1f}%)" if r == 0 else f"Raw MIP ({mstats['multi_peak_raw']*100:.1f}% multi-peak)",
            fontsize=10.5,
            fontweight="bold",
        )

        axes[r, 1].imshow(cln_mip, cmap="gray", vmin=vmin, vmax=vmax)
        axes[r, 1].set_title(
            f"Isolated MIP (Multi-Peak: {mstats['multi_peak_clean']*100:.1f}%, Off-Sheet -{mstats['off_sheet_suppression_pct']:.1f}%)",
            fontsize=10.5,
            fontweight="bold",
        )

        im = axes[r, 2].imshow(diff, cmap="inferno", vmin=0, vmax=max(np.percentile(diff, 99), 10.0))
        axes[r, 2].set_title("Removed Adjacent-Wrap Bleed (Raw - Isolated)", fontsize=10.5, fontweight="bold")
        plt.colorbar(im, ax=axes[r, 2], fraction=0.046, pad=0.03)

        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.suptitle(
        "Multi-Scroll Depth Projections: Eliminating Adjacent-Wrap Ghosting While Preserving Target Papyrus Fibers",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(FIG_DIR / "fig2_projection_bleed_removal.png", dpi=180)
    plt.close(fig)


def _make_fig3_synthetic(syn_results: dict, scaling: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=180)
    labels = [METHOD_LABELS[m] for m in METHODS]
    colors = ["#78909c", "#ffa726", "#ef5350", "#00897b"]
    x = np.arange(len(METHODS))

    # (a) Adjacent-Wrap Residual Energy (%)
    vals_adj = [syn_results[m]["adj_residual_energy_pct"] for m in METHODS]
    bars = axes[0, 0].bar(x, vals_adj, color=colors, edgecolor="#263238", linewidth=0.8)
    axes[0, 0].set_title("(a) Adjacent-Wrap Residual Energy (% — lower is better)", fontweight="bold")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels, fontsize=9)
    axes[0, 0].set_ylabel("Residual Energy (%)")
    axes[0, 0].grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals_adj):
        axes[0, 0].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # (b) Target-Sheet Signal Retention (%)
    vals_ret = [syn_results[m]["target_signal_retention_pct"] for m in METHODS]
    bars = axes[0, 1].bar(x, vals_ret, color=colors, edgecolor="#263238", linewidth=0.8)
    axes[0, 1].set_title("(b) Target-Sheet Signal Retention (% — higher is better)", fontweight="bold")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(labels, fontsize=9)
    axes[0, 1].set_ylabel("Signal Retention (%)")
    axes[0, 1].set_ylim(70, 104)
    axes[0, 1].grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals_ret):
        axes[0, 1].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # (c) Centerline & Boundary MAE (voxels)
    w = 0.36
    c_mae = [syn_results[m]["center_mae_vox"] for m in METHODS]
    b_mae = [syn_results[m]["boundary_mae_vox"] for m in METHODS]
    b1 = axes[1, 0].bar(x - w / 2, c_mae, width=w, label="Centerline MAE", color="#29b6f6", edgecolor="#263238", lw=0.7)
    b2 = axes[1, 0].bar(x + w / 2, b_mae, width=w, label="Boundary MAE", color="#ab47bc", edgecolor="#263238", lw=0.7)
    axes[1, 0].set_title("(c) Surface & Valley Tracking Error (voxels — lower is better)", fontweight="bold")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels, fontsize=9)
    axes[1, 0].set_ylabel("MAE (voxels)")
    axes[1, 0].legend(fontsize=9)
    axes[1, 0].grid(axis="y", alpha=0.3)
    for b, v in zip(b1, c_mae):
        axes[1, 0].text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for b, v in zip(b2, b_mae):
        axes[1, 0].text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    # (d) Pure-CPU Throughput Scaling (regularized_3d, Z=32)
    sizes = [f"{s['size']}x{s['size']}" for s in scaling]
    mvox = [s["throughput_mvox_s"] for s in scaling]
    secs = [s["runtime_sec"] for s in scaling]
    ax_d = axes[1, 1]
    ax_d.plot(sizes, mvox, marker="o", lw=2.2, color="#00897b", label="Throughput (MVox/s = MB/s u8)")
    ax_d.set_title("(d) Pure-CPU Throughput Scaling (regularized_3d, Z=32)", fontweight="bold")
    ax_d.set_xlabel("Tile Spatial Size (Y x X)")
    ax_d.set_ylabel("Throughput (MVox/s)", color="#00897b")
    ax_d.grid(True, alpha=0.3)
    for i, (m_v, s_v) in enumerate(zip(mvox, secs)):
        ax_d.annotate(f"{m_v:.2f} MVox/s\n({s_v:.2f}s)", (i, m_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    ax_d.set_xlim(-0.35, len(sizes) - 0.65)
    ax_d.set_ylim(0, max(mvox) * 1.35)

    fig.suptitle(
        "Synthetic Multi-Wrap CT Ground-Truth Benchmark (32 x 256 x 256) & Pure-CPU Performance",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig3_synthetic_benchmark.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_all()
