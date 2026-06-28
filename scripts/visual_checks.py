from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from core.born_adjoint import RayBornAdjoint
from core.born_forward import RayBornForward
from core.model import AcquisitionGeometry, Grid2D
from core.wavelet import ricker


def _build_grid_geometry(
    nx: int = 201,
    nz: int = 151,
    dx: float = 10.0,
    dz: float = 10.0,
    dt: float = 0.004,
    nt: int | None = None,
    nsrc: int = 21,
    nrec: int = 101,
) -> tuple[Grid2D, AcquisitionGeometry]:
    grid = Grid2D(nx=nx, nz=nz, dx=dx, dz=dz)
    sx = np.linspace(0.0, (nx - 1) * dx, nsrc, dtype=np.float64)
    rx = np.linspace(0.0, (nx - 1) * dx, nrec, dtype=np.float64)
    if nt is None:
        # Temporary value; replaced by auto-sized nt once velocity model is built.
        nt = 2
    geom = AcquisitionGeometry(
        sources_xz=np.column_stack([sx, np.zeros_like(sx)]),
        receivers_xz=np.column_stack([rx, np.zeros_like(rx)]),
        dt=dt,
        nt=nt,
    )
    geom.validate()
    return grid, geom


def _make_model(grid: Grid2D) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, z = grid.mesh()
    x_max = np.max(x)

    fold = 220.0 * np.sin(2.0 * np.pi * x / max(x_max, 1.0))
    fault_x = 0.6 * x_max
    uplift = np.where(x > fault_x, 140.0, 0.0)

    # Explicit horizon depth maps with floor constraints.
    # This keeps the first horizon from becoming shallower than 300 m.
    b1 = np.maximum(300.0, 360.0 + 0.05 * fold - uplift)
    b2 = np.maximum(520.0, 700.0 - 0.06 * fold - 0.75 * uplift)
    b3 = np.maximum(760.0, 1020.0 + 0.04 * fold - 0.70 * uplift)
    b4 = np.maximum(1020.0, 1320.0 - 0.03 * fold - 0.65 * uplift)

    v_forward = 1750.0 + 0.62 * z
    v_forward += 220.0 * (z > b1)
    v_forward += 280.0 * (z > b2)
    v_forward += 340.0 * (z > b3)
    v_forward += 420.0 * (z > b4)

    grad_z = np.gradient(v_forward, axis=1)
    dm_true = grad_z / max(float(np.max(np.abs(grad_z))), 1e-12)
    dm_true = gaussian_filter(dm_true, sigma=0.8)
    dm_true[np.abs(dm_true) < 0.08] = 0.0

    v_mig = gaussian_filter(v_forward, sigma=(2.5, 2.5))
    return v_forward.astype(np.float64), v_mig.astype(np.float64), dm_true.astype(np.float64)


def _auto_time_window_nt(
    grid: Grid2D,
    sources_xz: np.ndarray,
    receivers_xz: np.ndarray,
    velocity: np.ndarray,
    dt: float,
    margin: float = 1.3,
    min_tmax_sec: float = 1.0,
) -> int:
    v_min = max(float(np.min(velocity)), 1.0)
    x_max = (grid.nx - 1) * grid.dx
    z_max = (grid.nz - 1) * grid.dz

    src_x = sources_xz[:, 0]
    rec_x = receivers_xz[:, 0]
    max_offset = float(np.max(np.abs(src_x[:, None] - rec_x[None, :])))

    # Reflection-like upper bound: down-and-up path to maximum depth.
    twt_bound = 2.0 * np.sqrt(z_max**2 + (0.5 * max_offset) ** 2) / v_min
    tmax = max(min_tmax_sec, margin * twt_bound)
    nt = int(np.ceil(tmax / dt)) + 1
    return max(nt, 200)


def _add_noise(data: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signal_rms = float(np.sqrt(np.mean(data**2)))
    noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    return data + rng.normal(0.0, noise_rms, size=data.shape)


def _model_extent_m(grid: Grid2D) -> list[float]:
    x_max = (grid.nx - 1) * grid.dx
    z_max = (grid.nz - 1) * grid.dz
    return [0.0, x_max, z_max, 0.0]


def _save_forward_plots(
    out_dir: Path,
    grid: Grid2D,
    geom: AcquisitionGeometry,
    v_init: np.ndarray,
    v_mig: np.ndarray,
    observed_noisy: np.ndarray,
) -> None:
    extent_model = _model_extent_m(grid)

    # 0) Initial vs migration-smoothed velocity in physical units (m).
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, constrained_layout=True)
    vmin = min(float(np.min(v_init)), float(np.min(v_mig)))
    vmax = max(float(np.max(v_init)), float(np.max(v_mig)))
    src_x = geom.sources_xz[:, 0]
    rec_x = geom.receivers_xz[:, 0]
    marker_z = np.full_like(src_x, 0.5 * grid.dz)
    marker_z_rec = np.full_like(rec_x, 0.5 * grid.dz)

    im0 = axes[0].imshow(
        v_init.T,
        origin="upper",
        aspect="auto",
        cmap="turbo",
        extent=extent_model,
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].set_title("Скорость до сглаживания (Forward)")
    axes[0].set_xlabel("X, м")
    axes[0].set_ylabel("Z, м")
    axes[1].imshow(
        v_mig.T,
        origin="upper",
        aspect="auto",
        cmap="turbo",
        extent=extent_model,
        vmin=vmin,
        vmax=vmax,
    )
    axes[1].set_title("Сглаженная скорость (Migration)")
    axes[1].set_xlabel("X, м")
    for ax in axes:
        ax.scatter(src_x, marker_z, s=22, c="yellow", marker="*", edgecolors="black", linewidths=0.5, label="Sources")
        ax.scatter(rec_x, marker_z_rec, s=12, c="cyan", marker="v", edgecolors="black", linewidths=0.4, label="Receivers")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper right", fontsize=8, framealpha=0.85)
    fig.colorbar(im0, ax=axes.ravel().tolist(), shrink=0.86, label="V, м/с")
    fig.savefig(out_dir / "velocity_init_vs_migration_smooth.png", dpi=140)
    plt.close(fig)

    # 1) Forward test: three shot gathers with physical axes.
    rec_x = geom.receivers_xz[:, 0]
    t_ms_max = (geom.nt - 1) * geom.dt * 1e3
    src_indices = [0, geom.nsrc // 2, geom.nsrc - 1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True, constrained_layout=True)
    ims = []
    for ax, isrc in zip(axes, src_indices):
        shot = observed_noisy[isrc]
        im = ax.imshow(
            shot.T,
            origin="upper",
            aspect="auto",
            cmap="gray",
            extent=[float(rec_x[0]), float(rec_x[-1]), t_ms_max, 0.0],
        )
        ims.append(im)
        ax.set_title(f"Shot gather (src={isrc})")
        ax.set_xlabel("X приемников, м")
    axes[0].set_ylabel("Время, мс")
    fig.colorbar(ims[-1], ax=axes.ravel().tolist(), shrink=0.86, label="Амплитуда")
    fig.savefig(out_dir / "forward_seismogram_3shots.png", dpi=140)
    plt.close(fig)


def _save_migration_plots(out_dir: Path, grid: Grid2D, dm_true: np.ndarray, migrated: np.ndarray) -> None:
    extent_model = _model_extent_m(grid)
    # Use robust normalization to avoid a few extreme migration outliers
    # washing out the whole image contrast.
    dm_scale = max(float(np.quantile(np.abs(dm_true), 0.995)), 1e-8)
    mig_scale = max(float(np.quantile(np.abs(migrated), 0.995)), 1e-8)
    dm_show = dm_true / dm_scale
    mig_show = migrated / mig_scale
    vmax = 1.0
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, constrained_layout=True)
    im = axes[0].imshow(
        dm_show.T,
        origin="upper",
        aspect="auto",
        cmap="seismic",
        vmin=-vmax,
        vmax=vmax,
        extent=extent_model,
    )
    axes[0].set_title("Модель (dm)")
    axes[0].set_xlabel("X, м")
    axes[0].set_ylabel("Z, м")
    axes[1].imshow(
        mig_show.T,
        origin="upper",
        aspect="auto",
        cmap="seismic",
        vmin=-vmax,
        vmax=vmax,
        extent=extent_model,
    )
    axes[1].set_title("Migration image (Born Adjoint)")
    axes[1].set_xlabel("X, м")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, label="Норм. амплитуда")
    fig.savefig(out_dir / "migration_model_vs_image.png", dpi=140)
    plt.close(fig)


def run(stage: str, out_dir: Path, snr_db: float, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    grid, geom_tmp = _build_grid_geometry()
    v_forward, v_mig, dm_true = _make_model(grid)
    nt_auto = _auto_time_window_nt(
        grid=grid,
        sources_xz=geom_tmp.sources_xz,
        receivers_xz=geom_tmp.receivers_xz,
        velocity=v_forward,
        dt=geom_tmp.dt,
    )
    geom = AcquisitionGeometry(
        sources_xz=geom_tmp.sources_xz,
        receivers_xz=geom_tmp.receivers_xz,
        dt=geom_tmp.dt,
        nt=nt_auto,
    )
    geom.validate()
    wavelet = ricker(f0=9.0, dt=geom.dt, length=0.256)

    fwd_true = RayBornForward(grid, geom, v_forward, wavelet)
    observed_clean = fwd_true.forward(dm_true)
    observed_noisy = _add_noise(observed_clean, snr_db=snr_db, seed=seed)

    np.save(out_dir / "velocity_forward.npy", v_forward)
    np.save(out_dir / "velocity_migration.npy", v_mig)
    np.save(out_dir / "dm_true.npy", dm_true)
    np.save(out_dir / "observed_clean.npy", observed_clean)
    np.save(out_dir / "observed_noisy.npy", observed_noisy)
    np.save(out_dir / "time_axis_ms.npy", geom.time_axis * 1e3)

    _save_forward_plots(out_dir, grid, geom, v_forward, v_mig, observed_noisy)
    print(
        "forward visual check saved "
        f"(nt={geom.nt}, dt_ms={geom.dt * 1e3:.2f}, tmax_ms={geom.time_axis[-1] * 1e3:.1f})"
    )

    if stage == "forward":
        return

    migration_x_aperture_m = 300.0
    migrator = RayBornAdjoint(
        grid,
        geom,
        v_mig,
        wavelet,
        x_aperture_m=migration_x_aperture_m,
    )
    migrated = migrator.adjoint(observed_noisy)
    np.save(out_dir / "migrated.npy", migrated)
    _save_migration_plots(out_dir, grid, dm_true, migrated)
    print(f"migration visual check saved (x_aperture_m={migration_x_aperture_m:.1f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual checks for forward and migration stages")
    parser.add_argument("--stage", choices=["forward", "migration"], default="migration")
    parser.add_argument("--out-dir", default="benchmarks/out/visual_checks")
    parser.add_argument("--snr-db", type=float, default=18.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    run(stage=args.stage, out_dir=Path(args.out_dir), snr_db=args.snr_db, seed=args.seed)


if __name__ == "__main__":
    main()

