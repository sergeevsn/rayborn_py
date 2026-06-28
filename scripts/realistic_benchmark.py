from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from core.born_adjoint import RayBornAdjoint
from core.born_forward import RayBornForward
from core.misfit import envelope_misfit
from core.model import AcquisitionGeometry, Grid2D
from core.rwi import RWIParams, run_born_rwi
from core.wavelet import ricker


@dataclass(slots=True)
class BenchmarkPreset:
    name: str
    nx: int
    nz: int
    nt: int
    nsrc: int
    nrec: int
    dx: float
    dz: float
    dt: float
    wavelet_f0: float
    wavelet_length: float
    rwi_iterations: int
    snr_db: float


def _preset(name: str) -> BenchmarkPreset:
    if name == "quick":
        return BenchmarkPreset(
            name="quick",
            nx=120,
            nz=64,
            nt=700,
            nsrc=20,
            nrec=80,
            dx=10.0,
            dz=10.0,
            dt=0.004,
            wavelet_f0=10.0,
            wavelet_length=0.256,
            rwi_iterations=8,
            snr_db=18.0,
        )
    if name == "full":
        return BenchmarkPreset(
            name="full",
            nx=200,
            nz=100,
            nt=1000,
            nsrc=30,
            nrec=120,
            dx=10.0,
            dz=10.0,
            dt=0.004,
            wavelet_f0=8.0,
            wavelet_length=0.320,
            rwi_iterations=15,
            snr_db=20.0,
        )
    raise ValueError(f"Unknown preset: {name}")


def _build_geometry(grid: Grid2D, nsrc: int, nrec: int, dt: float, nt: int) -> AcquisitionGeometry:
    sx = np.linspace(0.0, (grid.nx - 1) * grid.dx, nsrc, dtype=np.float64)
    rx = np.linspace(0.0, (grid.nx - 1) * grid.dx, nrec, dtype=np.float64)
    sources = np.column_stack([sx, np.zeros_like(sx)])
    receivers = np.column_stack([rx, np.zeros_like(rx)])
    geom = AcquisitionGeometry(
        sources_xz=sources,
        receivers_xz=receivers,
        dt=dt,
        nt=nt,
    )
    geom.validate()
    return geom


def _make_realistic_velocity_and_reflectivity(grid: Grid2D) -> tuple[np.ndarray, np.ndarray]:
    x, z = grid.mesh()
    x_max = np.max(x)

    fold_amp = 220.0
    fold = fold_amp * np.sin(2.0 * np.pi * x / max(x_max, 1.0))

    fault_x = 0.62 * x_max
    throw = 110.0
    fault_shift = np.where(x > fault_x, throw, 0.0)

    z_def = z + 0.06 * fold + fault_shift

    b1 = 170.0 + 0.03 * fold
    b2 = 360.0 - 0.05 * fold + 0.25 * fault_shift
    b3 = 600.0 + 0.04 * fold + 0.35 * fault_shift

    v = 1850.0 + 0.65 * z
    v += 260.0 * (z_def > b1)
    v += 340.0 * (z_def > b2)
    v += 420.0 * (z_def > b3)

    # Reflectivity proxy from depth derivative of impedance-like field.
    imp = v.copy()
    grad_z = np.gradient(imp, axis=1)
    dm = grad_z / max(np.max(np.abs(grad_z)), 1e-12)
    dm = gaussian_filter(dm, sigma=0.8)
    dm[np.abs(dm) < 0.08] = 0.0
    return v.astype(np.float64), dm.astype(np.float64)


def _add_noise(data: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    signal_rms = float(np.sqrt(np.mean(data**2)))
    noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=data.shape)
    return data + noise


def _velocity_rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _arrival_rmse_seconds(observed: np.ndarray, predicted: np.ndarray, dt: float) -> float:
    obs_idx = np.argmax(np.abs(observed), axis=-1)
    pred_idx = np.argmax(np.abs(predicted), axis=-1)
    return float(np.sqrt(np.mean(((pred_idx - obs_idx) * dt) ** 2)))


def run_benchmark(preset_name: str, output_dir: Path, seed: int) -> dict[str, object]:
    preset = _preset(preset_name)
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    grid = Grid2D(nx=preset.nx, nz=preset.nz, dx=preset.dx, dz=preset.dz)
    geom = _build_geometry(grid, preset.nsrc, preset.nrec, preset.dt, preset.nt)
    wavelet = ricker(f0=preset.wavelet_f0, dt=preset.dt, length=preset.wavelet_length)

    velocity_true, dm_true = _make_realistic_velocity_and_reflectivity(grid)
    velocity_init = gaussian_filter(velocity_true, sigma=(9.0, 5.0))
    velocity_init = 0.97 * velocity_init

    op_true = RayBornForward(grid, geom, velocity_true, wavelet)
    observed_clean = op_true.forward(dm_true)
    observed = _add_noise(observed_clean, snr_db=preset.snr_db, rng=rng)

    # Build initial reflectivity guess from migration in initial background.
    migration_x_aperture_m = 300.0
    mig = RayBornAdjoint(
        grid,
        geom,
        velocity_init,
        wavelet,
        x_aperture_m=migration_x_aperture_m,
    )
    dm_init = mig.adjoint(observed)
    dm_init /= max(float(np.max(np.abs(dm_init))), 1e-12)
    dm_init *= 0.12

    op_init = RayBornForward(grid, geom, velocity_init, wavelet)
    pred_init = op_init.forward(dm_init)
    misfit_init, _ = envelope_misfit(observed, pred_init)

    rwi_params = RWIParams(
        iterations=preset.rwi_iterations,
        # Base step is scaled by max|gradient| inside optimizer.
        # Large value is intentional to keep effective updates visible.
        base_step=2.0e5,
        grad_sigma=1.6,
        grad_clip_quantile=0.995,
        grad_depth_power=0.5,
        misfit="envelope",
        min_velocity=1400.0,
        max_velocity=5200.0,
    )
    velocity_final, history = run_born_rwi(
        grid=grid,
        geometry=geom,
        observed=observed,
        velocity_init=velocity_init,
        dm=dm_init,
        wavelet=wavelet,
        params=rwi_params,
    )

    op_final = RayBornForward(grid, geom, velocity_final, wavelet)
    pred_final = op_final.forward(dm_init)
    misfit_final, _ = envelope_misfit(observed, pred_final)

    report = {
        "preset": asdict(preset),
        "seed": seed,
        "aperture": {
            "migration_x_aperture_m": migration_x_aperture_m,
        },
        "metrics": {
            "misfit_init": float(misfit_init),
            "misfit_final": float(misfit_final),
            "misfit_drop_percent": float(100.0 * (misfit_init - misfit_final) / max(misfit_init, 1e-12)),
            "velocity_rmse_init": _velocity_rmse(velocity_init, velocity_true),
            "velocity_rmse_final": _velocity_rmse(velocity_final, velocity_true),
            "arrival_rmse_sec_init": _arrival_rmse_seconds(observed, pred_init, geom.dt),
            "arrival_rmse_sec_final": _arrival_rmse_seconds(observed, pred_final, geom.dt),
        },
        "history_tail": history[-3:] if len(history) >= 3 else history,
    }

    np.save(output_dir / "velocity_true.npy", velocity_true)
    np.save(output_dir / "velocity_init.npy", velocity_init)
    np.save(output_dir / "velocity_final.npy", velocity_final)
    np.save(output_dir / "dm_true.npy", dm_true)
    np.save(output_dir / "dm_init.npy", dm_init)
    np.save(output_dir / "observed.npy", observed)
    np.save(output_dir / "pred_init.npy", pred_init)
    np.save(output_dir / "pred_final.npy", pred_final)
    Path(output_dir / "history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    Path(output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run realistic benchmark for ray-based Born RWI")
    parser.add_argument("--preset", choices=["quick", "full"], default="quick")
    parser.add_argument("--output-dir", default="benchmarks/out/realistic")
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    output_dir = Path(args.output_dir)
    report = run_benchmark(args.preset, output_dir=output_dir, seed=args.seed)
    metrics = report["metrics"]
    print("realistic benchmark: done")
    print(
        "misfit_drop_percent="
        f"{metrics['misfit_drop_percent']:.2f}, "
        f"velocity_rmse_init={metrics['velocity_rmse_init']:.2f}, "
        f"velocity_rmse_final={metrics['velocity_rmse_final']:.2f}"
    )


if __name__ == "__main__":
    main()

