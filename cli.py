from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from core.born_adjoint import RayBornAdjoint
from core.born_forward import RayBornForward
from core.model import AcquisitionGeometry, build_geometry, build_grid, load_config
from core.rwi import RWIParams, run_born_rwi
from core.wavelet import ricker
from seismic_io.segy import load_array, read_segy, save_array, traces_to_cube_by_bins


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="born-tool")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("model", "migrate", "rwi"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", required=True, help="Path to YAML/JSON config")
    return parser


def _load_wavelet(cfg: dict[str, Any], dt: float) -> np.ndarray:
    wcfg = cfg.get("wavelet", {})
    if "path" in wcfg:
        return np.asarray(load_array(wcfg["path"], key=wcfg.get("key")), dtype=np.float64)
    if wcfg.get("type", "ricker") != "ricker":
        raise ValueError("Only 'ricker' wavelet is supported currently")
    f0 = float(wcfg.get("f0", 10.0))
    length = float(wcfg.get("length", 0.256))
    return ricker(f0=f0, dt=dt, length=length)


def _build_geometry_from_segy_if_requested(
    cfg: dict[str, Any], default_geometry: AcquisitionGeometry
) -> AcquisitionGeometry:
    io_cfg = cfg.get("io", {})
    use_headers = bool(io_cfg.get("geometry_from_segy_headers", False))
    segy_path = io_cfg.get("geometry_segy_path")
    if not use_headers or not segy_path:
        return default_geometry

    _, meta = read_segy(segy_path)
    sxz = meta.get("sources_xz")
    rxz = meta.get("receivers_xz")
    if sxz is None or rxz is None:
        return default_geometry

    geometry = AcquisitionGeometry(
        sources_xz=np.asarray(sxz, dtype=np.float64),
        receivers_xz=np.asarray(rxz, dtype=np.float64),
        dt=default_geometry.dt,
        nt=default_geometry.nt,
    )
    geometry.validate()
    return geometry


def _load_aperture(cfg: dict[str, Any]) -> tuple[float | None, float | None]:
    acfg = cfg.get("aperture", {})
    x_ap = acfg.get("x_aperture_m")
    ang = acfg.get("angle_max_deg")
    x_aperture_m = None if x_ap is None else float(x_ap)
    angle_max_deg = None if ang is None else float(ang)
    return x_aperture_m, angle_max_deg


def _reshape_traces_to_cube(traces: np.ndarray, nsrc: int, nrec: int, nt: int) -> np.ndarray:
    traces = np.asarray(traces, dtype=np.float64)
    if traces.ndim == 3 and traces.shape == (nsrc, nrec, nt):
        return traces
    if traces.ndim != 2:
        raise ValueError("Input data must be 2D traces or 3D cube")
    if traces.shape[1] != nt:
        raise ValueError(f"Expected nt={nt}, got {traces.shape[1]}")
    expected = nsrc * nrec
    if traces.shape[0] != expected:
        raise ValueError(f"Expected {expected} traces (nsrc*nrec), got {traces.shape[0]}")
    return traces.reshape(nsrc, nrec, nt)


def _load_trace_cube(
    cfg: dict[str, Any], key: str, geometry: AcquisitionGeometry
) -> np.ndarray:
    path = cfg.get("inputs", {}).get(key)
    if not path:
        raise ValueError(f"Missing required input path: inputs.{key}")

    suffix = Path(path).suffix.lower()
    if suffix in {".sgy", ".segy"}:
        traces, meta = read_segy(path)
        cube, fold = traces_to_cube_by_bins(
            traces=traces,
            meta=meta,
            nsrc=geometry.nsrc,
            nrec=geometry.nrec,
            nt=geometry.nt,
        )
        if np.any(fold == 0):
            missing = int(np.sum(fold == 0))
            print(
                f"warning: {missing} source-receiver bins have no traces in SEG-Y; "
                "filled with zeros"
            )
        return cube

    traces = np.asarray(load_array(path), dtype=np.float64)
    return _reshape_traces_to_cube(traces, geometry.nsrc, geometry.nrec, geometry.nt)


def _flatten_cube(cube: np.ndarray) -> np.ndarray:
    if cube.ndim != 3:
        raise ValueError("Data cube must be 3D (nsrc, nrec, nt)")
    nsrc, nrec, nt = cube.shape
    return cube.reshape(nsrc * nrec, nt)


def _load_required_array(cfg: dict[str, Any], key: str) -> np.ndarray:
    path = cfg.get("inputs", {}).get(key)
    if not path:
        raise ValueError(f"Missing required input path: inputs.{key}")
    return np.asarray(load_array(path), dtype=np.float64)


def _save_outputs(cfg: dict[str, Any], key: str, array: np.ndarray) -> None:
    out_path = cfg.get("outputs", {}).get(key)
    if not out_path:
        raise ValueError(f"Missing output path: outputs.{key}")
    save_array(out_path, array)


def run_model(cfg: dict[str, Any]) -> None:
    grid = build_grid(cfg)
    geom = _build_geometry_from_segy_if_requested(cfg, build_geometry(cfg))
    velocity = _load_required_array(cfg, "velocity")
    dm = _load_required_array(cfg, "dm")
    wavelet = _load_wavelet(cfg, geom.dt)
    x_aperture_m, angle_max_deg = _load_aperture(cfg)
    op = RayBornForward(
        grid,
        geom,
        velocity,
        wavelet,
        x_aperture_m=x_aperture_m,
        angle_max_deg=angle_max_deg,
    )
    d_syn = op.forward(dm)

    _save_outputs(cfg, "synthetic", _flatten_cube(d_syn))
    _save_outputs(cfg, "synthetic_cube", d_syn)
    print(f"model: done, synthetic shape={d_syn.shape}")


def run_migrate(cfg: dict[str, Any]) -> None:
    grid = build_grid(cfg)
    geom = _build_geometry_from_segy_if_requested(cfg, build_geometry(cfg))
    velocity = _load_required_array(cfg, "velocity")
    residual = _load_trace_cube(cfg, "data", geom)
    wavelet = _load_wavelet(cfg, geom.dt)
    x_aperture_m, angle_max_deg = _load_aperture(cfg)

    op = RayBornAdjoint(
        grid,
        geom,
        velocity,
        wavelet,
        x_aperture_m=x_aperture_m,
        angle_max_deg=angle_max_deg,
    )
    image = op.adjoint(residual)
    _save_outputs(cfg, "image", image)
    print(f"migrate: done, image shape={image.shape}")


def run_rwi(cfg: dict[str, Any]) -> None:
    grid = build_grid(cfg)
    geom = _build_geometry_from_segy_if_requested(cfg, build_geometry(cfg))
    velocity_init = _load_required_array(cfg, "velocity_init")
    dm = _load_required_array(cfg, "dm")
    observed = _load_trace_cube(cfg, "observed", geom)
    wavelet = _load_wavelet(cfg, geom.dt)
    x_aperture_m, angle_max_deg = _load_aperture(cfg)

    pcfg = cfg.get("rwi", {})
    params = RWIParams(
        iterations=int(pcfg.get("iterations", 15)),
        base_step=float(pcfg.get("base_step", 0.05)),
        grad_sigma=float(pcfg.get("grad_sigma", 1.5)),
        grad_clip_quantile=float(pcfg.get("grad_clip_quantile", 0.995)),
        grad_depth_power=float(pcfg.get("grad_depth_power", 0.5)),
        misfit=str(pcfg.get("misfit", "envelope")),
        min_velocity=float(pcfg.get("min_velocity", 1000.0)),
        max_velocity=float(pcfg.get("max_velocity", 6000.0)),
    )
    velocity_final, history = run_born_rwi(
        grid=grid,
        geometry=geom,
        observed=observed,
        velocity_init=velocity_init,
        dm=dm,
        wavelet=wavelet,
        params=params,
        x_aperture_m=x_aperture_m,
        angle_max_deg=angle_max_deg,
    )
    _save_outputs(cfg, "velocity_final", velocity_final)

    history_path = cfg.get("outputs", {}).get("history")
    if history_path:
        Path(history_path).write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"rwi: done, iterations={len(history)}, final velocity shape={velocity_final.shape}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "model":
        run_model(cfg)
    elif args.command == "migrate":
        run_migrate(cfg)
    elif args.command == "rwi":
        run_rwi(cfg)
    else:
        raise RuntimeError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()

