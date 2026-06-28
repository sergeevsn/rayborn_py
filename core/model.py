from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class Grid2D:
    nx: int
    nz: int
    dx: float
    dz: float
    origin_x: float = 0.0
    origin_z: float = 0.0

    def x_axis(self) -> np.ndarray:
        return self.origin_x + np.arange(self.nx, dtype=np.float64) * self.dx

    def z_axis(self) -> np.ndarray:
        return self.origin_z + np.arange(self.nz, dtype=np.float64) * self.dz

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        x, z = np.meshgrid(self.x_axis(), self.z_axis(), indexing="ij")
        return x, z


@dataclass(slots=True)
class AcquisitionGeometry:
    sources_xz: np.ndarray
    receivers_xz: np.ndarray
    dt: float
    nt: int

    @property
    def nsrc(self) -> int:
        return int(self.sources_xz.shape[0])

    @property
    def nrec(self) -> int:
        return int(self.receivers_xz.shape[0])

    @property
    def time_axis(self) -> np.ndarray:
        return np.arange(self.nt, dtype=np.float64) * self.dt

    def validate(self) -> None:
        if self.sources_xz.ndim != 2 or self.sources_xz.shape[1] != 2:
            raise ValueError("sources_xz must have shape (nsrc, 2)")
        if self.receivers_xz.ndim != 2 or self.receivers_xz.shape[1] != 2:
            raise ValueError("receivers_xz must have shape (nrec, 2)")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.nt <= 1:
            raise ValueError("nt must be > 1")


@dataclass(slots=True)
class Wavelet:
    samples: np.ndarray
    dt: float

    def normalize(self) -> "Wavelet":
        peak = np.max(np.abs(self.samples))
        if peak == 0:
            return self
        return Wavelet(samples=self.samples / peak, dt=self.dt)


def ensure_2d(array: np.ndarray, name: str) -> np.ndarray:
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    return array.astype(np.float64, copy=False)


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to load YAML config files") from exc
        payload = yaml.safe_load(text)
    elif config_path.suffix.lower() == ".json":
        import json

        payload = json.loads(text)
    else:
        raise ValueError("Config file must be .yaml/.yml or .json")
    if not isinstance(payload, dict):
        raise ValueError("Top-level config must be a mapping/object")
    return payload


def build_grid(config: dict[str, Any]) -> Grid2D:
    block = config.get("grid", {})
    return Grid2D(
        nx=int(block["nx"]),
        nz=int(block["nz"]),
        dx=float(block["dx"]),
        dz=float(block["dz"]),
        origin_x=float(block.get("origin_x", 0.0)),
        origin_z=float(block.get("origin_z", 0.0)),
    )


def build_geometry(config: dict[str, Any]) -> AcquisitionGeometry:
    geom = config.get("geometry", {})
    geometry = AcquisitionGeometry(
        sources_xz=np.asarray(geom["sources_xz"], dtype=np.float64),
        receivers_xz=np.asarray(geom["receivers_xz"], dtype=np.float64),
        dt=float(geom["dt"]),
        nt=int(geom["nt"]),
    )
    geometry.validate()
    return geometry

