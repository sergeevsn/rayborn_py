from __future__ import annotations

import numpy as np

from core.model import Grid2D


def _distance(x0: float, z0: float, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sqrt((x - x0) ** 2 + (z - z0) ** 2)


def traveltime_map_straight_ray(
    source_xz: np.ndarray,
    grid: Grid2D,
    velocity: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    x, z = grid.mesh()
    dist = _distance(float(source_xz[0]), float(source_xz[1]), x, z)
    return dist / np.maximum(velocity, eps)


def receiver_traveltimes_straight_ray(
    receivers_xz: np.ndarray,
    grid: Grid2D,
    velocity: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    x, z = grid.mesh()
    out = np.empty((receivers_xz.shape[0], grid.nx, grid.nz), dtype=np.float64)
    for idx, rec in enumerate(receivers_xz):
        dist = _distance(float(rec[0]), float(rec[1]), x, z)
        out[idx] = dist / np.maximum(velocity, eps)
    return out


def geometric_spreading(
    point_xz: np.ndarray,
    grid: Grid2D,
    power: float = 0.5,
    eps: float = 1e-3,
) -> np.ndarray:
    x, z = grid.mesh()
    dist = _distance(float(point_xz[0]), float(point_xz[1]), x, z)
    return 1.0 / np.maximum(dist, eps) ** power

