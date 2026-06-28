from __future__ import annotations

import numpy as np

from core.born_adjoint import RayBornAdjoint
from core.born_forward import RayBornForward
from core.model import AcquisitionGeometry, Grid2D
from core.wavelet import ricker


def _setup():
    grid = Grid2D(nx=40, nz=20, dx=10.0, dz=10.0)
    geom = AcquisitionGeometry(
        sources_xz=np.array([[0.0, 0.0], [200.0, 0.0]], dtype=np.float64),
        receivers_xz=np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]], dtype=np.float64),
        dt=0.004,
        nt=300,
    )
    geom.validate()
    velocity = 2000.0 + 0.5 * np.arange(grid.nz)[None, :].repeat(grid.nx, axis=0)
    dm = np.zeros((grid.nx, grid.nz), dtype=np.float64)
    dm[:, 10] = 0.1
    wavelet = ricker(f0=10.0, dt=geom.dt, length=0.128)
    return grid, geom, velocity, dm, wavelet


def test_forward_aperture_reduces_total_energy() -> None:
    grid, geom, velocity, dm, wavelet = _setup()
    full = RayBornForward(grid, geom, velocity, wavelet).forward(dm)
    limited = RayBornForward(
        grid, geom, velocity, wavelet, x_aperture_m=30.0, angle_max_deg=20.0
    ).forward(dm)
    assert float(np.sum(np.abs(limited))) < float(np.sum(np.abs(full)))


def test_adjoint_aperture_reduces_total_energy() -> None:
    grid, geom, velocity, dm, wavelet = _setup()
    data = RayBornForward(grid, geom, velocity, wavelet).forward(dm)
    full = RayBornAdjoint(grid, geom, velocity, wavelet).adjoint(data)
    limited = RayBornAdjoint(
        grid, geom, velocity, wavelet, x_aperture_m=30.0, angle_max_deg=20.0
    ).adjoint(data)
    assert float(np.sum(np.abs(limited))) < float(np.sum(np.abs(full)))

