from __future__ import annotations

import numpy as np

from core.born_adjoint import RayBornAdjoint
from core.born_forward import RayBornForward
from core.model import AcquisitionGeometry, Grid2D
from core.wavelet import ricker


def test_forward_adjoint_dot_product_consistency() -> None:
    rng = np.random.default_rng(42)
    grid = Grid2D(nx=32, nz=16, dx=10.0, dz=10.0)
    geometry = AcquisitionGeometry(
        sources_xz=np.array([[0.0, 0.0], [80.0, 0.0]], dtype=np.float64),
        receivers_xz=np.array([[0.0, 0.0], [40.0, 0.0], [80.0, 0.0]], dtype=np.float64),
        dt=0.004,
        nt=300,
    )
    geometry.validate()

    velocity = 2000.0 + 0.8 * np.arange(grid.nz)[None, :].repeat(grid.nx, axis=0)
    wavelet = ricker(f0=10.0, dt=geometry.dt, length=0.128)

    model = rng.normal(0.0, 1.0, size=(grid.nx, grid.nz))
    data = rng.normal(0.0, 1.0, size=(geometry.nsrc, geometry.nrec, geometry.nt))

    fwd = RayBornForward(grid, geometry, velocity, wavelet)
    adj = RayBornAdjoint(grid, geometry, velocity, wavelet)

    lhs = float(np.vdot(fwd.forward(model), data))
    rhs = float(np.vdot(model, adj.adjoint(data)))

    denom = max(abs(lhs), abs(rhs), 1.0)
    rel_error = abs(lhs - rhs) / denom
    assert rel_error < 1e-6, f"Adjoint test failed: lhs={lhs}, rhs={rhs}, rel_error={rel_error}"

