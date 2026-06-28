from __future__ import annotations

import numpy as np

from core.model import AcquisitionGeometry, Grid2D, ensure_2d
from core.raytrace import (
    geometric_spreading,
    receiver_traveltimes_straight_ray,
    traveltime_map_straight_ray,
)


class RayBornAdjoint:
    def __init__(
        self,
        grid: Grid2D,
        geometry: AcquisitionGeometry,
        velocity: np.ndarray,
        wavelet: np.ndarray,
        x_aperture_m: float | None = None,
        angle_max_deg: float | None = None,
    ) -> None:
        self.grid = grid
        self.geometry = geometry
        self.velocity = ensure_2d(velocity, "velocity")
        self.wavelet = np.asarray(wavelet, dtype=np.float64)
        self.x_aperture_m = x_aperture_m
        self.angle_max_deg = angle_max_deg
        self._x, self._z = self.grid.mesh()
        if self.velocity.shape != (grid.nx, grid.nz):
            raise ValueError("velocity shape must be (nx, nz)")
        if self.wavelet.ndim != 1 or self.wavelet.size < 2:
            raise ValueError("wavelet must be 1D with at least two samples")
        if self.x_aperture_m is not None and self.x_aperture_m <= 0:
            raise ValueError("x_aperture_m must be positive when provided")
        if self.angle_max_deg is not None and not (0 < self.angle_max_deg <= 89.9):
            raise ValueError("angle_max_deg must be in (0, 89.9]")

    def adjoint(self, residual: np.ndarray) -> np.ndarray:
        if residual.shape != (self.geometry.nsrc, self.geometry.nrec, self.geometry.nt):
            raise ValueError("residual shape must be (nsrc, nrec, nt)")
        resid_filtered = self._correlate_wavelet(residual)
        image = np.zeros((self.grid.nx, self.grid.nz), dtype=np.float64)
        cell_area = self.grid.dx * self.grid.dz

        for isrc, src in enumerate(self.geometry.sources_xz):
            tau_s = traveltime_map_straight_ray(src, self.grid, self.velocity)
            gs = geometric_spreading(src, self.grid)
            tau_r = receiver_traveltimes_straight_ray(
                self.geometry.receivers_xz, self.grid, self.velocity
            )

            for irec in range(self.geometry.nrec):
                total_tau = tau_s + tau_r[irec]
                gr = geometric_spreading(self.geometry.receivers_xz[irec], self.grid)
                aperture_mask = self._aperture_mask(src, self.geometry.receivers_xz[irec])
                weight = gs * gr * cell_area * aperture_mask
                t_idx = np.rint(total_tau / self.geometry.dt).astype(np.int64)
                valid = (t_idx >= 0) & (t_idx < self.geometry.nt)
                back = np.zeros_like(image)
                back[valid] = resid_filtered[isrc, irec, t_idx[valid]]
                image += back * weight

        return image

    def _correlate_wavelet(self, residual: np.ndarray) -> np.ndarray:
        out = np.zeros_like(residual)
        wavelet_rev = self.wavelet[::-1]
        for isrc in range(residual.shape[0]):
            for irec in range(residual.shape[1]):
                out[isrc, irec] = np.convolve(
                    residual[isrc, irec], wavelet_rev, mode="same"
                )
        return out

    def _aperture_mask(self, src: np.ndarray, rec: np.ndarray) -> np.ndarray:
        mask = np.ones((self.grid.nx, self.grid.nz), dtype=np.float64)
        if self.x_aperture_m is not None:
            x_mid = 0.5 * (float(src[0]) + float(rec[0]))
            mask *= (np.abs(self._x - x_mid) <= self.x_aperture_m).astype(np.float64)

        if self.angle_max_deg is not None:
            theta_max = np.deg2rad(self.angle_max_deg)
            eps = 1e-3
            dxs = np.abs(self._x - float(src[0]))
            dzs = np.abs(self._z - float(src[1]))
            dxr = np.abs(self._x - float(rec[0]))
            dzr = np.abs(self._z - float(rec[1]))
            theta_s = np.arctan2(dxs, np.maximum(dzs, eps))
            theta_r = np.arctan2(dxr, np.maximum(dzr, eps))
            ang_mask = (theta_s <= theta_max) & (theta_r <= theta_max)
            mask *= ang_mask.astype(np.float64)
        return mask

