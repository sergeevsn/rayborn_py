from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def regularize_gradient(
    gradient: np.ndarray,
    sigma: float = 1.5,
    clip_quantile: float = 0.995,
    depth_power: float = 0.5,
) -> np.ndarray:
    g = gradient.astype(np.float64, copy=True)
    g = gaussian_filter(g, sigma=sigma)

    if 0.0 < clip_quantile < 1.0:
        limit = np.quantile(np.abs(g), clip_quantile)
        if limit > 0:
            g = np.clip(g, -limit, limit)

    depth_scale = np.linspace(1.0, 0.2, g.shape[1], dtype=np.float64) ** depth_power
    g *= depth_scale[None, :]
    return g

