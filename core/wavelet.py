from __future__ import annotations

import numpy as np


def ricker(f0: float, dt: float, length: float) -> np.ndarray:
    if f0 <= 0 or dt <= 0 or length <= 0:
        raise ValueError("f0, dt and length must be positive")
    t_max = length / 2.0
    t = np.arange(-t_max, t_max + dt, dt, dtype=np.float64)
    a = (np.pi * f0 * t) ** 2
    w = (1.0 - 2.0 * a) * np.exp(-a)
    peak = np.max(np.abs(w))
    if peak > 0:
        w /= peak
    return w

