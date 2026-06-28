from __future__ import annotations

import numpy as np


def steepest_descent_step(model: np.ndarray, gradient: np.ndarray, step: float) -> np.ndarray:
    return model - step * gradient


def normalize_step_by_gradient(gradient: np.ndarray, base_step: float, eps: float = 1e-10) -> float:
    scale = float(np.max(np.abs(gradient)))
    return base_step / max(scale, eps)

