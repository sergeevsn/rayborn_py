from __future__ import annotations

import numpy as np


def l2_misfit(observed: np.ndarray, predicted: np.ndarray) -> tuple[float, np.ndarray]:
    if observed.shape != predicted.shape:
        raise ValueError("observed and predicted shapes must match")
    residual = predicted - observed
    value = 0.5 * float(np.sum(residual**2))
    return value, residual


def envelope_misfit(observed: np.ndarray, predicted: np.ndarray) -> tuple[float, np.ndarray]:
    if observed.shape != predicted.shape:
        raise ValueError("observed and predicted shapes must match")
    obs_env = np.abs(observed)
    pred_env = np.abs(predicted)
    residual = pred_env - obs_env
    value = 0.5 * float(np.sum(residual**2))
    signed_residual = np.sign(predicted) * residual
    return value, signed_residual

