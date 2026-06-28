from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.born_adjoint import RayBornAdjoint
from core.born_forward import RayBornForward
from core.gradient import regularize_gradient
from core.misfit import envelope_misfit, l2_misfit
from core.model import AcquisitionGeometry, Grid2D, ensure_2d
from core.optimizer import normalize_step_by_gradient, steepest_descent_step


@dataclass(slots=True)
class RWIParams:
    iterations: int = 15
    base_step: float = 0.05
    grad_sigma: float = 1.5
    grad_clip_quantile: float = 0.995
    grad_depth_power: float = 0.5
    misfit: str = "envelope"
    min_velocity: float = 1000.0
    max_velocity: float = 6000.0
    max_backtracks: int = 6
    backtrack_factor: float = 0.5
    acceptance_rel_tol: float = 1e-8
    probe_direction: bool = True


def run_born_rwi(
    grid: Grid2D,
    geometry: AcquisitionGeometry,
    observed: np.ndarray,
    velocity_init: np.ndarray,
    dm: np.ndarray,
    wavelet: np.ndarray,
    params: RWIParams,
    x_aperture_m: float | None = None,
    angle_max_deg: float | None = None,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    velocity = ensure_2d(velocity_init, "velocity_init").copy()
    dm = ensure_2d(dm, "dm")
    observed = np.asarray(observed, dtype=np.float64)
    if observed.shape != (geometry.nsrc, geometry.nrec, geometry.nt):
        raise ValueError("observed shape must be (nsrc, nrec, nt)")

    history: list[dict[str, float]] = []
    for it in range(params.iterations):
        forward_current = RayBornForward(
            grid,
            geometry,
            velocity,
            wavelet,
            x_aperture_m=x_aperture_m,
            angle_max_deg=angle_max_deg,
        )
        predicted = forward_current.forward(dm)

        if params.misfit == "l2":
            misfit_value, residual = l2_misfit(observed, predicted)
        else:
            misfit_value, residual = envelope_misfit(observed, predicted)

        adjoint = RayBornAdjoint(
            grid,
            geometry,
            velocity,
            wavelet,
            x_aperture_m=x_aperture_m,
            angle_max_deg=angle_max_deg,
        )
        gradient = adjoint.adjoint(residual)
        gradient = regularize_gradient(
            gradient,
            sigma=params.grad_sigma,
            clip_quantile=params.grad_clip_quantile,
            depth_power=params.grad_depth_power,
        )

        step = normalize_step_by_gradient(gradient, params.base_step)
        direction = gradient

        if params.probe_direction:
            plus = np.clip(
                steepest_descent_step(velocity, -gradient, step),
                params.min_velocity,
                params.max_velocity,
            )
            minus = np.clip(
                steepest_descent_step(velocity, gradient, step),
                params.min_velocity,
                params.max_velocity,
            )
            pred_plus = RayBornForward(
                grid,
                geometry,
                plus,
                wavelet,
                x_aperture_m=x_aperture_m,
                angle_max_deg=angle_max_deg,
            ).forward(dm)
            pred_minus = RayBornForward(
                grid,
                geometry,
                minus,
                wavelet,
                x_aperture_m=x_aperture_m,
                angle_max_deg=angle_max_deg,
            ).forward(dm)
            if params.misfit == "l2":
                mis_plus, _ = l2_misfit(observed, pred_plus)
                mis_minus, _ = l2_misfit(observed, pred_minus)
            else:
                mis_plus, _ = envelope_misfit(observed, pred_plus)
                mis_minus, _ = envelope_misfit(observed, pred_minus)
            direction = gradient if mis_minus <= mis_plus else -gradient
        accepted = False
        best_misfit = float(misfit_value)
        new_velocity = velocity.copy()
        local_step = float(step)

        for _ in range(max(0, int(params.max_backtracks)) + 1):
            candidate = steepest_descent_step(velocity, direction, local_step)
            candidate = np.clip(candidate, params.min_velocity, params.max_velocity)
            forward_trial = RayBornForward(
                grid,
                geometry,
                candidate,
                wavelet,
                x_aperture_m=x_aperture_m,
                angle_max_deg=angle_max_deg,
            )
            predicted_trial = forward_trial.forward(dm)
            if params.misfit == "l2":
                trial_misfit, _ = l2_misfit(observed, predicted_trial)
            else:
                trial_misfit, _ = envelope_misfit(observed, predicted_trial)

            if trial_misfit <= misfit_value * (1.0 + params.acceptance_rel_tol):
                accepted = True
                best_misfit = float(trial_misfit)
                new_velocity = candidate
                break
            local_step *= params.backtrack_factor

        velocity = new_velocity

        history.append(
            {
                "iteration": float(it + 1),
                "misfit": float(best_misfit),
                "step": float(local_step),
                "grad_norm_l2": float(np.linalg.norm(gradient)),
                "accepted": float(1.0 if accepted else 0.0),
            }
        )

    return velocity, history

