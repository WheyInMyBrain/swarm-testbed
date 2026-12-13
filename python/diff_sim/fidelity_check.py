from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from python.diff_sim.surrogate_6dof import (
    SurrogateParams,
    default_float_dtype,
    rollout_tracking_loss,
)


@dataclass(frozen=True)
class FidelityReport:
    horizon_s: float
    max_pos_error_m: float
    max_vel_error_mps: float
    mean_tracking_loss: float
    passed: bool


def evaluate_surrogate_fidelity(
    initial_state_np: np.ndarray,
    actions_seq_np: np.ndarray,
    reference_states_np: np.ndarray,
    target_pos_seq_np: np.ndarray,
    target_vel_seq_np: np.ndarray,
    wind_ned_np: np.ndarray,
    dt_s: float,
    params: SurrogateParams,
    max_pos_tol_m: float = 0.5,
    max_vel_tol_mps: float = 0.75,
) -> FidelityReport:
    """Compares surrogate rollout against a reference trajectory over 0.5-1.0s."""
    dtype = default_float_dtype()
    horizon_s = actions_seq_np.shape[0] * dt_s
    empty_obs = jnp.zeros((0, 3), dtype=dtype)
    empty_rad = jnp.zeros((0,), dtype=dtype)

    loss, traj = rollout_tracking_loss(
        jnp.asarray(initial_state_np, dtype=dtype),
        jnp.asarray(actions_seq_np, dtype=dtype),
        jnp.asarray(target_pos_seq_np, dtype=dtype),
        jnp.asarray(target_vel_seq_np, dtype=dtype),
        jnp.asarray(wind_ned_np, dtype=dtype),
        empty_obs,
        empty_rad,
        dt_s,
        params,
    )
    traj_np = np.asarray(traj)
    pos_err = np.linalg.norm(traj_np[:, 0:3] - reference_states_np[:, 0:3], axis=-1)
    vel_err = np.linalg.norm(traj_np[:, 3:6] - reference_states_np[:, 3:6], axis=-1)

    max_pos = float(np.max(pos_err))
    max_vel = float(np.max(vel_err))
    passed = (max_pos <= max_pos_tol_m) and (max_vel <= max_vel_tol_mps)

    return FidelityReport(
        horizon_s=horizon_s,
        max_pos_error_m=max_pos,
        max_vel_error_mps=max_vel,
        mean_tracking_loss=float(loss),
        passed=passed,
    )
