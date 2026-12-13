from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

GRAVITY_MPS2: float = 9.80665


def default_float_dtype() -> np.dtype[np.float32] | np.dtype[np.float64]:
    if jax.config.jax_enable_x64:
        return np.dtype(np.float64)
    return np.dtype(np.float32)


@dataclass(frozen=True)
class SurrogateParams:
    mass_kg: float = 2.0
    inertia_diag_frd: tuple[float, float, float] = (0.025, 0.025, 0.045)
    max_thrust_n: float = 40.0
    hover_thrust_norm: float = 0.4903325
    motor_tau_s: float = 0.025
    rate_tau_s: float = 0.025
    linear_drag_coeff: float = 0.1
    quad_drag_coeff: float = 0.02
    lift_coeff: float = 0.01
    angular_damping_nms_rad: float = 0.005
    half_fov_rad: float = 0.55
    fov_sharpness: float = 12.0
    obstacle_barrier_weight: float = 25.0
    obstacle_margin_m: float = 4.0


def normalize_canonical_quat(q: jnp.ndarray) -> jnp.ndarray:
    """Normalizes quaternion [w, x, y, z] and enforces canonical sign w >= 0."""
    norm = jnp.linalg.norm(q) + 1e-12
    q_unit = q / norm
    sign = jnp.where(q_unit[0] < 0.0, -1.0, 1.0)
    canonical: jnp.ndarray = q_unit * sign
    return canonical


def quat_to_rot_ned_to_frd(q: jnp.ndarray) -> jnp.ndarray:
    """Converts unit quaternion [w, x, y, z] to 3x3 rotation matrix mapping NED -> FRD."""
    dtype = default_float_dtype()
    w, x, y, z = q[0], q[1], q[2], q[3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y + w * z)
    r02 = 2.0 * (x * z - w * y)

    r10 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z + w * x)

    r20 = 2.0 * (x * z + w * y)
    r21 = 2.0 * (y * z - w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    return jnp.array(
        [
            [r00, r01, r02],
            [r10, r11, r12],
            [r20, r21, r22],
        ],
        dtype=dtype,
    )


def quat_deriv(q: jnp.ndarray, omega_frd: jnp.ndarray) -> jnp.ndarray:
    """dq/dt = 0.5 * q * [0, omega_frd]."""
    dtype = default_float_dtype()
    w, x, y, z = q[0], q[1], q[2], q[3]
    p, r_rate, r_yaw = omega_frd[0], omega_frd[1], omega_frd[2]
    dw = -0.5 * (x * p + y * r_rate + z * r_yaw)
    dx = 0.5 * (w * p + y * r_yaw - z * r_rate)
    dy = 0.5 * (w * r_rate - x * r_yaw + z * p)
    dz = 0.5 * (w * r_yaw + x * r_rate - y * p)
    return jnp.array([dw, dx, dy, dz], dtype=dtype)


def surrogate_dynamics_deriv(
    state: jnp.ndarray,
    action_cont: jnp.ndarray,
    wind_ned: jnp.ndarray,
    params: SurrogateParams,
) -> jnp.ndarray:
    """Computes state derivative for state = [pos(3), vel(3), q(4), omega(3), thrust(1)].

    action_cont = [target_thrust_norm, roll_rate_cmd, pitch_rate_cmd, yaw_rate_cmd].
    """
    dtype = default_float_dtype()
    vel = state[3:6]
    q = normalize_canonical_quat(state[6:10])
    omega = state[10:13]
    thrust = jnp.clip(state[13], 0.0, 1.0)

    target_thrust = jnp.clip(action_cont[0], 0.0, 1.0)
    cmd_omega = action_cont[1:4]

    r_ned_to_frd = quat_to_rot_ned_to_frd(q)
    r_frd_to_ned = r_ned_to_frd.T

    v_rel_ned = wind_ned - vel
    speed = jnp.linalg.norm(v_rel_ned) + 1e-9
    drag_ned = -(params.linear_drag_coeff + params.quad_drag_coeff * speed) * v_rel_ned

    body_up_frd = jnp.array([0.0, 0.0, -1.0], dtype=dtype)
    body_up_ned = r_frd_to_ned @ body_up_frd
    rel_frd = r_ned_to_frd @ v_rel_ned
    horiz_speed = jnp.sqrt(rel_frd[0] ** 2 + rel_frd[1] ** 2) + 1e-6
    aoa = jnp.clip(-rel_frd[2] / horiz_speed, -1.0, 1.0)
    lift_mag = params.lift_coeff * (speed**2) * (1.0 + 0.5 * aoa)
    lift_ned = lift_mag * body_up_ned

    thrust_frd = jnp.array([0.0, 0.0, -thrust * params.max_thrust_n], dtype=dtype)
    thrust_ned = r_frd_to_ned @ thrust_frd

    gravity_ned = jnp.array([0.0, 0.0, params.mass_kg * GRAVITY_MPS2], dtype=dtype)
    total_force_ned = thrust_ned + drag_ned + lift_ned + gravity_ned
    d_vel = total_force_ned / params.mass_kg

    inertia = jnp.array(params.inertia_diag_frd, dtype=dtype)
    i_omega = inertia * omega
    gyro_cross = jnp.cross(omega, i_omega)
    rate_torque = inertia * ((cmd_omega - omega) / params.rate_tau_s)
    damp_torque = -params.angular_damping_nms_rad * omega
    d_omega = (rate_torque + damp_torque - gyro_cross) / inertia

    d_thrust = (target_thrust - thrust) / params.motor_tau_s
    d_q = quat_deriv(q, omega)

    return jnp.concatenate([vel, d_vel, d_q, d_omega, jnp.array([d_thrust], dtype=dtype)], axis=0)


def step_surrogate_rk4(
    state: jnp.ndarray,
    action_cont: jnp.ndarray,
    wind_ned: jnp.ndarray,
    dt_s: float,
    params: SurrogateParams,
) -> jnp.ndarray:
    """Single RK4 step in JAX with canonical quaternion normalization."""
    k1 = surrogate_dynamics_deriv(state, action_cont, wind_ned, params)
    k2 = surrogate_dynamics_deriv(state + 0.5 * dt_s * k1, action_cont, wind_ned, params)
    k3 = surrogate_dynamics_deriv(state + 0.5 * dt_s * k2, action_cont, wind_ned, params)
    k4 = surrogate_dynamics_deriv(state + dt_s * k3, action_cont, wind_ned, params)

    next_state = state + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    next_q = normalize_canonical_quat(next_state[6:10])
    next_thrust = jnp.clip(next_state[13], 0.0, 1.0)
    return next_state.at[6:10].set(next_q).at[13].set(next_thrust)


def fov_visibility_score(
    agent_pos_ned: jnp.ndarray,
    agent_q: jnp.ndarray,
    target_pos_ned: jnp.ndarray,
    params: SurrogateParams,
) -> jnp.ndarray:
    """Smooth differentiability-friendly FoV score in (0, 1] where 1 means centered in FoV."""
    r_ned_to_frd = quat_to_rot_ned_to_frd(normalize_canonical_quat(agent_q))
    rel_frd = r_ned_to_frd @ (target_pos_ned - agent_pos_ned)
    radial_err = jnp.sqrt(rel_frd[1] ** 2 + rel_frd[2] ** 2) + 1e-6
    angle = jnp.arctan2(radial_err, rel_frd[0])
    margin = params.half_fov_rad - angle
    return jax.nn.sigmoid(params.fov_sharpness * margin)


def compute_step_cost(
    next_state: jnp.ndarray,
    act: jnp.ndarray,
    tgt_pos: jnp.ndarray,
    tgt_vel: jnp.ndarray,
    obstacle_centers_ned: jnp.ndarray,
    obstacle_radii_m: jnp.ndarray,
    params: SurrogateParams,
) -> jnp.ndarray:
    """Single-step differentiable tracking + active-FoV + obstacle + energy cost."""
    dtype = default_float_dtype()
    pos_err = next_state[0:3] - tgt_pos
    vel_err = next_state[3:6] - tgt_vel

    vis = fov_visibility_score(next_state[0:3], next_state[6:10], tgt_pos, params)
    fov_loss = (1.0 - vis) ** 2

    if obstacle_centers_ned.shape[0] > 0:
        diffs = next_state[0:3][None, :] - obstacle_centers_ned
        dists = jnp.linalg.norm(diffs, axis=-1) + 1e-6
        clearances = dists - (obstacle_radii_m + params.obstacle_margin_m)
        barrier = jnp.sum(jax.nn.softplus(-clearances * 3.0) ** 2)
    else:
        barrier = jnp.array(0.0, dtype=dtype)

    effort = jnp.sum((act[1:4] * 0.2) ** 2) + (act[0] - params.hover_thrust_norm) ** 2
    return (
        jnp.sum(pos_err**2)
        + 0.25 * jnp.sum(vel_err**2)
        + 10.0 * fov_loss
        + params.obstacle_barrier_weight * barrier
        + 0.05 * effort
    )


def rollout_tracking_loss(
    initial_state: jnp.ndarray,
    actions_seq: jnp.ndarray,
    target_pos_seq: jnp.ndarray,
    target_vel_seq: jnp.ndarray,
    wind_ned: jnp.ndarray,
    obstacle_centers_ned: jnp.ndarray,
    obstacle_radii_m: jnp.ndarray,
    dt_s: float,
    params: SurrogateParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Differentiable rollout over horizon T returning (mean_loss, states_trajectory)."""
    dtype = default_float_dtype()

    def scan_fn(
        carry: tuple[jnp.ndarray, jnp.ndarray],
        step_inputs: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
        state, acc_loss = carry
        act, tgt_pos, tgt_vel = step_inputs
        next_state = step_surrogate_rk4(state, act, wind_ned, dt_s, params)
        step_loss = compute_step_cost(
            next_state, act, tgt_pos, tgt_vel, obstacle_centers_ned, obstacle_radii_m, params
        )
        return (next_state, acc_loss + step_loss), next_state

    (_, total_loss), traj = jax.lax.scan(
        scan_fn,
        (initial_state, jnp.array(0.0, dtype=dtype)),
        (actions_seq, target_pos_seq, target_vel_seq),
    )
    horizon_f = jnp.maximum(jnp.array(actions_seq.shape[0], dtype=dtype), 1.0)
    return total_loss / horizon_f, traj


rollout_loss_and_grad = jax.value_and_grad(rollout_tracking_loss, argnums=1, has_aux=True)
