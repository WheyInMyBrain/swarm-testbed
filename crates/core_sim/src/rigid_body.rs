use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};

pub const GRAVITY_MPS2: f64 = 9.80665;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum DynamicsError {
    #[error("non-finite floating-point value encountered in {stage}")]
    NonFinite { stage: &'static str },
    #[error("invalid physical parameter '{param}': must be finite and positive")]
    InvalidParameter { param: &'static str },
    #[error("quaternion norm became degenerate during integration")]
    DegenerateQuaternion,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InertiaTensorFrd {
    pub i_xx_kg_m2: f64,
    pub i_yy_kg_m2: f64,
    pub i_zz_kg_m2: f64,
}

impl InertiaTensorFrd {
    pub fn validate(&self) -> Result<(), DynamicsError> {
        if !self.i_xx_kg_m2.is_finite()
            || self.i_xx_kg_m2 <= 0.0
            || !self.i_yy_kg_m2.is_finite()
            || self.i_yy_kg_m2 <= 0.0
            || !self.i_zz_kg_m2.is_finite()
            || self.i_zz_kg_m2 <= 0.0
        {
            return Err(DynamicsError::InvalidParameter {
                param: "inertia_tensor_frd",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AeroAndMotorParams {
    pub mass_kg: f64,
    pub inertia: InertiaTensorFrd,
    /// Maximum hover/sea-level collective thrust in Newtons.
    pub max_thrust_n: f64,
    /// First-order motor/actuator lag time constant in seconds.
    pub motor_tau_s: f64,
    /// Maximum rate of change of normalized thrust per second [1/s].
    pub max_thrust_slew_per_s: f64,
    /// First-order angular-rate tracking time constant in seconds.
    pub rate_tau_s: f64,
    /// Linear aerodynamic drag coefficient [N * s / m].
    pub linear_drag_coeff: f64,
    /// Quadratic aerodynamic drag coefficient [N * s^2 / m^2].
    pub quad_drag_coeff: f64,
    /// Angle-of-attack / speed-coupled lift augmentation factor [N * s^2 / m^2].
    pub lift_coeff: f64,
    /// Rotational damping torque coefficient [N * m * s / rad].
    pub angular_damping_nms_rad: f64,
}

impl AeroAndMotorParams {
    pub fn validate(&self) -> Result<(), DynamicsError> {
        if !self.mass_kg.is_finite() || self.mass_kg <= 0.0 {
            return Err(DynamicsError::InvalidParameter { param: "mass_kg" });
        }
        self.inertia.validate()?;
        if !self.max_thrust_n.is_finite() || self.max_thrust_n <= 0.0 {
            return Err(DynamicsError::InvalidParameter {
                param: "max_thrust_n",
            });
        }
        if !self.motor_tau_s.is_finite() || self.motor_tau_s <= 0.0 {
            return Err(DynamicsError::InvalidParameter {
                param: "motor_tau_s",
            });
        }
        if !self.max_thrust_slew_per_s.is_finite() || self.max_thrust_slew_per_s <= 0.0 {
            return Err(DynamicsError::InvalidParameter {
                param: "max_thrust_slew_per_s",
            });
        }
        if !self.rate_tau_s.is_finite() || self.rate_tau_s <= 0.0 {
            return Err(DynamicsError::InvalidParameter {
                param: "rate_tau_s",
            });
        }
        if !self.linear_drag_coeff.is_finite()
            || self.linear_drag_coeff < 0.0
            || !self.quad_drag_coeff.is_finite()
            || self.quad_drag_coeff < 0.0
            || !self.lift_coeff.is_finite()
            || self.lift_coeff < 0.0
            || !self.angular_damping_nms_rad.is_finite()
            || self.angular_damping_nms_rad < 0.0
        {
            return Err(DynamicsError::InvalidParameter {
                param: "aero_or_damping_coeffs",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RigidBodyState {
    pub pos_ned_m: WorldVec3,
    pub vel_ned_mps: WorldVec3,
    pub att_ned_to_frd: UnitQuatNedToFrd,
    pub omega_frd_rad_s: BodyVec3,
    /// Filtered normalized collective thrust state in [0.0, 1.0].
    pub thrust_norm: f64,
    /// Desired body angular rates held from latest command [rad/s].
    pub cmd_omega_frd_rad_s: BodyVec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ExternalEnvironmentLoads {
    /// Ambient + wake air velocity in NED [m/s].
    pub air_vel_ned_mps: WorldVec3,
    /// Additional external force in NED (e.g., wake lift deficit or gust impulse) [N].
    pub extra_force_ned_n: WorldVec3,
    /// Additional external torque in FRD (e.g., wake turbulence roll/pitch moment) [N*m].
    pub extra_torque_frd_nm: BodyVec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RigidBodyCommand {
    /// Target normalized collective thrust before slew/voltage limits [0.0, 1.0].
    pub target_thrust_norm: f64,
    /// Target body angular rates in FRD [rad/s].
    pub target_omega_frd_rad_s: BodyVec3,
    /// Optional voltage-sag thrust ceiling multiplier in (0.0, 1.0]. Defaults to 1.0 if None.
    pub thrust_ceiling_scale: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
struct StateDerivative {
    d_pos: WorldVec3,
    d_vel: WorldVec3,
    d_q: [f64; 4], // [w, x, y, z]
    d_omega: BodyVec3,
    d_thrust: f64,
}

#[derive(Debug, Clone, Copy)]
struct Rk4StageState {
    pos: WorldVec3,
    vel: WorldVec3,
    q_arr: [f64; 4],
    omega: BodyVec3,
    thrust_norm: f64,
}

fn check_vec3_finite(v: WorldVec3, stage: &'static str) -> Result<(), DynamicsError> {
    if !v.north_m.is_finite() || !v.east_m.is_finite() || !v.down_m.is_finite() {
        return Err(DynamicsError::NonFinite { stage });
    }
    Ok(())
}

fn check_body3_finite(v: BodyVec3, stage: &'static str) -> Result<(), DynamicsError> {
    if !v.forward_m.is_finite() || !v.right_m.is_finite() || !v.down_m.is_finite() {
        return Err(DynamicsError::NonFinite { stage });
    }
    Ok(())
}

/// Rotates a Body (FRD) vector into World (NED) coordinates using q_ned_to_frd.
pub fn rotate_body_to_world(q: UnitQuatNedToFrd, v: BodyVec3) -> WorldVec3 {
    // q_world_to_body rotates NED -> FRD; its conjugate rotates FRD -> NED.
    let q_conj = UnitQuatNedToFrd {
        w: q.w,
        x: -q.x,
        y: -q.y,
        z: -q.z,
    };
    let qv = UnitQuatNedToFrd {
        w: 0.0,
        x: v.forward_m,
        y: v.right_m,
        z: v.down_m,
    };
    let q_inv = UnitQuatNedToFrd {
        w: q_conj.w,
        x: -q_conj.x,
        y: -q_conj.y,
        z: -q_conj.z,
    };
    let r = q_conj.mul_quat(qv).mul_quat(q_inv);
    WorldVec3 {
        north_m: r.x,
        east_m: r.y,
        down_m: r.z,
    }
}

/// Quaternion kinematics: dq/dt = 0.5 * q * [0, omega_frd].
fn quat_deriv(q: [f64; 4], omega: BodyVec3) -> [f64; 4] {
    let [w, x, y, z] = q;
    let (p, r_rate, r_yaw) = (omega.forward_m, omega.right_m, omega.down_m);
    [
        0.5 * (-x * p - y * r_rate - z * r_yaw),
        0.5 * (w * p + y * r_yaw - z * r_rate),
        0.5 * (w * r_rate - x * r_yaw + z * p),
        0.5 * (w * r_yaw + x * r_rate - y * p),
    ]
}

fn eval_derivative(
    stage: Rk4StageState,
    effective_thrust_cmd: f64,
    cmd_omega: BodyVec3,
    env: ExternalEnvironmentLoads,
    params: &AeroAndMotorParams,
) -> Result<StateDerivative, DynamicsError> {
    check_vec3_finite(stage.pos, "rk4_pos")?;
    check_vec3_finite(stage.vel, "rk4_vel")?;
    check_body3_finite(stage.omega, "rk4_omega")?;
    if !stage.thrust_norm.is_finite() || !effective_thrust_cmd.is_finite() {
        return Err(DynamicsError::NonFinite {
            stage: "rk4_thrust",
        });
    }

    let q_unit = UnitQuatNedToFrd {
        w: stage.q_arr[0],
        x: stage.q_arr[1],
        y: stage.q_arr[2],
        z: stage.q_arr[3],
    }
    .normalized_canonical()
    .ok_or(DynamicsError::DegenerateQuaternion)?;

    // Relative airspeed in NED: v_rel = v_air - v_ground.
    let v_rel_ned = WorldVec3 {
        north_m: env.air_vel_ned_mps.north_m - stage.vel.north_m,
        east_m: env.air_vel_ned_mps.east_m - stage.vel.east_m,
        down_m: env.air_vel_ned_mps.down_m - stage.vel.down_m,
    };
    let speed_sq = v_rel_ned.north_m * v_rel_ned.north_m
        + v_rel_ned.east_m * v_rel_ned.east_m
        + v_rel_ned.down_m * v_rel_ned.down_m;
    let speed = speed_sq.sqrt();

    // Drag opposes relative velocity (v_ground - v_air = -v_rel).
    let drag_ned = WorldVec3 {
        north_m: -(params.linear_drag_coeff + params.quad_drag_coeff * speed) * v_rel_ned.north_m,
        east_m: -(params.linear_drag_coeff + params.quad_drag_coeff * speed) * v_rel_ned.east_m,
        down_m: -(params.linear_drag_coeff + params.quad_drag_coeff * speed) * v_rel_ned.down_m,
    };

    // Speed-dependent lift contribution along body up (-down in FRD) projected to NED.
    let body_up_frd = BodyVec3 {
        forward_m: 0.0,
        right_m: 0.0,
        down_m: -1.0,
    };
    let body_up_ned = rotate_body_to_world(q_unit, body_up_frd);
    let rel_frd = q_unit.rotate_world_to_body(v_rel_ned);
    // Angle-of-attack proxy: ratio of vertical inflow to horizontal airspeed.
    let horiz_speed =
        (rel_frd.forward_m * rel_frd.forward_m + rel_frd.right_m * rel_frd.right_m).sqrt();
    let aoa_factor = if horiz_speed > 1e-6 {
        (-rel_frd.down_m / horiz_speed).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let lift_mag_n = params.lift_coeff * speed_sq * (1.0 + 0.5 * aoa_factor);
    let lift_ned = WorldVec3 {
        north_m: body_up_ned.north_m * lift_mag_n,
        east_m: body_up_ned.east_m * lift_mag_n,
        down_m: body_up_ned.down_m * lift_mag_n,
    };

    // Collective rotor thrust acts along body -down (FRD).
    let clamped_thrust = stage.thrust_norm.clamp(0.0, 1.0);
    let thrust_frd = BodyVec3 {
        forward_m: 0.0,
        right_m: 0.0,
        down_m: -clamped_thrust * params.max_thrust_n,
    };
    let thrust_ned = rotate_body_to_world(q_unit, thrust_frd);

    // Gravity in NED is +g along down.
    let total_force_ned = WorldVec3 {
        north_m: thrust_ned.north_m
            + drag_ned.north_m
            + lift_ned.north_m
            + env.extra_force_ned_n.north_m,
        east_m: thrust_ned.east_m
            + drag_ned.east_m
            + lift_ned.east_m
            + env.extra_force_ned_n.east_m,
        down_m: params.mass_kg * GRAVITY_MPS2
            + thrust_ned.down_m
            + drag_ned.down_m
            + lift_ned.down_m
            + env.extra_force_ned_n.down_m,
    };

    let d_vel = WorldVec3 {
        north_m: total_force_ned.north_m / params.mass_kg,
        east_m: total_force_ned.east_m / params.mass_kg,
        down_m: total_force_ned.down_m / params.mass_kg,
    };

    // Euler's rotational equations in FRD: I * d_omega/dt + omega x (I * omega) = tau.
    let i_omega = BodyVec3 {
        forward_m: params.inertia.i_xx_kg_m2 * stage.omega.forward_m,
        right_m: params.inertia.i_yy_kg_m2 * stage.omega.right_m,
        down_m: params.inertia.i_zz_kg_m2 * stage.omega.down_m,
    };
    let gyro_cross_frd = BodyVec3 {
        forward_m: stage.omega.right_m * i_omega.down_m - stage.omega.down_m * i_omega.right_m,
        right_m: stage.omega.down_m * i_omega.forward_m - stage.omega.forward_m * i_omega.down_m,
        down_m: stage.omega.forward_m * i_omega.right_m - stage.omega.right_m * i_omega.forward_m,
    };
    let rate_tracking_torque_frd = BodyVec3 {
        forward_m: params.inertia.i_xx_kg_m2
            * ((cmd_omega.forward_m - stage.omega.forward_m) / params.rate_tau_s),
        right_m: params.inertia.i_yy_kg_m2
            * ((cmd_omega.right_m - stage.omega.right_m) / params.rate_tau_s),
        down_m: params.inertia.i_zz_kg_m2
            * ((cmd_omega.down_m - stage.omega.down_m) / params.rate_tau_s),
    };
    let damping_torque_frd = BodyVec3 {
        forward_m: -params.angular_damping_nms_rad * stage.omega.forward_m,
        right_m: -params.angular_damping_nms_rad * stage.omega.right_m,
        down_m: -params.angular_damping_nms_rad * stage.omega.down_m,
    };

    let net_torque_frd = BodyVec3 {
        forward_m: rate_tracking_torque_frd.forward_m + damping_torque_frd.forward_m
            - gyro_cross_frd.forward_m
            + env.extra_torque_frd_nm.forward_m,
        right_m: rate_tracking_torque_frd.right_m + damping_torque_frd.right_m
            - gyro_cross_frd.right_m
            + env.extra_torque_frd_nm.right_m,
        down_m: rate_tracking_torque_frd.down_m + damping_torque_frd.down_m - gyro_cross_frd.down_m
            + env.extra_torque_frd_nm.down_m,
    };

    let d_omega = BodyVec3 {
        forward_m: net_torque_frd.forward_m / params.inertia.i_xx_kg_m2,
        right_m: net_torque_frd.right_m / params.inertia.i_yy_kg_m2,
        down_m: net_torque_frd.down_m / params.inertia.i_zz_kg_m2,
    };

    let d_thrust = (effective_thrust_cmd - stage.thrust_norm) / params.motor_tau_s;
    let d_q = quat_deriv(stage.q_arr, stage.omega);

    check_vec3_finite(d_vel, "rk4_d_vel")?;
    check_body3_finite(d_omega, "rk4_d_omega")?;
    if !d_thrust.is_finite() || !d_q.iter().all(|x| x.is_finite()) {
        return Err(DynamicsError::NonFinite { stage: "rk4_deriv" });
    }

    Ok(StateDerivative {
        d_pos: stage.vel,
        d_vel,
        d_q,
        d_omega,
        d_thrust,
    })
}

/// Advances a 6-DoF rigid body by `dt_s` using 4th-order Runge-Kutta (RK4),
/// enforcing thrust slew limits, voltage-sag thrust ceiling, and canonical unit quaternion normalization.
pub fn step_rigid_body_rk4(
    state: RigidBodyState,
    cmd: RigidBodyCommand,
    env: ExternalEnvironmentLoads,
    params: &AeroAndMotorParams,
    dt_s: f64,
) -> Result<RigidBodyState, DynamicsError> {
    params.validate()?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(DynamicsError::InvalidParameter { param: "dt_s" });
    }
    if !cmd.target_thrust_norm.is_finite() {
        return Err(DynamicsError::NonFinite {
            stage: "cmd_target_thrust_norm",
        });
    }
    check_body3_finite(cmd.target_omega_frd_rad_s, "cmd_target_omega")?;

    let ceiling_scale = cmd.thrust_ceiling_scale.unwrap_or(1.0);
    if !ceiling_scale.is_finite() || ceiling_scale <= 0.0 {
        return Err(DynamicsError::InvalidParameter {
            param: "thrust_ceiling_scale",
        });
    }

    let capped_target = cmd
        .target_thrust_norm
        .clamp(0.0, 1.0)
        .min(ceiling_scale.clamp(0.0, 1.0));
    let max_step_delta = params.max_thrust_slew_per_s * dt_s;
    let effective_thrust_cmd = state.thrust_norm
        + (capped_target - state.thrust_norm).clamp(-max_step_delta, max_step_delta);

    let q0 = state
        .att_ned_to_frd
        .normalized_canonical()
        .ok_or(DynamicsError::DegenerateQuaternion)?;
    let q0_arr = [q0.w, q0.x, q0.y, q0.z];

    let k1 = eval_derivative(
        Rk4StageState {
            pos: state.pos_ned_m,
            vel: state.vel_ned_mps,
            q_arr: q0_arr,
            omega: state.omega_frd_rad_s,
            thrust_norm: state.thrust_norm,
        },
        effective_thrust_cmd,
        cmd.target_omega_frd_rad_s,
        env,
        params,
    )?;

    let half_dt = 0.5 * dt_s;
    let q2_arr = [
        q0_arr[0] + half_dt * k1.d_q[0],
        q0_arr[1] + half_dt * k1.d_q[1],
        q0_arr[2] + half_dt * k1.d_q[2],
        q0_arr[3] + half_dt * k1.d_q[3],
    ];
    let k2 = eval_derivative(
        Rk4StageState {
            pos: WorldVec3 {
                north_m: state.pos_ned_m.north_m + half_dt * k1.d_pos.north_m,
                east_m: state.pos_ned_m.east_m + half_dt * k1.d_pos.east_m,
                down_m: state.pos_ned_m.down_m + half_dt * k1.d_pos.down_m,
            },
            vel: WorldVec3 {
                north_m: state.vel_ned_mps.north_m + half_dt * k1.d_vel.north_m,
                east_m: state.vel_ned_mps.east_m + half_dt * k1.d_vel.east_m,
                down_m: state.vel_ned_mps.down_m + half_dt * k1.d_vel.down_m,
            },
            q_arr: q2_arr,
            omega: BodyVec3 {
                forward_m: state.omega_frd_rad_s.forward_m + half_dt * k1.d_omega.forward_m,
                right_m: state.omega_frd_rad_s.right_m + half_dt * k1.d_omega.right_m,
                down_m: state.omega_frd_rad_s.down_m + half_dt * k1.d_omega.down_m,
            },
            thrust_norm: (state.thrust_norm + half_dt * k1.d_thrust).clamp(0.0, 1.0),
        },
        effective_thrust_cmd,
        cmd.target_omega_frd_rad_s,
        env,
        params,
    )?;

    let q3_arr = [
        q0_arr[0] + half_dt * k2.d_q[0],
        q0_arr[1] + half_dt * k2.d_q[1],
        q0_arr[2] + half_dt * k2.d_q[2],
        q0_arr[3] + half_dt * k2.d_q[3],
    ];
    let k3 = eval_derivative(
        Rk4StageState {
            pos: WorldVec3 {
                north_m: state.pos_ned_m.north_m + half_dt * k2.d_pos.north_m,
                east_m: state.pos_ned_m.east_m + half_dt * k2.d_pos.east_m,
                down_m: state.pos_ned_m.down_m + half_dt * k2.d_pos.down_m,
            },
            vel: WorldVec3 {
                north_m: state.vel_ned_mps.north_m + half_dt * k2.d_vel.north_m,
                east_m: state.vel_ned_mps.east_m + half_dt * k2.d_vel.east_m,
                down_m: state.vel_ned_mps.down_m + half_dt * k2.d_vel.down_m,
            },
            q_arr: q3_arr,
            omega: BodyVec3 {
                forward_m: state.omega_frd_rad_s.forward_m + half_dt * k2.d_omega.forward_m,
                right_m: state.omega_frd_rad_s.right_m + half_dt * k2.d_omega.right_m,
                down_m: state.omega_frd_rad_s.down_m + half_dt * k2.d_omega.down_m,
            },
            thrust_norm: (state.thrust_norm + half_dt * k2.d_thrust).clamp(0.0, 1.0),
        },
        effective_thrust_cmd,
        cmd.target_omega_frd_rad_s,
        env,
        params,
    )?;

    let q4_arr = [
        q0_arr[0] + dt_s * k3.d_q[0],
        q0_arr[1] + dt_s * k3.d_q[1],
        q0_arr[2] + dt_s * k3.d_q[2],
        q0_arr[3] + dt_s * k3.d_q[3],
    ];
    let k4 = eval_derivative(
        Rk4StageState {
            pos: WorldVec3 {
                north_m: state.pos_ned_m.north_m + dt_s * k3.d_pos.north_m,
                east_m: state.pos_ned_m.east_m + dt_s * k3.d_pos.east_m,
                down_m: state.pos_ned_m.down_m + dt_s * k3.d_pos.down_m,
            },
            vel: WorldVec3 {
                north_m: state.vel_ned_mps.north_m + dt_s * k3.d_vel.north_m,
                east_m: state.vel_ned_mps.east_m + dt_s * k3.d_vel.east_m,
                down_m: state.vel_ned_mps.down_m + dt_s * k3.d_vel.down_m,
            },
            q_arr: q4_arr,
            omega: BodyVec3 {
                forward_m: state.omega_frd_rad_s.forward_m + dt_s * k3.d_omega.forward_m,
                right_m: state.omega_frd_rad_s.right_m + dt_s * k3.d_omega.right_m,
                down_m: state.omega_frd_rad_s.down_m + dt_s * k3.d_omega.down_m,
            },
            thrust_norm: (state.thrust_norm + dt_s * k3.d_thrust).clamp(0.0, 1.0),
        },
        effective_thrust_cmd,
        cmd.target_omega_frd_rad_s,
        env,
        params,
    )?;

    let w6 = dt_s / 6.0;
    let next_pos = WorldVec3 {
        north_m: state.pos_ned_m.north_m
            + w6 * (k1.d_pos.north_m
                + 2.0 * k2.d_pos.north_m
                + 2.0 * k3.d_pos.north_m
                + k4.d_pos.north_m),
        east_m: state.pos_ned_m.east_m
            + w6 * (k1.d_pos.east_m
                + 2.0 * k2.d_pos.east_m
                + 2.0 * k3.d_pos.east_m
                + k4.d_pos.east_m),
        down_m: state.pos_ned_m.down_m
            + w6 * (k1.d_pos.down_m
                + 2.0 * k2.d_pos.down_m
                + 2.0 * k3.d_pos.down_m
                + k4.d_pos.down_m),
    };

    let next_vel = WorldVec3 {
        north_m: state.vel_ned_mps.north_m
            + w6 * (k1.d_vel.north_m
                + 2.0 * k2.d_vel.north_m
                + 2.0 * k3.d_vel.north_m
                + k4.d_vel.north_m),
        east_m: state.vel_ned_mps.east_m
            + w6 * (k1.d_vel.east_m
                + 2.0 * k2.d_vel.east_m
                + 2.0 * k3.d_vel.east_m
                + k4.d_vel.east_m),
        down_m: state.vel_ned_mps.down_m
            + w6 * (k1.d_vel.down_m
                + 2.0 * k2.d_vel.down_m
                + 2.0 * k3.d_vel.down_m
                + k4.d_vel.down_m),
    };

    let next_omega = BodyVec3 {
        forward_m: state.omega_frd_rad_s.forward_m
            + w6 * (k1.d_omega.forward_m
                + 2.0 * k2.d_omega.forward_m
                + 2.0 * k3.d_omega.forward_m
                + k4.d_omega.forward_m),
        right_m: state.omega_frd_rad_s.right_m
            + w6 * (k1.d_omega.right_m
                + 2.0 * k2.d_omega.right_m
                + 2.0 * k3.d_omega.right_m
                + k4.d_omega.right_m),
        down_m: state.omega_frd_rad_s.down_m
            + w6 * (k1.d_omega.down_m
                + 2.0 * k2.d_omega.down_m
                + 2.0 * k3.d_omega.down_m
                + k4.d_omega.down_m),
    };

    let next_q_raw = UnitQuatNedToFrd {
        w: q0_arr[0] + w6 * (k1.d_q[0] + 2.0 * k2.d_q[0] + 2.0 * k3.d_q[0] + k4.d_q[0]),
        x: q0_arr[1] + w6 * (k1.d_q[1] + 2.0 * k2.d_q[1] + 2.0 * k3.d_q[1] + k4.d_q[1]),
        y: q0_arr[2] + w6 * (k1.d_q[2] + 2.0 * k2.d_q[2] + 2.0 * k3.d_q[2] + k4.d_q[2]),
        z: q0_arr[3] + w6 * (k1.d_q[3] + 2.0 * k2.d_q[3] + 2.0 * k3.d_q[3] + k4.d_q[3]),
    };
    let next_q = next_q_raw
        .normalized_canonical()
        .ok_or(DynamicsError::DegenerateQuaternion)?;

    let next_thrust = (state.thrust_norm
        + w6 * (k1.d_thrust + 2.0 * k2.d_thrust + 2.0 * k3.d_thrust + k4.d_thrust))
        .clamp(0.0, 1.0);

    check_vec3_finite(next_pos, "next_pos")?;
    check_vec3_finite(next_vel, "next_vel")?;
    check_body3_finite(next_omega, "next_omega")?;
    if !next_thrust.is_finite() {
        return Err(DynamicsError::NonFinite {
            stage: "next_thrust",
        });
    }

    Ok(RigidBodyState {
        pos_ned_m: next_pos,
        vel_ned_mps: next_vel,
        att_ned_to_frd: next_q,
        omega_frd_rad_s: next_omega,
        thrust_norm: next_thrust,
        cmd_omega_frd_rad_s: cmd.target_omega_frd_rad_s,
    })
}
