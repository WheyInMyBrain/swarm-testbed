use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::coords::{BodyVec3, WorldVec3};
use crate::decentralized_tracker::{CovarianceLockStatus, ImmTrackState};
use crate::rigid_body::{GRAVITY_MPS2, RigidBodyCommand, RigidBodyState};
use crate::rng::AgentId;
use crate::time::SimTimeNs;
use crate::world_entities::ObstacleWorld3D;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AutonomyError {
    #[error("invalid classical autonomy parameter '{param}'")]
    InvalidParameter { param: &'static str },
    #[error("non-finite value in classical autonomy stage '{stage}'")]
    NonFinite { stage: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ApnGuidanceParams {
    /// Effective navigation constant (typically 3.0 to 5.0).
    pub nav_constant: f64,
    /// Target acceleration augmentation gain (typically 0.5 to 1.0).
    pub target_accel_gain: f64,
    /// Maximum lateral command acceleration [m/s^2].
    pub max_accel_mps2: f64,
    /// Minimum closing speed floor [m/s].
    pub min_closing_speed_mps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MpcParams {
    pub horizon_steps: usize,
    pub step_dt_s: f64,
    pub position_weight: f64,
    pub velocity_weight: f64,
    pub effort_weight: f64,
    pub obstacle_clearance_m: f64,
    pub obstacle_penalty_weight: f64,
    pub hover_thrust_norm: f64,
    pub max_rate_rad_s: f64,
}

/// Computes Augmented Proportional Navigation (APN) commanded acceleration in World NED.
pub fn compute_apn_accel_ned(
    pursuer_pos_ned_m: WorldVec3,
    pursuer_vel_ned_mps: WorldVec3,
    track: &ImmTrackState,
    estimated_target_accel_ned_mps2: WorldVec3,
    params: &ApnGuidanceParams,
) -> Result<WorldVec3, AutonomyError> {
    if !params.nav_constant.is_finite()
        || params.nav_constant <= 0.0
        || !params.target_accel_gain.is_finite()
        || !params.max_accel_mps2.is_finite()
        || params.max_accel_mps2 <= 0.0
    {
        return Err(AutonomyError::InvalidParameter {
            param: "apn_params",
        });
    }

    let los = WorldVec3 {
        north_m: track.pos_ned_m.north_m - pursuer_pos_ned_m.north_m,
        east_m: track.pos_ned_m.east_m - pursuer_pos_ned_m.east_m,
        down_m: track.pos_ned_m.down_m - pursuer_pos_ned_m.down_m,
    };
    let range_sq = los.north_m * los.north_m + los.east_m * los.east_m + los.down_m * los.down_m;
    let range = range_sq.sqrt();
    if !range.is_finite() || range <= 1e-4 {
        return Ok(WorldVec3::default());
    }

    let u_los = WorldVec3 {
        north_m: los.north_m / range,
        east_m: los.east_m / range,
        down_m: los.down_m / range,
    };

    let rel_vel = WorldVec3 {
        north_m: track.vel_ned_mps.north_m - pursuer_vel_ned_mps.north_m,
        east_m: track.vel_ned_mps.east_m - pursuer_vel_ned_mps.east_m,
        down_m: track.vel_ned_mps.down_m - pursuer_vel_ned_mps.down_m,
    };

    // Closing speed is positive when range is decreasing.
    let closing_speed = -(rel_vel.north_m * u_los.north_m
        + rel_vel.east_m * u_los.east_m
        + rel_vel.down_m * u_los.down_m)
        .max(params.min_closing_speed_mps.max(0.5));

    // Line-of-sight angular rate vector: omega_los = (los x rel_vel) / |los|^2.
    let cross = WorldVec3 {
        north_m: los.east_m * rel_vel.down_m - los.down_m * rel_vel.east_m,
        east_m: los.down_m * rel_vel.north_m - los.north_m * rel_vel.down_m,
        down_m: los.north_m * rel_vel.east_m - los.east_m * rel_vel.north_m,
    };
    let omega_los = WorldVec3 {
        north_m: cross.north_m / range_sq,
        east_m: cross.east_m / range_sq,
        down_m: cross.down_m / range_sq,
    };

    // APN lateral term: N' * V_c * (omega_los x u_los).
    let pn_term = WorldVec3 {
        north_m: params.nav_constant
            * closing_speed
            * (omega_los.east_m * u_los.down_m - omega_los.down_m * u_los.east_m),
        east_m: params.nav_constant
            * closing_speed
            * (omega_los.down_m * u_los.north_m - omega_los.north_m * u_los.down_m),
        down_m: params.nav_constant
            * closing_speed
            * (omega_los.north_m * u_los.east_m - omega_los.east_m * u_los.north_m),
    };

    // Target acceleration component perpendicular to LOS.
    let a_t_dot_los = estimated_target_accel_ned_mps2.north_m * u_los.north_m
        + estimated_target_accel_ned_mps2.east_m * u_los.east_m
        + estimated_target_accel_ned_mps2.down_m * u_los.down_m;
    let a_t_perp = WorldVec3 {
        north_m: estimated_target_accel_ned_mps2.north_m - a_t_dot_los * u_los.north_m,
        east_m: estimated_target_accel_ned_mps2.east_m - a_t_dot_los * u_los.east_m,
        down_m: estimated_target_accel_ned_mps2.down_m - a_t_dot_los * u_los.down_m,
    };

    let raw = WorldVec3 {
        north_m: pn_term.north_m + params.target_accel_gain * a_t_perp.north_m,
        east_m: pn_term.east_m + params.target_accel_gain * a_t_perp.east_m,
        down_m: pn_term.down_m + params.target_accel_gain * a_t_perp.down_m,
    };

    let mag =
        (raw.north_m * raw.north_m + raw.east_m * raw.east_m + raw.down_m * raw.down_m).sqrt();
    if !mag.is_finite() {
        return Err(AutonomyError::NonFinite { stage: "apn_accel" });
    }
    if mag > params.max_accel_mps2 && mag > 1e-9 {
        let scale = params.max_accel_mps2 / mag;
        Ok(WorldVec3 {
            north_m: raw.north_m * scale,
            east_m: raw.east_m * scale,
            down_m: raw.down_m * scale,
        })
    } else {
        Ok(raw)
    }
}

/// Receding-horizon MPC rollouts over candidate body-rate & thrust actions, penalizing
/// tracking error and nearby 3D obstacles in `ObstacleWorld3D`.
pub fn compute_mpc_pursuer_command(
    body: &RigidBodyState,
    track: &ImmTrackState,
    guidance_accel_ned: WorldVec3,
    world: &ObstacleWorld3D,
    params: &MpcParams,
) -> Result<RigidBodyCommand, AutonomyError> {
    if params.horizon_steps == 0 || !params.step_dt_s.is_finite() || params.step_dt_s <= 0.0 {
        return Err(AutonomyError::InvalidParameter {
            param: "mpc_params",
        });
    }

    // Desired velocity combines target velocity with short-horizon APN acceleration pull.
    let desired_vel = WorldVec3 {
        north_m: track.vel_ned_mps.north_m + guidance_accel_ned.north_m * 0.25,
        east_m: track.vel_ned_mps.east_m + guidance_accel_ned.east_m * 0.25,
        down_m: track.vel_ned_mps.down_m + guidance_accel_ned.down_m * 0.25,
    };

    // Map desired NED acceleration + velocity error into candidate pitch/roll rate & thrust adjustments.
    let err_n = track.pos_ned_m.north_m - body.pos_ned_m.north_m;
    let err_e = track.pos_ned_m.east_m - body.pos_ned_m.east_m;
    let err_d = track.pos_ned_m.down_m - body.pos_ned_m.down_m;

    let cmd_vel_n = err_n * 0.8 + desired_vel.north_m;
    let cmd_vel_e = err_e * 0.8 + desired_vel.east_m;
    let cmd_vel_d = err_d * 0.8 + desired_vel.down_m;

    let dv_n = cmd_vel_n - body.vel_ned_mps.north_m;
    let dv_e = cmd_vel_e - body.vel_ned_mps.east_m;
    let dv_d = cmd_vel_d - body.vel_ned_mps.down_m;

    // Candidate thrust levels around hover scaled by vertical/forward demand.
    let thrust_candidates = [
        (params.hover_thrust_norm - dv_d * 0.04).clamp(0.15, 0.95),
        params.hover_thrust_norm.clamp(0.15, 0.95),
        (params.hover_thrust_norm + 0.12 - dv_d * 0.04).clamp(0.15, 0.98),
    ];

    // Candidate body rates in FRD (pitch = right_m, roll = forward_m, yaw = down_m).
    let base_pitch = (dv_n * 0.06).clamp(-params.max_rate_rad_s, params.max_rate_rad_s);
    let base_roll = (-dv_e * 0.06).clamp(-params.max_rate_rad_s, params.max_rate_rad_s);
    let rate_candidates = [
        BodyVec3 {
            forward_m: base_roll,
            right_m: base_pitch,
            down_m: 0.0,
        },
        BodyVec3 {
            forward_m: (base_roll + 0.25).clamp(-params.max_rate_rad_s, params.max_rate_rad_s),
            right_m: base_pitch,
            down_m: 0.0,
        },
        BodyVec3 {
            forward_m: (base_roll - 0.25).clamp(-params.max_rate_rad_s, params.max_rate_rad_s),
            right_m: base_pitch,
            down_m: 0.0,
        },
        BodyVec3 {
            forward_m: base_roll,
            right_m: (base_pitch + 0.25).clamp(-params.max_rate_rad_s, params.max_rate_rad_s),
            down_m: 0.0,
        },
        BodyVec3 {
            forward_m: base_roll,
            right_m: (base_pitch - 0.25).clamp(-params.max_rate_rad_s, params.max_rate_rad_s),
            down_m: 0.0,
        },
    ];

    let mut best_cost = f64::INFINITY;
    let mut best_cmd = RigidBodyCommand {
        target_thrust_norm: params.hover_thrust_norm.clamp(0.0, 1.0),
        target_omega_frd_rad_s: BodyVec3::default(),
        thrust_ceiling_scale: None,
    };

    for &th in &thrust_candidates {
        for &omega_cmd in &rate_candidates {
            let mut p = body.pos_ned_m;
            let mut v = body.vel_ned_mps;
            let mut cost = 0.0_f64;

            // Approximate tilt from body pitch/roll rates over horizon to estimate lateral acceleration.
            let pitch_est = (body.att_ned_to_frd.y * 2.0
                + omega_cmd.right_m * params.step_dt_s * 4.0)
                .clamp(-0.6, 0.6);
            let roll_est = (body.att_ned_to_frd.x * 2.0
                + omega_cmd.forward_m * params.step_dt_s * 4.0)
                .clamp(-0.6, 0.6);

            let ax = GRAVITY_MPS2 * pitch_est.tan();
            let ay = -GRAVITY_MPS2 * roll_est.tan();
            let az = GRAVITY_MPS2 * (1.0 - (th / params.hover_thrust_norm.max(0.1)));

            for step_idx in 0..params.horizon_steps {
                let dt = params.step_dt_s;
                let h_s = ((step_idx + 1) as f64) * dt;
                v.north_m += ax * dt;
                v.east_m += ay * dt;
                v.down_m += az * dt;

                p.north_m += v.north_m * dt;
                p.east_m += v.east_m * dt;
                p.down_m += v.down_m * dt;

                let t_pred = WorldVec3 {
                    north_m: track.pos_ned_m.north_m + track.vel_ned_mps.north_m * h_s,
                    east_m: track.pos_ned_m.east_m + track.vel_ned_mps.east_m * h_s,
                    down_m: track.pos_ned_m.down_m + track.vel_ned_mps.down_m * h_s,
                };

                let pos_err_sq = (p.north_m - t_pred.north_m).powi(2)
                    + (p.east_m - t_pred.east_m).powi(2)
                    + (p.down_m - t_pred.down_m).powi(2);
                let vel_err_sq = (v.north_m - track.vel_ned_mps.north_m).powi(2)
                    + (v.east_m - track.vel_ned_mps.east_m).powi(2)
                    + (v.down_m - track.vel_ned_mps.down_m).powi(2);
                let effort_sq = omega_cmd.forward_m.powi(2)
                    + omega_cmd.right_m.powi(2)
                    + omega_cmd.down_m.powi(2)
                    + (th - params.hover_thrust_norm).powi(2);

                cost += params.position_weight * pos_err_sq
                    + params.velocity_weight * vel_err_sq
                    + params.effort_weight * effort_sq;

                // Check obstacle proximity along step segment.
                if let Some(hit) = world.check_segment_collision(body.pos_ned_m, p) {
                    let margin = (params.obstacle_clearance_m - hit.distance_m).max(0.1);
                    cost += params.obstacle_penalty_weight * (margin * margin + 100.0);
                }
            }

            if cost.is_finite() && cost < best_cost {
                best_cost = cost;
                best_cmd = RigidBodyCommand {
                    target_thrust_norm: th,
                    target_omega_frd_rad_s: omega_cmd,
                    thrust_ceiling_scale: None,
                };
            }
        }
    }

    Ok(best_cmd)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpotterBidInput {
    pub spotter_id: AgentId,
    pub track_id: u32,
    pub pos_ned_m: WorldVec3,
    pub track_pos_ned_m: WorldVec3,
    pub covariance_trace: f64,
    pub remaining_energy_frac: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShooterBidInput {
    pub shooter_id: AgentId,
    pub track_id: u32,
    pub pos_ned_m: WorldVec3,
    pub track_pos_ned_m: WorldVec3,
    pub lock_status: CovarianceLockStatus,
    pub remaining_energy_frac: f64,
    pub interceptors_available: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpotterShooterAssignment {
    pub track_id: u32,
    pub spotter_id: AgentId,
    pub shooter_id: AgentId,
    pub fire_interceptor: bool,
}

/// Deterministic heuristic auction matching spotters and shooters to tracks by highest utility score.
pub fn allocate_spotters_and_shooters(
    spotters: &[SpotterBidInput],
    shooters: &[ShooterBidInput],
    max_engagement_range_m: f64,
) -> Vec<SpotterShooterAssignment> {
    #[derive(Clone, Copy)]
    struct PairBid {
        track_id: u32,
        spotter_id: AgentId,
        shooter_id: AgentId,
        score: f64,
        fire_interceptor: bool,
    }

    let mut bids: Vec<PairBid> = Vec::new();

    for sp in spotters {
        if sp.remaining_energy_frac <= 0.05 {
            continue;
        }
        let sp_info = 1.0 / (1.0 + sp.covariance_trace.max(0.0));
        for sh in shooters {
            if sh.track_id != sp.track_id
                || sh.remaining_energy_frac <= 0.08
                || sh.interceptors_available == 0
            {
                continue;
            }
            let dx = sh.track_pos_ned_m.north_m - sh.pos_ned_m.north_m;
            let dy = sh.track_pos_ned_m.east_m - sh.pos_ned_m.east_m;
            let dz = sh.track_pos_ned_m.down_m - sh.pos_ned_m.down_m;
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist > max_engagement_range_m {
                continue;
            }

            let range_score = 1.0 / (1.0 + dist * 0.02);
            let lock_bonus = if sh.lock_status.has_lock { 2.0 } else { 0.0 };
            let score = sp_info * range_score * sh.remaining_energy_frac + lock_bonus;
            let fire_interceptor = sh.lock_status.has_lock && dist <= max_engagement_range_m * 0.85;

            bids.push(PairBid {
                track_id: sh.track_id,
                spotter_id: sp.spotter_id,
                shooter_id: sh.shooter_id,
                score,
                fire_interceptor,
            });
        }
    }

    bids.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.spotter_id.0.cmp(&b.spotter_id.0))
            .then_with(|| a.shooter_id.0.cmp(&b.shooter_id.0))
    });

    let mut used_spotters = Vec::new();
    let mut used_shooters = Vec::new();
    let mut assignments = Vec::new();

    for bid in bids {
        if used_spotters.contains(&bid.spotter_id) || used_shooters.contains(&bid.shooter_id) {
            continue;
        }
        used_spotters.push(bid.spotter_id);
        used_shooters.push(bid.shooter_id);
        assignments.push(SpotterShooterAssignment {
            track_id: bid.track_id,
            spotter_id: bid.spotter_id,
            shooter_id: bid.shooter_id,
            fire_interceptor: bid.fire_interceptor,
        });
    }

    assignments.sort_by_key(|a| a.track_id);
    assignments
}

/// Classical evading target acceleration in NED away from nearest threat and avoiding obstacles.
pub fn compute_evasive_target_accel_ned(
    target_pos_ned_m: WorldVec3,
    target_vel_ned_mps: WorldVec3,
    threat_positions_ned_m: &[WorldVec3],
    world: &ObstacleWorld3D,
    evade_accel_mps2: f64,
    time_s: f64,
) -> WorldVec3 {
    let mut away = WorldVec3::default();
    for &th in threat_positions_ned_m {
        let dx = target_pos_ned_m.north_m - th.north_m;
        let dy = target_pos_ned_m.east_m - th.east_m;
        let dz = target_pos_ned_m.down_m - th.down_m;
        let dist_sq = dx * dx + dy * dy + dz * dz;
        if dist_sq > 1e-4 {
            let inv = 1.0 / (dist_sq * dist_sq.sqrt());
            away.north_m += dx * inv;
            away.east_m += dy * inv;
            away.down_m += dz * inv;
        }
    }

    // Add deterministic sinusoidal jink perpendicular to current velocity.
    let jink_phase = time_s * 2.4;
    let jink = WorldVec3 {
        north_m: jink_phase.cos() * 0.4,
        east_m: jink_phase.sin() * 0.7,
        down_m: (jink_phase * 0.5).cos() * 0.25,
    };

    let mut raw = WorldVec3 {
        north_m: away.north_m * 50.0 + jink.north_m + target_vel_ned_mps.north_m * 0.05,
        east_m: away.east_m * 50.0 + jink.east_m,
        down_m: away.down_m * 50.0 + jink.down_m,
    };

    // Nudge away if an obstacle sits ahead along current velocity.
    let speed = (target_vel_ned_mps.north_m.powi(2)
        + target_vel_ned_mps.east_m.powi(2)
        + target_vel_ned_mps.down_m.powi(2))
    .sqrt();
    if speed > 0.5
        && let Some(hit) = world.raycast_first_hit(target_pos_ned_m, target_vel_ned_mps, 15.0)
    {
        raw.east_m += hit.normal_ned.east_m * 8.0;
        raw.down_m -= 5.0; // Climb (more negative down_m in NED) over obstacle
    }

    let mag = (raw.north_m.powi(2) + raw.east_m.powi(2) + raw.down_m.powi(2)).sqrt();
    if mag > 1e-6 {
        let scale = evade_accel_mps2.max(0.0) / mag;
        WorldVec3 {
            north_m: raw.north_m * scale,
            east_m: raw.east_m * scale,
            down_m: raw.down_m * scale,
        }
    } else {
        WorldVec3::default()
    }
}

pub fn make_timestamp(ns: u64) -> SimTimeNs {
    SimTimeNs(ns)
}
