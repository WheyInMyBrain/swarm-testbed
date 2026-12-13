use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::coords::{BodyVec3, WorldVec3};
use crate::rng::{AgentId, DeterministicRng};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AtmosphereError {
    #[error("invalid atmosphere or wake parameter '{param}'")]
    InvalidParameter { param: &'static str },
    #[error("non-finite floating-point value encountered in {stage}")]
    NonFinite { stage: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AtmosphereParams {
    /// Base mean wind in NED at reference altitude `ref_altitude_down_m` [m/s].
    pub base_wind_ned_mps: WorldVec3,
    /// Reference altitude in NED (`down_m`, e.g., `-20.0` for 20 m AGL) [m].
    pub ref_altitude_down_m: f64,
    /// Vertical wind shear gradient per meter of altitude change [(m/s) / m].
    pub wind_shear_per_m_ned: WorldVec3,
    /// Dryden turbulence velocity RMS in NED [m/s].
    pub gust_sigma_ned_mps: WorldVec3,
    /// Dryden turbulence correlation length scale [m].
    pub gust_length_scale_m: f64,
    /// Dryden rotational gust torque RMS in FRD [N*m].
    pub gust_torque_sigma_frd_nm: BodyVec3,
}

impl AtmosphereParams {
    pub fn validate(&self) -> Result<(), AtmosphereError> {
        if !self.base_wind_ned_mps.north_m.is_finite()
            || !self.base_wind_ned_mps.east_m.is_finite()
            || !self.base_wind_ned_mps.down_m.is_finite()
            || !self.ref_altitude_down_m.is_finite()
            || !self.wind_shear_per_m_ned.north_m.is_finite()
            || !self.wind_shear_per_m_ned.east_m.is_finite()
            || !self.wind_shear_per_m_ned.down_m.is_finite()
            || !self.gust_length_scale_m.is_finite()
            || self.gust_length_scale_m <= 1e-3
        {
            return Err(AtmosphereError::InvalidParameter {
                param: "atmosphere_params",
            });
        }
        if self.gust_sigma_ned_mps.north_m < 0.0
            || self.gust_sigma_ned_mps.east_m < 0.0
            || self.gust_sigma_ned_mps.down_m < 0.0
            || !self.gust_sigma_ned_mps.north_m.is_finite()
            || !self.gust_sigma_ned_mps.east_m.is_finite()
            || !self.gust_sigma_ned_mps.down_m.is_finite()
            || self.gust_torque_sigma_frd_nm.forward_m < 0.0
            || self.gust_torque_sigma_frd_nm.right_m < 0.0
            || self.gust_torque_sigma_frd_nm.down_m < 0.0
            || !self.gust_torque_sigma_frd_nm.forward_m.is_finite()
            || !self.gust_torque_sigma_frd_nm.right_m.is_finite()
            || !self.gust_torque_sigma_frd_nm.down_m.is_finite()
        {
            return Err(AtmosphereError::InvalidParameter {
                param: "gust_sigmas",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WakeParams {
    /// Peak induced downwash speed right beneath/behind a full-thrust rotor [m/s].
    pub max_downwash_mps: f64,
    /// Maximum lift-loss force multiplier when centered in a strong wake [N].
    pub max_lift_deficit_n: f64,
    /// Peak wake-induced roll/pitch disturbance torque [N*m].
    pub max_wake_torque_nm: f64,
    /// Wake cone spreading rate (`radius_growth_per_meter_aft`).
    pub cone_spread_slope: f64,
    /// Base wake core radius at the rotor disc [m].
    pub core_radius_m: f64,
    /// Maximum trailing distance behind an emitter where wake persists [m].
    pub max_trail_length_m: f64,
}

impl WakeParams {
    pub fn validate(&self) -> Result<(), AtmosphereError> {
        if !self.max_downwash_mps.is_finite()
            || self.max_downwash_mps < 0.0
            || !self.max_lift_deficit_n.is_finite()
            || self.max_lift_deficit_n < 0.0
            || !self.max_wake_torque_nm.is_finite()
            || self.max_wake_torque_nm < 0.0
            || !self.cone_spread_slope.is_finite()
            || self.cone_spread_slope < 0.0
            || !self.core_radius_m.is_finite()
            || self.core_radius_m <= 0.0
            || !self.max_trail_length_m.is_finite()
            || self.max_trail_length_m <= 0.0
        {
            return Err(AtmosphereError::InvalidParameter {
                param: "wake_params",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct DrydenGustState {
    pub gust_vel_ned_mps: WorldVec3,
    pub gust_torque_frd_nm: BodyVec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WakeEmitter {
    pub emitter_id: AgentId,
    pub pos_ned_m: WorldVec3,
    pub vel_ned_mps: WorldVec3,
    pub thrust_norm: f64,
}

/// Box-Muller standard normal draw from a deterministic uniform PRNG stream.
fn sample_standard_normal(rng: &mut DeterministicRng) -> f64 {
    let u1 = rng.next_f64_unit().max(1e-15);
    let u2 = rng.next_f64_unit();
    let mag = (-2.0 * u1.ln()).sqrt();
    mag * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Advances first-order Dryden turbulence filter state deterministically over `dt_s`.
pub fn step_dryden_gust(
    prev: DrydenGustState,
    air_speed_mps: f64,
    params: &AtmosphereParams,
    rng: &mut DeterministicRng,
    dt_s: f64,
) -> Result<DrydenGustState, AtmosphereError> {
    params.validate()?;
    if !dt_s.is_finite() || dt_s <= 0.0 || !air_speed_mps.is_finite() {
        return Err(AtmosphereError::InvalidParameter {
            param: "dryden_step_inputs",
        });
    }

    // Effective airspeed floor prevents division by zero during near-static hover.
    let v_eff = air_speed_mps.abs().max(2.0);
    let tau_s = (params.gust_length_scale_m / v_eff).max(1e-4);
    let alpha = (-dt_s / tau_s).exp();
    let noise_scale = (1.0 - alpha * alpha).sqrt();

    let n_n = sample_standard_normal(rng);
    let n_e = sample_standard_normal(rng);
    let n_d = sample_standard_normal(rng);

    let next_vel = WorldVec3 {
        north_m: alpha * prev.gust_vel_ned_mps.north_m
            + noise_scale * params.gust_sigma_ned_mps.north_m * n_n,
        east_m: alpha * prev.gust_vel_ned_mps.east_m
            + noise_scale * params.gust_sigma_ned_mps.east_m * n_e,
        down_m: alpha * prev.gust_vel_ned_mps.down_m
            + noise_scale * params.gust_sigma_ned_mps.down_m * n_d,
    };

    let t_p = sample_standard_normal(rng);
    let t_q = sample_standard_normal(rng);
    let t_r = sample_standard_normal(rng);

    let next_torque = BodyVec3 {
        forward_m: alpha * prev.gust_torque_frd_nm.forward_m
            + noise_scale * params.gust_torque_sigma_frd_nm.forward_m * t_p,
        right_m: alpha * prev.gust_torque_frd_nm.right_m
            + noise_scale * params.gust_torque_sigma_frd_nm.right_m * t_q,
        down_m: alpha * prev.gust_torque_frd_nm.down_m
            + noise_scale * params.gust_torque_sigma_frd_nm.down_m * t_r,
    };

    if !next_vel.north_m.is_finite()
        || !next_vel.east_m.is_finite()
        || !next_vel.down_m.is_finite()
        || !next_torque.forward_m.is_finite()
        || !next_torque.right_m.is_finite()
        || !next_torque.down_m.is_finite()
    {
        return Err(AtmosphereError::NonFinite {
            stage: "dryden_gust",
        });
    }

    Ok(DrydenGustState {
        gust_vel_ned_mps: next_vel,
        gust_torque_frd_nm: next_torque,
    })
}

/// Computes mean wind + vertical shear at `pos_ned_m`.
pub fn mean_wind_at(pos_ned_m: WorldVec3, params: &AtmosphereParams) -> WorldVec3 {
    // In NED, more negative `down_m` means higher altitude above ground.
    let alt_delta_m = params.ref_altitude_down_m - pos_ned_m.down_m;
    WorldVec3 {
        north_m: params.base_wind_ned_mps.north_m
            + params.wind_shear_per_m_ned.north_m * alt_delta_m,
        east_m: params.base_wind_ned_mps.east_m + params.wind_shear_per_m_ned.east_m * alt_delta_m,
        down_m: params.base_wind_ned_mps.down_m + params.wind_shear_per_m_ned.down_m * alt_delta_m,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WakeCouplingResult {
    /// Additional air velocity in NED (positive `down_m` = downward rotor wash) [m/s].
    pub induced_air_vel_ned_mps: WorldVec3,
    /// Additional NED force (positive `down_m` = lift deficit / downward push) [N].
    pub induced_force_ned_n: WorldVec3,
    /// Additional FRD disturbance torque [N*m].
    pub induced_torque_frd_nm: BodyVec3,
}

/// Evaluates wake/downwash coupling on `query_agent_id` at `query_pos_ned_m` from all active emitters,
/// sorting emitters by `AgentId` so floating-point accumulation is deterministic.
pub fn evaluate_wake_coupling(
    query_agent_id: AgentId,
    query_pos_ned_m: WorldVec3,
    emitters: &[WakeEmitter],
    wake_params: &WakeParams,
) -> Result<WakeCouplingResult, AtmosphereError> {
    wake_params.validate()?;

    let mut ordered: Vec<WakeEmitter> = emitters
        .iter()
        .copied()
        .filter(|e| e.emitter_id != query_agent_id)
        .collect();
    ordered.sort_by_key(|e| e.emitter_id.0);

    let mut result = WakeCouplingResult::default();

    for emitter in ordered {
        let thrust_scale = emitter.thrust_norm.clamp(0.0, 1.0);
        if thrust_scale <= 0.0 {
            continue;
        }

        let speed_sq = emitter.vel_ned_mps.north_m * emitter.vel_ned_mps.north_m
            + emitter.vel_ned_mps.east_m * emitter.vel_ned_mps.east_m
            + emitter.vel_ned_mps.down_m * emitter.vel_ned_mps.down_m;
        let speed = speed_sq.sqrt();

        // Trailing axis points opposite to emitter velocity; if hovering, trail points downward (+NED down).
        let trail_dir = if speed > 0.25 {
            WorldVec3 {
                north_m: -emitter.vel_ned_mps.north_m / speed,
                east_m: -emitter.vel_ned_mps.east_m / speed,
                down_m: (-emitter.vel_ned_mps.down_m / speed).max(0.25),
            }
        } else {
            WorldVec3 {
                north_m: 0.0,
                east_m: 0.0,
                down_m: 1.0,
            }
        };
        let t_norm = (trail_dir.north_m * trail_dir.north_m
            + trail_dir.east_m * trail_dir.east_m
            + trail_dir.down_m * trail_dir.down_m)
            .sqrt()
            .max(1e-9);
        let u_trail = WorldVec3 {
            north_m: trail_dir.north_m / t_norm,
            east_m: trail_dir.east_m / t_norm,
            down_m: trail_dir.down_m / t_norm,
        };

        let rel = WorldVec3 {
            north_m: query_pos_ned_m.north_m - emitter.pos_ned_m.north_m,
            east_m: query_pos_ned_m.east_m - emitter.pos_ned_m.east_m,
            down_m: query_pos_ned_m.down_m - emitter.pos_ned_m.down_m,
        };

        let along_m = rel.north_m * u_trail.north_m
            + rel.east_m * u_trail.east_m
            + rel.down_m * u_trail.down_m;
        if along_m < 0.0 || along_m > wake_params.max_trail_length_m {
            continue;
        }

        let perp_vec = WorldVec3 {
            north_m: rel.north_m - along_m * u_trail.north_m,
            east_m: rel.east_m - along_m * u_trail.east_m,
            down_m: rel.down_m - along_m * u_trail.down_m,
        };
        let radial_dist_m = (perp_vec.north_m * perp_vec.north_m
            + perp_vec.east_m * perp_vec.east_m
            + perp_vec.down_m * perp_vec.down_m)
            .sqrt();

        let cone_radius_m = wake_params.core_radius_m + wake_params.cone_spread_slope * along_m;
        if radial_dist_m > cone_radius_m {
            continue;
        }

        let radial_factor = 1.0 - (radial_dist_m / cone_radius_m);
        let axial_decay = 1.0 - (along_m / wake_params.max_trail_length_m);
        let strength = thrust_scale * radial_factor * axial_decay;

        // Downwash pushes air downward (+down_m in NED) and reduces effective lift (+down_m force).
        result.induced_air_vel_ned_mps.down_m += wake_params.max_downwash_mps * strength;
        result.induced_force_ned_n.down_m += wake_params.max_lift_deficit_n * strength;

        // Asymmetric radial offset induces roll/pitch disturbance torque.
        let sign_r = if perp_vec.east_m >= 0.0 { 1.0 } else { -1.0 };
        let sign_p = if perp_vec.north_m >= 0.0 { 1.0 } else { -1.0 };
        result.induced_torque_frd_nm.forward_m +=
            sign_r * wake_params.max_wake_torque_nm * strength * 0.5;
        result.induced_torque_frd_nm.right_m +=
            sign_p * wake_params.max_wake_torque_nm * strength * 0.5;
    }

    Ok(result)
}
