use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::coords::{BodyVec3, Radians, UnitQuatNedToFrd, WorldVec3};
use crate::packets::{ImuSample, RfBearingDetection};
use crate::rng::{AgentId, DeterministicRng};
use crate::time::SimTimeNs;
use crate::world_entities::ObstacleWorld3D;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SensorError {
    #[error("invalid sensor parameter '{param}'")]
    InvalidParameter { param: &'static str },
    #[error("non-finite value in sensor stage '{stage}'")]
    NonFinite { stage: &'static str },
}

fn sample_normal(rng: &mut DeterministicRng) -> f64 {
    let u1 = rng.next_f64_unit().max(1e-15);
    let u2 = rng.next_f64_unit();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImuCalibrationParams {
    /// White measurement noise spectral density / std per sample on accel [m/s^2].
    pub accel_noise_std_mps2: f64,
    /// White measurement noise std per sample on gyro [rad/s].
    pub gyro_noise_std_rad_s: f64,
    /// Bias random walk driving sigma per sqrt(s) on accel [(m/s^2)/sqrt(s)].
    pub accel_bias_rw_mps2_per_sqrt_s: f64,
    /// Bias random walk driving sigma per sqrt(s) on gyro [(rad/s)/sqrt(s)].
    pub gyro_bias_rw_rad_s_per_sqrt_s: f64,
    /// Fractional scale factor error std on accel and gyro [unitless].
    pub scale_error_std: f64,
    /// Vibration coupling gain from body angular rate / thrust into accel noise [(m/s^2)/(rad/s)].
    pub vibration_coupling_gain: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ImuState {
    pub accel_bias_frd_mps2: BodyVec3,
    pub gyro_bias_frd_rad_s: BodyVec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImuStepInput {
    pub true_accel_frd_mps2: BodyVec3,
    pub true_gyro_frd_rad_s: BodyVec3,
    pub thrust_norm: f64,
    pub timestamp: SimTimeNs,
    pub dt_s: f64,
}

/// Samples an Allan-variance-calibrated IMU reading from true FRD acceleration and angular rate.
pub fn step_imu_sensor(
    state: &mut ImuState,
    input: ImuStepInput,
    params: &ImuCalibrationParams,
    rng: &mut DeterministicRng,
) -> Result<ImuSample, SensorError> {
    if !input.dt_s.is_finite() || input.dt_s <= 0.0 || !input.thrust_norm.is_finite() {
        return Err(SensorError::InvalidParameter {
            param: "imu_inputs",
        });
    }

    let sqrt_dt = input.dt_s.sqrt();
    state.accel_bias_frd_mps2.forward_m +=
        params.accel_bias_rw_mps2_per_sqrt_s * sqrt_dt * sample_normal(rng);
    state.accel_bias_frd_mps2.right_m +=
        params.accel_bias_rw_mps2_per_sqrt_s * sqrt_dt * sample_normal(rng);
    state.accel_bias_frd_mps2.down_m +=
        params.accel_bias_rw_mps2_per_sqrt_s * sqrt_dt * sample_normal(rng);

    state.gyro_bias_frd_rad_s.forward_m +=
        params.gyro_bias_rw_rad_s_per_sqrt_s * sqrt_dt * sample_normal(rng);
    state.gyro_bias_frd_rad_s.right_m +=
        params.gyro_bias_rw_rad_s_per_sqrt_s * sqrt_dt * sample_normal(rng);
    state.gyro_bias_frd_rad_s.down_m +=
        params.gyro_bias_rw_rad_s_per_sqrt_s * sqrt_dt * sample_normal(rng);

    let vib_scale = 1.0
        + params.vibration_coupling_gain
            * input.thrust_norm.clamp(0.0, 1.0)
            * sample_normal(rng).abs();
    let s_ax = 1.0 + params.scale_error_std * sample_normal(rng);
    let s_ay = 1.0 + params.scale_error_std * sample_normal(rng);
    let s_az = 1.0 + params.scale_error_std * sample_normal(rng);

    let accel_meas = BodyVec3 {
        forward_m: input.true_accel_frd_mps2.forward_m * s_ax * vib_scale
            + state.accel_bias_frd_mps2.forward_m
            + params.accel_noise_std_mps2 * vib_scale * sample_normal(rng),
        right_m: input.true_accel_frd_mps2.right_m * s_ay * vib_scale
            + state.accel_bias_frd_mps2.right_m
            + params.accel_noise_std_mps2 * vib_scale * sample_normal(rng),
        down_m: input.true_accel_frd_mps2.down_m * s_az * vib_scale
            + state.accel_bias_frd_mps2.down_m
            + params.accel_noise_std_mps2 * vib_scale * sample_normal(rng),
    };

    let s_gx = 1.0 + params.scale_error_std * sample_normal(rng);
    let s_gy = 1.0 + params.scale_error_std * sample_normal(rng);
    let s_gz = 1.0 + params.scale_error_std * sample_normal(rng);

    let gyro_meas = BodyVec3 {
        forward_m: input.true_gyro_frd_rad_s.forward_m * s_gx
            + state.gyro_bias_frd_rad_s.forward_m
            + params.gyro_noise_std_rad_s * sample_normal(rng),
        right_m: input.true_gyro_frd_rad_s.right_m * s_gy
            + state.gyro_bias_frd_rad_s.right_m
            + params.gyro_noise_std_rad_s * sample_normal(rng),
        down_m: input.true_gyro_frd_rad_s.down_m * s_gz
            + state.gyro_bias_frd_rad_s.down_m
            + params.gyro_noise_std_rad_s * sample_normal(rng),
    };

    Ok(ImuSample {
        timestamp: input.timestamp,
        accel_frd_mps2: accel_meas,
        gyro_frd_rad_s: gyro_meas,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeekerParams {
    /// Half-angle field-of-view cone [rad] relative to forward body axis (+X in FRD).
    pub half_fov_rad: f64,
    pub max_range_m: f64,
    pub bearing_noise_std_rad: f64,
    /// Minimum radiant intensity / signature threshold to detect target.
    pub min_signature_intensity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeekerTargetCandidate {
    pub target_id: u32,
    pub pos_ned_m: WorldVec3,
    pub radiant_intensity: f64,
    pub is_glare_source: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeekerDetection {
    pub target_id: u32,
    pub timestamp: SimTimeNs,
    pub range_m: f64,
    pub azimuth_rad: Radians,
    pub elevation_rad: Radians,
    pub apparent_intensity: f64,
    pub optical_glare_saturated: bool,
}

/// Evaluates limited-FoV seeker detections with 3D raycast occlusion and optical glare bloom.
pub fn sense_seeker_targets(
    sensor_pos_ned_m: WorldVec3,
    att_ned_to_frd: UnitQuatNedToFrd,
    candidates: &[SeekerTargetCandidate],
    world: &ObstacleWorld3D,
    params: &SeekerParams,
    timestamp: SimTimeNs,
    rng: &mut DeterministicRng,
) -> Vec<SeekerDetection> {
    let mut detections = Vec::new();
    let total_glare: f64 = candidates
        .iter()
        .filter(|c| c.is_glare_source)
        .map(|c| c.radiant_intensity.max(0.0))
        .sum();

    for cand in candidates {
        let delta_ned = WorldVec3 {
            north_m: cand.pos_ned_m.north_m - sensor_pos_ned_m.north_m,
            east_m: cand.pos_ned_m.east_m - sensor_pos_ned_m.east_m,
            down_m: cand.pos_ned_m.down_m - sensor_pos_ned_m.down_m,
        };
        let range_m = (delta_ned.north_m * delta_ned.north_m
            + delta_ned.east_m * delta_ned.east_m
            + delta_ned.down_m * delta_ned.down_m)
            .sqrt();
        if range_m <= 1e-6 || range_m > params.max_range_m {
            continue;
        }

        // Occlusion check against 3D obstacle world.
        if let Some(hit) = world.raycast_first_hit(sensor_pos_ned_m, delta_ned, range_m)
            && hit.distance_m < range_m - 1e-4
        {
            continue;
        }

        let body_vec = att_ned_to_frd.rotate_world_to_body(delta_ned);
        let fwd = body_vec.forward_m;
        let right = body_vec.right_m;
        let down = body_vec.down_m;

        if fwd <= 0.0 {
            continue;
        }

        let horiz = (fwd * fwd + right * right).sqrt().max(1e-9);
        let azimuth = right.atan2(fwd);
        let elevation = (-down).atan2(horiz);
        let off_axis_angle = (right * right + down * down).sqrt().atan2(fwd);

        if off_axis_angle > params.half_fov_rad {
            continue;
        }

        let glare_bloom = if cand.is_glare_source {
            0.0
        } else {
            total_glare * 0.25
        };
        let apparent = (cand.radiant_intensity + glare_bloom) / (range_m * range_m).max(1.0);
        if apparent < params.min_signature_intensity {
            continue;
        }

        let az_noisy = azimuth + params.bearing_noise_std_rad * sample_normal(rng);
        let el_noisy = elevation + params.bearing_noise_std_rad * sample_normal(rng);

        detections.push(SeekerDetection {
            target_id: cand.target_id,
            timestamp,
            range_m,
            azimuth_rad: Radians(az_noisy),
            elevation_rad: Radians(el_noisy),
            apparent_intensity: apparent,
            optical_glare_saturated: cand.is_glare_source || total_glare > 50.0,
        });
    }

    detections
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GnssJammingZone {
    pub center_ned_m: WorldVec3,
    pub radius_m: f64,
    /// Jamming severity in [0.0, 1.0]; >= 0.85 denies GNSS lock completely.
    pub jamming_severity: f64,
    /// Multipath position error std when partially degraded [m].
    pub multipath_pos_std_m: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GnssMeasurement {
    pub timestamp: SimTimeNs,
    pub pos_ned_m: WorldVec3,
    pub vel_ned_mps: WorldVec3,
    pub jammed_outage: bool,
    pub effective_pos_std_m: f64,
}

/// Evaluates GNSS position/velocity measurements under jamming and multipath zones.
pub fn step_gnss_sensor(
    true_pos_ned_m: WorldVec3,
    true_vel_ned_mps: WorldVec3,
    base_pos_std_m: f64,
    base_vel_std_mps: f64,
    zones: &[GnssJammingZone],
    timestamp: SimTimeNs,
    rng: &mut DeterministicRng,
) -> Option<GnssMeasurement> {
    let mut max_severity = 0.0_f64;
    let mut multipath_std = 0.0_f64;

    for z in zones {
        let dx = true_pos_ned_m.north_m - z.center_ned_m.north_m;
        let dy = true_pos_ned_m.east_m - z.center_ned_m.east_m;
        let dz = true_pos_ned_m.down_m - z.center_ned_m.down_m;
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist <= z.radius_m {
            let sev = z.jamming_severity.clamp(0.0, 1.0);
            if sev > max_severity {
                max_severity = sev;
            }
            multipath_std = multipath_std.max(z.multipath_pos_std_m.max(0.0));
        }
    }

    if max_severity >= 0.85 {
        return None;
    }

    let pos_std = base_pos_std_m * (1.0 + 4.0 * max_severity) + multipath_std * max_severity;
    let vel_std = base_vel_std_mps * (1.0 + 3.0 * max_severity);

    Some(GnssMeasurement {
        timestamp,
        pos_ned_m: WorldVec3 {
            north_m: true_pos_ned_m.north_m + pos_std * sample_normal(rng),
            east_m: true_pos_ned_m.east_m + pos_std * sample_normal(rng),
            down_m: true_pos_ned_m.down_m + pos_std * sample_normal(rng),
        },
        vel_ned_mps: WorldVec3 {
            north_m: true_vel_ned_mps.north_m + vel_std * sample_normal(rng),
            east_m: true_vel_ned_mps.east_m + vel_std * sample_normal(rng),
            down_m: true_vel_ned_mps.down_m + vel_std * sample_normal(rng),
        },
        jammed_outage: false,
        effective_pos_std_m: pos_std,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RfEmissionEvent {
    pub emitter_id: AgentId,
    pub pos_ned_m: WorldVec3,
    pub tx_power_w: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PassiveBearingSensorParams {
    pub max_detection_range_m: f64,
    pub reference_snr_db_at_100m: f32,
    pub min_snr_db: f32,
    pub bearing_noise_std_rad: f64,
}

/// Computes noisy bearing-only RF/acoustic detections from active transmissions within range.
pub fn sense_passive_rf_bearings(
    receiver_id: AgentId,
    receiver_pos_ned_m: WorldVec3,
    emissions: &[RfEmissionEvent],
    world: &ObstacleWorld3D,
    params: &PassiveBearingSensorParams,
    timestamp: SimTimeNs,
    rng: &mut DeterministicRng,
) -> Vec<RfBearingDetection> {
    let mut ordered: Vec<RfEmissionEvent> = emissions
        .iter()
        .copied()
        .filter(|e| e.emitter_id != receiver_id && e.tx_power_w > 0.0)
        .collect();
    ordered.sort_by_key(|e| e.emitter_id.0);

    let mut out = Vec::new();
    for em in ordered {
        let delta = WorldVec3 {
            north_m: em.pos_ned_m.north_m - receiver_pos_ned_m.north_m,
            east_m: em.pos_ned_m.east_m - receiver_pos_ned_m.east_m,
            down_m: em.pos_ned_m.down_m - receiver_pos_ned_m.down_m,
        };
        let dist = (delta.north_m * delta.north_m
            + delta.east_m * delta.east_m
            + delta.down_m * delta.down_m)
            .sqrt();
        if dist <= 1e-6 || dist > params.max_detection_range_m {
            continue;
        }

        // Partial attenuation if a large obstacle sits directly between emitter and receiver.
        let path_loss_db = 20.0 * (dist / 100.0).max(1e-3).log10();
        let tx_gain_db = 10.0 * em.tx_power_w.max(1e-3).log10();
        let occlusion_loss_db = if world
            .raycast_first_hit(receiver_pos_ned_m, delta, dist)
            .is_some_and(|h| h.distance_m < dist - 1e-3)
        {
            12.0_f64
        } else {
            0.0_f64
        };

        let snr_db = (f64::from(params.reference_snr_db_at_100m) + tx_gain_db
            - path_loss_db
            - occlusion_loss_db) as f32;
        if snr_db < params.min_snr_db {
            continue;
        }

        let horiz = (delta.north_m * delta.north_m + delta.east_m * delta.east_m)
            .sqrt()
            .max(1e-9);
        let az =
            delta.east_m.atan2(delta.north_m) + params.bearing_noise_std_rad * sample_normal(rng);
        let el = (-delta.down_m).atan2(horiz) + params.bearing_noise_std_rad * sample_normal(rng);

        out.push(RfBearingDetection {
            timestamp,
            azimuth_rad: Radians(az),
            elevation_rad: Radians(el),
            snr_db,
        });
    }

    out
}
