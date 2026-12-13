use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::coords::WorldVec3;
use crate::packets::{CommsPacket, RfBearingDetection};
use crate::rng::AgentId;
use crate::time::SimTimeNs;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TrackerError {
    #[error("invalid tracker parameter '{param}'")]
    InvalidParameter { param: &'static str },
    #[error("non-finite value in tracker stage '{stage}'")]
    NonFinite { stage: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TargetMeasurement {
    pub source_id: u32,
    pub timestamp: SimTimeNs,
    pub pos_ned_m: WorldVec3,
    pub vel_ned_mps: WorldVec3,
    pub pos_var_m2: f64,
    pub vel_var_m2s2: f64,
    /// Optional radiant/IR intensity cue (bright decoys often spike intensity while decelerating fast).
    pub radiant_intensity: f64,
    /// Optional explicit spoof flag if known by simulation oracle only for test harness;
    /// production gating uses innovation & kinematics, never reading this field.
    pub oracle_spoof_tag: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImmTrackState {
    pub track_id: u32,
    pub last_update_time: SimTimeNs,
    pub update_count: u64,
    pub pos_ned_m: WorldVec3,
    pub vel_ned_mps: WorldVec3,
    /// Diagonal/isotropic position variance [m^2].
    pub pos_var_m2: f64,
    /// Diagonal/isotropic velocity variance [m^2/s^2].
    pub vel_var_m2s2: f64,
    /// IMM regime probabilities: `[prob_constant_vel, prob_high_g_evasive]`.
    pub mode_probs: [f64; 2],
    /// Accumulated gating rejections (decoys/spoofs).
    pub rejected_count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatingParams {
    /// Maximum allowed innovation residual distance in standard deviations (Mahalanobis-like threshold).
    pub max_innovation_sigma: f64,
    /// Maximum plausible target speed [m/s].
    pub max_target_speed_mps: f64,
    /// Deceleration threshold [m/s^2] above which a bright signature is flagged as a high-drag decoy.
    pub decoy_decel_threshold_mps2: f64,
    /// Radiant intensity ratio above baseline that combined with high decel flags a bright decoy.
    pub decoy_bright_intensity_threshold: f64,
    /// Process noise position variance growth per second [m^2/s].
    pub process_pos_noise_m2_per_s: f64,
    /// Process noise velocity variance growth per second for CV vs Evasive modes [(m^2/s^2)/s].
    pub cv_vel_noise_per_s: f64,
    pub evasive_vel_noise_per_s: f64,
}

impl ImmTrackState {
    pub fn new(
        track_id: u32,
        init_time: SimTimeNs,
        pos_ned_m: WorldVec3,
        vel_ned_mps: WorldVec3,
    ) -> Self {
        Self {
            track_id,
            last_update_time: init_time,
            update_count: 1,
            pos_ned_m,
            vel_ned_mps,
            pos_var_m2: 9.0,
            vel_var_m2s2: 4.0,
            mode_probs: [0.7, 0.3],
            rejected_count: 0,
        }
    }

    pub fn covariance_trace(&self) -> f64 {
        3.0 * self.pos_var_m2 + 3.0 * self.vel_var_m2s2
    }

    /// Predicts track forward by `dt_s` under Interacting Multiple Model (CV + Evasive).
    pub fn predict(
        &mut self,
        next_time: SimTimeNs,
        dt_s: f64,
        gating: &GatingParams,
    ) -> Result<(), TrackerError> {
        if !dt_s.is_finite() || dt_s < 0.0 {
            return Err(TrackerError::InvalidParameter { param: "dt_s" });
        }
        self.pos_ned_m.north_m += self.vel_ned_mps.north_m * dt_s;
        self.pos_ned_m.east_m += self.vel_ned_mps.east_m * dt_s;
        self.pos_ned_m.down_m += self.vel_ned_mps.down_m * dt_s;

        // Markov transition between CV (0) and Evasive (1).
        let p_cv = self.mode_probs[0];
        let p_ev = self.mode_probs[1];
        let next_cv = (0.92 * p_cv + 0.12 * p_ev).clamp(0.05, 0.95);
        let next_ev = (1.0 - next_cv).clamp(0.05, 0.95);
        let norm = next_cv + next_ev;
        self.mode_probs = [next_cv / norm, next_ev / norm];

        let blended_vel_noise = self.mode_probs[0] * gating.cv_vel_noise_per_s
            + self.mode_probs[1] * gating.evasive_vel_noise_per_s;

        self.pos_var_m2 +=
            gating.process_pos_noise_m2_per_s * dt_s + self.vel_var_m2s2 * dt_s * dt_s;
        self.vel_var_m2s2 += blended_vel_noise * dt_s;
        self.last_update_time = next_time;

        if !self.pos_ned_m.north_m.is_finite()
            || !self.pos_ned_m.east_m.is_finite()
            || !self.pos_ned_m.down_m.is_finite()
            || !self.pos_var_m2.is_finite()
            || !self.vel_var_m2s2.is_finite()
        {
            return Err(TrackerError::NonFinite {
                stage: "imm_predict",
            });
        }
        Ok(())
    }

    /// Gates and fuses a measurement. Returns `Ok(true)` if accepted, `Ok(false)` if rejected as decoy/spoof.
    pub fn update_gated(
        &mut self,
        meas: &TargetMeasurement,
        gating: &GatingParams,
    ) -> Result<bool, TrackerError> {
        let dt_s = (meas.timestamp.saturating_sub(self.last_update_time) as f64) * 1e-9;
        if dt_s > 0.0 {
            self.predict(meas.timestamp, dt_s, gating)?;
        }

        let speed_sq = meas.vel_ned_mps.north_m * meas.vel_ned_mps.north_m
            + meas.vel_ned_mps.east_m * meas.vel_ned_mps.east_m
            + meas.vel_ned_mps.down_m * meas.vel_ned_mps.down_m;
        let speed = speed_sq.sqrt();
        if speed > gating.max_target_speed_mps {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Ok(false);
        }

        // Kinematic decoy check: rapid deceleration combined with high brightness signature.
        let decel_mps2 = if dt_s > 1e-6 {
            let dv_n = (meas.vel_ned_mps.north_m - self.vel_ned_mps.north_m) / dt_s;
            let dv_e = (meas.vel_ned_mps.east_m - self.vel_ned_mps.east_m) / dt_s;
            let dv_d = (meas.vel_ned_mps.down_m - self.vel_ned_mps.down_m) / dt_s;
            (dv_n * dv_n + dv_e * dv_e + dv_d * dv_d).sqrt()
        } else {
            0.0
        };
        if decel_mps2 > gating.decoy_decel_threshold_mps2
            && meas.radiant_intensity > gating.decoy_bright_intensity_threshold
        {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Ok(false);
        }

        // Innovation gating in position space.
        let inn_n = meas.pos_ned_m.north_m - self.pos_ned_m.north_m;
        let inn_e = meas.pos_ned_m.east_m - self.pos_ned_m.east_m;
        let inn_d = meas.pos_ned_m.down_m - self.pos_ned_m.down_m;
        let inn_norm = (inn_n * inn_n + inn_e * inn_e + inn_d * inn_d).sqrt();
        let innov_std = (self.pos_var_m2 + meas.pos_var_m2.max(1e-4)).sqrt();

        if inn_norm > gating.max_innovation_sigma * innov_std {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Ok(false);
        }

        // Scalar-gain Kalman update along each axis using innovation & variance ratio.
        let r_pos = meas.pos_var_m2.max(1e-4);
        let k_pos = self.pos_var_m2 / (self.pos_var_m2 + r_pos);
        self.pos_ned_m.north_m += k_pos * inn_n;
        self.pos_ned_m.east_m += k_pos * inn_e;
        self.pos_ned_m.down_m += k_pos * inn_d;
        self.pos_var_m2 = ((1.0 - k_pos) * self.pos_var_m2).max(1e-4);

        let r_vel = meas.vel_var_m2s2.max(1e-4);
        let k_vel = self.vel_var_m2s2 / (self.vel_var_m2s2 + r_vel);
        self.vel_ned_mps.north_m += k_vel * (meas.vel_ned_mps.north_m - self.vel_ned_mps.north_m);
        self.vel_ned_mps.east_m += k_vel * (meas.vel_ned_mps.east_m - self.vel_ned_mps.east_m);
        self.vel_ned_mps.down_m += k_vel * (meas.vel_ned_mps.down_m - self.vel_ned_mps.down_m);
        self.vel_var_m2s2 = ((1.0 - k_vel) * self.vel_var_m2s2).max(1e-4);

        // Shift IMM weight toward evasive mode when innovation is moderately elevated.
        if inn_norm > 1.2 * innov_std {
            self.mode_probs = [0.25, 0.75];
        } else {
            self.mode_probs = [0.75, 0.25];
        }

        self.update_count = self.update_count.saturating_add(1);
        self.last_update_time = meas.timestamp;
        Ok(true)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeerTrackReport {
    pub peer_id: AgentId,
    pub timestamp: SimTimeNs,
    pub pos_ned_m: WorldVec3,
    pub vel_ned_mps: WorldVec3,
    pub pos_var_m2: f64,
    pub vel_var_m2s2: f64,
}

/// Byzantine-resilient Covariance Intersection (CI) fusion with median/consensus outlier gating.
/// Rejects peer tracks whose position deviates excessively from the peer median consensus
/// so a compromised spotter cannot pull the fused estimate off target.
pub fn fuse_tracks_covariance_intersection(
    local_track: &ImmTrackState,
    peer_reports: &[PeerTrackReport],
    ci_weight_omega: f64,
    max_consensus_outlier_dist_m: f64,
) -> Result<(ImmTrackState, usize), TrackerError> {
    if !(0.0..=1.0).contains(&ci_weight_omega) || !ci_weight_omega.is_finite() {
        return Err(TrackerError::InvalidParameter {
            param: "ci_weight_omega",
        });
    }
    if !max_consensus_outlier_dist_m.is_finite() || max_consensus_outlier_dist_m <= 0.0 {
        return Err(TrackerError::InvalidParameter {
            param: "max_consensus_outlier_dist_m",
        });
    }

    if peer_reports.is_empty() {
        return Ok((*local_track, 0));
    }

    // Compute coordinate-wise median across peer positions for robust consensus reference.
    let mut ns: Vec<f64> = peer_reports.iter().map(|p| p.pos_ned_m.north_m).collect();
    let mut es: Vec<f64> = peer_reports.iter().map(|p| p.pos_ned_m.east_m).collect();
    let mut ds: Vec<f64> = peer_reports.iter().map(|p| p.pos_ned_m.down_m).collect();
    ns.sort_by(f64::total_cmp);
    es.sort_by(f64::total_cmp);
    ds.sort_by(f64::total_cmp);
    let mid = ns.len() / 2;
    let consensus_pos = WorldVec3 {
        north_m: ns[mid],
        east_m: es[mid],
        down_m: ds[mid],
    };

    let mut fused = *local_track;
    let mut accepted_peers = 0_usize;

    // Sort peer reports deterministically by PeerId.
    let mut ordered_peers: Vec<PeerTrackReport> = peer_reports.to_vec();
    ordered_peers.sort_by_key(|p| p.peer_id.0);

    for peer in ordered_peers {
        let dn = peer.pos_ned_m.north_m - consensus_pos.north_m;
        let de = peer.pos_ned_m.east_m - consensus_pos.east_m;
        let dd = peer.pos_ned_m.down_m - consensus_pos.down_m;
        let outlier_dist = (dn * dn + de * de + dd * dd).sqrt();

        // Also check distance against current fused estimate to block Byzantine spoofs.
        let ln = peer.pos_ned_m.north_m - fused.pos_ned_m.north_m;
        let le = peer.pos_ned_m.east_m - fused.pos_ned_m.east_m;
        let ld = peer.pos_ned_m.down_m - fused.pos_ned_m.down_m;
        let local_dist = (ln * ln + le * le + ld * ld).sqrt();

        if outlier_dist > max_consensus_outlier_dist_m || local_dist > max_consensus_outlier_dist_m
        {
            fused.rejected_count = fused.rejected_count.saturating_add(1);
            continue;
        }

        let w = ci_weight_omega;
        let p_a = fused.pos_var_m2.max(1e-4);
        let p_b = peer.pos_var_m2.max(1e-4);
        let p_fused = 1.0 / (w / p_a + (1.0 - w) / p_b);
        let k_a = w * p_fused / p_a;
        let k_b = (1.0 - w) * p_fused / p_b;

        fused.pos_ned_m = WorldVec3 {
            north_m: k_a * fused.pos_ned_m.north_m + k_b * peer.pos_ned_m.north_m,
            east_m: k_a * fused.pos_ned_m.east_m + k_b * peer.pos_ned_m.east_m,
            down_m: k_a * fused.pos_ned_m.down_m + k_b * peer.pos_ned_m.down_m,
        };
        fused.pos_var_m2 = p_fused.max(1e-4);

        let v_a = fused.vel_var_m2s2.max(1e-4);
        let v_b = peer.vel_var_m2s2.max(1e-4);
        let v_fused = 1.0 / (w / v_a + (1.0 - w) / v_b);
        let kv_a = w * v_fused / v_a;
        let kv_b = (1.0 - w) * v_fused / v_b;

        fused.vel_ned_mps = WorldVec3 {
            north_m: kv_a * fused.vel_ned_mps.north_m + kv_b * peer.vel_ned_mps.north_m,
            east_m: kv_a * fused.vel_ned_mps.east_m + kv_b * peer.vel_ned_mps.east_m,
            down_m: kv_a * fused.vel_ned_mps.down_m + kv_b * peer.vel_ned_mps.down_m,
        };
        fused.vel_var_m2s2 = v_fused.max(1e-4);
        accepted_peers += 1;
    }

    Ok((fused, accepted_peers))
}

/// Decodes a 49-byte wire track payload from a delivered `CommsPacket` into a `PeerTrackReport`.
/// Intentionally ignores any simulated oracle flag so trackers rely solely on kinematics & consensus.
pub fn decode_peer_track_packet(pkt: &CommsPacket) -> Option<PeerTrackReport> {
    if pkt.payload_bytes.len() < 49 {
        return None;
    }
    let slice = &pkt.payload_bytes[1..49];
    let read_f64 = |offset: usize| -> Option<f64> {
        let bytes: [u8; 8] = slice.get(offset..offset + 8)?.try_into().ok()?;
        let val = f64::from_le_bytes(bytes);
        if val.is_finite() { Some(val) } else { None }
    };

    let pos_ned_m = WorldVec3 {
        north_m: read_f64(0)?,
        east_m: read_f64(8)?,
        down_m: read_f64(16)?,
    };
    let vel_ned_mps = WorldVec3 {
        north_m: read_f64(24)?,
        east_m: read_f64(32)?,
        down_m: read_f64(40)?,
    };

    Some(PeerTrackReport {
        peer_id: pkt.sender_id,
        timestamp: pkt.tx_time,
        pos_ned_m,
        vel_ned_mps,
        pos_var_m2: 1.0,
        vel_var_m2s2: 0.5,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BearingObservation3D {
    pub observer_id: AgentId,
    pub observer_pos_ned_m: WorldVec3,
    pub bearing: RfBearingDetection,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TriangulatedTargetEstimate {
    pub pos_ned_m: WorldVec3,
    pub residual_error_m: f64,
    pub contributing_observers: usize,
    pub rejected_spoofed_bearings: usize,
}

fn bearing_unit_dir_ned(b: &RfBearingDetection) -> WorldVec3 {
    let az = b.azimuth_rad.0;
    let el = b.elevation_rad.0;
    let cos_el = el.cos();
    WorldVec3 {
        north_m: cos_el * az.cos(),
        east_m: cos_el * az.sin(),
        down_m: -el.sin(),
    }
}

fn closest_point_between_rays(
    p1: WorldVec3,
    d1: WorldVec3,
    p2: WorldVec3,
    d2: WorldVec3,
) -> Option<(WorldVec3, f64)> {
    let w0 = WorldVec3 {
        north_m: p1.north_m - p2.north_m,
        east_m: p1.east_m - p2.east_m,
        down_m: p1.down_m - p2.down_m,
    };
    let a = d1.north_m * d1.north_m + d1.east_m * d1.east_m + d1.down_m * d1.down_m;
    let b = d1.north_m * d2.north_m + d1.east_m * d2.east_m + d1.down_m * d2.down_m;
    let c = d2.north_m * d2.north_m + d2.east_m * d2.east_m + d2.down_m * d2.down_m;
    let d = d1.north_m * w0.north_m + d1.east_m * w0.east_m + d1.down_m * w0.down_m;
    let e = d2.north_m * w0.north_m + d2.east_m * w0.east_m + d2.down_m * w0.down_m;

    let denom = a * c - b * b;
    if !denom.is_finite() || denom.abs() <= 1e-9 {
        return None;
    }

    let s = ((b * e - c * d) / denom).max(0.0);
    let t = ((a * e - b * d) / denom).max(0.0);

    let c1 = WorldVec3 {
        north_m: p1.north_m + s * d1.north_m,
        east_m: p1.east_m + s * d1.east_m,
        down_m: p1.down_m + s * d1.down_m,
    };
    let c2 = WorldVec3 {
        north_m: p2.north_m + t * d2.north_m,
        east_m: p2.east_m + t * d2.east_m,
        down_m: p2.down_m + t * d2.down_m,
    };

    let mid = WorldVec3 {
        north_m: 0.5 * (c1.north_m + c2.north_m),
        east_m: 0.5 * (c1.east_m + c2.east_m),
        down_m: 0.5 * (c1.down_m + c2.down_m),
    };
    let gap = ((c1.north_m - c2.north_m).powi(2)
        + (c1.east_m - c2.east_m).powi(2)
        + (c1.down_m - c2.down_m).powi(2))
    .sqrt();

    Some((mid, gap))
}

/// Triangulates a 3D target position from multiple bearing rays and rejects spoofed/outlier bearings
/// whose ray deviates from the consensus intersection beyond `max_ray_perp_error_m`.
pub fn triangulate_and_gate_bearings(
    observations: &[BearingObservation3D],
    max_pair_gap_m: f64,
    max_ray_perp_error_m: f64,
) -> Option<TriangulatedTargetEstimate> {
    if observations.len() < 2 || !max_pair_gap_m.is_finite() || max_pair_gap_m <= 0.0 {
        return None;
    }

    let mut ordered: Vec<BearingObservation3D> = observations.to_vec();
    ordered.sort_by_key(|o| o.observer_id.0);

    let mut pair_candidates: Vec<(WorldVec3, f64)> = Vec::new();
    for i in 0..ordered.len() {
        for j in (i + 1)..ordered.len() {
            let d_i = bearing_unit_dir_ned(&ordered[i].bearing);
            let d_j = bearing_unit_dir_ned(&ordered[j].bearing);
            if let Some((pt, gap)) = closest_point_between_rays(
                ordered[i].observer_pos_ned_m,
                d_i,
                ordered[j].observer_pos_ned_m,
                d_j,
            ) && gap <= max_pair_gap_m
            {
                pair_candidates.push((pt, gap));
            }
        }
    }

    if pair_candidates.is_empty() {
        return None;
    }

    // Median candidate position acts as robust consensus anchor against spoofed rays.
    let mut ns: Vec<f64> = pair_candidates.iter().map(|(p, _)| p.north_m).collect();
    let mut es: Vec<f64> = pair_candidates.iter().map(|(p, _)| p.east_m).collect();
    let mut ds: Vec<f64> = pair_candidates.iter().map(|(p, _)| p.down_m).collect();
    ns.sort_by(f64::total_cmp);
    es.sort_by(f64::total_cmp);
    ds.sort_by(f64::total_cmp);
    let mid = ns.len() / 2;
    let anchor = WorldVec3 {
        north_m: ns[mid],
        east_m: es[mid],
        down_m: ds[mid],
    };

    let mut inliers: Vec<WorldVec3> = Vec::new();
    let mut rejected_spoofed = 0_usize;

    for obs in &ordered {
        let dir = bearing_unit_dir_ned(&obs.bearing);
        let to_anchor = WorldVec3 {
            north_m: anchor.north_m - obs.observer_pos_ned_m.north_m,
            east_m: anchor.east_m - obs.observer_pos_ned_m.east_m,
            down_m: anchor.down_m - obs.observer_pos_ned_m.down_m,
        };
        let proj = (to_anchor.north_m * dir.north_m
            + to_anchor.east_m * dir.east_m
            + to_anchor.down_m * dir.down_m)
            .max(0.0);
        let closest_on_ray = WorldVec3 {
            north_m: obs.observer_pos_ned_m.north_m + proj * dir.north_m,
            east_m: obs.observer_pos_ned_m.east_m + proj * dir.east_m,
            down_m: obs.observer_pos_ned_m.down_m + proj * dir.down_m,
        };
        let perp_err = ((closest_on_ray.north_m - anchor.north_m).powi(2)
            + (closest_on_ray.east_m - anchor.east_m).powi(2)
            + (closest_on_ray.down_m - anchor.down_m).powi(2))
        .sqrt();

        if perp_err <= max_ray_perp_error_m {
            inliers.push(closest_on_ray);
        } else {
            rejected_spoofed += 1;
        }
    }

    if inliers.is_empty() {
        return None;
    }

    let count = inliers.len() as f64;
    let mean_pos = WorldVec3 {
        north_m: inliers.iter().map(|p| p.north_m).sum::<f64>() / count,
        east_m: inliers.iter().map(|p| p.east_m).sum::<f64>() / count,
        down_m: inliers.iter().map(|p| p.down_m).sum::<f64>() / count,
    };

    let residual_error_m = (inliers
        .iter()
        .map(|p| {
            (p.north_m - mean_pos.north_m).powi(2)
                + (p.east_m - mean_pos.east_m).powi(2)
                + (p.down_m - mean_pos.down_m).powi(2)
        })
        .sum::<f64>()
        / count)
        .sqrt();

    Some(TriangulatedTargetEstimate {
        pos_ned_m: mean_pos,
        residual_error_m,
        contributing_observers: inliers.len(),
        rejected_spoofed_bearings: rejected_spoofed,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LockCriteria {
    pub max_covariance_trace: f64,
    pub min_persistence_updates: u64,
    pub max_staleness_ns: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CovarianceLockStatus {
    pub has_lock: bool,
    pub target_in_fov: bool,
    pub persistence_met: bool,
    pub covariance_met: bool,
    pub fresh_enough: bool,
}

pub fn evaluate_covariance_lock(
    track: &ImmTrackState,
    target_in_fov: bool,
    now: SimTimeNs,
    criteria: &LockCriteria,
) -> CovarianceLockStatus {
    let persistence_met = track.update_count >= criteria.min_persistence_updates;
    let covariance_met = track.covariance_trace() <= criteria.max_covariance_trace;
    let fresh_enough = now.saturating_sub(track.last_update_time) <= criteria.max_staleness_ns;
    let has_lock = target_in_fov && persistence_met && covariance_met && fresh_enough;

    CovarianceLockStatus {
        has_lock,
        target_in_fov,
        persistence_met,
        covariance_met,
        fresh_enough,
    }
}
