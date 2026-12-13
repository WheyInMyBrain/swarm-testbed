use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::coords::WorldVec3;
use crate::decentralized_tracker::ImmTrackState;
use crate::rigid_body::RigidBodyCommand;
use crate::time::SimTimeNs;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum EventTriggerError {
    #[error("invalid event-triggered controller parameter '{param}'")]
    InvalidParameter { param: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EventTriggerParams {
    /// Position innovation threshold [m] above which a new control update & comms TX triggers.
    pub pos_innovation_threshold_m: f64,
    /// Velocity innovation threshold [m/s] above which an update triggers.
    pub vel_innovation_threshold_mps: f64,
    /// Maximum time [ns] allowed before forcing a periodic keepalive/refresh update.
    pub max_hold_interval_ns: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EventTriggeredControllerState {
    pub last_triggered_time: SimTimeNs,
    pub last_reported_pos_ned_m: WorldVec3,
    pub last_reported_vel_ned_mps: WorldVec3,
    pub active_command: RigidBodyCommand,
    pub triggered_updates: u64,
    pub skipped_updates: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EventTriggerDecision {
    pub triggered: bool,
    pub transmit_comms: bool,
    pub innovation_pos_m: f64,
    pub innovation_vel_mps: f64,
    pub command: RigidBodyCommand,
}

impl EventTriggeredControllerState {
    pub fn new(
        now: SimTimeNs,
        initial_track: &ImmTrackState,
        initial_cmd: RigidBodyCommand,
    ) -> Self {
        Self {
            last_triggered_time: now,
            last_reported_pos_ned_m: initial_track.pos_ned_m,
            last_reported_vel_ned_mps: initial_track.vel_ned_mps,
            active_command: initial_cmd,
            triggered_updates: 0,
            skipped_updates: 0,
        }
    }

    /// Evaluates whether estimation innovation exceeds threshold or max hold time expired.
    /// When below threshold, holds `active_command` and skips redundant transmission.
    pub fn step(
        &mut self,
        now: SimTimeNs,
        current_track: &ImmTrackState,
        candidate_command: RigidBodyCommand,
        params: &EventTriggerParams,
    ) -> Result<EventTriggerDecision, EventTriggerError> {
        if !params.pos_innovation_threshold_m.is_finite()
            || params.pos_innovation_threshold_m <= 0.0
            || !params.vel_innovation_threshold_mps.is_finite()
            || params.vel_innovation_threshold_mps <= 0.0
        {
            return Err(EventTriggerError::InvalidParameter {
                param: "event_trigger_params",
            });
        }

        let dp_n = current_track.pos_ned_m.north_m - self.last_reported_pos_ned_m.north_m;
        let dp_e = current_track.pos_ned_m.east_m - self.last_reported_pos_ned_m.east_m;
        let dp_d = current_track.pos_ned_m.down_m - self.last_reported_pos_ned_m.down_m;
        let inn_pos_m = (dp_n * dp_n + dp_e * dp_e + dp_d * dp_d).sqrt();

        let dv_n = current_track.vel_ned_mps.north_m - self.last_reported_vel_ned_mps.north_m;
        let dv_e = current_track.vel_ned_mps.east_m - self.last_reported_vel_ned_mps.east_m;
        let dv_d = current_track.vel_ned_mps.down_m - self.last_reported_vel_ned_mps.down_m;
        let inn_vel_mps = (dv_n * dv_n + dv_e * dv_e + dv_d * dv_d).sqrt();

        let elapsed_ns = now.saturating_sub(self.last_triggered_time);
        let exceeds_threshold = inn_pos_m >= params.pos_innovation_threshold_m
            || inn_vel_mps >= params.vel_innovation_threshold_mps;
        let keepalive_due =
            params.max_hold_interval_ns > 0 && elapsed_ns >= params.max_hold_interval_ns;

        if exceeds_threshold || keepalive_due {
            self.last_triggered_time = now;
            self.last_reported_pos_ned_m = current_track.pos_ned_m;
            self.last_reported_vel_ned_mps = current_track.vel_ned_mps;
            self.active_command = candidate_command;
            self.triggered_updates = self.triggered_updates.saturating_add(1);

            Ok(EventTriggerDecision {
                triggered: true,
                transmit_comms: true,
                innovation_pos_m: inn_pos_m,
                innovation_vel_mps: inn_vel_mps,
                command: candidate_command,
            })
        } else {
            self.skipped_updates = self.skipped_updates.saturating_add(1);
            Ok(EventTriggerDecision {
                triggered: false,
                transmit_comms: false,
                innovation_pos_m: inn_pos_m,
                innovation_vel_mps: inn_vel_mps,
                command: self.active_command,
            })
        }
    }
}
