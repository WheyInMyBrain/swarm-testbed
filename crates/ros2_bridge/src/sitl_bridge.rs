use core_sim::coords::{BodyVec3, UnitQuatNedToFrd};
use core_sim::rigid_body::{RigidBodyCommand, RigidBodyState};
use core_sim::rng::AgentId;
use core_sim::time::SimTimeNs;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MAVLINK_V2_STX: u8 = 0xFD;
pub const MAVLINK_MSG_ID_HEARTBEAT: u32 = 0;
pub const MAVLINK_MSG_ID_ATTITUDE: u32 = 30;
pub const MAVLINK_MSG_ID_SET_ATTITUDE_TARGET: u32 = 82;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SitlBridgeError {
    #[error("offboard setpoint rate below minimum heartbeat requirement")]
    OffboardHeartbeatTimeout,
    #[error("stale or out-of-order setpoint stamp_ns {stamp_ns} (last accepted {last_stamp_ns})")]
    StaleOrOutOfOrderSetpoint { stamp_ns: u64, last_stamp_ns: u64 },
    #[error("non-finite value in PX4 SITL offboard setpoint")]
    NonFiniteSetpoint,
    #[error("invalid MAVLink frame: {reason}")]
    InvalidMavlinkFrame { reason: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Px4OffboardSetpoint {
    pub agent_id: AgentId,
    pub stamp_ns: u64,
    pub armed: bool,
    pub offboard_mode_active: bool,
    /// Body roll rate around FRD +X [rad/s].
    pub roll_rate_frd_rad_s: f64,
    /// Body pitch rate around FRD +Y [rad/s].
    pub pitch_rate_frd_rad_s: f64,
    /// Body yaw rate around FRD +Z [rad/s].
    pub yaw_rate_frd_rad_s: f64,
    /// Normalized collective thrust in [0.0, 1.0].
    pub thrust_norm: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MavlinkAttitudeTelemetry {
    pub time_boot_ms: u32,
    pub q_ned_to_frd: UnitQuatNedToFrd,
    pub roll_speed_frd_rad_s: f32,
    pub pitch_speed_frd_rad_s: f32,
    pub yaw_speed_frd_rad_s: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SitlClockSync {
    pub sim_time: SimTimeNs,
    pub px4_time_ns: u64,
    pub last_setpoint_sim_time: Option<SimTimeNs>,
    pub last_setpoint_stamp_ns: Option<u64>,
    pub max_offboard_silence_ns: u64,
}

impl SitlClockSync {
    pub const fn new(initial_sim_time: SimTimeNs, initial_px4_time_ns: u64) -> Self {
        Self {
            sim_time: initial_sim_time,
            px4_time_ns: initial_px4_time_ns,
            last_setpoint_sim_time: None,
            last_setpoint_stamp_ns: None,
            max_offboard_silence_ns: 500_000_000,
        }
    }

    pub fn advance_sim_and_sitl(&mut self, dt_ns: u64) {
        self.sim_time = SimTimeNs(self.sim_time.0.saturating_add(dt_ns));
        self.px4_time_ns = self.px4_time_ns.saturating_add(dt_ns);
    }

    pub fn clock_skew_ns(&self) -> i128 {
        i128::from(self.px4_time_ns) - i128::from(self.sim_time.0)
    }

    pub fn is_heartbeat_timed_out(&self) -> bool {
        match self.last_setpoint_sim_time {
            Some(prev_t) => self.sim_time.saturating_sub(prev_t) > self.max_offboard_silence_ns,
            None => false,
        }
    }
}

pub const fn safe_hold_command() -> RigidBodyCommand {
    RigidBodyCommand {
        target_thrust_norm: 0.0,
        target_omega_frd_rad_s: BodyVec3 {
            forward_m: 0.0,
            right_m: 0.0,
            down_m: 0.0,
        },
        thrust_ceiling_scale: None,
    }
}

/// Translates an incoming offboard setpoint with strict ordering and heartbeat timeout checks.
/// If heartbeat silence exceeds `max_offboard_silence_ns`, automatically enters safe hold
/// and returns `Err(SitlBridgeError::OffboardHeartbeatTimeout)`.
pub fn translate_px4_setpoint_to_command(
    sp: &Px4OffboardSetpoint,
    sync: &mut SitlClockSync,
) -> Result<RigidBodyCommand, SitlBridgeError> {
    if !sp.roll_rate_frd_rad_s.is_finite()
        || !sp.pitch_rate_frd_rad_s.is_finite()
        || !sp.yaw_rate_frd_rad_s.is_finite()
        || !sp.thrust_norm.is_finite()
    {
        return Err(SitlBridgeError::NonFiniteSetpoint);
    }

    if sync.is_heartbeat_timed_out() {
        return Err(SitlBridgeError::OffboardHeartbeatTimeout);
    }

    if let Some(prev_stamp) = sync.last_setpoint_stamp_ns
        && sp.stamp_ns <= prev_stamp
    {
        return Err(SitlBridgeError::StaleOrOutOfOrderSetpoint {
            stamp_ns: sp.stamp_ns,
            last_stamp_ns: prev_stamp,
        });
    }

    sync.last_setpoint_sim_time = Some(sync.sim_time);
    sync.last_setpoint_stamp_ns = Some(sp.stamp_ns);

    if !sp.armed || !sp.offboard_mode_active {
        return Ok(safe_hold_command());
    }

    Ok(RigidBodyCommand {
        target_thrust_norm: sp.thrust_norm.clamp(0.0, 1.0),
        target_omega_frd_rad_s: BodyVec3 {
            forward_m: sp.roll_rate_frd_rad_s,
            right_m: sp.pitch_rate_frd_rad_s,
            down_m: sp.yaw_rate_frd_rad_s,
        },
        thrust_ceiling_scale: None,
    })
}

/// Convenience step helper that applies `safe_hold_command()` on heartbeat timeout so
/// simulation loops can transition cleanly without panicking.
pub fn step_px4_offboard_or_safe_hold(
    sp: Option<&Px4OffboardSetpoint>,
    sync: &mut SitlClockSync,
) -> (RigidBodyCommand, Result<(), SitlBridgeError>) {
    if sync.is_heartbeat_timed_out() {
        return (
            safe_hold_command(),
            Err(SitlBridgeError::OffboardHeartbeatTimeout),
        );
    }
    match sp {
        Some(setpoint) => match translate_px4_setpoint_to_command(setpoint, sync) {
            Ok(cmd) => (cmd, Ok(())),
            Err(err @ SitlBridgeError::OffboardHeartbeatTimeout) => (safe_hold_command(), Err(err)),
            Err(err) => (safe_hold_command(), Err(err)),
        },
        None => (safe_hold_command(), Ok(())),
    }
}

/// Encodes a compact MAVLink-v2-style frame for `SET_ATTITUDE_TARGET` (msg_id = 82).
/// Payload layout (24 bytes): `[roll_rate_f32, pitch_rate_f32, yaw_rate_f32, thrust_f32,
/// stamp_ms_u32, flags_u32]`.
pub fn encode_set_attitude_target_frame(
    sys_id: u8,
    comp_id: u8,
    seq: u8,
    sp: &Px4OffboardSetpoint,
) -> Vec<u8> {
    let mut payload = Vec::with_capacity(24);
    payload.extend_from_slice(&(sp.roll_rate_frd_rad_s as f32).to_le_bytes());
    payload.extend_from_slice(&(sp.pitch_rate_frd_rad_s as f32).to_le_bytes());
    payload.extend_from_slice(&(sp.yaw_rate_frd_rad_s as f32).to_le_bytes());
    payload.extend_from_slice(&(sp.thrust_norm.clamp(0.0, 1.0) as f32).to_le_bytes());
    let stamp_ms = (sp.stamp_ns / 1_000_000) as u32;
    payload.extend_from_slice(&stamp_ms.to_le_bytes());
    let flags: u32 = (u32::from(sp.armed)) | (u32::from(sp.offboard_mode_active) << 1);
    payload.extend_from_slice(&flags.to_le_bytes());

    let msg_id_bytes = MAVLINK_MSG_ID_SET_ATTITUDE_TARGET.to_le_bytes();
    let mut frame = Vec::with_capacity(10 + payload.len() + 2);
    frame.push(MAVLINK_V2_STX);
    frame.push(payload.len() as u8);
    frame.push(0); // incompat_flags
    frame.push(0); // compat_flags
    frame.push(seq);
    frame.push(sys_id);
    frame.push(comp_id);
    frame.push(msg_id_bytes[0]);
    frame.push(msg_id_bytes[1]);
    frame.push(msg_id_bytes[2]);
    frame.extend_from_slice(&payload);

    let checksum = crc16_mavlink_frame(&frame[1..]);
    frame.extend_from_slice(&checksum.to_le_bytes());
    frame
}

/// Decodes and validates a `SET_ATTITUDE_TARGET` frame back into a `Px4OffboardSetpoint`.
pub fn decode_set_attitude_target_frame(
    frame: &[u8],
    agent_id: AgentId,
) -> Result<Px4OffboardSetpoint, SitlBridgeError> {
    if frame.len() < 12 || frame[0] != MAVLINK_V2_STX {
        return Err(SitlBridgeError::InvalidMavlinkFrame {
            reason: "missing STX or truncated header",
        });
    }
    let payload_len = frame[1] as usize;
    if payload_len != 24 || frame.len() != 10 + payload_len + 2 {
        return Err(SitlBridgeError::InvalidMavlinkFrame {
            reason: "unexpected payload length for SET_ATTITUDE_TARGET",
        });
    }
    let msg_id = u32::from_le_bytes([frame[7], frame[8], frame[9], 0]);
    if msg_id != MAVLINK_MSG_ID_SET_ATTITUDE_TARGET {
        return Err(SitlBridgeError::InvalidMavlinkFrame {
            reason: "message id is not SET_ATTITUDE_TARGET",
        });
    }

    let expected_crc = crc16_mavlink_frame(&frame[1..10 + payload_len]);
    let actual_crc = u16::from_le_bytes([frame[10 + payload_len], frame[11 + payload_len]]);
    if expected_crc != actual_crc {
        return Err(SitlBridgeError::InvalidMavlinkFrame {
            reason: "CRC mismatch",
        });
    }

    let p = &frame[10..10 + payload_len];
    let read_f32 = |off: usize| -> Result<f32, SitlBridgeError> {
        let b: [u8; 4] = p.get(off..off + 4).and_then(|s| s.try_into().ok()).ok_or(
            SitlBridgeError::InvalidMavlinkFrame {
                reason: "out-of-bounds f32",
            },
        )?;
        Ok(f32::from_le_bytes(b))
    };
    let read_u32 = |off: usize| -> Result<u32, SitlBridgeError> {
        let b: [u8; 4] = p.get(off..off + 4).and_then(|s| s.try_into().ok()).ok_or(
            SitlBridgeError::InvalidMavlinkFrame {
                reason: "out-of-bounds u32",
            },
        )?;
        Ok(u32::from_le_bytes(b))
    };

    let roll_rate = f64::from(read_f32(0)?);
    let pitch_rate = f64::from(read_f32(4)?);
    let yaw_rate = f64::from(read_f32(8)?);
    let thrust_norm = f64::from(read_f32(12)?);
    let stamp_ms = read_u32(16)?;
    let flags = read_u32(20)?;

    if !roll_rate.is_finite()
        || !pitch_rate.is_finite()
        || !yaw_rate.is_finite()
        || !thrust_norm.is_finite()
    {
        return Err(SitlBridgeError::NonFiniteSetpoint);
    }

    Ok(Px4OffboardSetpoint {
        agent_id,
        stamp_ns: u64::from(stamp_ms).saturating_mul(1_000_000),
        armed: (flags & 1) != 0,
        offboard_mode_active: (flags & 2) != 0,
        roll_rate_frd_rad_s: roll_rate,
        pitch_rate_frd_rad_s: pitch_rate,
        yaw_rate_frd_rad_s: yaw_rate,
        thrust_norm,
    })
}

/// Builds an `ATTITUDE` (msg_id = 30) telemetry feedback snapshot from current `RigidBodyState`.
pub fn build_attitude_telemetry_from_body(
    body: &RigidBodyState,
    sim_time: SimTimeNs,
) -> MavlinkAttitudeTelemetry {
    MavlinkAttitudeTelemetry {
        time_boot_ms: (sim_time.0 / 1_000_000) as u32,
        q_ned_to_frd: body.att_ned_to_frd,
        roll_speed_frd_rad_s: body.omega_frd_rad_s.forward_m as f32,
        pitch_speed_frd_rad_s: body.omega_frd_rad_s.right_m as f32,
        yaw_speed_frd_rad_s: body.omega_frd_rad_s.down_m as f32,
    }
}

fn crc16_mavlink_frame(bytes: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in bytes {
        let mut tmp = u16::from(b) ^ (crc & 0x00FF);
        tmp ^= (tmp << 4) & 0x00FF;
        crc = (crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4);
    }
    crc
}

#[cfg(feature = "ros2")]
pub mod rclrs_adapter {
    use super::*;

    #[derive(Debug, Clone)]
    pub struct Ros2SitlBridgeConfig {
        pub node_name: String,
        pub setpoint_topic: String,
        pub attitude_topic: String,
    }

    /// Thin wrapper hook for `rclrs` node wiring when `--features ros2` is enabled.
    #[derive(Debug, Clone)]
    pub struct Ros2SitlBridgeHandle {
        pub config: Ros2SitlBridgeConfig,
        pub sync: SitlClockSync,
    }

    impl Ros2SitlBridgeHandle {
        pub fn new(config: Ros2SitlBridgeConfig, initial_sim_time: SimTimeNs) -> Self {
            Self {
                config,
                sync: SitlClockSync::new(initial_sim_time, initial_sim_time.0),
            }
        }
    }
}
