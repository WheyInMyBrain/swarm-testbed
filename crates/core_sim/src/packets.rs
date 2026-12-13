use serde::{Deserialize, Serialize};

use crate::coords::{BodyVec3, Radians};
use crate::rng::AgentId;
use crate::time::SimTimeNs;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImuSample {
    pub timestamp: SimTimeNs,
    pub accel_frd_mps2: BodyVec3,
    pub gyro_frd_rad_s: BodyVec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EventPolarity {
    On,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraEvent {
    pub x: u16,
    pub y: u16,
    pub timestamp: SimTimeNs,
    pub polarity: EventPolarity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventBatch {
    pub sensor_id: u32,
    pub capture_time: SimTimeNs,
    pub dropped_count: u64,
    pub events: Vec<CameraEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RfBearingDetection {
    pub timestamp: SimTimeNs,
    pub azimuth_rad: Radians,
    pub elevation_rad: Radians,
    pub snr_db: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensorPacket {
    pub agent_id: AgentId,
    pub delivery_time: SimTimeNs,
    pub imu: Option<ImuSample>,
    pub event_batch: Option<EventBatch>,
    pub rf_bearing: Option<RfBearingDetection>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommsPacket {
    pub sender_id: AgentId,
    pub tx_time: SimTimeNs,
    pub delivery_time: SimTimeNs,
    pub seq_no: u64,
    pub payload_bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActuatorCommand {
    pub agent_id: AgentId,
    pub command_time: SimTimeNs,
    /// Normalized collective thrust [0.0, 1.0].
    pub collective_thrust_norm: f64,
    /// Desired body angular rates in FRD [rad/s].
    pub body_rate_cmd_frd_rad_s: BodyVec3,
}
