use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::state_hash::CanonicalHasher64;

pub const SUPPORTED_CONFIG_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimulationConfig {
    pub schema_version: u32,
    pub scenario_name: String,
    pub master_seed: u64,
    pub duration_ns: u64,
    pub agent_count: u32,
    pub buffers: BufferConfig,
    pub rates: RateConfig,
    pub world_bounds: WorldBoundsConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BufferConfig {
    pub imu_buffer_capacity: usize,
    pub event_buffer_capacity: usize,
    pub comms_buffer_capacity: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateConfig {
    pub physics_hz: u32,
    pub estimation_hz: u32,
    pub perception_hz: u32,
    pub comms_hz: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldBoundsConfig {
    pub half_extent_north_m: f64,
    pub half_extent_east_m: f64,
    pub max_altitude_down_m: f64, // Negative in NED (e.g., -500.0 = 500m up)
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ConfigError {
    #[error("unsupported config schema_version {found}; expected {expected}")]
    UnsupportedSchemaVersion { found: u32, expected: u32 },
    #[error("failed to parse TOML config: {message}")]
    ParseError { message: String },
    #[error("invalid config field '{field}': {reason}")]
    InvalidValue { field: &'static str, reason: String },
}

impl SimulationConfig {
    pub fn from_toml_str(toml_text: &str) -> Result<Self, ConfigError> {
        let cfg: Self = toml::from_str(toml_text).map_err(|e| ConfigError::ParseError {
            message: e.to_string(),
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.schema_version != SUPPORTED_CONFIG_SCHEMA_VERSION {
            return Err(ConfigError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: SUPPORTED_CONFIG_SCHEMA_VERSION,
            });
        }
        if self.scenario_name.trim().is_empty() {
            return Err(ConfigError::InvalidValue {
                field: "scenario_name",
                reason: "must not be empty".to_string(),
            });
        }
        if self.duration_ns == 0 {
            return Err(ConfigError::InvalidValue {
                field: "duration_ns",
                reason: "must be greater than 0".to_string(),
            });
        }
        if self.agent_count == 0 {
            return Err(ConfigError::InvalidValue {
                field: "agent_count",
                reason: "must be greater than 0".to_string(),
            });
        }
        if self.buffers.imu_buffer_capacity == 0
            || self.buffers.event_buffer_capacity == 0
            || self.buffers.comms_buffer_capacity == 0
        {
            return Err(ConfigError::InvalidValue {
                field: "buffers",
                reason: "all ring-buffer capacities must be greater than 0".to_string(),
            });
        }
        if self.rates.physics_hz == 0
            || self.rates.estimation_hz == 0
            || self.rates.perception_hz == 0
            || self.rates.comms_hz == 0
        {
            return Err(ConfigError::InvalidValue {
                field: "rates",
                reason: "all tick rates must be greater than 0 Hz".to_string(),
            });
        }
        if !self.world_bounds.half_extent_north_m.is_finite()
            || self.world_bounds.half_extent_north_m <= 0.0
        {
            return Err(ConfigError::InvalidValue {
                field: "world_bounds.half_extent_north_m",
                reason: "must be finite and greater than 0".to_string(),
            });
        }
        if !self.world_bounds.half_extent_east_m.is_finite()
            || self.world_bounds.half_extent_east_m <= 0.0
        {
            return Err(ConfigError::InvalidValue {
                field: "world_bounds.half_extent_east_m",
                reason: "must be finite and greater than 0".to_string(),
            });
        }
        if !self.world_bounds.max_altitude_down_m.is_finite()
            || self.world_bounds.max_altitude_down_m >= 0.0
        {
            return Err(ConfigError::InvalidValue {
                field: "world_bounds.max_altitude_down_m",
                reason: "must be negative (NED down axis) and finite".to_string(),
            });
        }
        Ok(())
    }

    /// Deterministic hash over validated fields for run metadata & reproducibility checks.
    pub fn canonical_hash(&self) -> u64 {
        let mut h = CanonicalHasher64::new();
        h.write_u32(self.schema_version);
        h.write_u64(self.master_seed);
        h.write_u64(self.duration_ns);
        h.write_u32(self.agent_count);
        h.write_u64(self.buffers.imu_buffer_capacity as u64);
        h.write_u64(self.buffers.event_buffer_capacity as u64);
        h.write_u64(self.buffers.comms_buffer_capacity as u64);
        h.write_u32(self.rates.physics_hz);
        h.write_u32(self.rates.estimation_hz);
        h.write_u32(self.rates.perception_hz);
        h.write_u32(self.rates.comms_hz);
        h.write_f64(self.world_bounds.half_extent_north_m);
        h.write_f64(self.world_bounds.half_extent_east_m);
        h.write_f64(self.world_bounds.max_altitude_down_m);
        h.write_u64(self.scenario_name.len() as u64);
        h.write_bytes(self.scenario_name.as_bytes());
        h.finish_u64()
    }
}
