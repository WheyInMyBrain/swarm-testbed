use std::fs;
use std::path::PathBuf;

use core_sim::config::{ConfigError, SimulationConfig};

#[test]
fn baseline_config_parses_and_validates() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let config_path = manifest_dir.join("../../configs/phase0_baseline.toml");
    let raw = fs::read_to_string(&config_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", config_path.display()));
    let cfg = SimulationConfig::from_toml_str(&raw)
        .unwrap_or_else(|e| panic!("invalid baseline config: {e}"));
    assert_eq!(cfg.schema_version, 1);
    assert_eq!(cfg.agent_count, 8);
    assert_eq!(cfg.rates.physics_hz, 1000);
}

#[test]
fn rejects_unsupported_schema_and_positive_ned_altitude() {
    let bad_version = r#"
        schema_version = 99
        scenario_name = "bad"
        master_seed = 1
        duration_ns = 1000000000
        agent_count = 2
        [buffers]
        imu_buffer_capacity = 8
        event_buffer_capacity = 8
        comms_buffer_capacity = 8
        [rates]
        physics_hz = 1000
        estimation_hz = 100
        perception_hz = 20
        comms_hz = 50
        [world_bounds]
        half_extent_north_m = 100.0
        half_extent_east_m = 100.0
        max_altitude_down_m = -50.0
    "#;
    assert!(matches!(
        SimulationConfig::from_toml_str(bad_version),
        Err(ConfigError::UnsupportedSchemaVersion {
            found: 99,
            expected: 1
        })
    ));

    let bad_alt = r#"
        schema_version = 1
        scenario_name = "bad_alt"
        master_seed = 1
        duration_ns = 1000000000
        agent_count = 2
        [buffers]
        imu_buffer_capacity = 8
        event_buffer_capacity = 8
        comms_buffer_capacity = 8
        [rates]
        physics_hz = 1000
        estimation_hz = 100
        perception_hz = 20
        comms_hz = 50
        [world_bounds]
        half_extent_north_m = 100.0
        half_extent_east_m = 100.0
        max_altitude_down_m = 25.0
    "#;
    assert!(matches!(
        SimulationConfig::from_toml_str(bad_alt),
        Err(ConfigError::InvalidValue {
            field: "world_bounds.max_altitude_down_m",
            ..
        })
    ));
}
