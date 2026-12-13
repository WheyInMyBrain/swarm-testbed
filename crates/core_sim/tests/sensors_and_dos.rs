use core_sim::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};
use core_sim::event_camera::{
    ComputeBudgetParams, ComputeMode, EventCameraParams, EventCameraState, StrobeAttackSource,
    enforce_compute_event_budget, step_event_camera,
};
use core_sim::packets::EventPolarity;
use core_sim::rng::{AgentId, DeterministicRng};
use core_sim::sensors::{
    GnssJammingZone, ImuCalibrationParams, ImuState, ImuStepInput, PassiveBearingSensorParams,
    RfEmissionEvent, SeekerParams, SeekerTargetCandidate, sense_passive_rf_bearings,
    sense_seeker_targets, step_gnss_sensor, step_imu_sensor,
};
use core_sim::time::SimTimeNs;
use core_sim::world_entities::{AabbObstacle, ObstacleId, ObstacleKind, ObstacleWorld3D};

#[test]
fn event_camera_strobe_dos_saturates_budget_and_adds_latency() {
    let params = EventCameraParams {
        sensor_id: 1,
        width: 64,
        height: 64,
        nominal_contrast_threshold_ln: 0.2,
        threshold_mismatch_std: 0.05,
        refractory_period_ns: 10_000,
        background_rate_hz_per_pixel: 0.0,
        hot_pixel_fraction: 0.0,
        hot_pixel_rate_hz: 0.0,
    };
    let mut init_rng = DeterministicRng::from_seed(0xE001_0001);
    let mut cam_state =
        EventCameraState::new(&params, &mut init_rng).unwrap_or_else(|e| panic!("init: {e}"));

    let log_img = vec![0.0_f64; 64 * 64];
    let strobes = [StrobeAttackSource {
        center_x: 32.0,
        center_y: 32.0,
        radius_px: 18.0,
        log_intensity_delta: 2.5,
        polarity: EventPolarity::On,
    }];

    let mut step_rng = DeterministicRng::from_seed(0xE002_0002);
    let mut batch = step_event_camera(
        &mut cam_state,
        &log_img,
        &strobes,
        &params,
        SimTimeNs(10_000_000),
        0.01,
        &mut step_rng,
    )
    .unwrap_or_else(|e| panic!("step: {e}"));

    assert!(batch.events.len() > 250);

    let budget = ComputeBudgetParams {
        low_watt_budget_w: 8.0,
        high_watt_budget_w: 24.0,
        max_events_low_watt: 120,
        max_events_high_watt: 500,
        base_processing_latency_ns: 500_000,
        overload_penalty_latency_ns: 4_500_000,
    };

    let res = enforce_compute_event_budget(&mut batch, ComputeMode::LowWattSparse, &budget)
        .unwrap_or_else(|e| panic!("budget: {e}"));

    assert_eq!(batch.events.len(), 120);
    assert!(res.dropped_excess_events > 0);
    assert_eq!(batch.dropped_count, res.dropped_excess_events);
    assert_eq!(res.processing_latency_ns, 5_000_000);
}

#[test]
fn seeker_occlusion_gnss_jamming_imu_and_rf_bearings() {
    let world = ObstacleWorld3D::new(vec![AabbObstacle {
        id: ObstacleId(1),
        kind: ObstacleKind::UrbanBuilding,
        min_ned_m: WorldVec3 {
            north_m: 15.0,
            east_m: -10.0,
            down_m: -40.0,
        },
        max_ned_m: WorldVec3 {
            north_m: 25.0,
            east_m: 10.0,
            down_m: 0.0,
        },
    }])
    .unwrap_or_else(|e| panic!("world: {e}"));

    // Target behind building at N=40 should be occluded from N=0.
    let seeker_params = SeekerParams {
        half_fov_rad: 0.6,
        max_range_m: 150.0,
        bearing_noise_std_rad: 0.002,
        min_signature_intensity: 0.001,
    };
    let mut seeker_rng = DeterministicRng::from_seed(0x5E01_0001);
    let occluded = sense_seeker_targets(
        WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        UnitQuatNedToFrd::IDENTITY,
        &[SeekerTargetCandidate {
            target_id: 99,
            pos_ned_m: WorldVec3 {
                north_m: 40.0,
                east_m: 0.0,
                down_m: -20.0,
            },
            radiant_intensity: 100.0,
            is_glare_source: false,
        }],
        &world,
        &seeker_params,
        SimTimeNs(20_000_000),
        &mut seeker_rng,
    );
    assert!(occluded.is_empty());

    // GNSS jamming outage inside high-severity zone.
    let mut gnss_rng = DeterministicRng::from_seed(0x6E01_0001);
    let zones = [GnssJammingZone {
        center_ned_m: WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        radius_m: 50.0,
        jamming_severity: 0.95,
        multipath_pos_std_m: 12.0,
    }];
    let jammed = step_gnss_sensor(
        WorldVec3 {
            north_m: 5.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        WorldVec3::default(),
        1.0,
        0.1,
        &zones,
        SimTimeNs(20_000_000),
        &mut gnss_rng,
    );
    assert!(jammed.is_none());

    // IMU random walk + sample.
    let mut imu_state = ImuState::default();
    let mut imu_rng = DeterministicRng::from_seed(0x1E01_0001);
    let imu_cfg = ImuCalibrationParams {
        accel_noise_std_mps2: 0.02,
        gyro_noise_std_rad_s: 0.002,
        accel_bias_rw_mps2_per_sqrt_s: 0.001,
        gyro_bias_rw_rad_s_per_sqrt_s: 0.0002,
        scale_error_std: 0.0005,
        vibration_coupling_gain: 0.05,
    };
    let sample = step_imu_sensor(
        &mut imu_state,
        ImuStepInput {
            true_accel_frd_mps2: BodyVec3 {
                forward_m: 0.0,
                right_m: 0.0,
                down_m: -9.81,
            },
            true_gyro_frd_rad_s: BodyVec3::default(),
            thrust_norm: 0.5,
            timestamp: SimTimeNs(1_000_000),
            dt_s: 0.001,
        },
        &imu_cfg,
        &mut imu_rng,
    )
    .unwrap_or_else(|e| panic!("imu: {e}"));
    assert!(sample.accel_frd_mps2.down_m.is_finite());

    // Passive RF bearing detection from an active emitter east of receiver.
    let mut rf_rng = DeterministicRng::from_seed(0x8F01_0001);
    let rf_cfg = PassiveBearingSensorParams {
        max_detection_range_m: 300.0,
        reference_snr_db_at_100m: 18.0,
        min_snr_db: 0.0,
        bearing_noise_std_rad: 0.005,
    };
    let bearings = sense_passive_rf_bearings(
        AgentId(1),
        WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        &[RfEmissionEvent {
            emitter_id: AgentId(2),
            pos_ned_m: WorldVec3 {
                north_m: 0.0,
                east_m: 80.0,
                down_m: -20.0,
            },
            tx_power_w: 5.0,
        }],
        &world,
        &rf_cfg,
        SimTimeNs(20_000_000),
        &mut rf_rng,
    );
    assert_eq!(bearings.len(), 1);
    // East in NED corresponds to azimuth around +pi/2 (~1.5708 rad).
    assert!((bearings[0].azimuth_rad.0 - std::f64::consts::FRAC_PI_2).abs() < 0.05);
}
