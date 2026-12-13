use core_sim::atmosphere_wake::{AtmosphereParams, WakeParams};
use core_sim::battery_bus::BatteryParams;
use core_sim::coords::{BodyVec3, WorldVec3};
use core_sim::rigid_body::{AeroAndMotorParams, InertiaTensorFrd, RigidBodyCommand};
use core_sim::state_hash::{Phase1Config, WorldState};
use core_sim::world_entities::{
    AabbObstacle, CanyonGenParams, DecoyParams, ForestGenParams, InterceptorParams, ObstacleId,
    ObstacleKind, ObstacleWorld3D, UrbanCorridorGenParams,
};

fn sample_phase1_config() -> Phase1Config {
    Phase1Config {
        aero: AeroAndMotorParams {
            mass_kg: 2.0,
            inertia: InertiaTensorFrd {
                i_xx_kg_m2: 0.025,
                i_yy_kg_m2: 0.025,
                i_zz_kg_m2: 0.045,
            },
            max_thrust_n: 40.0,
            motor_tau_s: 0.02,
            max_thrust_slew_per_s: 25.0,
            rate_tau_s: 0.02,
            linear_drag_coeff: 0.1,
            quad_drag_coeff: 0.02,
            lift_coeff: 0.01,
            angular_damping_nms_rad: 0.005,
        },
        battery: BatteryParams {
            nominal_capacity_wh: 120.0,
            v_full_v: 25.2,
            v_empty_v: 19.8,
            internal_resistance_ohm: 0.15,
            min_bus_voltage_v: 14.0,
            sag_throttle_start_v: 22.0,
            sag_throttle_min_v: 18.0,
            min_thrust_ceiling_scale: 0.65,
            max_propulsion_w: 650.0,
        },
        atmosphere: AtmosphereParams {
            base_wind_ned_mps: WorldVec3 {
                north_m: 1.5,
                east_m: -0.5,
                down_m: 0.0,
            },
            ref_altitude_down_m: -20.0,
            wind_shear_per_m_ned: WorldVec3 {
                north_m: 0.02,
                east_m: 0.0,
                down_m: 0.0,
            },
            gust_sigma_ned_mps: WorldVec3 {
                north_m: 0.4,
                east_m: 0.4,
                down_m: 0.2,
            },
            gust_length_scale_m: 20.0,
            gust_torque_sigma_frd_nm: BodyVec3 {
                forward_m: 0.02,
                right_m: 0.02,
                down_m: 0.005,
            },
        },
        wake: WakeParams {
            max_downwash_mps: 3.0,
            max_lift_deficit_n: 6.0,
            max_wake_torque_nm: 0.2,
            cone_spread_slope: 0.2,
            core_radius_m: 1.5,
            max_trail_length_m: 20.0,
        },
        interceptor: InterceptorParams {
            mass_kg: 0.4,
            launch_delay_s: 0.05,
            burn_duration_s: 0.5,
            burn_thrust_n: 20.0,
            max_lateral_accel_mps2: 35.0,
            drag_coeff_kg_per_m: 0.01,
            max_lifetime_s: 3.0,
        },
        decoy: DecoyParams {
            mass_kg: 0.2,
            high_drag_coeff_kg_per_m: 0.4,
            divergent_accel_ned_mps2: WorldVec3 {
                north_m: 0.0,
                east_m: 10.0,
                down_m: 0.0,
            },
            max_lifetime_s: 4.0,
        },
        ground_down_m: 0.0,
    }
}

#[test]
fn procedural_canyon_urban_and_forest_generation_is_deterministic() {
    let canyon_a = ObstacleWorld3D::generate_canyon_corridor(&CanyonGenParams {
        seed: 42,
        corridor_length_north_m: 100.0,
        segment_step_north_m: 25.0,
        half_width_east_m: 15.0,
        wall_thickness_east_m: 5.0,
        wall_jitter_east_m: 1.5,
        floor_down_m: 0.0,
        rim_down_m: -60.0,
    })
    .unwrap_or_else(|e| panic!("canyon gen failed: {e}"));
    let canyon_b = ObstacleWorld3D::generate_canyon_corridor(&CanyonGenParams {
        seed: 42,
        corridor_length_north_m: 100.0,
        segment_step_north_m: 25.0,
        half_width_east_m: 15.0,
        wall_thickness_east_m: 5.0,
        wall_jitter_east_m: 1.5,
        floor_down_m: 0.0,
        rim_down_m: -60.0,
    })
    .unwrap_or_else(|e| panic!("canyon gen b failed: {e}"));
    assert_eq!(canyon_a.obstacle_count(), 8);
    assert_eq!(canyon_a.obstacle_count(), canyon_b.obstacle_count());

    let urban = ObstacleWorld3D::generate_urban_corridor(&UrbanCorridorGenParams {
        seed: 99,
        blocks_north: 3,
        blocks_east: 4,
        block_spacing_north_m: 30.0,
        block_spacing_east_m: 30.0,
        street_clearance_m: 10.0,
        ground_down_m: 0.0,
        min_roof_down_m: -20.0,
        max_roof_down_m: -50.0,
    })
    .unwrap_or_else(|e| panic!("urban gen failed: {e}"));
    assert_eq!(urban.obstacle_count(), 12);

    let forest = ObstacleWorld3D::generate_forest_columns(&ForestGenParams {
        seed: 123,
        trunk_count: 25,
        half_extent_north_m: 80.0,
        half_extent_east_m: 80.0,
        min_trunk_half_width_m: 0.4,
        max_trunk_half_width_m: 1.2,
        ground_down_m: 0.0,
        canopy_top_down_m: -35.0,
    })
    .unwrap_or_else(|e| panic!("forest gen failed: {e}"));
    assert_eq!(forest.obstacle_count(), 25);
}

#[test]
fn grazing_ray_along_obstacle_face_does_not_false_hit() {
    let world = ObstacleWorld3D::new(vec![AabbObstacle {
        id: ObstacleId(5),
        kind: ObstacleKind::TerrainBlock,
        min_ned_m: WorldVec3 {
            north_m: 10.0,
            east_m: 0.0,
            down_m: -30.0,
        },
        max_ned_m: WorldVec3 {
            north_m: 20.0,
            east_m: 10.0,
            down_m: -10.0,
        },
    }])
    .unwrap_or_else(|e| panic!("world creation failed: {e}"));

    // Ray grazes just outside the north face (`east_m = -0.5` along `+north_m`).
    let grazing_hit = world.raycast_first_hit(
        WorldVec3 {
            north_m: 0.0,
            east_m: -0.5,
            down_m: -20.0,
        },
        WorldVec3 {
            north_m: 1.0,
            east_m: 0.0,
            down_m: 0.0,
        },
        50.0,
    );
    assert!(grazing_hit.is_none());
}

#[test]
fn full_phase1_world_state_step_is_bit_exact_deterministic() {
    let cfg = sample_phase1_config();
    let world_obs = ObstacleWorld3D::generate_urban_corridor(&UrbanCorridorGenParams {
        seed: 777,
        blocks_north: 2,
        blocks_east: 2,
        block_spacing_north_m: 40.0,
        block_spacing_east_m: 40.0,
        street_clearance_m: 12.0,
        ground_down_m: 0.0,
        min_roof_down_m: -15.0,
        max_roof_down_m: -35.0,
    })
    .unwrap_or_else(|e| panic!("urban gen failed: {e}"));

    let run_once = |seed: u64| -> u64 {
        let mut w = WorldState::new(seed, 4);
        let cmds = vec![
            RigidBodyCommand {
                target_thrust_norm: 0.55,
                target_omega_frd_rad_s: BodyVec3::default(),
                thrust_ceiling_scale: None,
            };
            4
        ];
        let comp = vec![20.0; 4];
        let rf = vec![4.0; 4];

        for _ in 0..250 {
            let _ = w
                .step_phase1_tick(1_000_000, &cmds, &comp, &rf, &world_obs, &cfg)
                .unwrap_or_else(|e| panic!("phase1 step failed: {e}"));
        }
        w.canonical_hash()
    };

    let h1 = run_once(0xA1B2_C3D4);
    let h2 = run_once(0xA1B2_C3D4);
    assert_eq!(h1, h2);
}
