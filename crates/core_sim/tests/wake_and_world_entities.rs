use core_sim::atmosphere_wake::{
    AtmosphereParams, DrydenGustState, WakeEmitter, WakeParams, evaluate_wake_coupling,
    step_dryden_gust,
};
use core_sim::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};
use core_sim::rng::{AgentId, DeterministicRng};
use core_sim::time::SimTimeNs;
use core_sim::world_entities::{
    AabbObstacle, DecoyId, DecoyParams, InterceptorParams, InterceptorState, ObstacleId,
    ObstacleKind, ObstacleWorld3D, PhysicalDecoyState, ProjectileId, step_interceptor_6dof,
    step_physical_decoy,
};

#[test]
fn rotor_wake_induces_downwash_and_lift_deficit() {
    let wake_params = WakeParams {
        max_downwash_mps: 4.5,
        max_lift_deficit_n: 8.0,
        max_wake_torque_nm: 0.4,
        cone_spread_slope: 0.25,
        core_radius_m: 1.5,
        max_trail_length_m: 25.0,
    };

    // Emitter hovering at (0, 0, -20) with full thrust; follower below at (0, 0, -14) (+6m in NED down).
    let emitters = [WakeEmitter {
        emitter_id: AgentId(1),
        pos_ned_m: WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        vel_ned_mps: WorldVec3::default(),
        thrust_norm: 1.0,
    }];

    let in_wake = evaluate_wake_coupling(
        AgentId(2),
        WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -14.0,
        },
        &emitters,
        &wake_params,
    )
    .unwrap_or_else(|e| panic!("wake eval failed: {e}"));

    assert!(in_wake.induced_air_vel_ned_mps.down_m > 0.0);
    assert!(in_wake.induced_force_ned_n.down_m > 0.0);

    // Outside wake cone (far off to the east).
    let outside_wake = evaluate_wake_coupling(
        AgentId(2),
        WorldVec3 {
            north_m: 0.0,
            east_m: 40.0,
            down_m: -14.0,
        },
        &emitters,
        &wake_params,
    )
    .unwrap_or_else(|e| panic!("wake eval failed: {e}"));

    assert_eq!(outside_wake.induced_air_vel_ned_mps.down_m, 0.0);
    assert_eq!(outside_wake.induced_force_ned_n.down_m, 0.0);
}

#[test]
fn raycast_swept_collision_and_projectile_decoy_dynamics() {
    let world = ObstacleWorld3D::new(vec![AabbObstacle {
        id: ObstacleId(10),
        kind: ObstacleKind::UrbanBuilding,
        min_ned_m: WorldVec3 {
            north_m: 25.0,
            east_m: -10.0,
            down_m: -50.0,
        },
        max_ned_m: WorldVec3 {
            north_m: 35.0,
            east_m: 10.0,
            down_m: 0.0,
        },
    }])
    .unwrap_or_else(|e| panic!("world init failed: {e}"));

    // High-speed swept segment crossing the building slab from N=20 to N=40 in one step.
    let hit = world.check_segment_collision(
        WorldVec3 {
            north_m: 20.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        WorldVec3 {
            north_m: 40.0,
            east_m: 0.0,
            down_m: -20.0,
        },
    );
    assert!(hit.is_some());
    assert_eq!(
        hit.unwrap_or_else(|| unreachable!()).obstacle_id,
        ObstacleId(10)
    );

    // Interceptor with launch delay and finite burn.
    let proj_params = InterceptorParams {
        mass_kg: 0.4,
        launch_delay_s: 0.05,
        burn_duration_s: 0.5,
        burn_thrust_n: 25.0,
        max_lateral_accel_mps2: 40.0,
        drag_coeff_kg_per_m: 0.01,
        max_lifetime_s: 3.0,
    };
    let mut proj = InterceptorState {
        id: ProjectileId(1),
        shooter_id: AgentId(0),
        spawn_time: SimTimeNs::ZERO,
        age_s: 0.0,
        pos_ned_m: WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        vel_ned_mps: WorldVec3 {
            north_m: 15.0,
            east_m: 0.0,
            down_m: 0.0,
        },
        att_ned_to_frd: UnitQuatNedToFrd::IDENTITY,
        omega_frd_rad_s: BodyVec3::default(),
        active: true,
    };

    let mut hit = None;
    for _ in 0..120 {
        let (next_p, maybe_hit) = step_interceptor_6dof(
            proj,
            WorldVec3 {
                north_m: 0.0,
                east_m: 5.0,
                down_m: 0.0,
            },
            &world,
            &proj_params,
            0.01,
        )
        .unwrap_or_else(|e| panic!("proj step failed: {e}"));
        proj = next_p;
        if maybe_hit.is_some() {
            hit = maybe_hit;
            break;
        }
    }
    assert!(!proj.active);
    assert!(hit.is_some());

    // Decoy slows rapidly under high drag while peeling east.
    let decoy_params = DecoyParams {
        mass_kg: 0.2,
        high_drag_coeff_kg_per_m: 0.45,
        divergent_accel_ned_mps2: WorldVec3 {
            north_m: 0.0,
            east_m: 12.0,
            down_m: 0.0,
        },
        max_lifetime_s: 5.0,
    };
    let mut decoy = PhysicalDecoyState {
        id: DecoyId(7),
        deployer_id: AgentId(5),
        deploy_time: SimTimeNs::ZERO,
        age_s: 0.0,
        pos_ned_m: WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        vel_ned_mps: WorldVec3 {
            north_m: 25.0,
            east_m: 0.0,
            down_m: 0.0,
        },
        active: true,
    };

    for _ in 0..200 {
        let (next_d, _) = step_physical_decoy(decoy, &world, &decoy_params, 0.01)
            .unwrap_or_else(|e| panic!("decoy step failed: {e}"));
        decoy = next_d;
    }
    assert!(decoy.pos_ned_m.east_m > 1.0);
    assert!(decoy.vel_ned_mps.north_m < 10.0);

    // Deterministic Dryden gust check.
    let atmo = AtmosphereParams {
        base_wind_ned_mps: WorldVec3 {
            north_m: 3.0,
            east_m: -1.5,
            down_m: 0.0,
        },
        ref_altitude_down_m: -20.0,
        wind_shear_per_m_ned: WorldVec3 {
            north_m: 0.05,
            east_m: 0.0,
            down_m: 0.0,
        },
        gust_sigma_ned_mps: WorldVec3 {
            north_m: 1.2,
            east_m: 1.2,
            down_m: 0.6,
        },
        gust_length_scale_m: 25.0,
        gust_torque_sigma_frd_nm: BodyVec3 {
            forward_m: 0.05,
            right_m: 0.05,
            down_m: 0.01,
        },
    };
    let mut rng_a = DeterministicRng::from_seed(0x0D81_D001);
    let mut rng_b = DeterministicRng::from_seed(0x0D81_D001);
    let g_a = step_dryden_gust(DrydenGustState::default(), 10.0, &atmo, &mut rng_a, 0.01)
        .unwrap_or_else(|e| panic!("gust a failed: {e}"));
    let g_b = step_dryden_gust(DrydenGustState::default(), 10.0, &atmo, &mut rng_b, 0.01)
        .unwrap_or_else(|e| panic!("gust b failed: {e}"));
    assert_eq!(g_a, g_b);
}
