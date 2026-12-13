use core_sim::classical_autonomy::{
    ApnGuidanceParams, MpcParams, ShooterBidInput, SpotterBidInput, allocate_spotters_and_shooters,
    compute_apn_accel_ned, compute_evasive_target_accel_ned, compute_mpc_pursuer_command,
};
use core_sim::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};
use core_sim::decentralized_tracker::{
    GatingParams, ImmTrackState, LockCriteria, TargetMeasurement, evaluate_covariance_lock,
};
use core_sim::delay_buffer::TimestampedDelayBuffer;
use core_sim::emergent_engagement::{EmergentEngagementConfig, EmergentEngagementEngine};
use core_sim::event_triggered_ctrl::{EventTriggerParams, EventTriggeredControllerState};
use core_sim::packets::CommsPacket;
use core_sim::rigid_body::{
    AeroAndMotorParams, ExternalEnvironmentLoads, GRAVITY_MPS2, InertiaTensorFrd, RigidBodyCommand,
    RigidBodyState, step_rigid_body_rk4,
};
use core_sim::rng::{AgentId, DeterministicRng};
use core_sim::scheduler::{DomainChannel, EventScheduler, SimEventKind};
use core_sim::sensors::PassiveBearingSensorParams;
use core_sim::state_hash::WorldState;
use core_sim::time::SimTimeNs;
use core_sim::world_entities::{
    AabbObstacle, InterceptorParams, InterceptorState, ObstacleId, ObstacleKind, ObstacleWorld3D,
    ProjectileId, step_interceptor_6dof,
};
use core_sim::zero_trust_comms::{
    CommsBusState, CommsLinkParams, OutboundMessage, TrafficPriority, dispatch_zero_trust_comms,
};

#[test]
fn emergent_spotter_shooter_decoy_split_projectile_emcon_and_ttlr() {
    let aero = AeroAndMotorParams {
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
    };
    let cfg = EmergentEngagementConfig {
        dt_ns: 20_000_000,
        spotter_id: AgentId(0),
        shooter_id: AgentId(1),
        target_id: AgentId(2),
        emcon_enabled: false,
        ci_fusion_enabled: true,
        decoy_split_enabled: true,
        intercept_radius_m: 12.0,
        max_engagement_range_m: 150.0,
        max_interceptors_per_shooter: 2,
        max_decoys_per_target: 3,
        aero,
        interceptor: core_sim::world_entities::InterceptorParams {
            mass_kg: 0.4,
            launch_delay_s: 0.0,
            burn_duration_s: 1.5,
            burn_thrust_n: 30.0,
            max_lateral_accel_mps2: 45.0,
            drag_coeff_kg_per_m: 0.002,
            max_lifetime_s: 4.0,
        },
        decoy: core_sim::world_entities::DecoyParams {
            mass_kg: 0.25,
            high_drag_coeff_kg_per_m: 1.8,
            divergent_accel_ned_mps2: WorldVec3 {
                north_m: -4.0,
                east_m: 6.0,
                down_m: -2.0,
            },
            max_lifetime_s: 3.0,
        },
        seeker: core_sim::sensors::SeekerParams {
            half_fov_rad: 1.2,
            max_range_m: 160.0,
            bearing_noise_std_rad: 0.005,
            min_signature_intensity: 0.001,
        },
        rf_sensor: PassiveBearingSensorParams {
            max_detection_range_m: 200.0,
            reference_snr_db_at_100m: 35.0,
            min_snr_db: 5.0,
            bearing_noise_std_rad: 0.01,
        },
        gating: GatingParams {
            max_innovation_sigma: 8.0,
            max_target_speed_mps: 80.0,
            decoy_decel_threshold_mps2: 20.0,
            decoy_bright_intensity_threshold: 50.0,
            process_pos_noise_m2_per_s: 0.2,
            cv_vel_noise_per_s: 0.2,
            evasive_vel_noise_per_s: 2.0,
        },
        lock_criteria: LockCriteria {
            max_covariance_trace: 200.0,
            min_persistence_updates: 1,
            max_staleness_ns: 200_000_000,
        },
        apn: ApnGuidanceParams {
            nav_constant: 3.5,
            target_accel_gain: 0.75,
            max_accel_mps2: 20.0,
            min_closing_speed_mps: 1.0,
        },
        comms_link: CommsLinkParams {
            max_bytes_per_interval: 1024,
            min_latency_ns: 10_000_000,
            jitter_span_ns: 2_000_000,
            p_good_to_bad: 0.05,
            p_bad_to_good: 0.5,
            drop_prob_good: 0.0,
            drop_prob_bad: 0.1,
            tx_power_per_packet_w: 2.0,
        },
        interceptor_init_speed_boost_mps: 18.0,
        decoy_deploy_speed_drop_mps: 6.0,
        decoy_radiant_intensity: 120.0,
        target_radiant_intensity: 20.0,
    };

    let occluder = ObstacleWorld3D::new(vec![AabbObstacle {
        id: ObstacleId(77),
        kind: ObstacleKind::TerrainBlock,
        min_ned_m: WorldVec3 {
            north_m: 35.0,
            east_m: -4.0,
            down_m: -30.0,
        },
        max_ned_m: WorldVec3 {
            north_m: 40.0,
            east_m: 4.0,
            down_m: -10.0,
        },
    }])
    .unwrap_or_else(|e| panic!("occluder: {e}"));

    let mut engine_a = EmergentEngagementEngine::new(0x9001, cfg, occluder)
        .unwrap_or_else(|e| panic!("engine_a: {e}"));
    let mut engine_b = EmergentEngagementEngine::new(
        0x9001,
        cfg,
        ObstacleWorld3D::new(vec![AabbObstacle {
            id: ObstacleId(77),
            kind: ObstacleKind::TerrainBlock,
            min_ned_m: WorldVec3 {
                north_m: 35.0,
                east_m: -4.0,
                down_m: -30.0,
            },
            max_ned_m: WorldVec3 {
                north_m: 40.0,
                east_m: 4.0,
                down_m: -10.0,
            },
        }])
        .unwrap_or_else(|e| panic!("occluder_b: {e}")),
    )
    .unwrap_or_else(|e| panic!("engine_b: {e}"));

    let sum_a = engine_a
        .run_for_ticks(45)
        .unwrap_or_else(|e| panic!("run_a: {e}"));
    let sum_b = engine_b
        .run_for_ticks(45)
        .unwrap_or_else(|e| panic!("run_b: {e}"));

    assert_eq!(sum_a.final_state_hash, sum_b.final_state_hash);
    assert!(sum_a.handoff_count > 0);
    assert!(sum_a.decoys_deployed > 0);
    assert!(sum_a.interceptors_fired > 0);
    assert!(sum_a.rf_triangulation_fixes > 0);
}

#[test]
fn multi_agent_closed_loop_spotters_shooters_and_6dof_target() {
    let aero = AeroAndMotorParams {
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
    };
    let hover_thrust = (aero.mass_kg * GRAVITY_MPS2) / aero.max_thrust_n;
    let empty_world = ObstacleWorld3D::new(Vec::new()).unwrap_or_else(|e| panic!("world: {e}"));

    // Agents: 0 = spotter, 1 = shooter, 2 = 6-DoF evading target.
    let mut world = WorldState::new(0x4004_0001, 3);
    world.agents[0].pos_ned_m = WorldVec3 {
        north_m: 15.0,
        east_m: 8.0,
        down_m: -20.0,
    };
    world.agents[0].thrust_norm = hover_thrust;

    world.agents[1].pos_ned_m = WorldVec3 {
        north_m: 0.0,
        east_m: 0.0,
        down_m: -20.0,
    };
    world.agents[1].vel_ned_mps = WorldVec3 {
        north_m: 14.0,
        east_m: 0.0,
        down_m: 0.0,
    };
    world.agents[1].thrust_norm = hover_thrust;

    world.agents[2].pos_ned_m = WorldVec3 {
        north_m: 55.0,
        east_m: 2.0,
        down_m: -20.0,
    };
    world.agents[2].vel_ned_mps = WorldVec3 {
        north_m: 8.0,
        east_m: 0.0,
        down_m: 0.0,
    };
    world.agents[2].thrust_norm = hover_thrust;

    let mut scheduler = EventScheduler::new();
    let _ = scheduler.schedule_periodic(
        DomainChannel::Physics1000Hz,
        SimTimeNs::ZERO,
        SimTimeNs(500_000_000),
    );
    let _ = scheduler.schedule_periodic(
        DomainChannel::Estimation100Hz,
        SimTimeNs::ZERO,
        SimTimeNs(500_000_000),
    );
    let _ = scheduler.schedule_periodic(
        DomainChannel::Perception20Hz,
        SimTimeNs::ZERO,
        SimTimeNs(500_000_000),
    );

    let gating = GatingParams {
        max_innovation_sigma: 5.0,
        max_target_speed_mps: 60.0,
        decoy_decel_threshold_mps2: 25.0,
        decoy_bright_intensity_threshold: 100.0,
        process_pos_noise_m2_per_s: 0.2,
        cv_vel_noise_per_s: 0.2,
        evasive_vel_noise_per_s: 2.0,
    };
    let mut shooter_track = ImmTrackState::new(
        2,
        SimTimeNs::ZERO,
        world.agents[2].pos_ned_m,
        world.agents[2].vel_ned_mps,
    );
    let mut target_self_track = ImmTrackState::new(
        99,
        SimTimeNs::ZERO,
        world.agents[2].pos_ned_m,
        world.agents[2].vel_ned_mps,
    );

    let mut comms_bus = CommsBusState::default();
    let mut comms_buf: TimestampedDelayBuffer<CommsPacket> =
        TimestampedDelayBuffer::new(64).unwrap_or_else(|_| unreachable!());
    let mut comms_rng = DeterministicRng::from_seed(0x4004_9999);
    let link_params = CommsLinkParams {
        max_bytes_per_interval: 1024,
        min_latency_ns: 10_000_000,
        jitter_span_ns: 5_000_000,
        p_good_to_bad: 0.1,
        p_bad_to_good: 0.5,
        drop_prob_good: 0.0,
        drop_prob_bad: 0.2,
        tx_power_per_packet_w: 1.5,
    };

    let apn = ApnGuidanceParams {
        nav_constant: 3.5,
        target_accel_gain: 0.7,
        max_accel_mps2: 18.0,
        min_closing_speed_mps: 1.0,
    };

    let mut shooter_cmd = RigidBodyCommand {
        target_thrust_norm: hover_thrust,
        target_omega_frd_rad_s: BodyVec3::default(),
        thrust_ceiling_scale: None,
    };
    let mut target_cmd = RigidBodyCommand {
        target_thrust_norm: hover_thrust,
        target_omega_frd_rad_s: BodyVec3::default(),
        thrust_ceiling_scale: None,
    };

    while let Some(ev) = scheduler.pop_next_until(SimTimeNs(500_000_000)) {
        let SimEventKind::PeriodicTick { channel } = ev.kind else {
            continue;
        };
        match channel {
            DomainChannel::Perception20Hz => {
                // Spotter 0 observes target and dispatches track packet through comms bus.
                let mut payload = Vec::with_capacity(24);
                payload.extend_from_slice(&world.agents[2].pos_ned_m.north_m.to_le_bytes());
                payload.extend_from_slice(&world.agents[2].pos_ned_m.east_m.to_le_bytes());
                payload.extend_from_slice(&world.agents[2].pos_ned_m.down_m.to_le_bytes());
                let _ = dispatch_zero_trust_comms(
                    &mut comms_bus,
                    &mut comms_buf,
                    &[OutboundMessage {
                        sender_id: AgentId(0),
                        tx_time: ev.due_time,
                        seq_no: ev.seq_id,
                        priority: TrafficPriority::LockCue,
                        payload_bytes: payload,
                    }],
                    world.agents[0].pos_ned_m,
                    &link_params,
                    &mut comms_rng,
                );
            }
            DomainChannel::Estimation100Hz => {
                for pkt in comms_buf.drain_ready(ev.due_time) {
                    if pkt.payload_bytes.len() >= 24
                        && let (Ok(bn), Ok(be), Ok(bd)) = (
                            pkt.payload_bytes[0..8].try_into(),
                            pkt.payload_bytes[8..16].try_into(),
                            pkt.payload_bytes[16..24].try_into(),
                        )
                    {
                        let pos = WorldVec3 {
                            north_m: f64::from_le_bytes(bn),
                            east_m: f64::from_le_bytes(be),
                            down_m: f64::from_le_bytes(bd),
                        };
                        let _ = shooter_track.update_gated(
                            &TargetMeasurement {
                                source_id: pkt.sender_id.0,
                                timestamp: ev.due_time,
                                pos_ned_m: pos,
                                vel_ned_mps: world.agents[2].vel_ned_mps,
                                pos_var_m2: 0.25,
                                vel_var_m2s2: 0.2,
                                radiant_intensity: 15.0,
                                oracle_spoof_tag: false,
                            },
                            &gating,
                        );
                    }
                }

                let acc_ned = compute_apn_accel_ned(
                    world.agents[1].pos_ned_m,
                    world.agents[1].vel_ned_mps,
                    &shooter_track,
                    WorldVec3::default(),
                    &apn,
                )
                .unwrap_or_else(|e| panic!("apn: {e}"));
                shooter_cmd = RigidBodyCommand {
                    target_thrust_norm: (hover_thrust + (acc_ned.north_m * 0.005)).clamp(0.2, 0.9),
                    target_omega_frd_rad_s: BodyVec3 {
                        forward_m: (-acc_ned.east_m * 0.04).clamp(-1.0, 1.0),
                        right_m: (acc_ned.north_m * 0.04).clamp(-1.0, 1.0),
                        down_m: 0.0,
                    },
                    thrust_ceiling_scale: None,
                };

                // Classical target self-estimator + 6-DoF evasive command.
                let _ = target_self_track.update_gated(
                    &TargetMeasurement {
                        source_id: 2,
                        timestamp: ev.due_time,
                        pos_ned_m: world.agents[2].pos_ned_m,
                        vel_ned_mps: world.agents[2].vel_ned_mps,
                        pos_var_m2: 0.1,
                        vel_var_m2s2: 0.1,
                        radiant_intensity: 10.0,
                        oracle_spoof_tag: false,
                    },
                    &gating,
                );
                let ev_acc = compute_evasive_target_accel_ned(
                    target_self_track.pos_ned_m,
                    target_self_track.vel_ned_mps,
                    &[world.agents[1].pos_ned_m],
                    &empty_world,
                    3.0,
                    ev.due_time.as_secs_f64(),
                );
                target_cmd = RigidBodyCommand {
                    target_thrust_norm: hover_thrust,
                    target_omega_frd_rad_s: BodyVec3 {
                        forward_m: (-ev_acc.east_m * 0.05).clamp(-1.2, 1.2),
                        right_m: (ev_acc.north_m * 0.05).clamp(-1.2, 1.2),
                        down_m: 0.0,
                    },
                    thrust_ceiling_scale: None,
                };
            }
            DomainChannel::Physics1000Hz => {
                let dt_s = 0.001;
                let sh_rb = RigidBodyState {
                    pos_ned_m: world.agents[1].pos_ned_m,
                    vel_ned_mps: world.agents[1].vel_ned_mps,
                    att_ned_to_frd: world.agents[1].att_ned_to_frd,
                    omega_frd_rad_s: world.agents[1].omega_frd_rad_s,
                    thrust_norm: world.agents[1].thrust_norm,
                    cmd_omega_frd_rad_s: world.agents[1].cmd_omega_frd_rad_s,
                };
                let sh_next = step_rigid_body_rk4(
                    sh_rb,
                    shooter_cmd,
                    ExternalEnvironmentLoads::default(),
                    &aero,
                    dt_s,
                )
                .unwrap_or_else(|e| panic!("shooter rk4: {e}"));
                world.agents[1].pos_ned_m = sh_next.pos_ned_m;
                world.agents[1].vel_ned_mps = sh_next.vel_ned_mps;
                world.agents[1].att_ned_to_frd = sh_next.att_ned_to_frd;
                world.agents[1].omega_frd_rad_s = sh_next.omega_frd_rad_s;
                world.agents[1].thrust_norm = sh_next.thrust_norm;

                let tg_rb = RigidBodyState {
                    pos_ned_m: world.agents[2].pos_ned_m,
                    vel_ned_mps: world.agents[2].vel_ned_mps,
                    att_ned_to_frd: world.agents[2].att_ned_to_frd,
                    omega_frd_rad_s: world.agents[2].omega_frd_rad_s,
                    thrust_norm: world.agents[2].thrust_norm,
                    cmd_omega_frd_rad_s: world.agents[2].cmd_omega_frd_rad_s,
                };
                let tg_next = step_rigid_body_rk4(
                    tg_rb,
                    target_cmd,
                    ExternalEnvironmentLoads::default(),
                    &aero,
                    dt_s,
                )
                .unwrap_or_else(|e| panic!("target rk4: {e}"));
                world.agents[2].pos_ned_m = tg_next.pos_ned_m;
                world.agents[2].vel_ned_mps = tg_next.vel_ned_mps;
                world.agents[2].att_ned_to_frd = tg_next.att_ned_to_frd;
                world.agents[2].omega_frd_rad_s = tg_next.omega_frd_rad_s;
                world.agents[2].thrust_norm = tg_next.thrust_norm;

                world.time = ev.due_time;
                world.tick_count = world.tick_count.saturating_add(1);
            }
            DomainChannel::Comms50Hz => {}
        }
    }

    let lock = evaluate_covariance_lock(
        &shooter_track,
        true,
        SimTimeNs(500_000_000),
        &LockCriteria {
            max_covariance_trace: 20.0,
            min_persistence_updates: 2,
            max_staleness_ns: 100_000_000,
        },
    );
    assert!(lock.has_lock);
    assert!(world.agents[1].pos_ned_m.north_m > 0.0);
    assert!(world.agents[2].pos_ned_m.north_m > 55.0);
}

#[test]
fn end_to_end_spotter_shooter_lock_and_interceptor_engagement() {
    let world = ObstacleWorld3D::new(vec![AabbObstacle {
        id: ObstacleId(1),
        kind: ObstacleKind::UrbanBuilding,
        min_ned_m: WorldVec3 {
            north_m: 120.0,
            east_m: -5.0,
            down_m: -40.0,
        },
        max_ned_m: WorldVec3 {
            north_m: 130.0,
            east_m: 5.0,
            down_m: 0.0,
        },
    }])
    .unwrap_or_else(|e| panic!("world: {e}"));

    let gating = GatingParams {
        max_innovation_sigma: 4.0,
        max_target_speed_mps: 60.0,
        decoy_decel_threshold_mps2: 25.0,
        decoy_bright_intensity_threshold: 100.0,
        process_pos_noise_m2_per_s: 0.2,
        cv_vel_noise_per_s: 0.2,
        evasive_vel_noise_per_s: 2.0,
    };

    let mut track = ImmTrackState::new(
        10,
        SimTimeNs(0),
        WorldVec3 {
            north_m: 60.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        WorldVec3 {
            north_m: 10.0,
            east_m: 0.0,
            down_m: 0.0,
        },
    );

    let mut target_pos = WorldVec3 {
        north_m: 60.0,
        east_m: 0.0,
        down_m: -20.0,
    };
    let mut target_vel = WorldVec3 {
        north_m: 10.0,
        east_m: 0.0,
        down_m: 0.0,
    };

    let mut shooter_body = RigidBodyState {
        pos_ned_m: WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        vel_ned_mps: WorldVec3 {
            north_m: 18.0,
            east_m: 0.0,
            down_m: 0.0,
        },
        att_ned_to_frd: UnitQuatNedToFrd::IDENTITY,
        omega_frd_rad_s: BodyVec3::default(),
        thrust_norm: (2.0 * GRAVITY_MPS2) / 40.0,
        cmd_omega_frd_rad_s: BodyVec3::default(),
    };

    let apn = ApnGuidanceParams {
        nav_constant: 3.5,
        target_accel_gain: 0.75,
        max_accel_mps2: 20.0,
        min_closing_speed_mps: 2.0,
    };
    let mpc = MpcParams {
        horizon_steps: 4,
        step_dt_s: 0.02,
        position_weight: 2.0,
        velocity_weight: 0.5,
        effort_weight: 0.1,
        obstacle_clearance_m: 5.0,
        obstacle_penalty_weight: 50.0,
        hover_thrust_norm: (2.0 * GRAVITY_MPS2) / 40.0,
        max_rate_rad_s: 2.0,
    };

    let mut fired_proj: Option<InterceptorState> = None;
    let proj_params = InterceptorParams {
        mass_kg: 0.4,
        launch_delay_s: 0.0,
        burn_duration_s: 1.5,
        burn_thrust_n: 30.0,
        max_lateral_accel_mps2: 45.0,
        drag_coeff_kg_per_m: 0.002,
        max_lifetime_s: 4.0,
    };

    let mut min_miss_distance_m = f64::INFINITY;

    for step in 1..=80_u64 {
        let t_ns = step * 20_000_000;
        let t_s = (t_ns as f64) * 1e-9;

        // Evade classically.
        let ev_acc = compute_evasive_target_accel_ned(
            target_pos,
            target_vel,
            &[shooter_body.pos_ned_m],
            &world,
            4.0,
            t_s,
        );
        target_vel.north_m += ev_acc.north_m * 0.02;
        target_vel.east_m += ev_acc.east_m * 0.02;
        target_vel.down_m += ev_acc.down_m * 0.02;
        target_pos.north_m += target_vel.north_m * 0.02;
        target_pos.east_m += target_vel.east_m * 0.02;
        target_pos.down_m += target_vel.down_m * 0.02;

        // Spotter feeds noisy track update to local IMM filter.
        let _ = track
            .update_gated(
                &TargetMeasurement {
                    source_id: 1,
                    timestamp: SimTimeNs(t_ns),
                    pos_ned_m: target_pos,
                    vel_ned_mps: target_vel,
                    pos_var_m2: 0.15,
                    vel_var_m2s2: 0.1,
                    radiant_intensity: 20.0,
                    oracle_spoof_tag: false,
                },
                &gating,
            )
            .unwrap_or_else(|e| panic!("track update: {e}"));

        let lock = evaluate_covariance_lock(
            &track,
            true,
            SimTimeNs(t_ns),
            &LockCriteria {
                max_covariance_trace: 10.0,
                min_persistence_updates: 2,
                max_staleness_ns: 100_000_000,
            },
        );

        let allocs = allocate_spotters_and_shooters(
            &[SpotterBidInput {
                spotter_id: AgentId(1),
                track_id: 10,
                pos_ned_m: WorldVec3 {
                    north_m: 10.0,
                    east_m: 5.0,
                    down_m: -22.0,
                },
                track_pos_ned_m: track.pos_ned_m,
                covariance_trace: track.covariance_trace(),
                remaining_energy_frac: 0.9,
            }],
            &[ShooterBidInput {
                shooter_id: AgentId(2),
                track_id: 10,
                pos_ned_m: shooter_body.pos_ned_m,
                track_pos_ned_m: track.pos_ned_m,
                lock_status: lock,
                remaining_energy_frac: 0.85,
                interceptors_available: if fired_proj.is_none() { 1 } else { 0 },
            }],
            200.0,
        );

        let apn_acc = compute_apn_accel_ned(
            shooter_body.pos_ned_m,
            shooter_body.vel_ned_mps,
            &track,
            ev_acc,
            &apn,
        )
        .unwrap_or_else(|e| panic!("apn failed: {e}"));
        let _mpc_cmd = compute_mpc_pursuer_command(&shooter_body, &track, apn_acc, &world, &mpc)
            .unwrap_or_else(|e| panic!("mpc failed: {e}"));

        shooter_body.vel_ned_mps.north_m += apn_acc.north_m * 0.02;
        shooter_body.vel_ned_mps.east_m += apn_acc.east_m * 0.02;
        shooter_body.vel_ned_mps.down_m += apn_acc.down_m * 0.02;
        shooter_body.pos_ned_m.north_m += shooter_body.vel_ned_mps.north_m * 0.02;
        shooter_body.pos_ned_m.east_m += shooter_body.vel_ned_mps.east_m * 0.02;
        shooter_body.pos_ned_m.down_m += shooter_body.vel_ned_mps.down_m * 0.02;

        if fired_proj.is_none() && allocs.iter().any(|a| a.fire_interceptor) {
            fired_proj = Some(InterceptorState {
                id: ProjectileId(1),
                shooter_id: AgentId(2),
                spawn_time: SimTimeNs(t_ns),
                age_s: 0.0,
                pos_ned_m: shooter_body.pos_ned_m,
                vel_ned_mps: WorldVec3 {
                    north_m: shooter_body.vel_ned_mps.north_m + 15.0,
                    east_m: shooter_body.vel_ned_mps.east_m,
                    down_m: shooter_body.vel_ned_mps.down_m,
                },
                att_ned_to_frd: UnitQuatNedToFrd::IDENTITY,
                omega_frd_rad_s: BodyVec3::default(),
                active: true,
            });
        }

        if let Some(mut p) = fired_proj
            && p.active
        {
            let to_target = WorldVec3 {
                north_m: (target_pos.north_m - p.pos_ned_m.north_m) * 4.0,
                east_m: (target_pos.east_m - p.pos_ned_m.east_m) * 4.0,
                down_m: (target_pos.down_m - p.pos_ned_m.down_m) * 4.0,
            };
            let (next_p, _hit) = step_interceptor_6dof(p, to_target, &world, &proj_params, 0.02)
                .unwrap_or_else(|e| panic!("proj step failed: {e}"));
            p = next_p;
            let miss = ((p.pos_ned_m.north_m - target_pos.north_m).powi(2)
                + (p.pos_ned_m.east_m - target_pos.east_m).powi(2)
                + (p.pos_ned_m.down_m - target_pos.down_m).powi(2))
            .sqrt();
            if miss < min_miss_distance_m {
                min_miss_distance_m = miss;
            }
            fired_proj = Some(p);
        }
    }

    assert!(fired_proj.is_some());
    assert!(min_miss_distance_m < 8.0);
}

#[test]
fn event_triggered_controller_suppresses_small_innovations() {
    let mut track = ImmTrackState::new(
        1,
        SimTimeNs(0),
        WorldVec3 {
            north_m: 50.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        WorldVec3::default(),
    );
    let init_cmd = RigidBodyCommand {
        target_thrust_norm: 0.5,
        target_omega_frd_rad_s: BodyVec3::default(),
        thrust_ceiling_scale: None,
    };
    let mut ctrl = EventTriggeredControllerState::new(SimTimeNs(0), &track, init_cmd);
    let params = EventTriggerParams {
        pos_innovation_threshold_m: 2.0,
        vel_innovation_threshold_mps: 1.5,
        max_hold_interval_ns: 1_000_000_000,
    };

    // Tiny shift (0.2m) should not trigger an update or comms transmission.
    track.pos_ned_m.north_m = 50.2;
    let d1 = ctrl
        .step(
            SimTimeNs(20_000_000),
            &track,
            RigidBodyCommand {
                target_thrust_norm: 0.7,
                target_omega_frd_rad_s: BodyVec3::default(),
                thrust_ceiling_scale: None,
            },
            &params,
        )
        .unwrap_or_else(|e| panic!("step 1: {e}"));
    assert!(!d1.triggered);
    assert!(!d1.transmit_comms);
    assert_eq!(d1.command.target_thrust_norm, 0.5);

    // Large shift (3.5m) exceeds threshold and triggers update + comms TX.
    track.pos_ned_m.north_m = 53.7;
    let d2 = ctrl
        .step(
            SimTimeNs(40_000_000),
            &track,
            RigidBodyCommand {
                target_thrust_norm: 0.7,
                target_omega_frd_rad_s: BodyVec3::default(),
                thrust_ceiling_scale: None,
            },
            &params,
        )
        .unwrap_or_else(|e| panic!("step 2: {e}"));
    assert!(d2.triggered);
    assert!(d2.transmit_comms);
    assert_eq!(d2.command.target_thrust_norm, 0.7);
}
