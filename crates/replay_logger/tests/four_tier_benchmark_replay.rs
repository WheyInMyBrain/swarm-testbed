use core_sim::battery_bus::{BatteryBusState, BatteryParams};
use core_sim::classical_autonomy::{ApnGuidanceParams, compute_apn_accel_ned};
use core_sim::coords::WorldVec3;
use core_sim::decentralized_tracker::{
    GatingParams, ImmTrackState, PeerTrackReport, TargetMeasurement,
    fuse_tracks_covariance_intersection,
};
use core_sim::delay_buffer::TimestampedDelayBuffer;
use core_sim::event_camera::{
    ComputeBudgetParams, ComputeMode, EventCameraParams, EventCameraState, StrobeAttackSource,
    enforce_compute_event_budget, step_event_camera,
};
use core_sim::packets::{CommsPacket, EventPolarity};
use core_sim::rigid_body::GRAVITY_MPS2;
use core_sim::rng::{AgentId, DeterministicRng};
use core_sim::scheduler::{DomainChannel, EventScheduler, SimEventKind};
use core_sim::state_hash::WorldState;
use core_sim::time::SimTimeNs;
use core_sim::zero_trust_comms::{
    CommsBusState, CommsLinkParams, OutboundMessage, TrafficPriority, dispatch_zero_trust_comms,
};

#[test]
fn four_tier_core_sim_closed_loop_benchmark() {
    let tiers = [
        ("tier_1_nominal", false, false),
        ("tier_2_clutter_wake", false, false),
        ("tier_3_strobe_gnss_denial", true, true),
        ("tier_4_decoy_byzantine_sag", true, true),
    ];

    let ev_params = EventCameraParams {
        sensor_id: 1,
        width: 16,
        height: 16,
        nominal_contrast_threshold_ln: 0.22,
        threshold_mismatch_std: 0.05,
        refractory_period_ns: 20_000,
        background_rate_hz_per_pixel: 0.05,
        hot_pixel_fraction: 0.001,
        hot_pixel_rate_hz: 50.0,
    };
    let budget_params = ComputeBudgetParams {
        low_watt_budget_w: 6.0,
        high_watt_budget_w: 16.0,
        max_events_low_watt: 32,
        max_events_high_watt: 128,
        base_processing_latency_ns: 2_000_000,
        overload_penalty_latency_ns: 8_000_000,
    };
    let bat_params = BatteryParams {
        nominal_capacity_wh: 120.0,
        v_full_v: 25.2,
        v_empty_v: 19.8,
        internal_resistance_ohm: 0.04,
        min_bus_voltage_v: 16.0,
        sag_throttle_start_v: 21.0,
        sag_throttle_min_v: 17.5,
        min_thrust_ceiling_scale: 0.65,
        max_propulsion_w: 420.0,
    };

    for (tier_idx, (tier_name, strobe_on, gnss_jammed)) in tiers.iter().enumerate() {
        let mut world = WorldState::new(0x6000_0000 + (tier_idx as u64), 3);
        world.agents[0].pos_ned_m = WorldVec3 {
            north_m: 12.0,
            east_m: 6.0,
            down_m: -20.0,
        };
        world.agents[1].pos_ned_m = WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -20.0,
        };
        world.agents[1].vel_ned_mps = WorldVec3 {
            north_m: 12.0,
            east_m: 0.0,
            down_m: 0.0,
        };
        world.agents[2].pos_ned_m = WorldVec3 {
            north_m: 45.0,
            east_m: 1.0,
            down_m: -20.0,
        };
        world.agents[2].vel_ned_mps = WorldVec3 {
            north_m: 8.0,
            east_m: 0.0,
            down_m: 0.0,
        };

        let mut scheduler = EventScheduler::new();
        let _ = scheduler.schedule_periodic(
            DomainChannel::Estimation100Hz,
            SimTimeNs::ZERO,
            SimTimeNs(200_000_000),
        );
        let _ = scheduler.schedule_periodic(
            DomainChannel::Perception20Hz,
            SimTimeNs::ZERO,
            SimTimeNs(200_000_000),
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
        let mut track_a = ImmTrackState::new(
            2,
            SimTimeNs::ZERO,
            world.agents[2].pos_ned_m,
            world.agents[2].vel_ned_mps,
        );

        let mut rng = DeterministicRng::from_seed(0x6100_0000 + (tier_idx as u64));
        let mut ev_cam =
            EventCameraState::new(&ev_params, &mut rng).unwrap_or_else(|e| panic!("ev_cam: {e}"));
        let mut battery =
            BatteryBusState::new(&bat_params).unwrap_or_else(|e| panic!("battery: {e}"));
        let mut comms_bus = CommsBusState::default();
        let mut comms_buf: TimestampedDelayBuffer<CommsPacket> =
            TimestampedDelayBuffer::new(32).unwrap_or_else(|_| unreachable!());
        let link_params = CommsLinkParams {
            max_bytes_per_interval: 1024,
            min_latency_ns: 5_000_000,
            jitter_span_ns: 2_000_000,
            p_good_to_bad: 0.15,
            p_bad_to_good: 0.5,
            drop_prob_good: 0.0,
            drop_prob_bad: 0.25,
            tx_power_per_packet_w: 1.5,
        };
        let apn = ApnGuidanceParams {
            nav_constant: 3.5,
            target_accel_gain: 0.6,
            max_accel_mps2: 18.0,
            min_closing_speed_mps: 1.0,
        };

        let pixel_count = (ev_params.width as usize) * (ev_params.height as usize);
        let log_img = vec![1.0_f64; pixel_count];
        let mut hashes = Vec::new();

        while let Some(ev) = scheduler.pop_next_until(SimTimeNs(200_000_000)) {
            let SimEventKind::PeriodicTick { channel } = ev.kind else {
                continue;
            };
            match channel {
                DomainChannel::Perception20Hz => {
                    let strobes = if *strobe_on {
                        vec![StrobeAttackSource {
                            center_x: 8.0,
                            center_y: 8.0,
                            radius_px: 5.0,
                            log_intensity_delta: 4.5,
                            polarity: EventPolarity::On,
                        }]
                    } else {
                        Vec::new()
                    };
                    let mut batch = step_event_camera(
                        &mut ev_cam,
                        &log_img,
                        &strobes,
                        &ev_params,
                        ev.due_time,
                        0.05,
                        &mut rng,
                    )
                    .unwrap_or_else(|e| panic!("step_event_camera: {e}"));
                    let _ = enforce_compute_event_budget(
                        &mut batch,
                        ComputeMode::HighWattDiscrimination,
                        &budget_params,
                    )
                    .unwrap_or_else(|e| panic!("budget: {e}"));

                    let _ = dispatch_zero_trust_comms(
                        &mut comms_bus,
                        &mut comms_buf,
                        &[OutboundMessage {
                            sender_id: AgentId(0),
                            tx_time: ev.due_time,
                            seq_no: ev.seq_id,
                            priority: TrafficPriority::TrackUpdate,
                            payload_bytes: vec![1, 2, 3, 4],
                        }],
                        world.agents[0].pos_ned_m,
                        &link_params,
                        &mut rng,
                    );
                }
                DomainChannel::Estimation100Hz => {
                    let _ = comms_buf.drain_ready(ev.due_time);
                    world.agents[2].pos_ned_m.north_m += 0.08;
                    let jam_var = if *gnss_jammed { 1.2 } else { 0.1 };
                    let _ = track_a.update_gated(
                        &TargetMeasurement {
                            source_id: 1,
                            timestamp: ev.due_time,
                            pos_ned_m: world.agents[2].pos_ned_m,
                            vel_ned_mps: world.agents[2].vel_ned_mps,
                            pos_var_m2: jam_var,
                            vel_var_m2s2: jam_var,
                            radiant_intensity: 12.0,
                            oracle_spoof_tag: false,
                        },
                        &gating,
                    );

                    let peer = PeerTrackReport {
                        peer_id: AgentId(1),
                        timestamp: ev.due_time,
                        pos_ned_m: world.agents[2].pos_ned_m,
                        vel_ned_mps: world.agents[2].vel_ned_mps,
                        pos_var_m2: jam_var * 1.1,
                        vel_var_m2s2: jam_var * 1.1,
                    };
                    let (fused_track, _accepted) =
                        fuse_tracks_covariance_intersection(&track_a, &[peer], 0.5, 25.0)
                            .unwrap_or_else(|e| panic!("ci fusion: {e}"));

                    let acc = compute_apn_accel_ned(
                        world.agents[1].pos_ned_m,
                        world.agents[1].vel_ned_mps,
                        &fused_track,
                        WorldVec3::default(),
                        &apn,
                    )
                    .unwrap_or_default();
                    world.agents[1].vel_ned_mps.north_m += acc.north_m * 0.01;
                    world.agents[1].pos_ned_m.north_m += world.agents[1].vel_ned_mps.north_m * 0.01;

                    let hover = (2.0 * GRAVITY_MPS2) / 40.0;
                    let _ = battery
                        .step_bus(
                            hover,
                            budget_params.high_watt_budget_w,
                            1.5,
                            &bat_params,
                            0.01,
                        )
                        .unwrap_or_else(|e| panic!("battery step_bus: {e}"));

                    world.time = ev.due_time;
                    world.tick_count = world.tick_count.saturating_add(1);
                    hashes.push(world.canonical_hash());
                }
                DomainChannel::Physics1000Hz | DomainChannel::Comms50Hz => {}
            }
        }

        assert!(!hashes.is_empty(), "tier {tier_name} produced frames");
        assert!(battery.remaining_wh < bat_params.nominal_capacity_wh);
    }
}
