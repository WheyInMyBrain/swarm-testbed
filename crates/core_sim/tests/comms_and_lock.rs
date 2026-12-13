use core_sim::coords::{Radians, WorldVec3};
use core_sim::decentralized_tracker::{
    BearingObservation3D, GatingParams, ImmTrackState, LockCriteria, PeerTrackReport,
    TargetMeasurement, decode_peer_track_packet, evaluate_covariance_lock,
    fuse_tracks_covariance_intersection, triangulate_and_gate_bearings,
};
use core_sim::delay_buffer::TimestampedDelayBuffer;
use core_sim::packets::{CommsPacket, RfBearingDetection};
use core_sim::rng::{AgentId, DeterministicRng};
use core_sim::time::SimTimeNs;
use core_sim::zero_trust_comms::{
    ByzantineInjectedTrack, CommsBusState, CommsLinkParams, OutboundMessage, TrafficPriority,
    dispatch_zero_trust_comms, inject_byzantine_tracks,
};

#[test]
fn decoy_spoof_gating_byzantine_ci_and_lock() {
    let gating = GatingParams {
        max_innovation_sigma: 3.5,
        max_target_speed_mps: 60.0,
        decoy_decel_threshold_mps2: 18.0,
        decoy_bright_intensity_threshold: 50.0,
        process_pos_noise_m2_per_s: 0.5,
        cv_vel_noise_per_s: 0.4,
        evasive_vel_noise_per_s: 4.0,
    };

    let mut track = ImmTrackState::new(
        1,
        SimTimeNs(0),
        WorldVec3 {
            north_m: 100.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        WorldVec3 {
            north_m: 15.0,
            east_m: 0.0,
            down_m: 0.0,
        },
    );

    let accepted_true = track
        .update_gated(
            &TargetMeasurement {
                source_id: 10,
                timestamp: SimTimeNs(10_000_000),
                pos_ned_m: WorldVec3 {
                    north_m: 100.15,
                    east_m: 0.0,
                    down_m: -20.0,
                },
                vel_ned_mps: WorldVec3 {
                    north_m: 15.0,
                    east_m: 0.0,
                    down_m: 0.0,
                },
                pos_var_m2: 0.25,
                vel_var_m2s2: 0.1,
                radiant_intensity: 10.0,
                oracle_spoof_tag: false,
            },
            &gating,
        )
        .unwrap_or_else(|e| panic!("true update: {e}"));
    assert!(accepted_true);

    let rejected_decoy = track
        .update_gated(
            &TargetMeasurement {
                source_id: 10,
                timestamp: SimTimeNs(20_000_000),
                pos_ned_m: WorldVec3 {
                    north_m: 100.20,
                    east_m: 0.0,
                    down_m: -20.0,
                },
                vel_ned_mps: WorldVec3 {
                    north_m: 2.0,
                    east_m: 0.0,
                    down_m: 0.0,
                },
                pos_var_m2: 0.25,
                vel_var_m2s2: 0.1,
                radiant_intensity: 120.0,
                oracle_spoof_tag: false,
            },
            &gating,
        )
        .unwrap_or_else(|e| panic!("decoy update: {e}"));
    assert!(!rejected_decoy);

    let peers = [
        PeerTrackReport {
            peer_id: AgentId(2),
            timestamp: SimTimeNs(20_000_000),
            pos_ned_m: WorldVec3 {
                north_m: 100.3,
                east_m: 0.2,
                down_m: -20.0,
            },
            vel_ned_mps: WorldVec3 {
                north_m: 15.0,
                east_m: 0.0,
                down_m: 0.0,
            },
            pos_var_m2: 0.3,
            vel_var_m2s2: 0.2,
        },
        PeerTrackReport {
            peer_id: AgentId(3),
            timestamp: SimTimeNs(20_000_000),
            pos_ned_m: WorldVec3 {
                north_m: 100.25,
                east_m: -0.1,
                down_m: -20.0,
            },
            vel_ned_mps: WorldVec3 {
                north_m: 15.0,
                east_m: 0.0,
                down_m: 0.0,
            },
            pos_var_m2: 0.3,
            vel_var_m2s2: 0.2,
        },
        PeerTrackReport {
            peer_id: AgentId(4),
            timestamp: SimTimeNs(20_000_000),
            pos_ned_m: WorldVec3 {
                north_m: 600.0,
                east_m: 400.0,
                down_m: -80.0,
            },
            vel_ned_mps: WorldVec3 {
                north_m: -20.0,
                east_m: 0.0,
                down_m: 0.0,
            },
            pos_var_m2: 0.05,
            vel_var_m2s2: 0.05,
        },
    ];

    let (fused, accepted_peers) = fuse_tracks_covariance_intersection(&track, &peers, 0.5, 25.0)
        .unwrap_or_else(|e| panic!("CI fusion: {e}"));
    assert_eq!(accepted_peers, 2);
    assert!((fused.pos_ned_m.north_m - 100.25).abs() < 1.0);

    let mut locked_track = fused;
    locked_track.pos_var_m2 = 0.2;
    locked_track.vel_var_m2s2 = 0.1;
    locked_track.update_count = 5;

    let lock = evaluate_covariance_lock(
        &locked_track,
        true,
        SimTimeNs(30_000_000),
        &LockCriteria {
            max_covariance_trace: 5.0,
            min_persistence_updates: 3,
            max_staleness_ns: 50_000_000,
        },
    );
    assert!(lock.has_lock);
}

#[test]
fn comms_bitrate_cap_bursty_loss_and_byzantine_wire_decode() {
    let mut bus = CommsBusState::default();
    let mut inbox: TimestampedDelayBuffer<CommsPacket> =
        TimestampedDelayBuffer::new(32).unwrap_or_else(|_| unreachable!());
    let mut rng = DeterministicRng::from_seed(0xC003_0001);

    // Deterministic bitrate cap check: two 80B packets against 120B cap drops one.
    let cap_params = CommsLinkParams {
        max_bytes_per_interval: 120,
        min_latency_ns: 20_000_000,
        jitter_span_ns: 0,
        p_good_to_bad: 0.0,
        p_bad_to_good: 0.0,
        drop_prob_good: 0.0,
        drop_prob_bad: 0.0,
        tx_power_per_packet_w: 2.5,
    };

    let msgs = [
        OutboundMessage {
            sender_id: AgentId(1),
            tx_time: SimTimeNs(10_000_000),
            seq_no: 1,
            priority: TrafficPriority::LowTelemetry,
            payload_bytes: vec![1_u8; 80],
        },
        OutboundMessage {
            sender_id: AgentId(1),
            tx_time: SimTimeNs(10_000_000),
            seq_no: 2,
            priority: TrafficPriority::LockCue,
            payload_bytes: vec![2_u8; 80],
        },
    ];

    let report = dispatch_zero_trust_comms(
        &mut bus,
        &mut inbox,
        &msgs,
        WorldVec3 {
            north_m: 10.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        &cap_params,
        &mut rng,
    )
    .unwrap_or_else(|e| panic!("dispatch: {e}"));

    assert_eq!(report.queued_for_delivery, 1);
    assert_eq!(report.dropped_bitrate, 1);
    assert_eq!(report.rf_emissions.len(), 1);

    // Inject a Byzantine packet and decode it without reading the oracle flag.
    inject_byzantine_tracks(
        &mut inbox,
        &[ByzantineInjectedTrack {
            forged_sender_id: AgentId(9),
            inject_time: SimTimeNs(15_000_000),
            seq_no: 77,
            forged_pos_ned_m: WorldVec3 {
                north_m: 500.0,
                east_m: 500.0,
                down_m: -50.0,
            },
            forged_vel_ned_mps: WorldVec3::default(),
            is_byzantine_forged: true,
        }],
        10_000_000,
    );

    let delivered = inbox.drain_ready(SimTimeNs(100_000_000));
    let decoded: Vec<PeerTrackReport> = delivered
        .iter()
        .filter_map(decode_peer_track_packet)
        .collect();
    assert!(!decoded.is_empty());
}

#[test]
fn multi_bearing_3d_triangulation_rejects_spoofed_bearing() {
    // True target at North = 50m, East = 20m, Down = -20m.
    // Observer 1 at (0, 0, -20): azimuth = atan2(20, 50) ~= 0.3805 rad, elevation = 0.
    // Observer 2 at (0, 40, -20): azimuth = atan2(-20, 50) ~= -0.3805 rad, elevation = 0.
    // Observer 3 is spoofed, pointing sharply east (azimuth = +1.3 rad).
    let obs = [
        BearingObservation3D {
            observer_id: AgentId(1),
            observer_pos_ned_m: WorldVec3 {
                north_m: 0.0,
                east_m: 0.0,
                down_m: -20.0,
            },
            bearing: RfBearingDetection {
                timestamp: SimTimeNs(10_000_000),
                azimuth_rad: Radians(20.0_f64.atan2(50.0)),
                elevation_rad: Radians(0.0),
                snr_db: 15.0,
            },
        },
        BearingObservation3D {
            observer_id: AgentId(2),
            observer_pos_ned_m: WorldVec3 {
                north_m: 0.0,
                east_m: 40.0,
                down_m: -20.0,
            },
            bearing: RfBearingDetection {
                timestamp: SimTimeNs(10_000_000),
                azimuth_rad: Radians((-20.0_f64).atan2(50.0)),
                elevation_rad: Radians(0.0),
                snr_db: 14.0,
            },
        },
        BearingObservation3D {
            observer_id: AgentId(3),
            observer_pos_ned_m: WorldVec3 {
                north_m: 0.0,
                east_m: -20.0,
                down_m: -20.0,
            },
            bearing: RfBearingDetection {
                timestamp: SimTimeNs(10_000_000),
                azimuth_rad: Radians(1.3),
                elevation_rad: Radians(0.2),
                snr_db: 20.0,
            },
        },
    ];

    let est = triangulate_and_gate_bearings(&obs, 2.0, 5.0)
        .unwrap_or_else(|| panic!("triangulation failed"));
    assert_eq!(est.contributing_observers, 2);
    assert_eq!(est.rejected_spoofed_bearings, 1);
    assert!((est.pos_ned_m.north_m - 50.0).abs() < 1.0);
    assert!((est.pos_ned_m.east_m - 20.0).abs() < 1.0);
}
