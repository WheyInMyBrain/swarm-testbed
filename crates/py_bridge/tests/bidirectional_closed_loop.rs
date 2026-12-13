use py_bridge::{
    BatchedAeroParams, ClosedLoopInitConfig, ClosedLoopSession, ClosedLoopStepCommand, STATE_STRIDE,
};

fn make_session(seed: u64) -> ClosedLoopSession {
    let mut s0 = [0.0_f64; STATE_STRIDE];
    s0[2] = -20.0;
    s0[3] = 10.0;
    s0[6] = 1.0;
    s0[13] = 0.5;

    ClosedLoopSession::new(ClosedLoopInitConfig {
        seed,
        dt_ns: 20_000_000,
        initial_pursuer_state_14: s0,
        initial_target_pos_ned_m: [25.0, 0.0, -20.0],
        initial_target_vel_ned_mps: [9.0, 1.0, 0.0],
        wind_ned_mps: [2.0, -1.0, 0.2],
        initial_battery_wh: 95.0,
        strobe_active: true,
        gnss_jammed: true,
        decoy_and_byzantine_active: true,
        emcon_enabled: true,
        ci_fusion_enabled: true,
        anytime_compute: true,
        aero: BatchedAeroParams::default_quadrotor(),
    })
    .unwrap_or_else(|e| panic!("session init failed: {e}"))
}

#[test]
fn per_step_closed_loop_session_is_deterministic_and_advances_state() {
    let mut sess_a = make_session(777);
    let mut sess_b = make_session(777);

    let mut hashes_a = Vec::new();
    let mut hashes_b = Vec::new();

    for k in 1..=10 {
        let t_s = (k as f64) * 0.02;
        let tgt_p = [25.0 + 9.0 * t_s, 3.0 * t_s.sin(), -20.0];
        let tgt_v = [9.0, 3.0 * t_s.cos(), 0.0];
        let cmd = ClosedLoopStepCommand {
            target_thrust_norm: 0.52,
            roll_rate_cmd_rad_s: 0.05,
            pitch_rate_cmd_rad_s: -0.04,
            yaw_rate_cmd_rad_s: 0.02,
            discrete_action_id: (k % 6) as u32,
        };

        let obs_a = sess_a
            .step(cmd, tgt_p, tgt_v)
            .unwrap_or_else(|e| panic!("sess_a step {k}: {e}"));
        let obs_b = sess_b
            .step(cmd, tgt_p, tgt_v)
            .unwrap_or_else(|e| panic!("sess_b step {k}: {e}"));

        assert_eq!(obs_a.canonical_state_hash, obs_b.canonical_state_hash);
        assert_eq!(obs_a.pursuer_state_14, obs_b.pursuer_state_14);
        assert_eq!(obs_a.obs_16, obs_b.obs_16);
        assert!(obs_a.obs_16.iter().all(|v| v.is_finite()));
        hashes_a.push(obs_a.canonical_state_hash);
        hashes_b.push(obs_b.canonical_state_hash);
    }

    assert_eq!(hashes_a, hashes_b);
    assert!(sess_a.current_observation().energy_used_wh > 0.0);
    assert!(sess_a.current_observation().remaining_battery_wh < 95.0);
}
