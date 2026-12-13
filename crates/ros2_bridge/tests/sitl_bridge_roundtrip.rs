use core_sim::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};
use core_sim::rigid_body::{
    AeroAndMotorParams, ExternalEnvironmentLoads, GRAVITY_MPS2, InertiaTensorFrd, RigidBodyState,
    step_rigid_body_rk4,
};
use core_sim::rng::AgentId;
use core_sim::time::SimTimeNs;
use ros2_bridge::sitl_bridge::{
    Px4OffboardSetpoint, SitlBridgeError, SitlClockSync, build_attitude_telemetry_from_body,
    decode_set_attitude_target_frame, encode_set_attitude_target_frame,
    step_px4_offboard_or_safe_hold, translate_px4_setpoint_to_command,
};

#[test]
fn px4_sitl_offboard_setpoint_flies_pursuer_with_clock_sync() {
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
    let mut body = RigidBodyState {
        pos_ned_m: WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -20.0,
        },
        vel_ned_mps: WorldVec3::default(),
        att_ned_to_frd: UnitQuatNedToFrd::IDENTITY,
        omega_frd_rad_s: BodyVec3::default(),
        thrust_norm: hover_thrust,
        cmd_omega_frd_rad_s: BodyVec3::default(),
    };

    let mut sync = SitlClockSync::new(SimTimeNs::ZERO, 100_000_000);

    for step_idx in 0..200_u64 {
        let sp = Px4OffboardSetpoint {
            agent_id: AgentId(0),
            stamp_ns: sync.px4_time_ns + step_idx * 5_000_000,
            armed: true,
            offboard_mode_active: true,
            roll_rate_frd_rad_s: 0.0,
            pitch_rate_frd_rad_s: 0.15,
            yaw_rate_frd_rad_s: 0.0,
            thrust_norm: hover_thrust + 0.02,
        };
        let cmd = translate_px4_setpoint_to_command(&sp, &mut sync)
            .unwrap_or_else(|e| panic!("setpoint translation failed: {e}"));
        body = step_rigid_body_rk4(body, cmd, ExternalEnvironmentLoads::default(), &aero, 0.005)
            .unwrap_or_else(|e| panic!("rk4 step failed: {e}"));
        sync.advance_sim_and_sitl(5_000_000);
        assert_eq!(sync.clock_skew_ns(), 100_000_000);
    }

    let telem = build_attitude_telemetry_from_body(&body, sync.sim_time);
    assert!(telem.q_ned_to_frd.w.is_finite());
    assert!(body.pos_ned_m.north_m.abs() > 0.0);
    assert!(body.pos_ned_m.down_m.is_finite());
}

#[test]
fn mavlink_framing_stale_rejection_and_heartbeat_safe_hold() {
    let sp1 = Px4OffboardSetpoint {
        agent_id: AgentId(1),
        stamp_ns: 50_000_000,
        armed: true,
        offboard_mode_active: true,
        roll_rate_frd_rad_s: 0.2,
        pitch_rate_frd_rad_s: -0.1,
        yaw_rate_frd_rad_s: 0.05,
        thrust_norm: 0.6,
    };

    let frame = encode_set_attitude_target_frame(1, 1, 7, &sp1);
    let decoded = decode_set_attitude_target_frame(&frame, AgentId(1))
        .unwrap_or_else(|e| panic!("decode: {e}"));
    assert!((decoded.roll_rate_frd_rad_s - 0.2).abs() < 1e-4);
    assert!(decoded.armed);
    assert!(decoded.offboard_mode_active);

    let mut sync = SitlClockSync::new(SimTimeNs(10_000_000), 10_000_000);
    let _ = translate_px4_setpoint_to_command(&decoded, &mut sync)
        .unwrap_or_else(|e| panic!("first setpoint: {e}"));

    // Out-of-order / stale stamp_ns must be rejected.
    let stale_err = translate_px4_setpoint_to_command(
        &Px4OffboardSetpoint {
            stamp_ns: 40_000_000,
            ..decoded
        },
        &mut sync,
    );
    assert!(matches!(
        stale_err,
        Err(SitlBridgeError::StaleOrOutOfOrderSetpoint { .. })
    ));

    // Advance past max_offboard_silence_ns (500ms) -> safe hold command returned.
    sync.advance_sim_and_sitl(600_000_000);
    let (hold_cmd, res) = step_px4_offboard_or_safe_hold(Some(&decoded), &mut sync);
    assert_eq!(hold_cmd.target_thrust_norm, 0.0);
    assert!(matches!(
        res,
        Err(SitlBridgeError::OffboardHeartbeatTimeout)
    ));
}
