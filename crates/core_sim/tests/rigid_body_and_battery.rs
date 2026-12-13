use core_sim::battery_bus::{BatteryBusState, BatteryParams};
use core_sim::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};
use core_sim::rigid_body::{
    AeroAndMotorParams, ExternalEnvironmentLoads, GRAVITY_MPS2, InertiaTensorFrd, RigidBodyCommand,
    RigidBodyState, step_rigid_body_rk4,
};

fn default_aero_params() -> AeroAndMotorParams {
    AeroAndMotorParams {
        mass_kg: 2.0,
        inertia: InertiaTensorFrd {
            i_xx_kg_m2: 0.025,
            i_yy_kg_m2: 0.025,
            i_zz_kg_m2: 0.045,
        },
        max_thrust_n: 40.0,
        motor_tau_s: 0.03,
        max_thrust_slew_per_s: 20.0,
        rate_tau_s: 0.02,
        linear_drag_coeff: 0.1,
        quad_drag_coeff: 0.02,
        lift_coeff: 0.01,
        angular_damping_nms_rad: 0.005,
    }
}

fn default_battery_params() -> BatteryParams {
    BatteryParams {
        nominal_capacity_wh: 120.0,
        v_full_v: 25.2,
        v_empty_v: 19.8,
        internal_resistance_ohm: 0.18,
        min_bus_voltage_v: 14.0,
        sag_throttle_start_v: 22.0,
        sag_throttle_min_v: 18.0,
        min_thrust_ceiling_scale: 0.65,
        max_propulsion_w: 650.0,
    }
}

#[test]
fn hover_equilibrium_and_10k_step_quaternion_stability() {
    let params = default_aero_params();
    let hover_thrust_norm = (params.mass_kg * GRAVITY_MPS2) / params.max_thrust_n;

    let mut state = RigidBodyState {
        pos_ned_m: WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -30.0,
        },
        vel_ned_mps: WorldVec3::default(),
        att_ned_to_frd: UnitQuatNedToFrd::IDENTITY,
        omega_frd_rad_s: BodyVec3::default(),
        thrust_norm: hover_thrust_norm,
        cmd_omega_frd_rad_s: BodyVec3::default(),
    };

    let cmd = RigidBodyCommand {
        target_thrust_norm: hover_thrust_norm,
        target_omega_frd_rad_s: BodyVec3::default(),
        thrust_ceiling_scale: Some(1.0),
    };
    let env = ExternalEnvironmentLoads::default();
    let dt_s = 0.001; // 1000 Hz -> 10,000 steps = 10 seconds.

    for _ in 0..10_000 {
        state = step_rigid_body_rk4(state, cmd, env, &params, dt_s)
            .unwrap_or_else(|e| panic!("RK4 step failed: {e}"));
    }

    let q_norm = (state.att_ned_to_frd.w * state.att_ned_to_frd.w
        + state.att_ned_to_frd.x * state.att_ned_to_frd.x
        + state.att_ned_to_frd.y * state.att_ned_to_frd.y
        + state.att_ned_to_frd.z * state.att_ned_to_frd.z)
        .sqrt();
    assert!((q_norm - 1.0).abs() < 1e-12);
    assert!(state.att_ned_to_frd.w >= 0.0);
    assert!((state.pos_ned_m.down_m - (-30.0)).abs() < 1e-9);
    assert!(state.vel_ned_mps.down_m.abs() < 1e-9);
}

#[test]
fn motor_lag_slew_and_coupled_battery_voltage_sag_ceiling() {
    let aero = default_aero_params();
    let bat_params = default_battery_params();
    let mut bat_state =
        BatteryBusState::new(&bat_params).unwrap_or_else(|e| panic!("battery init failed: {e}"));

    let mut body = RigidBodyState {
        pos_ned_m: WorldVec3 {
            north_m: 0.0,
            east_m: 0.0,
            down_m: -25.0,
        },
        vel_ned_mps: WorldVec3::default(),
        att_ned_to_frd: UnitQuatNedToFrd::IDENTITY,
        omega_frd_rad_s: BodyVec3::default(),
        thrust_norm: 0.5,
        cmd_omega_frd_rad_s: BodyVec3::default(),
    };

    // Drain pack partially so open-circuit voltage is near sag threshold.
    bat_state.remaining_wh = 35.0;

    // Step under high thrust + heavy compute + active RF transmission.
    let load = bat_state
        .step_bus(1.0, 45.0, 15.0, &bat_params, 0.01)
        .unwrap_or_else(|e| panic!("bus step failed: {e}"));

    assert!(load.sagged_voltage_v < load.open_circuit_v);
    assert!(load.thrust_ceiling_scale < 1.0);

    let step1 = step_rigid_body_rk4(
        body,
        RigidBodyCommand {
            target_thrust_norm: 1.0,
            target_omega_frd_rad_s: BodyVec3 {
                forward_m: 0.5,
                right_m: 0.0,
                down_m: 0.0,
            },
            thrust_ceiling_scale: Some(load.thrust_ceiling_scale),
        },
        ExternalEnvironmentLoads::default(),
        &aero,
        0.001,
    )
    .unwrap_or_else(|e| panic!("step1 failed: {e}"));

    // Thrust cannot jump instantaneously due to motor lag + slew rate.
    assert!(step1.thrust_norm > body.thrust_norm);
    assert!(step1.thrust_norm < 1.0);

    // Run until thrust settles against the voltage-sag ceiling.
    body = step1;
    for _ in 0..2_000 {
        body = step_rigid_body_rk4(
            body,
            RigidBodyCommand {
                target_thrust_norm: 1.0,
                target_omega_frd_rad_s: BodyVec3::default(),
                thrust_ceiling_scale: Some(load.thrust_ceiling_scale),
            },
            ExternalEnvironmentLoads::default(),
            &aero,
            0.001,
        )
        .unwrap_or_else(|e| panic!("settle step failed: {e}"));
    }

    assert!((body.thrust_norm - load.thrust_ceiling_scale).abs() < 1e-3);
}
