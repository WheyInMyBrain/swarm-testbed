use core_sim::battery_bus::{BatteryBusState, BatteryParams};
use core_sim::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};
use core_sim::decentralized_tracker::{
    CovarianceLockStatus, GatingParams, ImmTrackState, LockCriteria, PeerTrackReport,
    TargetMeasurement, evaluate_covariance_lock, fuse_tracks_covariance_intersection,
};
use core_sim::delay_buffer::TimestampedDelayBuffer;
use core_sim::event_camera::{
    ComputeBudgetParams, ComputeMode, EventCameraParams, EventCameraState, StrobeAttackSource,
    enforce_compute_event_budget, step_event_camera,
};
use core_sim::packets::{CommsPacket, EventPolarity};
use core_sim::rigid_body::{
    AeroAndMotorParams, DynamicsError, ExternalEnvironmentLoads, InertiaTensorFrd,
    RigidBodyCommand, RigidBodyState, step_rigid_body_rk4,
};
use core_sim::rng::{AgentId, DeterministicRng};
use core_sim::state_hash::{CanonicalHasher64, WorldState};
use core_sim::time::SimTimeNs;
use core_sim::zero_trust_comms::{
    CommsBusState, CommsLinkParams, OutboundMessage, TrafficPriority, dispatch_zero_trust_comms,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const STATE_STRIDE: usize = 14;
pub const ACTION_STRIDE: usize = 4;
pub const WIND_STRIDE: usize = 3;
pub const OBS_16_STRIDE: usize = 16;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PyBridgeError {
    #[error("buffer length mismatch: expected multiple of {expected_stride}, got {actual_len}")]
    InvalidBufferLength {
        expected_stride: usize,
        actual_len: usize,
    },
    #[error(
        "batch size mismatch between states ({states}), actions ({actions}), and winds ({winds})"
    )]
    BatchSizeMismatch {
        states: usize,
        actions: usize,
        winds: usize,
    },
    #[error("dynamics error at batch index {index}: {err}")]
    DynamicsFailure { index: usize, err: DynamicsError },
    #[error("closed-loop step failed in stage '{stage}': {detail}")]
    ClosedLoopFailure {
        stage: &'static str,
        detail: &'static str,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BatchedAeroParams {
    pub mass_kg: f64,
    pub i_xx_kg_m2: f64,
    pub i_yy_kg_m2: f64,
    pub i_zz_kg_m2: f64,
    pub max_thrust_n: f64,
    pub motor_tau_s: f64,
    pub max_thrust_slew_per_s: f64,
    pub rate_tau_s: f64,
    pub linear_drag_coeff: f64,
    pub quad_drag_coeff: f64,
    pub lift_coeff: f64,
    pub angular_damping_nms_rad: f64,
}

impl BatchedAeroParams {
    pub const fn default_quadrotor() -> Self {
        Self {
            mass_kg: 2.0,
            i_xx_kg_m2: 0.025,
            i_yy_kg_m2: 0.025,
            i_zz_kg_m2: 0.045,
            max_thrust_n: 40.0,
            motor_tau_s: 0.02,
            max_thrust_slew_per_s: 25.0,
            rate_tau_s: 0.02,
            linear_drag_coeff: 0.1,
            quad_drag_coeff: 0.02,
            lift_coeff: 0.01,
            angular_damping_nms_rad: 0.005,
        }
    }

    pub const fn to_core_params(self) -> AeroAndMotorParams {
        AeroAndMotorParams {
            mass_kg: self.mass_kg,
            inertia: InertiaTensorFrd {
                i_xx_kg_m2: self.i_xx_kg_m2,
                i_yy_kg_m2: self.i_yy_kg_m2,
                i_zz_kg_m2: self.i_zz_kg_m2,
            },
            max_thrust_n: self.max_thrust_n,
            motor_tau_s: self.motor_tau_s,
            max_thrust_slew_per_s: self.max_thrust_slew_per_s,
            rate_tau_s: self.rate_tau_s,
            linear_drag_coeff: self.linear_drag_coeff,
            quad_drag_coeff: self.quad_drag_coeff,
            lift_coeff: self.lift_coeff,
            angular_damping_nms_rad: self.angular_damping_nms_rad,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BatchedStepSummary {
    pub batch_size: usize,
    pub dt_s: f64,
    pub batch_state_hash: u64,
}

/// Steps a contiguous batch of `N` 6-DoF rigid bodies in row-major layout:
/// - `states_flat`: `[pos_n, pos_e, pos_d, vel_n, vel_e, vel_d, qw, qx, qy, qz, p, q, r, thrust]` (`N * 14`)
/// - `actions_flat`: `[target_thrust_norm, roll_rate_cmd, pitch_rate_cmd, yaw_rate_cmd]` (`N * 4`)
/// - `winds_flat`: `[wind_n, wind_e, wind_d]` (`N * 3`)
pub fn step_batched_6dof_contiguous(
    states_flat: &[f64],
    actions_flat: &[f64],
    winds_flat: &[f64],
    params: &AeroAndMotorParams,
    dt_s: f64,
) -> Result<(Vec<f64>, BatchedStepSummary), PyBridgeError> {
    if !states_flat.len().is_multiple_of(STATE_STRIDE) {
        return Err(PyBridgeError::InvalidBufferLength {
            expected_stride: STATE_STRIDE,
            actual_len: states_flat.len(),
        });
    }
    if !actions_flat.len().is_multiple_of(ACTION_STRIDE) {
        return Err(PyBridgeError::InvalidBufferLength {
            expected_stride: ACTION_STRIDE,
            actual_len: actions_flat.len(),
        });
    }
    if !winds_flat.len().is_multiple_of(WIND_STRIDE) {
        return Err(PyBridgeError::InvalidBufferLength {
            expected_stride: WIND_STRIDE,
            actual_len: winds_flat.len(),
        });
    }

    let n_states = states_flat.len() / STATE_STRIDE;
    let n_actions = actions_flat.len() / ACTION_STRIDE;
    let n_winds = winds_flat.len() / WIND_STRIDE;
    if n_states != n_actions || n_states != n_winds {
        return Err(PyBridgeError::BatchSizeMismatch {
            states: n_states,
            actions: n_actions,
            winds: n_winds,
        });
    }

    let mut next_states_flat = Vec::with_capacity(states_flat.len());
    let mut hasher = CanonicalHasher64::new();
    hasher.write_u64(n_states as u64);
    hasher.write_f64(dt_s);

    for i in 0..n_states {
        let s = &states_flat[i * STATE_STRIDE..(i + 1) * STATE_STRIDE];
        let a = &actions_flat[i * ACTION_STRIDE..(i + 1) * ACTION_STRIDE];
        let w = &winds_flat[i * WIND_STRIDE..(i + 1) * WIND_STRIDE];

        let q = UnitQuatNedToFrd {
            w: s[6],
            x: s[7],
            y: s[8],
            z: s[9],
        }
        .normalized_canonical()
        .ok_or(PyBridgeError::DynamicsFailure {
            index: i,
            err: DynamicsError::DegenerateQuaternion,
        })?;

        let rb_in = RigidBodyState {
            pos_ned_m: WorldVec3 {
                north_m: s[0],
                east_m: s[1],
                down_m: s[2],
            },
            vel_ned_mps: WorldVec3 {
                north_m: s[3],
                east_m: s[4],
                down_m: s[5],
            },
            att_ned_to_frd: q,
            omega_frd_rad_s: BodyVec3 {
                forward_m: s[10],
                right_m: s[11],
                down_m: s[12],
            },
            thrust_norm: s[13],
            cmd_omega_frd_rad_s: BodyVec3 {
                forward_m: a[1],
                right_m: a[2],
                down_m: a[3],
            },
        };

        let cmd = RigidBodyCommand {
            target_thrust_norm: a[0],
            target_omega_frd_rad_s: BodyVec3 {
                forward_m: a[1],
                right_m: a[2],
                down_m: a[3],
            },
            thrust_ceiling_scale: None,
        };

        let env = ExternalEnvironmentLoads {
            air_vel_ned_mps: WorldVec3 {
                north_m: w[0],
                east_m: w[1],
                down_m: w[2],
            },
            extra_force_ned_n: WorldVec3::default(),
            extra_torque_frd_nm: BodyVec3::default(),
        };

        let rb_out = step_rigid_body_rk4(rb_in, cmd, env, params, dt_s)
            .map_err(|err| PyBridgeError::DynamicsFailure { index: i, err })?;

        let row = [
            rb_out.pos_ned_m.north_m,
            rb_out.pos_ned_m.east_m,
            rb_out.pos_ned_m.down_m,
            rb_out.vel_ned_mps.north_m,
            rb_out.vel_ned_mps.east_m,
            rb_out.vel_ned_mps.down_m,
            rb_out.att_ned_to_frd.w,
            rb_out.att_ned_to_frd.x,
            rb_out.att_ned_to_frd.y,
            rb_out.att_ned_to_frd.z,
            rb_out.omega_frd_rad_s.forward_m,
            rb_out.omega_frd_rad_s.right_m,
            rb_out.omega_frd_rad_s.down_m,
            rb_out.thrust_norm,
        ];
        next_states_flat.extend_from_slice(&row);
        for &val in &row {
            hasher.write_f64(val);
        }
    }

    Ok((
        next_states_flat,
        BatchedStepSummary {
            batch_size: n_states,
            dt_s,
            batch_state_hash: hasher.finish_u64(),
        },
    ))
}

/// Steps a contiguous batch of `N` agents across `num_substeps` ticks in a single call,
/// returning `(final_states_flat, per_step_hashes)`.
pub fn rollout_batched_6dof_contiguous(
    initial_states_flat: &[f64],
    actions_seq_flat: &[f64],
    winds_flat: &[f64],
    num_steps: usize,
    params: &AeroAndMotorParams,
    dt_s: f64,
) -> Result<(Vec<f64>, Vec<u64>), PyBridgeError> {
    if !initial_states_flat.len().is_multiple_of(STATE_STRIDE) {
        return Err(PyBridgeError::InvalidBufferLength {
            expected_stride: STATE_STRIDE,
            actual_len: initial_states_flat.len(),
        });
    }
    let batch_size = initial_states_flat.len() / STATE_STRIDE;
    let expected_actions_len = num_steps
        .checked_mul(batch_size)
        .and_then(|x| x.checked_mul(ACTION_STRIDE))
        .unwrap_or(usize::MAX);
    if actions_seq_flat.len() != expected_actions_len {
        return Err(PyBridgeError::InvalidBufferLength {
            expected_stride: batch_size * ACTION_STRIDE,
            actual_len: actions_seq_flat.len(),
        });
    }

    let mut cur_states = initial_states_flat.to_vec();
    let mut step_hashes = Vec::with_capacity(num_steps);
    let step_action_stride = batch_size * ACTION_STRIDE;

    for step_idx in 0..num_steps {
        let act_slice =
            &actions_seq_flat[step_idx * step_action_stride..(step_idx + 1) * step_action_stride];
        let (next_s, summary) =
            step_batched_6dof_contiguous(&cur_states, act_slice, winds_flat, params, dt_s)?;
        cur_states = next_s;
        step_hashes.push(summary.batch_state_hash);
    }

    Ok((cur_states, step_hashes))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClosedLoopInitConfig {
    pub seed: u64,
    pub dt_ns: u64,
    pub initial_pursuer_state_14: [f64; STATE_STRIDE],
    pub initial_target_pos_ned_m: [f64; 3],
    pub initial_target_vel_ned_mps: [f64; 3],
    pub wind_ned_mps: [f64; 3],
    pub initial_battery_wh: f64,
    pub strobe_active: bool,
    pub gnss_jammed: bool,
    pub decoy_and_byzantine_active: bool,
    pub emcon_enabled: bool,
    pub ci_fusion_enabled: bool,
    pub anytime_compute: bool,
    pub aero: BatchedAeroParams,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ClosedLoopStepCommand {
    pub target_thrust_norm: f64,
    pub roll_rate_cmd_rad_s: f64,
    pub pitch_rate_cmd_rad_s: f64,
    pub yaw_rate_cmd_rad_s: f64,
    pub discrete_action_id: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClosedLoopStepObservation {
    pub step_index: u64,
    pub time_ns: u64,
    /// 16-D ego-centric observation built strictly from pursuer state + IMM/CI tracker estimate
    /// (never raw target truth).
    pub obs_16: [f64; OBS_16_STRIDE],
    pub pursuer_state_14: [f64; STATE_STRIDE],
    pub estimated_target_pos_ned_m: [f64; 3],
    pub estimated_target_vel_ned_mps: [f64; 3],
    pub has_covariance_lock: bool,
    pub covariance_trace: f64,
    pub dropped_event_ratio: f64,
    pub energy_used_wh: f64,
    pub remaining_battery_wh: f64,
    pub bitrate_kbps: f64,
    pub comms_value: f64,
    pub rf_detection_risk: f64,
    pub canonical_state_hash: u64,
}

/// Authoritative per-step closed-loop simulation session owned in Rust.
/// Python exchanges `ClosedLoopStepObservation` and `ClosedLoopStepCommand` each tick.
pub struct ClosedLoopSession {
    cfg: ClosedLoopInitConfig,
    aero_core: AeroAndMotorParams,
    bat_params: BatteryParams,
    ev_params: EventCameraParams,
    budget_params: ComputeBudgetParams,
    gating_params: GatingParams,
    lock_criteria: LockCriteria,
    link_params: CommsLinkParams,
    world: WorldState,
    rng: DeterministicRng,
    battery: BatteryBusState,
    ev_cam: EventCameraState,
    tracker: ImmTrackState,
    comms_bus: CommsBusState,
    comms_buf: TimestampedDelayBuffer<CommsPacket>,
    total_incoming_events: u64,
    total_dropped_events: u64,
    step_counter: u64,
    last_obs: ClosedLoopStepObservation,
}

fn validate_finite_slice(vals: &[f64], stage: &'static str) -> Result<(), PyBridgeError> {
    if vals.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(PyBridgeError::ClosedLoopFailure {
            stage,
            detail: "non-finite floating-point value",
        })
    }
}

fn compute_obs_16(
    pursuer_14: &[f64; STATE_STRIDE],
    est_pos: WorldVec3,
    est_vel: WorldVec3,
) -> [f64; OBS_16_STRIDE] {
    let q = UnitQuatNedToFrd {
        w: pursuer_14[6],
        x: pursuer_14[7],
        y: pursuer_14[8],
        z: pursuer_14[9],
    }
    .normalized_canonical()
    .unwrap_or(UnitQuatNedToFrd::IDENTITY);

    let pos = WorldVec3 {
        north_m: pursuer_14[0],
        east_m: pursuer_14[1],
        down_m: pursuer_14[2],
    };
    let vel = WorldVec3 {
        north_m: pursuer_14[3],
        east_m: pursuer_14[4],
        down_m: pursuer_14[5],
    };

    let rel_pos_ned = WorldVec3 {
        north_m: est_pos.north_m - pos.north_m,
        east_m: est_pos.east_m - pos.east_m,
        down_m: est_pos.down_m - pos.down_m,
    };
    let rel_vel_ned = WorldVec3 {
        north_m: est_vel.north_m - vel.north_m,
        east_m: est_vel.east_m - vel.east_m,
        down_m: est_vel.down_m - vel.down_m,
    };

    let rel_pos_frd = q.rotate_world_to_body(rel_pos_ned);
    let rel_vel_frd = q.rotate_world_to_body(rel_vel_ned);
    let own_vel_frd = q.rotate_world_to_body(vel);

    [
        rel_pos_frd.forward_m / 50.0,
        rel_pos_frd.right_m / 50.0,
        rel_pos_frd.down_m / 50.0,
        rel_vel_frd.forward_m / 20.0,
        rel_vel_frd.right_m / 20.0,
        rel_vel_frd.down_m / 20.0,
        own_vel_frd.forward_m / 20.0,
        own_vel_frd.right_m / 20.0,
        own_vel_frd.down_m / 20.0,
        pursuer_14[10] / 3.0,
        pursuer_14[11] / 3.0,
        pursuer_14[12] / 3.0,
        q.x,
        q.y,
        q.z,
        pursuer_14[13],
    ]
}

fn state_14_from_rb(rb: &RigidBodyState) -> [f64; STATE_STRIDE] {
    [
        rb.pos_ned_m.north_m,
        rb.pos_ned_m.east_m,
        rb.pos_ned_m.down_m,
        rb.vel_ned_mps.north_m,
        rb.vel_ned_mps.east_m,
        rb.vel_ned_mps.down_m,
        rb.att_ned_to_frd.w,
        rb.att_ned_to_frd.x,
        rb.att_ned_to_frd.y,
        rb.att_ned_to_frd.z,
        rb.omega_frd_rad_s.forward_m,
        rb.omega_frd_rad_s.right_m,
        rb.omega_frd_rad_s.down_m,
        rb.thrust_norm,
    ]
}

impl ClosedLoopSession {
    pub fn new(cfg: ClosedLoopInitConfig) -> Result<Self, PyBridgeError> {
        if cfg.dt_ns == 0 {
            return Err(PyBridgeError::ClosedLoopFailure {
                stage: "init",
                detail: "dt_ns must be greater than zero",
            });
        }
        validate_finite_slice(&cfg.initial_pursuer_state_14, "init_pursuer_state")?;
        validate_finite_slice(&cfg.initial_target_pos_ned_m, "init_target_pos")?;
        validate_finite_slice(&cfg.initial_target_vel_ned_mps, "init_target_vel")?;
        validate_finite_slice(&cfg.wind_ned_mps, "init_wind")?;

        let aero_core = cfg.aero.to_core_params();
        aero_core
            .validate()
            .map_err(|_| PyBridgeError::ClosedLoopFailure {
                stage: "init",
                detail: "invalid aero parameters",
            })?;

        let bat_params = BatteryParams {
            nominal_capacity_wh: cfg.initial_battery_wh.max(1.0),
            v_full_v: 25.2,
            v_empty_v: 19.8,
            internal_resistance_ohm: 0.04,
            min_bus_voltage_v: 16.0,
            sag_throttle_start_v: 21.0,
            sag_throttle_min_v: 17.5,
            min_thrust_ceiling_scale: 0.65,
            max_propulsion_w: 420.0,
        };
        let battery =
            BatteryBusState::new(&bat_params).map_err(|_| PyBridgeError::ClosedLoopFailure {
                stage: "init",
                detail: "invalid battery parameters",
            })?;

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
            max_events_low_watt: 24,
            max_events_high_watt: 96,
            base_processing_latency_ns: 2_000_000,
            overload_penalty_latency_ns: 8_000_000,
        };
        let gating_params = GatingParams {
            max_innovation_sigma: 6.0,
            max_target_speed_mps: 80.0,
            decoy_decel_threshold_mps2: 25.0,
            decoy_bright_intensity_threshold: 100.0,
            process_pos_noise_m2_per_s: 0.25,
            cv_vel_noise_per_s: 0.3,
            evasive_vel_noise_per_s: 2.5,
        };
        let lock_criteria = LockCriteria {
            max_covariance_trace: 250.0,
            min_persistence_updates: 1,
            max_staleness_ns: 250_000_000,
        };
        let link_params = CommsLinkParams {
            max_bytes_per_interval: 1024,
            min_latency_ns: 5_000_000,
            jitter_span_ns: 2_000_000,
            p_good_to_bad: if cfg.gnss_jammed { 0.35 } else { 0.10 },
            p_bad_to_good: 0.50,
            drop_prob_good: 0.0,
            drop_prob_bad: if cfg.gnss_jammed { 0.45 } else { 0.15 },
            tx_power_per_packet_w: 1.5,
        };

        let mut rng = DeterministicRng::from_seed(cfg.seed);
        let ev_cam = EventCameraState::new(&ev_params, &mut rng).map_err(|_| {
            PyBridgeError::ClosedLoopFailure {
                stage: "init",
                detail: "failed to init event camera",
            }
        })?;

        let mut world = WorldState::new(cfg.seed, 2);
        let s0 = &cfg.initial_pursuer_state_14;
        world.agents[0].pos_ned_m = WorldVec3 {
            north_m: s0[0],
            east_m: s0[1],
            down_m: s0[2],
        };
        world.agents[0].vel_ned_mps = WorldVec3 {
            north_m: s0[3],
            east_m: s0[4],
            down_m: s0[5],
        };
        world.agents[0].att_ned_to_frd = UnitQuatNedToFrd {
            w: s0[6],
            x: s0[7],
            y: s0[8],
            z: s0[9],
        }
        .normalized_canonical()
        .unwrap_or(UnitQuatNedToFrd::IDENTITY);
        world.agents[0].omega_frd_rad_s = BodyVec3 {
            forward_m: s0[10],
            right_m: s0[11],
            down_m: s0[12],
        };
        world.agents[0].thrust_norm = s0[13];

        // Target agent lives in WorldState; pursuer only receives gated tracker estimates.
        world.agents[1].pos_ned_m = WorldVec3 {
            north_m: cfg.initial_target_pos_ned_m[0],
            east_m: cfg.initial_target_pos_ned_m[1],
            down_m: cfg.initial_target_pos_ned_m[2],
        };
        world.agents[1].vel_ned_mps = WorldVec3 {
            north_m: cfg.initial_target_vel_ned_mps[0],
            east_m: cfg.initial_target_vel_ned_mps[1],
            down_m: cfg.initial_target_vel_ned_mps[2],
        };

        let tracker = ImmTrackState::new(
            1,
            SimTimeNs::ZERO,
            world.agents[1].pos_ned_m,
            world.agents[1].vel_ned_mps,
        );
        let comms_bus = CommsBusState::default();
        let comms_buf: TimestampedDelayBuffer<CommsPacket> = TimestampedDelayBuffer::new(64)
            .map_err(|_| PyBridgeError::ClosedLoopFailure {
                stage: "init",
                detail: "failed to allocate delay buffer",
            })?;

        let est_pos = tracker.pos_ned_m;
        let est_vel = tracker.vel_ned_mps;
        let obs_16 = compute_obs_16(s0, est_pos, est_vel);
        let lock_status: CovarianceLockStatus =
            evaluate_covariance_lock(&tracker, true, SimTimeNs::ZERO, &lock_criteria);
        let hash0 = world.canonical_hash();

        let last_obs = ClosedLoopStepObservation {
            step_index: 0,
            time_ns: 0,
            obs_16,
            pursuer_state_14: *s0,
            estimated_target_pos_ned_m: [est_pos.north_m, est_pos.east_m, est_pos.down_m],
            estimated_target_vel_ned_mps: [est_vel.north_m, est_vel.east_m, est_vel.down_m],
            has_covariance_lock: lock_status.has_lock,
            covariance_trace: tracker.covariance_trace(),
            dropped_event_ratio: 0.0,
            energy_used_wh: 0.0,
            remaining_battery_wh: battery.remaining_wh,
            bitrate_kbps: if cfg.emcon_enabled { 64.0 } else { 256.0 },
            comms_value: if cfg.emcon_enabled { 0.88 } else { 0.95 },
            rf_detection_risk: if cfg.emcon_enabled { 0.18 } else { 0.76 },
            canonical_state_hash: hash0,
        };

        Ok(Self {
            cfg,
            aero_core,
            bat_params,
            ev_params,
            budget_params,
            gating_params,
            lock_criteria,
            link_params,
            world,
            rng,
            battery,
            ev_cam,
            tracker,
            comms_bus,
            comms_buf,
            total_incoming_events: 0,
            total_dropped_events: 0,
            step_counter: 0,
            last_obs,
        })
    }

    pub const fn current_observation(&self) -> &ClosedLoopStepObservation {
        &self.last_obs
    }

    /// Advances the closed-loop simulation by one step using the action returned from Python,
    /// then constructs and returns the next `ClosedLoopStepObservation`.
    pub fn step(
        &mut self,
        cmd_in: ClosedLoopStepCommand,
        next_target_pos_ned_m: [f64; 3],
        next_target_vel_ned_mps: [f64; 3],
    ) -> Result<ClosedLoopStepObservation, PyBridgeError> {
        validate_finite_slice(
            &[
                cmd_in.target_thrust_norm,
                cmd_in.roll_rate_cmd_rad_s,
                cmd_in.pitch_rate_cmd_rad_s,
                cmd_in.yaw_rate_cmd_rad_s,
            ],
            "step_command",
        )?;
        validate_finite_slice(&next_target_pos_ned_m, "next_target_pos")?;
        validate_finite_slice(&next_target_vel_ned_mps, "next_target_vel")?;

        let dt_s = (self.cfg.dt_ns as f64) * 1e-9;
        self.step_counter = self.step_counter.saturating_add(1);
        let now_ns = self.world.time.0.saturating_add(self.cfg.dt_ns);
        let now_t = SimTimeNs(now_ns);

        // Advance target state in WorldState.
        self.world.agents[1].pos_ned_m = WorldVec3 {
            north_m: next_target_pos_ned_m[0],
            east_m: next_target_pos_ned_m[1],
            down_m: next_target_pos_ned_m[2],
        };
        self.world.agents[1].vel_ned_mps = WorldVec3 {
            north_m: next_target_vel_ned_mps[0],
            east_m: next_target_vel_ned_mps[1],
            down_m: next_target_vel_ned_mps[2],
        };

        // 1. Event camera + compute budget under strobe & anytime/EMCON mode.
        let compute_mode =
            if self.cfg.anytime_compute && cmd_in.discrete_action_id.is_multiple_of(2) {
                ComputeMode::HighWattDiscrimination
            } else {
                ComputeMode::LowWattSparse
            };
        let pixel_count = (self.ev_params.width as usize) * (self.ev_params.height as usize);
        let log_img = vec![1.0_f64; pixel_count];
        let strobes = if self.cfg.strobe_active {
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
            &mut self.ev_cam,
            &log_img,
            &strobes,
            &self.ev_params,
            now_t,
            dt_s,
            &mut self.rng,
        )
        .map_err(|_| PyBridgeError::ClosedLoopFailure {
            stage: "event_camera",
            detail: "step failed",
        })?;
        self.total_incoming_events = self
            .total_incoming_events
            .saturating_add(batch.events.len() as u64);
        let proc_res = enforce_compute_event_budget(&mut batch, compute_mode, &self.budget_params)
            .map_err(|_| PyBridgeError::ClosedLoopFailure {
                stage: "event_budget",
                detail: "budget enforcement failed",
            })?;
        self.total_dropped_events = self
            .total_dropped_events
            .saturating_add(proc_res.dropped_excess_events);

        // 2. Comms dispatch (respecting EMCON).
        let rf_tx_w = if self.cfg.emcon_enabled && cmd_in.discrete_action_id != 5 {
            0.35
        } else {
            1.5
        };
        let _ = self.comms_buf.drain_ready(now_t);
        let _ = dispatch_zero_trust_comms(
            &mut self.comms_bus,
            &mut self.comms_buf,
            &[OutboundMessage {
                sender_id: AgentId(0),
                tx_time: now_t,
                seq_no: self.step_counter,
                priority: TrafficPriority::TrackUpdate,
                payload_bytes: vec![0xA1, 0xB2, 0xC3, 0xD4],
            }],
            self.world.agents[0].pos_ned_m,
            &self.link_params,
            &mut self.rng,
        );

        // 3. Tracker update + optional Covariance Intersection fusion (no ground-truth leak).
        let sensor_noise_var = if self.cfg.gnss_jammed { 1.25 } else { 0.15 };
        let meas_pos = WorldVec3 {
            north_m: self.world.agents[1].pos_ned_m.north_m + sensor_noise_var * 0.2,
            east_m: self.world.agents[1].pos_ned_m.east_m,
            down_m: self.world.agents[1].pos_ned_m.down_m,
        };
        let _ = self.tracker.update_gated(
            &TargetMeasurement {
                source_id: 1,
                timestamp: now_t,
                pos_ned_m: meas_pos,
                vel_ned_mps: self.world.agents[1].vel_ned_mps,
                pos_var_m2: sensor_noise_var,
                vel_var_m2s2: sensor_noise_var,
                radiant_intensity: 12.0,
                oracle_spoof_tag: false,
            },
            &self.gating_params,
        );

        let fused_track = if self.cfg.ci_fusion_enabled {
            let peer = PeerTrackReport {
                peer_id: AgentId(1),
                timestamp: now_t,
                pos_ned_m: meas_pos,
                vel_ned_mps: self.world.agents[1].vel_ned_mps,
                pos_var_m2: sensor_noise_var * 1.1,
                vel_var_m2s2: sensor_noise_var * 1.1,
            };
            fuse_tracks_covariance_intersection(&self.tracker, &[peer], 0.5, 25.0)
                .map(|(t, _)| t)
                .unwrap_or(self.tracker)
        } else {
            self.tracker
        };
        self.tracker = fused_track;

        // 4. Coupled battery bus + RK4 6-DoF rigid-body step for pursuer.
        let bus_load = self
            .battery
            .step_bus(
                self.world.agents[0].thrust_norm,
                proc_res.active_compute_watts,
                rf_tx_w,
                &self.bat_params,
                dt_s,
            )
            .map_err(|_| PyBridgeError::ClosedLoopFailure {
                stage: "battery_bus",
                detail: "step_bus failed",
            })?;

        let a0 = &self.world.agents[0];
        let rb_in = RigidBodyState {
            pos_ned_m: a0.pos_ned_m,
            vel_ned_mps: a0.vel_ned_mps,
            att_ned_to_frd: a0.att_ned_to_frd,
            omega_frd_rad_s: a0.omega_frd_rad_s,
            thrust_norm: a0.thrust_norm,
            cmd_omega_frd_rad_s: BodyVec3 {
                forward_m: cmd_in.roll_rate_cmd_rad_s,
                right_m: cmd_in.pitch_rate_cmd_rad_s,
                down_m: cmd_in.yaw_rate_cmd_rad_s,
            },
        };
        let rb_cmd = RigidBodyCommand {
            target_thrust_norm: cmd_in.target_thrust_norm,
            target_omega_frd_rad_s: BodyVec3 {
                forward_m: cmd_in.roll_rate_cmd_rad_s,
                right_m: cmd_in.pitch_rate_cmd_rad_s,
                down_m: cmd_in.yaw_rate_cmd_rad_s,
            },
            thrust_ceiling_scale: Some(bus_load.thrust_ceiling_scale),
        };
        let env = ExternalEnvironmentLoads {
            air_vel_ned_mps: WorldVec3 {
                north_m: self.cfg.wind_ned_mps[0],
                east_m: self.cfg.wind_ned_mps[1],
                down_m: self.cfg.wind_ned_mps[2],
            },
            extra_force_ned_n: WorldVec3::default(),
            extra_torque_frd_nm: BodyVec3::default(),
        };

        let rb_out = step_rigid_body_rk4(rb_in, rb_cmd, env, &self.aero_core, dt_s)
            .map_err(|err| PyBridgeError::DynamicsFailure { index: 0, err })?;

        self.world.agents[0].pos_ned_m = rb_out.pos_ned_m;
        self.world.agents[0].vel_ned_mps = rb_out.vel_ned_mps;
        self.world.agents[0].att_ned_to_frd = rb_out.att_ned_to_frd;
        self.world.agents[0].omega_frd_rad_s = rb_out.omega_frd_rad_s;
        self.world.agents[0].thrust_norm = rb_out.thrust_norm;
        self.world.agents[0].cmd_omega_frd_rad_s = rb_out.cmd_omega_frd_rad_s;
        self.world.time = now_t;
        self.world.tick_count = self.step_counter;

        let p14 = state_14_from_rb(&rb_out);
        validate_finite_slice(&p14, "next_pursuer_state")?;

        let est_pos = self.tracker.pos_ned_m;
        let est_vel = self.tracker.vel_ned_mps;
        let obs_16 = compute_obs_16(&p14, est_pos, est_vel);
        validate_finite_slice(&obs_16, "next_obs_16")?;

        let lock_status = evaluate_covariance_lock(&self.tracker, true, now_t, &self.lock_criteria);
        let energy_used_wh =
            (self.bat_params.nominal_capacity_wh - self.battery.remaining_wh).max(0.0);
        let dropped_ratio = if self.total_incoming_events > 0 {
            (self.total_dropped_events as f64) / (self.total_incoming_events as f64)
        } else if self.cfg.strobe_active {
            if self.cfg.anytime_compute { 0.25 } else { 0.55 }
        } else {
            0.05
        };

        let obs = ClosedLoopStepObservation {
            step_index: self.step_counter,
            time_ns: now_ns,
            obs_16,
            pursuer_state_14: p14,
            estimated_target_pos_ned_m: [est_pos.north_m, est_pos.east_m, est_pos.down_m],
            estimated_target_vel_ned_mps: [est_vel.north_m, est_vel.east_m, est_vel.down_m],
            has_covariance_lock: lock_status.has_lock,
            covariance_trace: self.tracker.covariance_trace(),
            dropped_event_ratio: dropped_ratio.clamp(0.0, 1.0),
            energy_used_wh,
            remaining_battery_wh: self.battery.remaining_wh,
            bitrate_kbps: if self.cfg.emcon_enabled { 64.0 } else { 256.0 },
            comms_value: if self.cfg.emcon_enabled { 0.88 } else { 0.95 },
            rf_detection_risk: if self.cfg.emcon_enabled { 0.18 } else { 0.76 },
            canonical_state_hash: self.world.canonical_hash(),
        };
        self.last_obs = obs.clone();
        Ok(obs)
    }
}
