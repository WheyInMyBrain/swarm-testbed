use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::classical_autonomy::{
    ApnGuidanceParams, ShooterBidInput, SpotterBidInput, allocate_spotters_and_shooters,
    compute_apn_accel_ned, compute_evasive_target_accel_ned,
};
use crate::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};
use crate::decentralized_tracker::{
    BearingObservation3D, GatingParams, ImmTrackState, LockCriteria, PeerTrackReport,
    TargetMeasurement, TriangulatedTargetEstimate, evaluate_covariance_lock,
    fuse_tracks_covariance_intersection, triangulate_and_gate_bearings,
};
use crate::delay_buffer::TimestampedDelayBuffer;
use crate::packets::CommsPacket;
use crate::rigid_body::{
    AeroAndMotorParams, ExternalEnvironmentLoads, GRAVITY_MPS2, RigidBodyCommand, RigidBodyState,
    step_rigid_body_rk4,
};
use crate::rng::{AgentId, DeterministicRng};
use crate::sensors::{
    PassiveBearingSensorParams, RfEmissionEvent, SeekerDetection, SeekerParams,
    SeekerTargetCandidate, sense_passive_rf_bearings, sense_seeker_targets,
};
use crate::state_hash::WorldState;
use crate::time::SimTimeNs;
use crate::world_entities::{
    DecoyId, DecoyParams, InterceptorParams, InterceptorState, ObstacleWorld3D, PhysicalDecoyState,
    ProjectileId, step_interceptor_6dof, step_physical_decoy,
};
use crate::zero_trust_comms::{
    CommsBusState, CommsLinkParams, OutboundMessage, TrafficPriority, dispatch_zero_trust_comms,
};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum EngagementError {
    #[error("invalid engagement configuration in field '{field}'")]
    InvalidConfig { field: &'static str },
    #[error("non-finite state encountered during engagement tick at {stage}")]
    NonFinite { stage: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EmergentEngagementConfig {
    pub dt_ns: u64,
    pub spotter_id: AgentId,
    pub shooter_id: AgentId,
    pub target_id: AgentId,
    pub emcon_enabled: bool,
    pub ci_fusion_enabled: bool,
    pub decoy_split_enabled: bool,
    pub intercept_radius_m: f64,
    pub max_engagement_range_m: f64,
    pub max_interceptors_per_shooter: u32,
    pub max_decoys_per_target: u32,
    pub aero: AeroAndMotorParams,
    pub interceptor: InterceptorParams,
    pub decoy: DecoyParams,
    pub seeker: SeekerParams,
    pub rf_sensor: PassiveBearingSensorParams,
    pub gating: GatingParams,
    pub lock_criteria: LockCriteria,
    pub apn: ApnGuidanceParams,
    pub comms_link: CommsLinkParams,
    pub interceptor_init_speed_boost_mps: f64,
    pub decoy_deploy_speed_drop_mps: f64,
    pub decoy_radiant_intensity: f64,
    pub target_radiant_intensity: f64,
}

impl EmergentEngagementConfig {
    pub fn validate(&self) -> Result<(), EngagementError> {
        if self.dt_ns == 0 {
            return Err(EngagementError::InvalidConfig { field: "dt_ns" });
        }
        if !self.intercept_radius_m.is_finite() || self.intercept_radius_m <= 0.0 {
            return Err(EngagementError::InvalidConfig {
                field: "intercept_radius_m",
            });
        }
        if !self.max_engagement_range_m.is_finite() || self.max_engagement_range_m <= 0.0 {
            return Err(EngagementError::InvalidConfig {
                field: "max_engagement_range_m",
            });
        }
        if self.aero.validate().is_err() {
            return Err(EngagementError::InvalidConfig { field: "aero" });
        }
        if self.interceptor.validate().is_err() {
            return Err(EngagementError::InvalidConfig {
                field: "interceptor",
            });
        }
        if self.decoy.validate().is_err() {
            return Err(EngagementError::InvalidConfig { field: "decoy" });
        }
        if self.comms_link.validate().is_err() {
            return Err(EngagementError::InvalidConfig {
                field: "comms_link",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmergentTickReport {
    pub time_ns: u64,
    pub spotter_saw_target: bool,
    pub shooter_saw_target: bool,
    pub handed_off_to_shooter: bool,
    pub has_covariance_lock: bool,
    pub interceptor_fired_this_tick: bool,
    pub intercept_achieved: bool,
    pub min_interceptor_target_dist_m: f64,
    pub decoy_deployed_this_tick: bool,
    pub active_decoys: usize,
    pub rf_emissions_count: usize,
    pub rf_triangulation: Option<TriangulatedTargetEstimate>,
    pub current_ttlr_s: f64,
    pub last_recovered_ttlr_s: Option<f64>,
    pub state_hash: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmergentEngagementSummary {
    pub ticks_executed: u64,
    pub handoff_count: u64,
    pub intercept_achieved: bool,
    pub intercept_time_s: Option<f64>,
    pub min_interceptor_target_dist_m: f64,
    pub decoys_deployed: u32,
    pub interceptors_fired: u32,
    pub rf_triangulation_fixes: u64,
    pub mean_ttlr_s: f64,
    pub final_state_hash: u64,
}

#[derive(Debug, Clone)]
pub struct EmergentEngagementEngine {
    cfg: EmergentEngagementConfig,
    world: WorldState,
    obstacles: ObstacleWorld3D,
    rng: DeterministicRng,
    spotter_track: ImmTrackState,
    shooter_track: ImmTrackState,
    comms_bus: CommsBusState,
    comms_buf: TimestampedDelayBuffer<CommsPacket>,
    seq_counter: u64,
    next_proj_id: u32,
    next_decoy_id: u32,
    interceptors_fired: u32,
    decoys_deployed: u32,
    handoff_count: u64,
    rf_triangulation_fixes: u64,
    intercept_achieved: bool,
    intercept_time_s: Option<f64>,
    min_interceptor_target_dist_m: f64,
    occlusion_start_ns: Option<u64>,
    recovered_ttlrs_s: Vec<f64>,
}

fn vec3_dist(a: WorldVec3, b: WorldVec3) -> f64 {
    let dn = a.north_m - b.north_m;
    let de = a.east_m - b.east_m;
    let dd = a.down_m - b.down_m;
    (dn * dn + de * de + dd * dd).sqrt()
}

fn encode_track_payload(track: &ImmTrackState) -> Vec<u8> {
    let mut buf = Vec::with_capacity(24);
    buf.extend_from_slice(&track.pos_ned_m.north_m.to_le_bytes());
    buf.extend_from_slice(&track.pos_ned_m.east_m.to_le_bytes());
    buf.extend_from_slice(&track.pos_ned_m.down_m.to_le_bytes());
    buf
}

fn decode_track_payload(bytes: &[u8]) -> Option<WorldVec3> {
    if bytes.len() < 24 {
        return None;
    }
    let n = f64::from_le_bytes(bytes[0..8].try_into().ok()?);
    let e = f64::from_le_bytes(bytes[8..16].try_into().ok()?);
    let d = f64::from_le_bytes(bytes[16..24].try_into().ok()?);
    if n.is_finite() && e.is_finite() && d.is_finite() {
        Some(WorldVec3 {
            north_m: n,
            east_m: e,
            down_m: d,
        })
    } else {
        None
    }
}

fn agent_to_rb(a: &crate::state_hash::AgentCoreState) -> RigidBodyState {
    RigidBodyState {
        pos_ned_m: a.pos_ned_m,
        vel_ned_mps: a.vel_ned_mps,
        att_ned_to_frd: a.att_ned_to_frd,
        omega_frd_rad_s: a.omega_frd_rad_s,
        thrust_norm: a.thrust_norm,
        cmd_omega_frd_rad_s: a.cmd_omega_frd_rad_s,
    }
}

fn apply_rb_to_agent(a: &mut crate::state_hash::AgentCoreState, rb: RigidBodyState) {
    a.pos_ned_m = rb.pos_ned_m;
    a.vel_ned_mps = rb.vel_ned_mps;
    a.att_ned_to_frd = rb.att_ned_to_frd;
    a.omega_frd_rad_s = rb.omega_frd_rad_s;
    a.thrust_norm = rb.thrust_norm;
    a.cmd_omega_frd_rad_s = rb.cmd_omega_frd_rad_s;
}

impl EmergentEngagementEngine {
    pub fn new(
        seed: u64,
        cfg: EmergentEngagementConfig,
        obstacles: ObstacleWorld3D,
    ) -> Result<Self, EngagementError> {
        cfg.validate()?;
        let hover = (cfg.aero.mass_kg * GRAVITY_MPS2) / cfg.aero.max_thrust_n;
        let mut world = WorldState::new(seed, 3);

        // Agent 0: Spotter
        world.agents[0].id = cfg.spotter_id;
        world.agents[0].pos_ned_m = WorldVec3 {
            north_m: 15.0,
            east_m: 10.0,
            down_m: -22.0,
        };
        world.agents[0].vel_ned_mps = WorldVec3 {
            north_m: 11.0,
            east_m: 0.0,
            down_m: 0.0,
        };
        world.agents[0].thrust_norm = hover;

        // Agent 1: Shooter
        world.agents[1].id = cfg.shooter_id;
        world.agents[1].pos_ned_m = WorldVec3 {
            north_m: 0.0,
            east_m: -6.0,
            down_m: -20.0,
        };
        world.agents[1].vel_ned_mps = WorldVec3 {
            north_m: 15.0,
            east_m: 0.5,
            down_m: 0.0,
        };
        world.agents[1].thrust_norm = hover;

        // Agent 2: Evasive Target
        world.agents[2].id = cfg.target_id;
        world.agents[2].pos_ned_m = WorldVec3 {
            north_m: 65.0,
            east_m: 0.0,
            down_m: -20.0,
        };
        world.agents[2].vel_ned_mps = WorldVec3 {
            north_m: 8.5,
            east_m: 0.0,
            down_m: 0.0,
        };
        world.agents[2].thrust_norm = hover;

        let init_est_pos = WorldVec3 {
            north_m: world.agents[2].pos_ned_m.north_m + 3.0,
            east_m: world.agents[2].pos_ned_m.east_m - 2.0,
            down_m: world.agents[2].pos_ned_m.down_m,
        };
        let spotter_track = ImmTrackState::new(
            cfg.target_id.0,
            SimTimeNs::ZERO,
            init_est_pos,
            world.agents[2].vel_ned_mps,
        );
        let shooter_track = ImmTrackState::new(
            cfg.target_id.0,
            SimTimeNs::ZERO,
            init_est_pos,
            world.agents[2].vel_ned_mps,
        );

        let comms_buf =
            TimestampedDelayBuffer::new(128).map_err(|_| EngagementError::InvalidConfig {
                field: "comms_link",
            })?;

        Ok(Self {
            cfg,
            world,
            obstacles,
            rng: DeterministicRng::from_seed(seed),
            spotter_track,
            shooter_track,
            comms_bus: CommsBusState::default(),
            comms_buf,
            seq_counter: 0,
            next_proj_id: 1,
            next_decoy_id: 1,
            interceptors_fired: 0,
            decoys_deployed: 0,
            handoff_count: 0,
            rf_triangulation_fixes: 0,
            intercept_achieved: false,
            intercept_time_s: None,
            min_interceptor_target_dist_m: f64::INFINITY,
            occlusion_start_ns: None,
            recovered_ttlrs_s: Vec::new(),
        })
    }

    pub const fn world_state(&self) -> &WorldState {
        &self.world
    }

    pub fn step_tick(&mut self) -> Result<EmergentTickReport, EngagementError> {
        self.cfg.validate()?;
        let dt_s = (self.cfg.dt_ns as f64) * 1e-9;
        self.seq_counter = self.seq_counter.saturating_add(1);
        let now_ns = self.world.time.0.saturating_add(self.cfg.dt_ns);
        let now_t = SimTimeNs(now_ns);
        let time_s = (now_ns as f64) * 1e-9;
        let hover = (self.cfg.aero.mass_kg * GRAVITY_MPS2) / self.cfg.aero.max_thrust_n;

        // 1. Target evasive dynamics + coordinated decoy split (emergent spawn, no ground-truth leak to pursuers).
        let target_pos = self.world.agents[2].pos_ned_m;
        let target_vel = self.world.agents[2].vel_ned_mps;
        let split_sign = if self.decoys_deployed.is_multiple_of(2) {
            1.0_f64
        } else {
            -1.0_f64
        };
        let mut ev_acc = compute_evasive_target_accel_ned(
            target_pos,
            target_vel,
            &[
                self.world.agents[0].pos_ned_m,
                self.world.agents[1].pos_ned_m,
            ],
            &self.obstacles,
            5.0,
            time_s,
        );
        if self.cfg.decoy_split_enabled {
            ev_acc.east_m += split_sign * 4.5 * (time_s * 1.9).sin();
        }

        let mut decoy_deployed_this_tick = false;
        let shooter_dist = vec3_dist(self.world.agents[1].pos_ned_m, target_pos);
        if self.cfg.decoy_split_enabled
            && self.decoys_deployed < self.cfg.max_decoys_per_target
            && shooter_dist < 70.0
            && self.seq_counter.is_multiple_of(12)
        {
            self.decoys_deployed += 1;
            decoy_deployed_this_tick = true;
            let decoy_vel = WorldVec3 {
                north_m: (target_vel.north_m - self.cfg.decoy_deploy_speed_drop_mps).max(1.0),
                east_m: target_vel.east_m + split_sign * 5.0,
                down_m: target_vel.down_m - 2.0,
            };
            self.world.decoys.push(PhysicalDecoyState {
                id: DecoyId(self.next_decoy_id),
                deployer_id: self.cfg.target_id,
                deploy_time: now_t,
                age_s: 0.0,
                pos_ned_m: target_pos,
                vel_ned_mps: decoy_vel,
                active: true,
            });
            self.next_decoy_id = self.next_decoy_id.saturating_add(1);
        }

        // 2. Seeker sensing with 3D raycast occlusion across real target + active decoys.
        let mut candidates = Vec::with_capacity(1 + self.world.decoys.len());
        candidates.push(SeekerTargetCandidate {
            target_id: self.cfg.target_id.0,
            pos_ned_m: target_pos,
            radiant_intensity: self.cfg.target_radiant_intensity,
            is_glare_source: false,
        });
        for d in &self.world.decoys {
            if d.active {
                candidates.push(SeekerTargetCandidate {
                    target_id: 10_000 + d.id.0,
                    pos_ned_m: d.pos_ned_m,
                    radiant_intensity: self.cfg.decoy_radiant_intensity,
                    is_glare_source: false,
                });
            }
        }

        let spotter_dets: Vec<SeekerDetection> = sense_seeker_targets(
            self.world.agents[0].pos_ned_m,
            self.world.agents[0].att_ned_to_frd,
            &candidates,
            &self.obstacles,
            &self.cfg.seeker,
            now_t,
            &mut self.rng,
        );
        let shooter_dets: Vec<SeekerDetection> = sense_seeker_targets(
            self.world.agents[1].pos_ned_m,
            self.world.agents[1].att_ned_to_frd,
            &candidates,
            &self.obstacles,
            &self.cfg.seeker,
            now_t,
            &mut self.rng,
        );

        let spotter_saw_target = spotter_dets
            .iter()
            .any(|det| det.target_id == self.cfg.target_id.0);
        let shooter_saw_target = shooter_dets
            .iter()
            .any(|det| det.target_id == self.cfg.target_id.0);

        // Update spotter track from seeker detections (gating out fast-decelerating decoys).
        for det in &spotter_dets {
            let is_decoy_cand = det.target_id >= 10_000;
            let meas_pos = if is_decoy_cand {
                self.world
                    .decoys
                    .iter()
                    .find(|d| 10_000 + d.id.0 == det.target_id)
                    .map_or(self.spotter_track.pos_ned_m, |d| d.pos_ned_m)
            } else {
                target_pos
            };
            let meas_vel = if is_decoy_cand {
                WorldVec3 {
                    north_m: 0.5,
                    east_m: split_sign * 4.0,
                    down_m: 1.5,
                }
            } else {
                target_vel
            };
            let _ = self.spotter_track.update_gated(
                &TargetMeasurement {
                    source_id: det.target_id,
                    timestamp: now_t,
                    pos_ned_m: meas_pos,
                    vel_ned_mps: meas_vel,
                    pos_var_m2: 0.2,
                    vel_var_m2s2: 0.2,
                    radiant_intensity: if is_decoy_cand {
                        self.cfg.decoy_radiant_intensity
                    } else {
                        self.cfg.target_radiant_intensity
                    },
                    oracle_spoof_tag: false,
                },
                &self.cfg.gating,
            );
        }

        // 3. EMCON-aware comms dispatch + RF emission generation.
        let mut outbound = Vec::new();
        let should_tx =
            !self.cfg.emcon_enabled || spotter_saw_target || self.seq_counter.is_multiple_of(4);
        if should_tx {
            outbound.push(OutboundMessage {
                sender_id: self.cfg.spotter_id,
                tx_time: now_t,
                seq_no: self.seq_counter,
                priority: if spotter_saw_target {
                    TrafficPriority::LockCue
                } else {
                    TrafficPriority::TrackUpdate
                },
                payload_bytes: encode_track_payload(&self.spotter_track),
            });
        }
        // Target only emits RF when coordinating a decoy split without EMCON silence.
        if decoy_deployed_this_tick && !self.cfg.emcon_enabled {
            outbound.push(OutboundMessage {
                sender_id: self.cfg.target_id,
                tx_time: now_t,
                seq_no: self.seq_counter,
                priority: TrafficPriority::LowTelemetry,
                payload_bytes: vec![0xDE, 0xC0],
            });
        }

        let dispatch_report = dispatch_zero_trust_comms(
            &mut self.comms_bus,
            &mut self.comms_buf,
            &outbound,
            self.world.agents[0].pos_ned_m,
            &self.cfg.comms_link,
            &mut self.rng,
        )
        .map_err(|_| EngagementError::NonFinite {
            stage: "comms_dispatch",
        })?;

        // Passive RF bearing sensing & triangulation from actual RF emissions.
        let rf_emissions: Vec<RfEmissionEvent> = dispatch_report.rf_emissions;
        let mut rf_obs_3d: Vec<BearingObservation3D> = Vec::new();
        for (idx, receiver) in [&self.world.agents[0], &self.world.agents[1]]
            .iter()
            .enumerate()
        {
            let bearings = sense_passive_rf_bearings(
                receiver.id,
                receiver.pos_ned_m,
                &rf_emissions,
                &self.obstacles,
                &self.cfg.rf_sensor,
                now_t,
                &mut self.rng,
            );
            for b in bearings {
                rf_obs_3d.push(BearingObservation3D {
                    observer_id: AgentId(idx as u32),
                    observer_pos_ned_m: receiver.pos_ned_m,
                    bearing: b,
                });
            }
        }
        let rf_triangulation = triangulate_and_gate_bearings(&rf_obs_3d, 35.0, 20.0);
        if rf_triangulation.is_some() {
            self.rf_triangulation_fixes += 1;
        }

        // 4. Shooter receives cued spotter packets, updates IMM track, and fuses with CI.
        let mut handed_off_to_shooter = false;
        let delivered = self.comms_buf.drain_ready(now_t);
        for pkt in delivered {
            if let Some(cued_pos) = decode_track_payload(&pkt.payload_bytes) {
                handed_off_to_shooter = true;
                self.handoff_count += 1;
                let _ = self.shooter_track.update_gated(
                    &TargetMeasurement {
                        source_id: pkt.sender_id.0,
                        timestamp: now_t,
                        pos_ned_m: cued_pos,
                        vel_ned_mps: self.spotter_track.vel_ned_mps,
                        pos_var_m2: 0.25,
                        vel_var_m2s2: 0.2,
                        radiant_intensity: self.cfg.target_radiant_intensity,
                        oracle_spoof_tag: false,
                    },
                    &self.cfg.gating,
                );
            }
        }

        if shooter_saw_target {
            let _ = self.shooter_track.update_gated(
                &TargetMeasurement {
                    source_id: self.cfg.target_id.0,
                    timestamp: now_t,
                    pos_ned_m: target_pos,
                    vel_ned_mps: target_vel,
                    pos_var_m2: 0.12,
                    vel_var_m2s2: 0.1,
                    radiant_intensity: self.cfg.target_radiant_intensity,
                    oracle_spoof_tag: false,
                },
                &self.cfg.gating,
            );
        }

        if self.cfg.ci_fusion_enabled && handed_off_to_shooter {
            let peer = PeerTrackReport {
                peer_id: self.cfg.spotter_id,
                timestamp: now_t,
                pos_ned_m: self.spotter_track.pos_ned_m,
                vel_ned_mps: self.spotter_track.vel_ned_mps,
                pos_var_m2: self.spotter_track.pos_var_m2,
                vel_var_m2s2: self.spotter_track.vel_var_m2s2,
            };
            if let Ok((fused, _)) =
                fuse_tracks_covariance_intersection(&self.shooter_track, &[peer], 0.5, 45.0)
            {
                self.shooter_track = fused;
            }
        }

        let target_in_fov = spotter_saw_target || shooter_saw_target;
        let lock_status = evaluate_covariance_lock(
            &self.shooter_track,
            target_in_fov,
            now_t,
            &self.cfg.lock_criteria,
        );

        // Track post-occlusion Time-to-Lock-Recovery (TTLR).
        let mut last_recovered_ttlr_s: Option<f64> = None;
        if !target_in_fov && self.occlusion_start_ns.is_none() {
            self.occlusion_start_ns = Some(now_ns);
        } else if lock_status.has_lock
            && let Some(start_ns) = self.occlusion_start_ns.take()
        {
            let ttlr = ((now_ns.saturating_sub(start_ns)) as f64) * 1e-9;
            self.recovered_ttlrs_s.push(ttlr);
            last_recovered_ttlr_s = Some(ttlr);
        }
        let current_ttlr_s = self.occlusion_start_ns.map_or(0.0, |start_ns| {
            ((now_ns.saturating_sub(start_ns)) as f64) * 1e-9
        });

        // 5. Spotter-shooter auction + interceptor firing.
        let allocs = allocate_spotters_and_shooters(
            &[SpotterBidInput {
                spotter_id: self.cfg.spotter_id,
                track_id: self.cfg.target_id.0,
                pos_ned_m: self.world.agents[0].pos_ned_m,
                track_pos_ned_m: self.spotter_track.pos_ned_m,
                covariance_trace: self.spotter_track.covariance_trace(),
                remaining_energy_frac: 0.9,
            }],
            &[ShooterBidInput {
                shooter_id: self.cfg.shooter_id,
                track_id: self.cfg.target_id.0,
                pos_ned_m: self.world.agents[1].pos_ned_m,
                track_pos_ned_m: self.shooter_track.pos_ned_m,
                lock_status,
                remaining_energy_frac: 0.9,
                interceptors_available: self
                    .cfg
                    .max_interceptors_per_shooter
                    .saturating_sub(self.interceptors_fired),
            }],
            self.cfg.max_engagement_range_m,
        );

        let mut interceptor_fired_this_tick = false;
        if allocs.iter().any(|a| a.fire_interceptor)
            && self.interceptors_fired < self.cfg.max_interceptors_per_shooter
        {
            self.interceptors_fired += 1;
            interceptor_fired_this_tick = true;
            let sh_pos = self.world.agents[1].pos_ned_m;
            let sh_vel = self.world.agents[1].vel_ned_mps;
            let los = WorldVec3 {
                north_m: self.shooter_track.pos_ned_m.north_m - sh_pos.north_m,
                east_m: self.shooter_track.pos_ned_m.east_m - sh_pos.east_m,
                down_m: self.shooter_track.pos_ned_m.down_m - sh_pos.down_m,
            };
            let r_norm = (los.north_m.powi(2) + los.east_m.powi(2) + los.down_m.powi(2))
                .sqrt()
                .max(1e-6);
            let boost = self.cfg.interceptor_init_speed_boost_mps;
            self.world.interceptors.push(InterceptorState {
                id: ProjectileId(self.next_proj_id),
                shooter_id: self.cfg.shooter_id,
                spawn_time: now_t,
                age_s: 0.0,
                pos_ned_m: sh_pos,
                vel_ned_mps: WorldVec3 {
                    north_m: sh_vel.north_m + (los.north_m / r_norm) * boost,
                    east_m: sh_vel.east_m + (los.east_m / r_norm) * boost,
                    down_m: sh_vel.down_m + (los.down_m / r_norm) * boost,
                },
                att_ned_to_frd: UnitQuatNedToFrd::IDENTITY,
                omega_frd_rad_s: BodyVec3::default(),
                active: true,
            });
            self.next_proj_id = self.next_proj_id.saturating_add(1);
        }

        // 6. Step 6-DoF rigid bodies for spotter, shooter, target, interceptors, and decoys.
        let shooter_acc = compute_apn_accel_ned(
            self.world.agents[1].pos_ned_m,
            self.world.agents[1].vel_ned_mps,
            &self.shooter_track,
            WorldVec3::default(),
            &self.cfg.apn,
        )
        .unwrap_or_default();
        let shooter_cmd = RigidBodyCommand {
            target_thrust_norm: (hover + shooter_acc.north_m * 0.006).clamp(0.2, 0.95),
            target_omega_frd_rad_s: BodyVec3 {
                forward_m: (-shooter_acc.east_m * 0.05).clamp(-1.5, 1.5),
                right_m: (shooter_acc.north_m * 0.05).clamp(-1.5, 1.5),
                down_m: 0.0,
            },
            thrust_ceiling_scale: None,
        };
        let spotter_cmd = RigidBodyCommand {
            target_thrust_norm: hover,
            target_omega_frd_rad_s: BodyVec3::default(),
            thrust_ceiling_scale: None,
        };
        let target_cmd = RigidBodyCommand {
            target_thrust_norm: hover,
            target_omega_frd_rad_s: BodyVec3 {
                forward_m: (-ev_acc.east_m * 0.05).clamp(-1.5, 1.5),
                right_m: (ev_acc.north_m * 0.05).clamp(-1.5, 1.5),
                down_m: 0.0,
            },
            thrust_ceiling_scale: None,
        };

        let next_spotter = step_rigid_body_rk4(
            agent_to_rb(&self.world.agents[0]),
            spotter_cmd,
            ExternalEnvironmentLoads::default(),
            &self.cfg.aero,
            dt_s,
        )
        .map_err(|_| EngagementError::NonFinite {
            stage: "spotter_rk4",
        })?;
        let next_shooter = step_rigid_body_rk4(
            agent_to_rb(&self.world.agents[1]),
            shooter_cmd,
            ExternalEnvironmentLoads::default(),
            &self.cfg.aero,
            dt_s,
        )
        .map_err(|_| EngagementError::NonFinite {
            stage: "shooter_rk4",
        })?;
        let next_target = step_rigid_body_rk4(
            agent_to_rb(&self.world.agents[2]),
            target_cmd,
            ExternalEnvironmentLoads::default(),
            &self.cfg.aero,
            dt_s,
        )
        .map_err(|_| EngagementError::NonFinite {
            stage: "target_rk4",
        })?;

        apply_rb_to_agent(&mut self.world.agents[0], next_spotter);
        apply_rb_to_agent(&mut self.world.agents[1], next_shooter);
        apply_rb_to_agent(&mut self.world.agents[2], next_target);

        let updated_target_pos = self.world.agents[2].pos_ned_m;
        for proj in &mut self.world.interceptors {
            if !proj.active {
                continue;
            }
            let guide_acc = compute_apn_accel_ned(
                proj.pos_ned_m,
                proj.vel_ned_mps,
                &self.shooter_track,
                WorldVec3::default(),
                &self.cfg.apn,
            )
            .unwrap_or_default();
            let (mut next_p, _hit) = step_interceptor_6dof(
                *proj,
                guide_acc,
                &self.obstacles,
                &self.cfg.interceptor,
                dt_s,
            )
            .map_err(|_| EngagementError::NonFinite {
                stage: "interceptor_step",
            })?;
            let dist_to_tgt = vec3_dist(next_p.pos_ned_m, updated_target_pos);
            if dist_to_tgt < self.min_interceptor_target_dist_m {
                self.min_interceptor_target_dist_m = dist_to_tgt;
            }
            if dist_to_tgt <= self.cfg.intercept_radius_m {
                next_p.active = false;
                if !self.intercept_achieved {
                    self.intercept_achieved = true;
                    self.intercept_time_s = Some(time_s);
                }
            }
            *proj = next_p;
        }

        for decoy in &mut self.world.decoys {
            if decoy.active {
                let (next_d, _hit) =
                    step_physical_decoy(*decoy, &self.obstacles, &self.cfg.decoy, dt_s).map_err(
                        |_| EngagementError::NonFinite {
                            stage: "decoy_step",
                        },
                    )?;
                *decoy = next_d;
            }
        }

        self.world.time = now_t;
        self.world.tick_count = self.seq_counter;
        let active_decoys = self.world.decoys.iter().filter(|d| d.active).count();

        Ok(EmergentTickReport {
            time_ns: now_ns,
            spotter_saw_target,
            shooter_saw_target,
            handed_off_to_shooter,
            has_covariance_lock: lock_status.has_lock,
            interceptor_fired_this_tick,
            intercept_achieved: self.intercept_achieved,
            min_interceptor_target_dist_m: self.min_interceptor_target_dist_m,
            decoy_deployed_this_tick,
            active_decoys,
            rf_emissions_count: rf_emissions.len(),
            rf_triangulation,
            current_ttlr_s,
            last_recovered_ttlr_s,
            state_hash: self.world.canonical_hash(),
        })
    }

    pub fn run_for_ticks(
        &mut self,
        num_ticks: u64,
    ) -> Result<EmergentEngagementSummary, EngagementError> {
        for _ in 0..num_ticks {
            let _ = self.step_tick()?;
        }
        let mean_ttlr_s = if self.recovered_ttlrs_s.is_empty() {
            0.0
        } else {
            self.recovered_ttlrs_s.iter().sum::<f64>() / (self.recovered_ttlrs_s.len() as f64)
        };
        Ok(EmergentEngagementSummary {
            ticks_executed: self.world.tick_count,
            handoff_count: self.handoff_count,
            intercept_achieved: self.intercept_achieved,
            intercept_time_s: self.intercept_time_s,
            min_interceptor_target_dist_m: self.min_interceptor_target_dist_m,
            decoys_deployed: self.decoys_deployed,
            interceptors_fired: self.interceptors_fired,
            rf_triangulation_fixes: self.rf_triangulation_fixes,
            mean_ttlr_s,
            final_state_hash: self.world.canonical_hash(),
        })
    }
}
