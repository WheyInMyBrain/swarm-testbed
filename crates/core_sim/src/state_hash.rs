use serde::{Deserialize, Serialize};

use crate::atmosphere_wake::{
    AtmosphereError, AtmosphereParams, DrydenGustState, WakeEmitter, WakeParams,
    evaluate_wake_coupling, mean_wind_at, step_dryden_gust,
};
use crate::battery_bus::{BatteryBusState, BatteryError, BatteryParams, BusLoadBreakdown};
use crate::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};
use crate::rigid_body::{
    AeroAndMotorParams, DynamicsError, ExternalEnvironmentLoads, RigidBodyCommand, RigidBodyState,
    step_rigid_body_rk4,
};
use crate::rng::{AgentId, Subsystem, SubsystemRngBank};
use crate::time::SimTimeNs;
use crate::world_entities::{
    DecoyParams, InterceptorParams, InterceptorState, ObstacleWorld3D, PhysicalDecoyState, RayHit,
    WorldEntityError, step_interceptor_6dof, step_physical_decoy,
};

#[derive(Debug, Clone, Default)]
pub struct CanonicalHasher64 {
    hash: u64,
}

impl CanonicalHasher64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    pub fn new() -> Self {
        Self {
            hash: Self::FNV_OFFSET_BASIS,
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash ^= u64::from(b);
            self.hash = self.hash.wrapping_mul(Self::FNV_PRIME);
        }
    }

    pub fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    pub fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub fn write_f64(&mut self, v: f64) {
        // Normalize -0.0 to +0.0 bits so IEEE negative zero never causes spurious mismatches.
        let normalized = if v == 0.0 { 0.0 } else { v };
        self.write_u64(normalized.to_bits());
    }

    pub fn write_world_vec3(&mut self, v: WorldVec3) {
        self.write_f64(v.north_m);
        self.write_f64(v.east_m);
        self.write_f64(v.down_m);
    }

    pub fn write_body_vec3(&mut self, v: BodyVec3) {
        self.write_f64(v.forward_m);
        self.write_f64(v.right_m);
        self.write_f64(v.down_m);
    }

    pub fn write_quat(&mut self, q: UnitQuatNedToFrd) {
        self.write_f64(q.w);
        self.write_f64(q.x);
        self.write_f64(q.y);
        self.write_f64(q.z);
    }

    pub const fn finish_u64(&self) -> u64 {
        self.hash
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phase1Config {
    pub aero: AeroAndMotorParams,
    pub battery: BatteryParams,
    pub atmosphere: AtmosphereParams,
    pub wake: WakeParams,
    pub interceptor: InterceptorParams,
    pub decoy: DecoyParams,
    /// Ground plane `down_m` in NED (e.g. `0.0` at sea/ground level; collision if `down_m > ground_down_m`).
    pub ground_down_m: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentTickTelemetry {
    pub agent_id: AgentId,
    pub bus_load: BusLoadBreakdown,
    pub obstacle_hit: Option<RayHit>,
    pub ground_contact: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentCoreState {
    pub id: AgentId,
    pub pos_ned_m: WorldVec3,
    pub vel_ned_mps: WorldVec3,
    pub att_ned_to_frd: UnitQuatNedToFrd,
    pub omega_frd_rad_s: BodyVec3,
    pub thrust_norm: f64,
    pub cmd_omega_frd_rad_s: BodyVec3,
    pub battery: BatteryBusState,
    pub gust: DrydenGustState,
    pub rngs: SubsystemRngBank,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldState {
    pub master_seed: u64,
    pub time: SimTimeNs,
    pub tick_count: u64,
    pub agents: Vec<AgentCoreState>,
    pub interceptors: Vec<InterceptorState>,
    pub decoys: Vec<PhysicalDecoyState>,
}

impl WorldState {
    pub fn new(master_seed: u64, agent_count: u32) -> Self {
        let mut agents = Vec::with_capacity(agent_count as usize);
        for i in 0..agent_count {
            let id = AgentId(i);
            agents.push(AgentCoreState {
                id,
                pos_ned_m: WorldVec3 {
                    north_m: f64::from(i) * 10.0,
                    east_m: 0.0,
                    down_m: -20.0,
                },
                vel_ned_mps: WorldVec3::default(),
                att_ned_to_frd: UnitQuatNedToFrd::IDENTITY,
                omega_frd_rad_s: BodyVec3::default(),
                thrust_norm: 0.0,
                cmd_omega_frd_rad_s: BodyVec3::default(),
                battery: BatteryBusState::nominal_default(),
                gust: DrydenGustState::default(),
                rngs: SubsystemRngBank::new(master_seed, id),
            });
        }
        Self {
            master_seed,
            time: SimTimeNs::ZERO,
            tick_count: 0,
            agents,
            interceptors: Vec::new(),
            decoys: Vec::new(),
        }
    }

    /// Deterministic placeholder step using subsystem PRNGs until Phase 1 6-DoF physics lands.
    pub fn step_deterministic_stub(&mut self, dt_ns: u64) {
        self.time = SimTimeNs(self.time.0.saturating_add(dt_ns));
        self.tick_count = self.tick_count.saturating_add(1);
        let dt_s = (dt_ns as f64) * 1e-9;

        for agent in &mut self.agents {
            let jitter_n = (agent.rngs.stream_mut(Subsystem::Wind).next_f64_unit() - 0.5) * 0.02;
            let jitter_e = (agent.rngs.stream_mut(Subsystem::Wind).next_f64_unit() - 0.5) * 0.02;
            let imu_bias = (agent.rngs.stream_mut(Subsystem::Imu).next_f64_unit() - 0.5) * 1e-4;

            agent.vel_ned_mps.north_m += jitter_n * dt_s;
            agent.vel_ned_mps.east_m += jitter_e * dt_s;
            agent.pos_ned_m.north_m += agent.vel_ned_mps.north_m * dt_s;
            agent.pos_ned_m.east_m += agent.vel_ned_mps.east_m * dt_s;
            agent.omega_frd_rad_s.down_m += imu_bias * dt_s;
        }
    }

    /// Full Phase 1 coupled physics tick:
    /// 1) Collects wake emitters in sorted `AgentId` order,
    /// 2) Evaluates Dryden gusts + rotor wake + shared battery voltage sag,
    /// 3) Advances each agent with RK4 6-DoF quaternion dynamics + swept obstacle/ground collision,
    /// 4) Advances active interceptors and physical decoys.
    pub fn step_phase1_tick(
        &mut self,
        dt_ns: u64,
        commands: &[RigidBodyCommand],
        compute_watts: &[f64],
        rf_tx_watts: &[f64],
        world_obstacles: &ObstacleWorld3D,
        cfg: &Phase1Config,
    ) -> Result<Vec<AgentTickTelemetry>, &'static str> {
        if dt_ns == 0 {
            return Err("dt_ns must be non-zero");
        }
        cfg.aero
            .validate()
            .map_err(|_: DynamicsError| "invalid aero params")?;
        cfg.battery
            .validate()
            .map_err(|_: BatteryError| "invalid battery params")?;
        cfg.atmosphere
            .validate()
            .map_err(|_: AtmosphereError| "invalid atmosphere params")?;
        cfg.wake
            .validate()
            .map_err(|_: AtmosphereError| "invalid wake params")?;
        cfg.interceptor
            .validate()
            .map_err(|_: WorldEntityError| "invalid interceptor params")?;
        cfg.decoy
            .validate()
            .map_err(|_: WorldEntityError| "invalid decoy params")?;

        let dt_s = (dt_ns as f64) * 1e-9;
        self.time = SimTimeNs(self.time.0.saturating_add(dt_ns));
        self.tick_count = self.tick_count.saturating_add(1);

        // Sort indices by AgentId for deterministic order across runs and threads.
        let mut sorted_indices: Vec<usize> = (0..self.agents.len()).collect();
        sorted_indices.sort_by_key(|&idx| self.agents[idx].id.0);

        let emitters: Vec<WakeEmitter> = sorted_indices
            .iter()
            .map(|&idx| {
                let a = &self.agents[idx];
                WakeEmitter {
                    emitter_id: a.id,
                    pos_ned_m: a.pos_ned_m,
                    vel_ned_mps: a.vel_ned_mps,
                    thrust_norm: a.thrust_norm,
                }
            })
            .collect();

        let mut telemetries = Vec::with_capacity(sorted_indices.len());

        for idx in sorted_indices {
            let cmd = commands.get(idx).copied().unwrap_or(RigidBodyCommand {
                target_thrust_norm: 0.0,
                target_omega_frd_rad_s: BodyVec3::default(),
                thrust_ceiling_scale: None,
            });
            let p_comp = compute_watts.get(idx).copied().unwrap_or(0.0);
            let p_rf = rf_tx_watts.get(idx).copied().unwrap_or(0.0);

            let agent = &mut self.agents[idx];
            let prev_pos = agent.pos_ned_m;

            let bus_load = agent
                .battery
                .step_bus(agent.thrust_norm, p_comp, p_rf, &cfg.battery, dt_s)
                .map_err(|_: BatteryError| "battery bus step failed")?;

            let air_speed = (agent.vel_ned_mps.north_m * agent.vel_ned_mps.north_m
                + agent.vel_ned_mps.east_m * agent.vel_ned_mps.east_m
                + agent.vel_ned_mps.down_m * agent.vel_ned_mps.down_m)
                .sqrt();

            agent.gust = step_dryden_gust(
                agent.gust,
                air_speed,
                &cfg.atmosphere,
                agent.rngs.stream_mut(Subsystem::Wind),
                dt_s,
            )
            .map_err(|_: AtmosphereError| "dryden gust step failed")?;

            let wake = evaluate_wake_coupling(agent.id, agent.pos_ned_m, &emitters, &cfg.wake)
                .map_err(|_: AtmosphereError| "wake coupling failed")?;

            let mean_wind = mean_wind_at(agent.pos_ned_m, &cfg.atmosphere);
            let env = ExternalEnvironmentLoads {
                air_vel_ned_mps: WorldVec3 {
                    north_m: mean_wind.north_m
                        + agent.gust.gust_vel_ned_mps.north_m
                        + wake.induced_air_vel_ned_mps.north_m,
                    east_m: mean_wind.east_m
                        + agent.gust.gust_vel_ned_mps.east_m
                        + wake.induced_air_vel_ned_mps.east_m,
                    down_m: mean_wind.down_m
                        + agent.gust.gust_vel_ned_mps.down_m
                        + wake.induced_air_vel_ned_mps.down_m,
                },
                extra_force_ned_n: wake.induced_force_ned_n,
                extra_torque_frd_nm: BodyVec3 {
                    forward_m: agent.gust.gust_torque_frd_nm.forward_m
                        + wake.induced_torque_frd_nm.forward_m,
                    right_m: agent.gust.gust_torque_frd_nm.right_m
                        + wake.induced_torque_frd_nm.right_m,
                    down_m: agent.gust.gust_torque_frd_nm.down_m
                        + wake.induced_torque_frd_nm.down_m,
                },
            };

            let effective_cmd = RigidBodyCommand {
                target_thrust_norm: cmd.target_thrust_norm,
                target_omega_frd_rad_s: cmd.target_omega_frd_rad_s,
                thrust_ceiling_scale: Some(
                    cmd.thrust_ceiling_scale
                        .unwrap_or(1.0)
                        .min(bus_load.thrust_ceiling_scale),
                ),
            };

            let rb_in = RigidBodyState {
                pos_ned_m: agent.pos_ned_m,
                vel_ned_mps: agent.vel_ned_mps,
                att_ned_to_frd: agent.att_ned_to_frd,
                omega_frd_rad_s: agent.omega_frd_rad_s,
                thrust_norm: agent.thrust_norm,
                cmd_omega_frd_rad_s: agent.cmd_omega_frd_rad_s,
            };

            let mut rb_out = step_rigid_body_rk4(rb_in, effective_cmd, env, &cfg.aero, dt_s)
                .map_err(|_: DynamicsError| "rk4 rigid body step failed")?;

            let obstacle_hit = world_obstacles.check_segment_collision(prev_pos, rb_out.pos_ned_m);
            if let Some(hit) = obstacle_hit {
                rb_out.pos_ned_m = hit.point_ned_m;
                rb_out.vel_ned_mps = WorldVec3::default();
            }

            let mut ground_contact = false;
            if rb_out.pos_ned_m.down_m > cfg.ground_down_m {
                rb_out.pos_ned_m.down_m = cfg.ground_down_m;
                if rb_out.vel_ned_mps.down_m > 0.0 {
                    rb_out.vel_ned_mps.down_m = 0.0;
                }
                ground_contact = true;
            }

            agent.pos_ned_m = rb_out.pos_ned_m;
            agent.vel_ned_mps = rb_out.vel_ned_mps;
            agent.att_ned_to_frd = rb_out.att_ned_to_frd;
            agent.omega_frd_rad_s = rb_out.omega_frd_rad_s;
            agent.thrust_norm = rb_out.thrust_norm;
            agent.cmd_omega_frd_rad_s = rb_out.cmd_omega_frd_rad_s;

            telemetries.push(AgentTickTelemetry {
                agent_id: agent.id,
                bus_load,
                obstacle_hit,
                ground_contact,
            });
        }

        for proj in &mut self.interceptors {
            if proj.active {
                let (next_proj, _hit) = step_interceptor_6dof(
                    *proj,
                    WorldVec3::default(),
                    world_obstacles,
                    &cfg.interceptor,
                    dt_s,
                )
                .map_err(|_: WorldEntityError| "interceptor step failed")?;
                *proj = next_proj;
            }
        }

        for decoy in &mut self.decoys {
            if decoy.active {
                let (next_decoy, _hit) =
                    step_physical_decoy(*decoy, world_obstacles, &cfg.decoy, dt_s)
                        .map_err(|_: WorldEntityError| "decoy step failed")?;
                *decoy = next_decoy;
            }
        }

        Ok(telemetries)
    }

    pub fn canonical_hash(&self) -> u64 {
        let mut h = CanonicalHasher64::new();
        h.write_u64(self.master_seed);
        h.write_u64(self.time.0);
        h.write_u64(self.tick_count);
        h.write_u64(self.agents.len() as u64);

        let mut sorted_indices: Vec<usize> = (0..self.agents.len()).collect();
        sorted_indices.sort_by_key(|&idx| self.agents[idx].id.0);

        for idx in sorted_indices {
            let a = &self.agents[idx];
            h.write_u32(a.id.0);
            h.write_world_vec3(a.pos_ned_m);
            h.write_world_vec3(a.vel_ned_mps);
            h.write_quat(a.att_ned_to_frd);
            h.write_body_vec3(a.omega_frd_rad_s);
            h.write_f64(a.thrust_norm);
            h.write_body_vec3(a.cmd_omega_frd_rad_s);
            h.write_f64(a.battery.remaining_wh);
            h.write_f64(a.battery.sagged_voltage_v);
            h.write_f64(a.battery.current_a);
            h.write_world_vec3(a.gust.gust_vel_ned_mps);
            h.write_body_vec3(a.gust.gust_torque_frd_nm);
        }

        h.write_u64(self.interceptors.len() as u64);
        let mut proj_indices: Vec<usize> = (0..self.interceptors.len()).collect();
        proj_indices.sort_by_key(|&idx| self.interceptors[idx].id.0);
        for idx in proj_indices {
            let p = &self.interceptors[idx];
            h.write_u32(p.id.0);
            h.write_u32(p.shooter_id.0);
            h.write_u64(p.spawn_time.0);
            h.write_f64(p.age_s);
            h.write_world_vec3(p.pos_ned_m);
            h.write_world_vec3(p.vel_ned_mps);
            h.write_quat(p.att_ned_to_frd);
            h.write_body_vec3(p.omega_frd_rad_s);
            h.write_u8(u8::from(p.active));
        }

        h.write_u64(self.decoys.len() as u64);
        let mut decoy_indices: Vec<usize> = (0..self.decoys.len()).collect();
        decoy_indices.sort_by_key(|&idx| self.decoys[idx].id.0);
        for idx in decoy_indices {
            let d = &self.decoys[idx];
            h.write_u32(d.id.0);
            h.write_u32(d.deployer_id.0);
            h.write_u64(d.deploy_time.0);
            h.write_f64(d.age_s);
            h.write_world_vec3(d.pos_ned_m);
            h.write_world_vec3(d.vel_ned_mps);
            h.write_u8(u8::from(d.active));
        }

        h.finish_u64()
    }
}
