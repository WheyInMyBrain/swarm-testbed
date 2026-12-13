use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::coords::{BodyVec3, UnitQuatNedToFrd, WorldVec3};
use crate::rng::{AgentId, DeterministicRng};
use crate::time::SimTimeNs;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum WorldEntityError {
    #[error("invalid AABB bounds for obstacle {id}: min must be <= max in all axes")]
    InvalidObstacleBounds { id: u32 },
    #[error("invalid entity parameter '{param}'")]
    InvalidParameter { param: &'static str },
    #[error("non-finite floating-point value in {stage}")]
    NonFinite { stage: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ObstacleId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProjectileId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DecoyId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObstacleKind {
    TerrainBlock,
    UrbanBuilding,
    CanyonWall,
    ForestColumn,
}

/// Axis-Aligned Bounding Box in World NED coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AabbObstacle {
    pub id: ObstacleId,
    pub kind: ObstacleKind,
    pub min_ned_m: WorldVec3,
    pub max_ned_m: WorldVec3,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RayHit {
    pub obstacle_id: ObstacleId,
    pub distance_m: f64,
    pub point_ned_m: WorldVec3,
    pub normal_ned: WorldVec3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObstacleWorld3D {
    obstacles: Vec<AabbObstacle>,
}

impl ObstacleWorld3D {
    pub fn new(obstacles: Vec<AabbObstacle>) -> Result<Self, WorldEntityError> {
        for obs in &obstacles {
            if !obs.min_ned_m.north_m.is_finite()
                || !obs.min_ned_m.east_m.is_finite()
                || !obs.min_ned_m.down_m.is_finite()
                || !obs.max_ned_m.north_m.is_finite()
                || !obs.max_ned_m.east_m.is_finite()
                || !obs.max_ned_m.down_m.is_finite()
                || obs.min_ned_m.north_m > obs.max_ned_m.north_m
                || obs.min_ned_m.east_m > obs.max_ned_m.east_m
                || obs.min_ned_m.down_m > obs.max_ned_m.down_m
            {
                return Err(WorldEntityError::InvalidObstacleBounds { id: obs.id.0 });
            }
        }
        Ok(Self { obstacles })
    }

    pub fn obstacle_count(&self) -> usize {
        self.obstacles.len()
    }

    pub fn contains_point(&self, p: WorldVec3) -> Option<ObstacleId> {
        for obs in &self.obstacles {
            if p.north_m >= obs.min_ned_m.north_m
                && p.north_m <= obs.max_ned_m.north_m
                && p.east_m >= obs.min_ned_m.east_m
                && p.east_m <= obs.max_ned_m.east_m
                && p.down_m >= obs.min_ned_m.down_m
                && p.down_m <= obs.max_ned_m.down_m
            {
                return Some(obs.id);
            }
        }
        None
    }

    /// Slab raycast returning the closest hit within `[0.0, max_distance_m]`.
    pub fn raycast_first_hit(
        &self,
        origin_ned_m: WorldVec3,
        dir_ned: WorldVec3,
        max_distance_m: f64,
    ) -> Option<RayHit> {
        let len_sq = dir_ned.north_m * dir_ned.north_m
            + dir_ned.east_m * dir_ned.east_m
            + dir_ned.down_m * dir_ned.down_m;
        if !len_sq.is_finite() || len_sq <= 1e-18 || max_distance_m <= 0.0 {
            return None;
        }
        let inv_len = 1.0 / len_sq.sqrt();
        let d = WorldVec3 {
            north_m: dir_ned.north_m * inv_len,
            east_m: dir_ned.east_m * inv_len,
            down_m: dir_ned.down_m * inv_len,
        };

        let mut best_hit: Option<RayHit> = None;
        let mut best_t = max_distance_m;

        for obs in &self.obstacles {
            if let Some((t_entry, normal)) =
                intersect_ray_aabb(origin_ned_m, d, obs.min_ned_m, obs.max_ned_m, best_t)
                && t_entry >= 0.0
                && t_entry <= best_t
            {
                best_t = t_entry;
                best_hit = Some(RayHit {
                    obstacle_id: obs.id,
                    distance_m: t_entry,
                    point_ned_m: WorldVec3 {
                        north_m: origin_ned_m.north_m + d.north_m * t_entry,
                        east_m: origin_ned_m.east_m + d.east_m * t_entry,
                        down_m: origin_ned_m.down_m + d.down_m * t_entry,
                    },
                    normal_ned: normal,
                });
            }
        }

        best_hit
    }

    /// Swept segment collision check from `p0` to `p1` (prevents high-speed tunneling).
    pub fn check_segment_collision(&self, p0: WorldVec3, p1: WorldVec3) -> Option<RayHit> {
        if let Some(id) = self.contains_point(p0) {
            return Some(RayHit {
                obstacle_id: id,
                distance_m: 0.0,
                point_ned_m: p0,
                normal_ned: WorldVec3 {
                    north_m: 0.0,
                    east_m: 0.0,
                    down_m: -1.0,
                },
            });
        }
        let delta = WorldVec3 {
            north_m: p1.north_m - p0.north_m,
            east_m: p1.east_m - p0.east_m,
            down_m: p1.down_m - p0.down_m,
        };
        let dist = (delta.north_m * delta.north_m
            + delta.east_m * delta.east_m
            + delta.down_m * delta.down_m)
            .sqrt();
        if dist <= 1e-12 {
            return self.contains_point(p1).map(|id| RayHit {
                obstacle_id: id,
                distance_m: 0.0,
                point_ned_m: p1,
                normal_ned: WorldVec3 {
                    north_m: 0.0,
                    east_m: 0.0,
                    down_m: -1.0,
                },
            });
        }
        self.raycast_first_hit(p0, delta, dist)
    }
}

fn intersect_ray_aabb(
    origin: WorldVec3,
    dir: WorldVec3,
    min_b: WorldVec3,
    max_b: WorldVec3,
    t_max_limit: f64,
) -> Option<(f64, WorldVec3)> {
    let mut t_min = 0.0_f64;
    let mut t_max = t_max_limit;
    let mut hit_normal = WorldVec3::default();

    let axes = [
        (
            origin.north_m,
            dir.north_m,
            min_b.north_m,
            max_b.north_m,
            0_u8,
        ),
        (origin.east_m, dir.east_m, min_b.east_m, max_b.east_m, 1_u8),
        (origin.down_m, dir.down_m, min_b.down_m, max_b.down_m, 2_u8),
    ];

    for (o, d, b_min, b_max, axis_idx) in axes {
        if d.abs() <= 1e-12 {
            if o < b_min || o > b_max {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (b_min - o) * inv_d;
            let mut t2 = (b_max - o) * inv_d;
            let mut n_enter = if inv_d < 0.0 { 1.0 } else { -1.0 };

            if t1 > t2 {
                core::mem::swap(&mut t1, &mut t2);
                n_enter = -n_enter;
            }

            if t1 > t_min {
                t_min = t1;
                hit_normal = match axis_idx {
                    0 => WorldVec3 {
                        north_m: n_enter,
                        east_m: 0.0,
                        down_m: 0.0,
                    },
                    1 => WorldVec3 {
                        north_m: 0.0,
                        east_m: n_enter,
                        down_m: 0.0,
                    },
                    _ => WorldVec3 {
                        north_m: 0.0,
                        east_m: 0.0,
                        down_m: n_enter,
                    },
                };
            }
            if t2 < t_max {
                t_max = t2;
            }
            if t_min > t_max {
                return None;
            }
        }
    }

    Some((t_min, hit_normal))
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InterceptorParams {
    pub mass_kg: f64,
    /// Delay after firing before motor ignites [s].
    pub launch_delay_s: f64,
    /// Motor burn duration after ignition [s].
    pub burn_duration_s: f64,
    /// Axial thrust during active burn [N].
    pub burn_thrust_n: f64,
    /// Lateral acceleration / turn-G limit [m/s^2].
    pub max_lateral_accel_mps2: f64,
    /// Quadratic aerodynamic drag coefficient [kg / m].
    pub drag_coeff_kg_per_m: f64,
    /// Maximum flight lifetime before self-destruct/expiration [s].
    pub max_lifetime_s: f64,
}

impl InterceptorParams {
    pub fn validate(&self) -> Result<(), WorldEntityError> {
        if !self.mass_kg.is_finite()
            || self.mass_kg <= 0.0
            || !self.launch_delay_s.is_finite()
            || self.launch_delay_s < 0.0
            || !self.burn_duration_s.is_finite()
            || self.burn_duration_s < 0.0
            || !self.burn_thrust_n.is_finite()
            || self.burn_thrust_n < 0.0
            || !self.max_lateral_accel_mps2.is_finite()
            || self.max_lateral_accel_mps2 <= 0.0
            || !self.drag_coeff_kg_per_m.is_finite()
            || self.drag_coeff_kg_per_m < 0.0
            || !self.max_lifetime_s.is_finite()
            || self.max_lifetime_s <= 0.0
        {
            return Err(WorldEntityError::InvalidParameter {
                param: "interceptor_params",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InterceptorState {
    pub id: ProjectileId,
    pub shooter_id: AgentId,
    pub spawn_time: SimTimeNs,
    pub age_s: f64,
    pub pos_ned_m: WorldVec3,
    pub vel_ned_mps: WorldVec3,
    pub att_ned_to_frd: UnitQuatNedToFrd,
    pub omega_frd_rad_s: BodyVec3,
    pub active: bool,
}

/// Steps a 6-DoF interceptor projectile toward `desired_accel_ned_mps2` (clamped by G-limit)
/// with launch delay, finite motor burn, drag, and obstacle collision check.
pub fn step_interceptor_6dof(
    state: InterceptorState,
    desired_accel_ned_mps2: WorldVec3,
    world: &ObstacleWorld3D,
    params: &InterceptorParams,
    dt_s: f64,
) -> Result<(InterceptorState, Option<RayHit>), WorldEntityError> {
    params.validate()?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(WorldEntityError::InvalidParameter { param: "dt_s" });
    }
    if !state.active {
        return Ok((state, None));
    }

    let next_age_s = state.age_s + dt_s;
    if next_age_s >= params.max_lifetime_s {
        return Ok((
            InterceptorState {
                age_s: next_age_s,
                active: false,
                ..state
            },
            None,
        ));
    }

    let burning = next_age_s >= params.launch_delay_s
        && next_age_s <= (params.launch_delay_s + params.burn_duration_s);

    let speed_sq = state.vel_ned_mps.north_m * state.vel_ned_mps.north_m
        + state.vel_ned_mps.east_m * state.vel_ned_mps.east_m
        + state.vel_ned_mps.down_m * state.vel_ned_mps.down_m;
    let speed = speed_sq.sqrt();

    let fwd_dir = if speed > 1e-6 {
        WorldVec3 {
            north_m: state.vel_ned_mps.north_m / speed,
            east_m: state.vel_ned_mps.east_m / speed,
            down_m: state.vel_ned_mps.down_m / speed,
        }
    } else {
        WorldVec3 {
            north_m: 1.0,
            east_m: 0.0,
            down_m: 0.0,
        }
    };

    let burn_accel = if burning {
        params.burn_thrust_n / params.mass_kg
    } else {
        0.0
    };

    // Clamp lateral guidance acceleration to turn-G limit.
    let lat_mag_sq = desired_accel_ned_mps2.north_m * desired_accel_ned_mps2.north_m
        + desired_accel_ned_mps2.east_m * desired_accel_ned_mps2.east_m
        + desired_accel_ned_mps2.down_m * desired_accel_ned_mps2.down_m;
    let lat_mag = lat_mag_sq.sqrt();
    let lat_scale = if lat_mag > params.max_lateral_accel_mps2 && lat_mag > 1e-9 {
        params.max_lateral_accel_mps2 / lat_mag
    } else {
        1.0
    };

    let drag_accel_mag = (params.drag_coeff_kg_per_m * speed_sq) / params.mass_kg;
    let accel_ned = WorldVec3 {
        north_m: fwd_dir.north_m * burn_accel - fwd_dir.north_m * drag_accel_mag
            + desired_accel_ned_mps2.north_m * lat_scale,
        east_m: fwd_dir.east_m * burn_accel - fwd_dir.east_m * drag_accel_mag
            + desired_accel_ned_mps2.east_m * lat_scale,
        down_m: fwd_dir.down_m * burn_accel - fwd_dir.down_m * drag_accel_mag
            + desired_accel_ned_mps2.down_m * lat_scale
            + crate::rigid_body::GRAVITY_MPS2,
    };

    let next_vel = WorldVec3 {
        north_m: state.vel_ned_mps.north_m + accel_ned.north_m * dt_s,
        east_m: state.vel_ned_mps.east_m + accel_ned.east_m * dt_s,
        down_m: state.vel_ned_mps.down_m + accel_ned.down_m * dt_s,
    };
    let next_pos = WorldVec3 {
        north_m: state.pos_ned_m.north_m + next_vel.north_m * dt_s,
        east_m: state.pos_ned_m.east_m + next_vel.east_m * dt_s,
        down_m: state.pos_ned_m.down_m + next_vel.down_m * dt_s,
    };

    if !next_pos.north_m.is_finite()
        || !next_pos.east_m.is_finite()
        || !next_pos.down_m.is_finite()
        || !next_vel.north_m.is_finite()
        || !next_vel.east_m.is_finite()
        || !next_vel.down_m.is_finite()
    {
        return Err(WorldEntityError::NonFinite {
            stage: "interceptor_step",
        });
    }

    let hit = world.check_segment_collision(state.pos_ned_m, next_pos);
    let active = hit.is_none();

    Ok((
        InterceptorState {
            age_s: next_age_s,
            pos_ned_m: next_pos,
            vel_ned_mps: next_vel,
            active,
            ..state
        },
        hit,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DecoyParams {
    pub mass_kg: f64,
    /// High initial drag coefficient causing rapid velocity decay [kg / m].
    pub high_drag_coeff_kg_per_m: f64,
    /// Divergent lateral/vertical acceleration vector in NED [m/s^2].
    pub divergent_accel_ned_mps2: WorldVec3,
    pub max_lifetime_s: f64,
}

impl DecoyParams {
    pub fn validate(&self) -> Result<(), WorldEntityError> {
        if !self.mass_kg.is_finite()
            || self.mass_kg <= 0.0
            || !self.high_drag_coeff_kg_per_m.is_finite()
            || self.high_drag_coeff_kg_per_m < 0.0
            || !self.divergent_accel_ned_mps2.north_m.is_finite()
            || !self.divergent_accel_ned_mps2.east_m.is_finite()
            || !self.divergent_accel_ned_mps2.down_m.is_finite()
            || !self.max_lifetime_s.is_finite()
            || self.max_lifetime_s <= 0.0
        {
            return Err(WorldEntityError::InvalidParameter {
                param: "decoy_params",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhysicalDecoyState {
    pub id: DecoyId,
    pub deployer_id: AgentId,
    pub deploy_time: SimTimeNs,
    pub age_s: f64,
    pub pos_ned_m: WorldVec3,
    pub vel_ned_mps: WorldVec3,
    pub active: bool,
}

/// Steps a physical decoy with high initial drag and divergent trajectory in NED.
pub fn step_physical_decoy(
    state: PhysicalDecoyState,
    world: &ObstacleWorld3D,
    params: &DecoyParams,
    dt_s: f64,
) -> Result<(PhysicalDecoyState, Option<RayHit>), WorldEntityError> {
    params.validate()?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(WorldEntityError::InvalidParameter { param: "dt_s" });
    }
    if !state.active {
        return Ok((state, None));
    }

    let next_age_s = state.age_s + dt_s;
    if next_age_s >= params.max_lifetime_s {
        return Ok((
            PhysicalDecoyState {
                age_s: next_age_s,
                active: false,
                ..state
            },
            None,
        ));
    }

    let speed_sq = state.vel_ned_mps.north_m * state.vel_ned_mps.north_m
        + state.vel_ned_mps.east_m * state.vel_ned_mps.east_m
        + state.vel_ned_mps.down_m * state.vel_ned_mps.down_m;
    let speed = speed_sq.sqrt();

    let drag_accel = if speed > 1e-9 {
        let f_drag = params.high_drag_coeff_kg_per_m * speed_sq;
        WorldVec3 {
            north_m: -(f_drag / params.mass_kg) * (state.vel_ned_mps.north_m / speed),
            east_m: -(f_drag / params.mass_kg) * (state.vel_ned_mps.east_m / speed),
            down_m: -(f_drag / params.mass_kg) * (state.vel_ned_mps.down_m / speed),
        }
    } else {
        WorldVec3::default()
    };

    let accel_ned = WorldVec3 {
        north_m: drag_accel.north_m + params.divergent_accel_ned_mps2.north_m,
        east_m: drag_accel.east_m + params.divergent_accel_ned_mps2.east_m,
        down_m: drag_accel.down_m
            + params.divergent_accel_ned_mps2.down_m
            + crate::rigid_body::GRAVITY_MPS2,
    };

    let next_vel = WorldVec3 {
        north_m: state.vel_ned_mps.north_m + accel_ned.north_m * dt_s,
        east_m: state.vel_ned_mps.east_m + accel_ned.east_m * dt_s,
        down_m: state.vel_ned_mps.down_m + accel_ned.down_m * dt_s,
    };
    let next_pos = WorldVec3 {
        north_m: state.pos_ned_m.north_m + next_vel.north_m * dt_s,
        east_m: state.pos_ned_m.east_m + next_vel.east_m * dt_s,
        down_m: state.pos_ned_m.down_m + next_vel.down_m * dt_s,
    };

    if !next_pos.north_m.is_finite()
        || !next_pos.east_m.is_finite()
        || !next_pos.down_m.is_finite()
        || !next_vel.north_m.is_finite()
        || !next_vel.east_m.is_finite()
        || !next_vel.down_m.is_finite()
    {
        return Err(WorldEntityError::NonFinite {
            stage: "decoy_step",
        });
    }

    let hit = world.check_segment_collision(state.pos_ned_m, next_pos);
    let active = hit.is_none();

    Ok((
        PhysicalDecoyState {
            age_s: next_age_s,
            pos_ned_m: next_pos,
            vel_ned_mps: next_vel,
            active,
            ..state
        },
        hit,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CanyonGenParams {
    pub seed: u64,
    pub corridor_length_north_m: f64,
    pub segment_step_north_m: f64,
    pub half_width_east_m: f64,
    pub wall_thickness_east_m: f64,
    pub wall_jitter_east_m: f64,
    pub floor_down_m: f64,
    pub rim_down_m: f64, // Negative in NED (e.g., -80.0 = 80m tall canyon walls)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UrbanCorridorGenParams {
    pub seed: u64,
    pub blocks_north: u32,
    pub blocks_east: u32,
    pub block_spacing_north_m: f64,
    pub block_spacing_east_m: f64,
    pub street_clearance_m: f64,
    pub ground_down_m: f64,
    pub min_roof_down_m: f64, // Negative in NED
    pub max_roof_down_m: f64, // More negative in NED (taller building)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ForestGenParams {
    pub seed: u64,
    pub trunk_count: u32,
    pub half_extent_north_m: f64,
    pub half_extent_east_m: f64,
    pub min_trunk_half_width_m: f64,
    pub max_trunk_half_width_m: f64,
    pub ground_down_m: f64,
    pub canopy_top_down_m: f64, // Negative in NED
}

impl ObstacleWorld3D {
    pub fn generate_canyon_corridor(params: &CanyonGenParams) -> Result<Self, WorldEntityError> {
        if !params.corridor_length_north_m.is_finite()
            || params.corridor_length_north_m <= 0.0
            || !params.segment_step_north_m.is_finite()
            || params.segment_step_north_m <= 0.0
            || !params.half_width_east_m.is_finite()
            || params.half_width_east_m <= 0.0
            || !params.wall_thickness_east_m.is_finite()
            || params.wall_thickness_east_m <= 0.0
            || !params.wall_jitter_east_m.is_finite()
            || params.wall_jitter_east_m < 0.0
            || !params.floor_down_m.is_finite()
            || !params.rim_down_m.is_finite()
            || params.rim_down_m >= params.floor_down_m
        {
            return Err(WorldEntityError::InvalidParameter {
                param: "canyon_gen_params",
            });
        }

        let mut rng = DeterministicRng::from_seed(params.seed);
        let mut obstacles = Vec::new();
        let mut next_id: u32 = 1;
        let mut n_cursor = 0.0_f64;

        while n_cursor < params.corridor_length_north_m {
            let n_end =
                (n_cursor + params.segment_step_north_m).min(params.corridor_length_north_m);
            let jitter_w = (rng.next_f64_unit() - 0.5) * 2.0 * params.wall_jitter_east_m;
            let jitter_e = (rng.next_f64_unit() - 0.5) * 2.0 * params.wall_jitter_east_m;

            let west_inner_east = -(params.half_width_east_m + jitter_w);
            let east_inner_east = params.half_width_east_m + jitter_e;

            // West canyon wall (negative east).
            obstacles.push(AabbObstacle {
                id: ObstacleId(next_id),
                kind: ObstacleKind::CanyonWall,
                min_ned_m: WorldVec3 {
                    north_m: n_cursor,
                    east_m: west_inner_east - params.wall_thickness_east_m,
                    down_m: params.rim_down_m,
                },
                max_ned_m: WorldVec3 {
                    north_m: n_end,
                    east_m: west_inner_east,
                    down_m: params.floor_down_m,
                },
            });
            next_id = next_id.saturating_add(1);

            // East canyon wall (positive east).
            obstacles.push(AabbObstacle {
                id: ObstacleId(next_id),
                kind: ObstacleKind::CanyonWall,
                min_ned_m: WorldVec3 {
                    north_m: n_cursor,
                    east_m: east_inner_east,
                    down_m: params.rim_down_m,
                },
                max_ned_m: WorldVec3 {
                    north_m: n_end,
                    east_m: east_inner_east + params.wall_thickness_east_m,
                    down_m: params.floor_down_m,
                },
            });
            next_id = next_id.saturating_add(1);

            n_cursor = n_end;
        }

        Self::new(obstacles)
    }

    pub fn generate_urban_corridor(
        params: &UrbanCorridorGenParams,
    ) -> Result<Self, WorldEntityError> {
        if params.blocks_north == 0
            || params.blocks_east == 0
            || !params.block_spacing_north_m.is_finite()
            || params.block_spacing_north_m <= 0.0
            || !params.block_spacing_east_m.is_finite()
            || params.block_spacing_east_m <= 0.0
            || !params.street_clearance_m.is_finite()
            || params.street_clearance_m < 0.0
            || params.street_clearance_m >= params.block_spacing_north_m
            || params.street_clearance_m >= params.block_spacing_east_m
            || !params.ground_down_m.is_finite()
            || !params.min_roof_down_m.is_finite()
            || !params.max_roof_down_m.is_finite()
            || params.min_roof_down_m >= params.ground_down_m
            || params.max_roof_down_m > params.min_roof_down_m
        {
            return Err(WorldEntityError::InvalidParameter {
                param: "urban_corridor_gen_params",
            });
        }

        let mut rng = DeterministicRng::from_seed(params.seed);
        let mut obstacles = Vec::with_capacity((params.blocks_north * params.blocks_east) as usize);
        let mut next_id: u32 = 1;

        let bld_len_n = (params.block_spacing_north_m - params.street_clearance_m).max(1.0);
        let bld_len_e = (params.block_spacing_east_m - params.street_clearance_m).max(1.0);

        for i in 0..params.blocks_north {
            let n0 = f64::from(i) * params.block_spacing_north_m + params.street_clearance_m * 0.5;
            for j in 0..params.blocks_east {
                let e0 =
                    f64::from(j) * params.block_spacing_east_m + params.street_clearance_m * 0.5;
                let h_frac = rng.next_f64_unit();
                // More negative down_m = higher roof elevation above ground.
                let roof_down = params.min_roof_down_m
                    + h_frac * (params.max_roof_down_m - params.min_roof_down_m);

                obstacles.push(AabbObstacle {
                    id: ObstacleId(next_id),
                    kind: ObstacleKind::UrbanBuilding,
                    min_ned_m: WorldVec3 {
                        north_m: n0,
                        east_m: e0,
                        down_m: roof_down,
                    },
                    max_ned_m: WorldVec3 {
                        north_m: n0 + bld_len_n,
                        east_m: e0 + bld_len_e,
                        down_m: params.ground_down_m,
                    },
                });
                next_id = next_id.saturating_add(1);
            }
        }

        Self::new(obstacles)
    }

    pub fn generate_forest_columns(params: &ForestGenParams) -> Result<Self, WorldEntityError> {
        if params.trunk_count == 0
            || !params.half_extent_north_m.is_finite()
            || params.half_extent_north_m <= 0.0
            || !params.half_extent_east_m.is_finite()
            || params.half_extent_east_m <= 0.0
            || !params.min_trunk_half_width_m.is_finite()
            || params.min_trunk_half_width_m <= 0.0
            || !params.max_trunk_half_width_m.is_finite()
            || params.max_trunk_half_width_m < params.min_trunk_half_width_m
            || !params.ground_down_m.is_finite()
            || !params.canopy_top_down_m.is_finite()
            || params.canopy_top_down_m >= params.ground_down_m
        {
            return Err(WorldEntityError::InvalidParameter {
                param: "forest_gen_params",
            });
        }

        let mut rng = DeterministicRng::from_seed(params.seed);
        let mut obstacles = Vec::with_capacity(params.trunk_count as usize);

        for idx in 0..params.trunk_count {
            let cx = (rng.next_f64_unit() * 2.0 - 1.0) * params.half_extent_north_m;
            let cy = (rng.next_f64_unit() * 2.0 - 1.0) * params.half_extent_east_m;
            let half_w = params.min_trunk_half_width_m
                + rng.next_f64_unit()
                    * (params.max_trunk_half_width_m - params.min_trunk_half_width_m);

            obstacles.push(AabbObstacle {
                id: ObstacleId(idx + 1),
                kind: ObstacleKind::ForestColumn,
                min_ned_m: WorldVec3 {
                    north_m: cx - half_w,
                    east_m: cy - half_w,
                    down_m: params.canopy_top_down_m,
                },
                max_ned_m: WorldVec3 {
                    north_m: cx + half_w,
                    east_m: cy + half_w,
                    down_m: params.ground_down_m,
                },
            });
        }

        Self::new(obstacles)
    }
}
