use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Meters(pub f64);

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Radians(pub f64);

impl Radians {
    pub fn from_degrees(deg: f64) -> Self {
        Self(deg.to_radians())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct WorldVec3 {
    pub north_m: f64,
    pub east_m: f64,
    pub down_m: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct BodyVec3 {
    pub forward_m: f64,
    pub right_m: f64,
    pub down_m: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnitQuatNedToFrd {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl UnitQuatNedToFrd {
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Re-normalizes the quaternion and locks canonical sign (w >= 0).
    pub fn normalized_canonical(self) -> Option<Self> {
        let norm_sq = self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z;
        if !norm_sq.is_finite() || norm_sq <= 1e-18 {
            return None;
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        let mut q = Self {
            w: self.w * inv_norm,
            x: self.x * inv_norm,
            y: self.y * inv_norm,
            z: self.z * inv_norm,
        };
        if q.w < 0.0 {
            q.w = -q.w;
            q.x = -q.x;
            q.y = -q.y;
            q.z = -q.z;
        }
        Some(q)
    }

    /// Rotates a World (NED) vector into Body (FRD) coordinates.
    pub fn rotate_world_to_body(self, v: WorldVec3) -> BodyVec3 {
        let qv = Self {
            w: 0.0,
            x: v.north_m,
            y: v.east_m,
            z: v.down_m,
        };
        let q_conj = Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        };
        let r = q_conj.mul_quat(qv).mul_quat(self);
        BodyVec3 {
            forward_m: r.x,
            right_m: r.y,
            down_m: r.z,
        }
    }

    pub fn mul_quat(self, rhs: Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }
}
