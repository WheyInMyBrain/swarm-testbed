use serde::{Deserialize, Serialize};

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct SimTimeNs(pub u64);

impl SimTimeNs {
    pub const ZERO: Self = Self(0);
    pub const NS_PER_SEC: u64 = 1_000_000_000;

    pub const fn from_secs_u64(secs: u64) -> Self {
        Self(secs.saturating_mul(Self::NS_PER_SEC))
    }

    pub const fn from_hz_period_ns(hz: u64) -> Self {
        Self(Self::NS_PER_SEC / hz)
    }

    pub fn as_secs_f64(self) -> f64 {
        (self.0 as f64) / (Self::NS_PER_SEC as f64)
    }

    pub const fn checked_add_ns(self, delta_ns: u64) -> Option<Self> {
        match self.0.checked_add(delta_ns) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn saturating_sub(self, earlier: Self) -> u64 {
        self.0.saturating_sub(earlier.0)
    }
}
