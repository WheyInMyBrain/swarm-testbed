use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AgentId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Subsystem {
    Wind,
    Imu,
    EventCam,
    Seeker,
    RfBearing,
    Comms,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn from_seed(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64_unit(&mut self) -> f64 {
        let top_53 = self.next_u64() >> 11;
        (top_53 as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsystemRngBank {
    wind: DeterministicRng,
    imu: DeterministicRng,
    event_cam: DeterministicRng,
    seeker: DeterministicRng,
    rf_bearing: DeterministicRng,
    comms: DeterministicRng,
}

impl SubsystemRngBank {
    pub fn new(master_seed: u64, agent: AgentId) -> Self {
        let base = Self::mix(master_seed, u64::from(agent.0));
        Self {
            wind: DeterministicRng::from_seed(Self::mix(base, 0x1001)),
            imu: DeterministicRng::from_seed(Self::mix(base, 0x1002)),
            event_cam: DeterministicRng::from_seed(Self::mix(base, 0x1003)),
            seeker: DeterministicRng::from_seed(Self::mix(base, 0x1004)),
            rf_bearing: DeterministicRng::from_seed(Self::mix(base, 0x1005)),
            comms: DeterministicRng::from_seed(Self::mix(base, 0x1006)),
        }
    }

    pub fn stream_mut(&mut self, subsystem: Subsystem) -> &mut DeterministicRng {
        match subsystem {
            Subsystem::Wind => &mut self.wind,
            Subsystem::Imu => &mut self.imu,
            Subsystem::EventCam => &mut self.event_cam,
            Subsystem::Seeker => &mut self.seeker,
            Subsystem::RfBearing => &mut self.rf_bearing,
            Subsystem::Comms => &mut self.comms,
        }
    }

    fn mix(a: u64, b: u64) -> u64 {
        let mut r = DeterministicRng::from_seed(a ^ b.rotate_left(17));
        r.next_u64()
    }
}
