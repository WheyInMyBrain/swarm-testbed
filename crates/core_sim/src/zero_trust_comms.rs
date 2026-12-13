use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::coords::WorldVec3;
use crate::delay_buffer::TimestampedDelayBuffer;
use crate::packets::CommsPacket;
use crate::rng::{AgentId, DeterministicRng};
use crate::sensors::RfEmissionEvent;
use crate::time::SimTimeNs;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CommsBusError {
    #[error("invalid comms bus parameter '{param}'")]
    InvalidParameter { param: &'static str },
    #[error("non-finite value in comms bus stage '{stage}'")]
    NonFinite { stage: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TrafficPriority {
    LowTelemetry = 0,
    TrackUpdate = 1,
    LockCue = 2,
    EmergencyAlert = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GilbertElliottState {
    /// Good channel state: low drop probability.
    Good,
    /// Bad burst-loss channel state: high drop probability.
    Bad,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CommsLinkParams {
    /// Hard maximum outbound payload bytes permitted per window/interval.
    pub max_bytes_per_interval: usize,
    /// Minimum one-way propagation + processing delay [ns].
    pub min_latency_ns: u64,
    /// Additional jitter / queuing latency span [ns].
    pub jitter_span_ns: u64,
    /// Transition probability from Good -> Bad in [0.0, 1.0].
    pub p_good_to_bad: f64,
    /// Transition probability from Bad -> Good in [0.0, 1.0].
    pub p_bad_to_good: f64,
    /// Packet drop probability while in Good state [0.0, 1.0].
    pub drop_prob_good: f64,
    /// Packet drop probability while in Bad state [0.0, 1.0].
    pub drop_prob_bad: f64,
    /// RF transmit power per emitted packet [W] (creates detectable RF signature).
    pub tx_power_per_packet_w: f64,
}

impl CommsLinkParams {
    pub fn validate(&self) -> Result<(), CommsBusError> {
        if self.max_bytes_per_interval == 0
            || self.min_latency_ns == u64::MAX
            || !self.p_good_to_bad.is_finite()
            || !(0.0..=1.0).contains(&self.p_good_to_bad)
            || !self.p_bad_to_good.is_finite()
            || !(0.0..=1.0).contains(&self.p_bad_to_good)
            || !self.drop_prob_good.is_finite()
            || !(0.0..=1.0).contains(&self.drop_prob_good)
            || !self.drop_prob_bad.is_finite()
            || !(0.0..=1.0).contains(&self.drop_prob_bad)
            || !self.tx_power_per_packet_w.is_finite()
            || self.tx_power_per_packet_w < 0.0
        {
            return Err(CommsBusError::InvalidParameter {
                param: "comms_link_params",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutboundMessage {
    pub sender_id: AgentId,
    pub tx_time: SimTimeNs,
    pub seq_no: u64,
    pub priority: TrafficPriority,
    pub payload_bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ByzantineInjectedTrack {
    pub forged_sender_id: AgentId,
    pub inject_time: SimTimeNs,
    pub seq_no: u64,
    pub forged_pos_ned_m: WorldVec3,
    pub forged_vel_ned_mps: WorldVec3,
    pub is_byzantine_forged: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommsBusState {
    pub channel_state: GilbertElliottState,
    pub bytes_sent_in_interval: usize,
    pub dropped_by_loss: u64,
    pub dropped_by_bitrate_cap: u64,
    pub delivered_count: u64,
}

impl Default for CommsBusState {
    fn default() -> Self {
        Self {
            channel_state: GilbertElliottState::Good,
            bytes_sent_in_interval: 0,
            dropped_by_loss: 0,
            dropped_by_bitrate_cap: 0,
            delivered_count: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct CommsDispatchReport {
    pub queued_for_delivery: usize,
    pub dropped_loss: u64,
    pub dropped_bitrate: u64,
    pub rf_emissions: Vec<RfEmissionEvent>,
}

/// Steps the Gilbert-Elliott channel state and dispatches prioritized outbound messages
/// under a hard byte cap, variable latency buffer, and RF signature emission.
pub fn dispatch_zero_trust_comms(
    bus: &mut CommsBusState,
    inbox_buffer: &mut TimestampedDelayBuffer<CommsPacket>,
    messages: &[OutboundMessage],
    sender_pos_ned_m: WorldVec3,
    params: &CommsLinkParams,
    rng: &mut DeterministicRng,
) -> Result<CommsDispatchReport, CommsBusError> {
    params.validate()?;
    bus.bytes_sent_in_interval = 0;

    // Sort highest priority first, then deterministic (tx_time, seq_no).
    let mut ordered: Vec<OutboundMessage> = messages.to_vec();
    ordered.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| a.tx_time.cmp(&b.tx_time))
            .then_with(|| a.seq_no.cmp(&b.seq_no))
    });

    let mut report = CommsDispatchReport::default();

    for msg in ordered {
        // Advance Gilbert-Elliott Markov chain per packet.
        let u_trans = rng.next_f64_unit();
        bus.channel_state = match bus.channel_state {
            GilbertElliottState::Good => {
                if u_trans < params.p_good_to_bad {
                    GilbertElliottState::Bad
                } else {
                    GilbertElliottState::Good
                }
            }
            GilbertElliottState::Bad => {
                if u_trans < params.p_bad_to_good {
                    GilbertElliottState::Good
                } else {
                    GilbertElliottState::Bad
                }
            }
        };

        // Hard bitrate cap check: drop low-priority messages first when budget is exceeded.
        let next_bytes = bus
            .bytes_sent_in_interval
            .saturating_add(msg.payload_bytes.len());
        if next_bytes > params.max_bytes_per_interval {
            bus.dropped_by_bitrate_cap = bus.dropped_by_bitrate_cap.saturating_add(1);
            report.dropped_bitrate += 1;
            continue;
        }

        // Bursty loss check.
        let drop_prob = match bus.channel_state {
            GilbertElliottState::Good => params.drop_prob_good,
            GilbertElliottState::Bad => params.drop_prob_bad,
        };
        if rng.next_f64_unit() < drop_prob {
            bus.dropped_by_loss = bus.dropped_by_loss.saturating_add(1);
            report.dropped_loss += 1;
            continue;
        }

        // Every actual transmission emits a detectable RF signature.
        if params.tx_power_per_packet_w > 0.0 {
            report.rf_emissions.push(RfEmissionEvent {
                emitter_id: msg.sender_id,
                pos_ned_m: sender_pos_ned_m,
                tx_power_w: params.tx_power_per_packet_w,
            });
        }

        let jitter_ns = if params.jitter_span_ns > 0 {
            ((rng.next_f64_unit() * (params.jitter_span_ns as f64)) as u64)
                .min(params.jitter_span_ns)
        } else {
            0
        };
        let total_delay_ns = params.min_latency_ns.saturating_add(jitter_ns);
        let delivery_time = SimTimeNs(msg.tx_time.0.saturating_add(total_delay_ns));

        let _ = inbox_buffer.push_at(
            delivery_time,
            CommsPacket {
                sender_id: msg.sender_id,
                tx_time: msg.tx_time,
                delivery_time,
                seq_no: msg.seq_no,
                payload_bytes: msg.payload_bytes,
            },
        );

        bus.bytes_sent_in_interval = next_bytes;
        bus.delivered_count = bus.delivered_count.saturating_add(1);
        report.queued_for_delivery += 1;
    }

    Ok(report)
}

/// Injects Byzantine spoofed track packets directly into the network delivery buffer
/// with variable latency so trackers must reject forged or inconsistent peer reports.
pub fn inject_byzantine_tracks(
    target_buffer: &mut TimestampedDelayBuffer<CommsPacket>,
    injections: &[ByzantineInjectedTrack],
    extra_delay_ns: u64,
) {
    for inj in injections {
        let mut encoded = Vec::with_capacity(49);
        encoded.push(u8::from(inj.is_byzantine_forged));
        encoded.extend_from_slice(&inj.forged_pos_ned_m.north_m.to_le_bytes());
        encoded.extend_from_slice(&inj.forged_pos_ned_m.east_m.to_le_bytes());
        encoded.extend_from_slice(&inj.forged_pos_ned_m.down_m.to_le_bytes());
        encoded.extend_from_slice(&inj.forged_vel_ned_mps.north_m.to_le_bytes());
        encoded.extend_from_slice(&inj.forged_vel_ned_mps.east_m.to_le_bytes());
        encoded.extend_from_slice(&inj.forged_vel_ned_mps.down_m.to_le_bytes());

        let delivery_time = SimTimeNs(inj.inject_time.0.saturating_add(extra_delay_ns));
        let _ = target_buffer.push_at(
            delivery_time,
            CommsPacket {
                sender_id: inj.forged_sender_id,
                tx_time: inj.inject_time,
                delivery_time,
                seq_no: inj.seq_no,
                payload_bytes: encoded,
            },
        );
    }
}
