use core_sim::delay_buffer::TimestampedDelayBuffer;
use core_sim::packets::{CommsPacket, ImuSample};
use core_sim::rng::AgentId;
use core_sim::scheduler::{DomainChannel, EventScheduler, SimEventKind};
use core_sim::state_hash::WorldState;
use core_sim::time::SimTimeNs;

fn run_60s_rollout(master_seed: u64, agent_count: u32) -> (u64, u64) {
    let duration_ns: u64 = 60 * SimTimeNs::NS_PER_SEC;
    let mut scheduler = EventScheduler::new();
    let _ = scheduler.schedule_periodic(
        DomainChannel::Physics1000Hz,
        SimTimeNs::ZERO,
        SimTimeNs(duration_ns),
    );
    let _ = scheduler.schedule_periodic(
        DomainChannel::Estimation100Hz,
        SimTimeNs::ZERO,
        SimTimeNs(duration_ns),
    );
    let _ = scheduler.schedule_periodic(
        DomainChannel::Comms50Hz,
        SimTimeNs::ZERO,
        SimTimeNs(duration_ns),
    );

    let mut world = WorldState::new(master_seed, agent_count);
    let mut physics_ticks: u64 = 0;

    while let Some(ev) = scheduler.pop_next_until(SimTimeNs(duration_ns)) {
        if let SimEventKind::PeriodicTick {
            channel: DomainChannel::Physics1000Hz,
        } = ev.kind
        {
            world.step_deterministic_stub(DomainChannel::Physics1000Hz.period_ns());
            physics_ticks += 1;
        }
    }

    (physics_ticks, world.canonical_hash())
}

#[test]
fn rollout_60s_bit_exact_determinism() {
    let seed = 0x5EED_2026_u64;
    let (ticks_a, hash_a) = run_60s_rollout(seed, 8);
    let (ticks_b, hash_b) = run_60s_rollout(seed, 8);

    assert_eq!(ticks_a, 60_000);
    assert_eq!(ticks_b, 60_000);
    assert_eq!(hash_a, hash_b);

    let (_ticks_c, hash_different_seed) = run_60s_rollout(seed + 1, 8);
    assert_ne!(hash_a, hash_different_seed);
}

#[test]
fn out_of_order_and_delayed_packet_buffer() {
    let mut imu_buf: TimestampedDelayBuffer<ImuSample> =
        TimestampedDelayBuffer::new(16).unwrap_or_else(|_| unreachable!());
    let mut comms_buf: TimestampedDelayBuffer<CommsPacket> =
        TimestampedDelayBuffer::new(4).unwrap_or_else(|_| unreachable!());

    // Arrive out of order: 30ms packet pushed first, 10ms second, 20ms third.
    let _ = imu_buf.push_at(
        SimTimeNs(30_000_000),
        ImuSample {
            timestamp: SimTimeNs(30_000_000),
            accel_frd_mps2: Default::default(),
            gyro_frd_rad_s: Default::default(),
        },
    );
    let _ = imu_buf.push_at(
        SimTimeNs(10_000_000),
        ImuSample {
            timestamp: SimTimeNs(10_000_000),
            accel_frd_mps2: Default::default(),
            gyro_frd_rad_s: Default::default(),
        },
    );
    let _ = imu_buf.push_at(
        SimTimeNs(20_000_000),
        ImuSample {
            timestamp: SimTimeNs(20_000_000),
            accel_frd_mps2: Default::default(),
            gyro_frd_rad_s: Default::default(),
        },
    );

    let ready_20ms = imu_buf.drain_ready(SimTimeNs(20_000_000));
    assert_eq!(ready_20ms.len(), 2);
    assert_eq!(ready_20ms[0].timestamp, SimTimeNs(10_000_000));
    assert_eq!(ready_20ms[1].timestamp, SimTimeNs(20_000_000));
    assert_eq!(imu_buf.len(), 1);

    let ready_30ms = imu_buf.drain_ready(SimTimeNs(30_000_000));
    assert_eq!(ready_30ms.len(), 1);
    assert_eq!(ready_30ms[0].timestamp, SimTimeNs(30_000_000));
    assert!(imu_buf.is_empty());

    // Capacity overflow test on comms buffer (capacity 4, push 6).
    for seq in 0..6_u64 {
        let _ = comms_buf.push_at(
            SimTimeNs(50_000_000),
            CommsPacket {
                sender_id: AgentId(1),
                tx_time: SimTimeNs(10_000_000),
                delivery_time: SimTimeNs(50_000_000),
                seq_no: seq,
                payload_bytes: vec![seq as u8],
            },
        );
    }
    assert_eq!(comms_buf.dropped_overflow(), 2);
    let delivered = comms_buf.drain_ready(SimTimeNs(50_000_000));
    assert_eq!(delivered.len(), 4);
    assert_eq!(delivered[0].seq_no, 2);
    assert_eq!(delivered[3].seq_no, 5);
}
