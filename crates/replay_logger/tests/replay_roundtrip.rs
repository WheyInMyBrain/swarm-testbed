use std::env;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use core_sim::state_hash::WorldState;
use replay_logger::binary_log::{BinaryReplayWriter, read_binary_replay};
use replay_logger::parquet_export::TrajectoryBuffer;

#[test]
fn binary_replay_and_parquet_export_roundtrip() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|e| panic!("clock error: {e}"))
        .as_nanos();
    let dir = env::temp_dir().join(format!("swarm_testbed_phase0_{nanos}"));
    fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("mkdir failed: {e}"));

    let bin_path = dir.join("rollout.bin");
    let pq_path = dir.join("trajectories.parquet");

    let mut world = WorldState::new(0x5EED_2026, 4);
    let init_hash = world.canonical_hash();

    let mut writer = BinaryReplayWriter::create(&bin_path, 0x5EED_2026, 0xABCD_1234, init_hash)
        .unwrap_or_else(|e| panic!("create replay failed: {e}"));
    let mut traj = TrajectoryBuffer::default();

    for _ in 0..10 {
        world.step_deterministic_stub(1_000_000);
        writer
            .record_state(&world)
            .unwrap_or_else(|e| panic!("record_state failed: {e}"));
        traj.push_world_snapshot(&world);
    }

    let written = writer
        .flush_and_sync()
        .unwrap_or_else(|e| panic!("flush failed: {e}"));
    assert_eq!(written, 10);

    traj.write_parquet(&pq_path)
        .unwrap_or_else(|e| panic!("write_parquet failed: {e}"));
    assert!(pq_path.exists());

    let (header, records) =
        read_binary_replay(&bin_path).unwrap_or_else(|e| panic!("read replay failed: {e}"));
    assert_eq!(header.master_seed, 0x5EED_2026);
    assert_eq!(header.config_hash, 0xABCD_1234);
    assert_eq!(header.initial_state_hash, init_hash);
    assert_eq!(records.len(), 10);
    assert_eq!(records[9].tick_count, 10);

    let _ = fs::remove_dir_all(&dir);
}
