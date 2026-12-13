use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use core_sim::state_hash::WorldState;
use core_sim::time::SimTimeNs;
use thiserror::Error;

const MAGIC_BYTES: &[u8; 8] = b"SWMRPL01";
const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum ReplayError {
    #[error("I/O error in replay logger: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid replay file header magic bytes")]
    InvalidMagic,
    #[error("unsupported replay format version {found}; expected {expected}")]
    UnsupportedVersion { found: u32, expected: u32 },
    #[error("replay frame truncated at record {record_index}")]
    TruncatedFrame { record_index: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayHeader {
    pub version: u32,
    pub master_seed: u64,
    pub config_hash: u64,
    pub initial_state_hash: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayFrameRecord {
    pub time_ns: u64,
    pub tick_count: u64,
    pub agent_count: u32,
    pub state_hash: u64,
}

pub struct BinaryReplayWriter {
    writer: BufWriter<File>,
    frames_written: u64,
}

impl BinaryReplayWriter {
    pub fn create(
        path: &Path,
        master_seed: u64,
        config_hash: u64,
        initial_state_hash: u64,
    ) -> Result<Self, ReplayError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(MAGIC_BYTES)?;
        writer.write_all(&FORMAT_VERSION.to_le_bytes())?;
        writer.write_all(&master_seed.to_le_bytes())?;
        writer.write_all(&config_hash.to_le_bytes())?;
        writer.write_all(&initial_state_hash.to_le_bytes())?;
        Ok(Self {
            writer,
            frames_written: 0,
        })
    }

    pub fn record_state(&mut self, world: &WorldState) -> Result<(), ReplayError> {
        let agent_count_u32 = u32::try_from(world.agents.len()).unwrap_or(u32::MAX);
        let state_hash = world.canonical_hash();
        self.writer.write_all(&world.time.0.to_le_bytes())?;
        self.writer.write_all(&world.tick_count.to_le_bytes())?;
        self.writer.write_all(&agent_count_u32.to_le_bytes())?;
        self.writer.write_all(&state_hash.to_le_bytes())?;
        self.frames_written = self.frames_written.saturating_add(1);
        Ok(())
    }

    pub fn flush_and_sync(&mut self) -> Result<u64, ReplayError> {
        self.writer.flush()?;
        Ok(self.frames_written)
    }
}

pub fn read_binary_replay(
    path: &Path,
) -> Result<(ReplayHeader, Vec<ReplayFrameRecord>), ReplayError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut magic = [0_u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != MAGIC_BYTES {
        return Err(ReplayError::InvalidMagic);
    }

    let version = read_u32_le(&mut reader)?;
    if version != FORMAT_VERSION {
        return Err(ReplayError::UnsupportedVersion {
            found: version,
            expected: FORMAT_VERSION,
        });
    }

    let master_seed = read_u64_le(&mut reader)?;
    let config_hash = read_u64_le(&mut reader)?;
    let initial_state_hash = read_u64_le(&mut reader)?;

    let header = ReplayHeader {
        version,
        master_seed,
        config_hash,
        initial_state_hash,
    };

    let mut records = Vec::new();
    let mut idx: u64 = 0;
    loop {
        let mut time_buf = [0_u8; 8];
        match reader.read_exact(&mut time_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(ReplayError::Io(e)),
        }
        let time_ns = u64::from_le_bytes(time_buf);

        let tick_count = read_u64_le(&mut reader)
            .map_err(|_| ReplayError::TruncatedFrame { record_index: idx })?;
        let agent_count = read_u32_le(&mut reader)
            .map_err(|_| ReplayError::TruncatedFrame { record_index: idx })?;
        let state_hash = read_u64_le(&mut reader)
            .map_err(|_| ReplayError::TruncatedFrame { record_index: idx })?;

        records.push(ReplayFrameRecord {
            time_ns,
            tick_count,
            agent_count,
            state_hash,
        });
        idx = idx.saturating_add(1);
    }

    Ok((header, records))
}

fn read_u32_le<R: Read>(reader: &mut R) -> Result<u32, std::io::Error> {
    let mut buf = [0_u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64_le<R: Read>(reader: &mut R) -> Result<u64, std::io::Error> {
    let mut buf = [0_u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

pub fn sim_time_from_record(rec: ReplayFrameRecord) -> SimTimeNs {
    SimTimeNs(rec.time_ns)
}
