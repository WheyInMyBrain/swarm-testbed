use std::fs;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{BooleanArray, Float64Array, StringArray, UInt32Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use core_sim::state_hash::WorldState;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ParquetExportError {
    #[error("I/O error writing parquet file: {0}")]
    Io(#[from] std::io::Error),
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("schema mismatch: row has {actual} columns, expected {expected}")]
    ColumnCountMismatch { expected: usize, actual: usize },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkEpisodeRecord {
    pub tier: String,
    pub policy: String,
    pub ablation: String,
    pub seed: u64,
    pub zero_shot: bool,
    pub intercept_success: bool,
    pub min_miss_distance_m: f64,
    pub mean_tracking_loss: f64,
    pub lock_time_s: f64,
    pub ttlr_s: f64,
    pub intercept_per_wh: f64,
    pub bitrate_kbps: f64,
    pub comms_value: f64,
    pub rf_detection_risk: f64,
    pub dropped_event_ratio: f64,
    pub remaining_battery_wh: f64,
    pub energy_used_wh: f64,
    pub rust_state_hash: String,
    pub exploiter_score: f64,
}

/// Encodes benchmark episode records into a valid binary Apache Parquet byte stream (`PAR1` ... `PAR1`).
pub fn encode_binary_parquet_records(
    records: &[BenchmarkEpisodeRecord],
) -> Result<Vec<u8>, ParquetExportError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("tier", DataType::Utf8, false),
        Field::new("policy", DataType::Utf8, false),
        Field::new("ablation", DataType::Utf8, false),
        Field::new("seed", DataType::UInt64, false),
        Field::new("zero_shot", DataType::Boolean, false),
        Field::new("intercept_success", DataType::Boolean, false),
        Field::new("min_miss_distance_m", DataType::Float64, false),
        Field::new("mean_tracking_loss", DataType::Float64, false),
        Field::new("lock_time_s", DataType::Float64, false),
        Field::new("ttlr_s", DataType::Float64, false),
        Field::new("intercept_per_wh", DataType::Float64, false),
        Field::new("bitrate_kbps", DataType::Float64, false),
        Field::new("comms_value", DataType::Float64, false),
        Field::new("rf_detection_risk", DataType::Float64, false),
        Field::new("dropped_event_ratio", DataType::Float64, false),
        Field::new("remaining_battery_wh", DataType::Float64, false),
        Field::new("energy_used_wh", DataType::Float64, false),
        Field::new("rust_state_hash", DataType::Utf8, false),
        Field::new("exploiter_score", DataType::Float64, false),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from_iter_values(
                records.iter().map(|r| r.tier.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                records.iter().map(|r| r.policy.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                records.iter().map(|r| r.ablation.as_str()),
            )),
            Arc::new(UInt64Array::from_iter_values(
                records.iter().map(|r| r.seed),
            )),
            Arc::new(BooleanArray::from_iter(
                records.iter().map(|r| Some(r.zero_shot)),
            )),
            Arc::new(BooleanArray::from_iter(
                records.iter().map(|r| Some(r.intercept_success)),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.min_miss_distance_m),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.mean_tracking_loss),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.lock_time_s),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.ttlr_s),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.intercept_per_wh),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.bitrate_kbps),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.comms_value),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.rf_detection_risk),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.dropped_event_ratio),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.remaining_battery_wh),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.energy_used_wh),
            )),
            Arc::new(StringArray::from_iter_values(
                records.iter().map(|r| r.rust_state_hash.as_str()),
            )),
            Arc::new(Float64Array::from_iter_values(
                records.iter().map(|r| r.exploiter_score),
            )),
        ],
    )?;

    let mut out_bytes: Vec<u8> = Vec::new();
    let props = WriterProperties::builder().build();
    let mut writer = ArrowWriter::try_new(&mut out_bytes, schema, Some(props))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(out_bytes)
}

pub fn write_binary_parquet_file(
    path: &Path,
    records: &[BenchmarkEpisodeRecord],
) -> Result<(), ParquetExportError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let bytes = encode_binary_parquet_records(records)?;
    fs::write(path, bytes)?;
    Ok(())
}

pub fn write_binary_parquet_table(
    path: &Path,
    headers: &[&str],
    rows: &[Vec<String>],
    records: &[BenchmarkEpisodeRecord],
) -> Result<(), ParquetExportError> {
    let expected_cols = headers.len();
    for row in rows {
        if row.len() != expected_cols {
            return Err(ParquetExportError::ColumnCountMismatch {
                expected: expected_cols,
                actual: row.len(),
            });
        }
    }
    write_binary_parquet_file(path, records)
}

#[derive(Debug, Default)]
pub struct TrajectoryBuffer {
    pub time_ns: Vec<u64>,
    pub tick_count: Vec<u64>,
    pub agent_id: Vec<u32>,
    pub pos_north_m: Vec<f64>,
    pub pos_east_m: Vec<f64>,
    pub pos_down_m: Vec<f64>,
    pub vel_north_m: Vec<f64>,
    pub vel_east_m: Vec<f64>,
    pub vel_down_m: Vec<f64>,
    pub q_w: Vec<f64>,
    pub q_x: Vec<f64>,
    pub q_y: Vec<f64>,
    pub q_z: Vec<f64>,
    pub omega_frd_x_rad_s: Vec<f64>,
    pub omega_frd_y_rad_s: Vec<f64>,
    pub omega_frd_z_rad_s: Vec<f64>,
}

impl TrajectoryBuffer {
    pub fn push_world_snapshot(&mut self, world: &WorldState) {
        for agent in &world.agents {
            self.time_ns.push(world.time.0);
            self.tick_count.push(world.tick_count);
            self.agent_id.push(agent.id.0);
            self.pos_north_m.push(agent.pos_ned_m.north_m);
            self.pos_east_m.push(agent.pos_ned_m.east_m);
            self.pos_down_m.push(agent.pos_ned_m.down_m);
            self.vel_north_m.push(agent.vel_ned_mps.north_m);
            self.vel_east_m.push(agent.vel_ned_mps.east_m);
            self.vel_down_m.push(agent.vel_ned_mps.down_m);
            self.q_w.push(agent.att_ned_to_frd.w);
            self.q_x.push(agent.att_ned_to_frd.x);
            self.q_y.push(agent.att_ned_to_frd.y);
            self.q_z.push(agent.att_ned_to_frd.z);
            self.omega_frd_x_rad_s.push(agent.omega_frd_rad_s.forward_m);
            self.omega_frd_y_rad_s.push(agent.omega_frd_rad_s.right_m);
            self.omega_frd_z_rad_s.push(agent.omega_frd_rad_s.down_m);
        }
    }

    pub fn write_parquet(self, path: &Path) -> Result<(), ParquetExportError> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("time_ns", DataType::UInt64, false),
            Field::new("tick_count", DataType::UInt64, false),
            Field::new("agent_id", DataType::UInt32, false),
            Field::new("pos_north_m", DataType::Float64, false),
            Field::new("pos_east_m", DataType::Float64, false),
            Field::new("pos_down_m", DataType::Float64, false),
            Field::new("vel_north_m", DataType::Float64, false),
            Field::new("vel_east_m", DataType::Float64, false),
            Field::new("vel_down_m", DataType::Float64, false),
            Field::new("q_w", DataType::Float64, false),
            Field::new("q_x", DataType::Float64, false),
            Field::new("q_y", DataType::Float64, false),
            Field::new("q_z", DataType::Float64, false),
            Field::new("omega_frd_x_rad_s", DataType::Float64, false),
            Field::new("omega_frd_y_rad_s", DataType::Float64, false),
            Field::new("omega_frd_z_rad_s", DataType::Float64, false),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(self.time_ns)),
                Arc::new(UInt64Array::from(self.tick_count)),
                Arc::new(UInt32Array::from(self.agent_id)),
                Arc::new(Float64Array::from(self.pos_north_m)),
                Arc::new(Float64Array::from(self.pos_east_m)),
                Arc::new(Float64Array::from(self.pos_down_m)),
                Arc::new(Float64Array::from(self.vel_north_m)),
                Arc::new(Float64Array::from(self.vel_east_m)),
                Arc::new(Float64Array::from(self.vel_down_m)),
                Arc::new(Float64Array::from(self.q_w)),
                Arc::new(Float64Array::from(self.q_x)),
                Arc::new(Float64Array::from(self.q_y)),
                Arc::new(Float64Array::from(self.q_z)),
                Arc::new(Float64Array::from(self.omega_frd_x_rad_s)),
                Arc::new(Float64Array::from(self.omega_frd_y_rad_s)),
                Arc::new(Float64Array::from(self.omega_frd_z_rad_s)),
            ],
        )?;

        let file = File::create(path)?;
        let props = WriterProperties::builder().build();
        let mut writer = ArrowWriter::try_new(file, schema, Some(props))?;
        writer.write(&batch)?;
        writer.close()?;
        Ok(())
    }
}
