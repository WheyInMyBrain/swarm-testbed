use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, UInt32Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use core_sim::state_hash::WorldState;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ParquetExportError {
    #[error("I/O error writing parquet file: {0}")]
    Io(#[from] std::io::Error),
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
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
