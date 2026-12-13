use std::env;
use std::fs;
use std::path::PathBuf;

use replay_logger::parquet_export::{BenchmarkEpisodeRecord, write_binary_parquet_file};
use serde::Deserialize;

#[derive(Deserialize)]
struct ExportPayload {
    records: Vec<BenchmarkEpisodeRecord>,
}

fn main() {
    let mut input_json: Option<PathBuf> = None;
    let mut output_parquet: Option<PathBuf> = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input-json" => input_json = args.next().map(PathBuf::from),
            "--output-parquet" => output_parquet = args.next().map(PathBuf::from),
            _ => {}
        }
    }

    let (Some(in_path), Some(out_path)) = (input_json, output_parquet) else {
        std::process::exit(1);
    };
    let raw = match fs::read_to_string(&in_path) {
        Ok(s) => s,
        Err(_) => std::process::exit(2),
    };
    let payload: ExportPayload = match serde_json::from_str(&raw) {
        Ok(p) => p,
        Err(_) => std::process::exit(3),
    };
    if write_binary_parquet_file(&out_path, &payload.records).is_err() {
        std::process::exit(4);
    }
}
