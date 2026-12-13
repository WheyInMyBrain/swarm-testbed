use std::fs;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("I/O error writing run manifest: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunManifest {
    pub schema_version: u32,
    pub scenario_name: String,
    pub master_seed: u64,
    pub config_hash: u64,
    pub initial_state_hash: u64,
    pub git_commit: String,
    pub rustc_version: String,
    pub os_arch: String,
}

impl RunManifest {
    pub fn capture(
        repo_root: &Path,
        scenario_name: &str,
        master_seed: u64,
        config_hash: u64,
        initial_state_hash: u64,
    ) -> Self {
        let git_commit = read_git_commit(repo_root).unwrap_or_else(|| "unknown".to_string());
        let rustc_version = read_rustc_version().unwrap_or_else(|| "unknown".to_string());
        let os_arch = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);

        Self {
            schema_version: 1,
            scenario_name: scenario_name.to_string(),
            master_seed,
            config_hash,
            initial_state_hash,
            git_commit,
            rustc_version,
            os_arch,
        }
    }

    pub fn write_bundle(
        &self,
        run_dir: &Path,
        raw_config_toml: Option<&str>,
    ) -> Result<(), ManifestError> {
        fs::create_dir_all(run_dir)?;
        let manifest_path = run_dir.join("run_manifest.json");
        let serialized = serde_json::to_string_pretty(self)?;
        fs::write(manifest_path, serialized)?;

        if let Some(toml_text) = raw_config_toml {
            let cfg_snapshot_path = run_dir.join("config_snapshot.toml");
            fs::write(cfg_snapshot_path, toml_text)?;
        }
        Ok(())
    }
}

fn read_git_commit(repo_root: &Path) -> Option<String> {
    let output = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(repo_root)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sha = String::from_utf8(output.stdout).ok()?;
    let trimmed = sha.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn read_rustc_version() -> Option<String> {
    let output = Command::new("rustc").arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let ver = String::from_utf8(output.stdout).ok()?;
    let trimmed = ver.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}
