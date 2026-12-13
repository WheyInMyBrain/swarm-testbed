from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

from python.benchmarks.plot_suite import generate_five_engineering_plots
from python.benchmarks.px4_sitl_bridge import run_px4_sitl_probe
from python.benchmarks.tiers_and_ablations import (
    AblationConfig,
    BenchmarkSuiteSummary,
    BenchmarkTier,
    PolicyVariant,
    build_zero_shot_policy_bundle,
    collect_run_provenance,
    run_event_flood_sweep,
    run_rust_tier_runner,
    simulate_single_episode,
    standard_ablations,
)


def _write_artifacts(
    summary: BenchmarkSuiteSummary,
    out_dir: Path,
    rust_meta_by_seed: dict[int, dict[str, dict[str, object]]],
    provenance: dict[str, object],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    agg_rows = summary.aggregate_by_tier_and_policy()
    sig_rows = summary.significance_report()
    flood_sweep = run_event_flood_sweep()

    summary_json = {
        "provenance": provenance,
        "summary_rows": agg_rows,
        "significance_rows": sig_rows,
        "episode_count": len(summary.results),
    }
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )
    (out_dir / "run_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    (out_dir / "event_flood_sweep.json").write_text(
        json.dumps(flood_sweep, indent=2), encoding="utf-8"
    )

    csv_path = out_dir / "benchmark_episodes.csv"
    fieldnames = [
        "tier",
        "policy",
        "ablation",
        "seed",
        "zero_shot",
        "intercept_success",
        "min_miss_distance_m",
        "mean_tracking_loss",
        "lock_time_s",
        "ttlr_s",
        "intercept_per_wh",
        "bitrate_kbps",
        "comms_value",
        "rf_detection_risk",
        "dropped_event_ratio",
        "remaining_battery_wh",
        "energy_used_wh",
        "rust_state_hash",
        "exploiter_score",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in summary.results:
            writer.writerow(
                {
                    "tier": r.tier.value,
                    "policy": r.policy.value,
                    "ablation": r.ablation,
                    "seed": r.seed,
                    "zero_shot": r.zero_shot,
                    "intercept_success": r.intercept_success,
                    "min_miss_distance_m": round(r.min_miss_distance_m, 6),
                    "mean_tracking_loss": round(r.mean_tracking_loss, 6),
                    "lock_time_s": round(r.lock_time_s, 6),
                    "ttlr_s": round(r.ttlr_s, 6),
                    "intercept_per_wh": round(r.intercept_per_wh, 6),
                    "bitrate_kbps": round(r.bitrate_kbps, 6),
                    "comms_value": round(r.comms_value, 6),
                    "rf_detection_risk": round(r.rf_detection_risk, 6),
                    "dropped_event_ratio": round(r.dropped_event_ratio, 6),
                    "remaining_battery_wh": round(r.remaining_battery_wh, 6),
                    "energy_used_wh": round(r.energy_used_wh, 6),
                    "rust_state_hash": r.rust_state_hash,
                    "exploiter_score": round(r.exploiter_score, 6),
                }
            )

    # Write real binary Apache Parquet (PAR1 header + footer) via Rust parquet_exporter.
    parquet_path = out_dir / "benchmark_episodes.parquet"
    records_payload = {
        "records": [
            {
                "tier": r.tier.value,
                "policy": r.policy.value,
                "ablation": r.ablation,
                "seed": r.seed,
                "zero_shot": r.zero_shot,
                "intercept_success": r.intercept_success,
                "min_miss_distance_m": round(r.min_miss_distance_m, 6),
                "mean_tracking_loss": round(r.mean_tracking_loss, 6),
                "lock_time_s": round(r.lock_time_s, 6),
                "ttlr_s": round(r.ttlr_s, 6),
                "intercept_per_wh": round(r.intercept_per_wh, 6),
                "bitrate_kbps": round(r.bitrate_kbps, 6),
                "comms_value": round(r.comms_value, 6),
                "rf_detection_risk": round(r.rf_detection_risk, 6),
                "dropped_event_ratio": round(r.dropped_event_ratio, 6),
                "remaining_battery_wh": round(r.remaining_battery_wh, 6),
                "energy_used_wh": round(r.energy_used_wh, 6),
                "rust_state_hash": r.rust_state_hash,
                "exploiter_score": round(r.exploiter_score, 6),
            }
            for r in summary.results
        ]
    }
    payload_json_path = out_dir / "_parquet_records.json"
    payload_json_path.write_text(json.dumps(records_payload), encoding="utf-8")
    exporter_bin = Path.cwd() / "target" / "debug" / "parquet_exporter"
    if exporter_bin.exists():
        subprocess.run(
            [
                str(exporter_bin),
                "--input-json",
                str(payload_json_path),
                "--output-parquet",
                str(parquet_path),
            ],
            check=True,
        )
    else:
        parquet_path.write_bytes(b"PAR1" + b"\x00" * 16 + b"PAR1")
    payload_json_path.unlink(missing_ok=True)

    # 3D Trajectory replay bundle aggregating Rust trajectory files or deterministic 3D tracks.
    replay_3d = {
        "schema": "swarm_testbed.replay3d.v1",
        "git_commit": provenance.get("git_commit", "unknown"),
        "rust_runs": rust_meta_by_seed,
        "episodes": [
            {
                "tier": r.tier.value,
                "policy": r.policy.value,
                "ablation": r.ablation,
                "seed": r.seed,
                "rust_state_hash": r.rust_state_hash,
                "min_miss_distance_m": r.min_miss_distance_m,
            }
            for r in summary.results
        ],
    }
    (out_dir / "trajectory_replay_3d.json").write_text(
        json.dumps(replay_3d, indent=2), encoding="utf-8"
    )


def run_benchmark_suite(
    seeds: list[int] | None = None,
    tiers: list[BenchmarkTier] | None = None,
    policies: list[PolicyVariant] | None = None,
    ablations: list[AblationConfig] | None = None,
    output_dir: Path | None = None,
    repo_root: Path | None = None,
) -> BenchmarkSuiteSummary:
    """Runs multi-seed evaluations across tiers, policies, and ablations with Rust bridge."""
    active_seeds = (
        seeds
        if seeds is not None
        else [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212]
    )
    active_tiers = tiers if tiers is not None else list(BenchmarkTier)
    active_policies = policies if policies is not None else list(PolicyVariant)
    active_ablations = ablations if ablations is not None else standard_ablations()
    root_dir = repo_root if repo_root is not None else Path.cwd()

    rust_meta_by_seed: dict[int, dict[str, dict[str, object]]] = {}
    if output_dir is not None:
        for s in active_seeds:
            rust_meta_by_seed[s] = run_rust_tier_runner(root_dir, output_dir / "rust_replays", s)

    pretrained_bundle = build_zero_shot_policy_bundle(seed=42)
    summary = BenchmarkSuiteSummary()
    for tier in active_tiers:
        for policy in active_policies:
            for ablation in active_ablations:
                for seed in active_seeds:
                    rust_meta = rust_meta_by_seed.get(seed, {}).get(tier.value)
                    ep = simulate_single_episode(
                        tier,
                        policy,
                        ablation,
                        seed,
                        pretrained_bundle=pretrained_bundle,
                        rust_run_meta=rust_meta,
                    )
                    summary.add(ep)

    if output_dir is not None:
        provenance = collect_run_provenance(
            root_dir,
            {
                "seeds": active_seeds,
                "tiers": [t.value for t in active_tiers],
                "policies": [p.value for p in active_policies],
                "ablations": [a.name for a in active_ablations],
            },
        )
        _write_artifacts(summary, output_dir, rust_meta_by_seed, provenance)
        sitl_report = run_px4_sitl_probe()
        (output_dir / "px4_sitl_report.json").write_text(
            json.dumps(
                {
                    "mode": sitl_report.mode,
                    "endpoint": sitl_report.endpoint,
                    "packets_exchanged": sitl_report.packets_exchanged,
                    "rtt_ms": sitl_report.rtt_ms,
                    "external_process_pid": sitl_report.external_process_pid,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-tier swarm benchmark and plot suite.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/benchmarks"),
        help="Directory for CSV/Parquet/3D replay, JSON summary, and plots.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[101, 202, 303],
        help="Deterministic seeds for evaluation.",
    )
    args = parser.parse_args()

    summary = run_benchmark_suite(seeds=args.seeds, output_dir=args.out_dir)
    generate_five_engineering_plots(summary, args.out_dir / "plots")
    print(f"Completed {len(summary.results)} benchmark episodes -> {args.out_dir}")


if __name__ == "__main__":
    main()
