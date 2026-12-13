from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def verify_and_inspect(out_dir: Path, top_n: int = 12) -> None:
    """Verifies generated benchmark artifacts and prints key metrics and significance rows."""
    expected_files = [
        out_dir / "benchmark_summary.json",
        out_dir / "run_provenance.json",
        out_dir / "event_flood_sweep.json",
        out_dir / "px4_sitl_report.json",
        out_dir / "benchmark_episodes.csv",
        out_dir / "benchmark_episodes.parquet",
        out_dir / "trajectory_replay_3d.json",
        out_dir / "plots" / "01_intercept_per_watt_hour.png",
        out_dir / "plots" / "02_bitrate_vs_intercept_pareto.png",
        out_dir / "plots" / "03_event_flood_degradation_curve.png",
        out_dir / "plots" / "04_time_to_lock_recovery.png",
        out_dir / "plots" / "05_emcon_tradeoff_surface.png",
    ]

    for path in expected_files:
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Empty artifact: {path}")

    parquet_bytes = (out_dir / "benchmark_episodes.parquet").read_bytes()
    if not (parquet_bytes.startswith(b"PAR1") and parquet_bytes.endswith(b"PAR1")):
        raise ValueError("benchmark_episodes.parquet is missing leading/trailing PAR1 bytes")

    summary = json.loads((out_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    provenance = json.loads((out_dir / "run_provenance.json").read_text(encoding="utf-8"))
    flood = json.loads((out_dir / "event_flood_sweep.json").read_text(encoding="utf-8"))
    sitl = json.loads((out_dir / "px4_sitl_report.json").read_text(encoding="utf-8"))
    replay3d = json.loads((out_dir / "trajectory_replay_3d.json").read_text(encoding="utf-8"))

    with (out_dir / "benchmark_episodes.csv").open(newline="", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))

    episode_count = int(summary["episode_count"])
    if episode_count != len(csv_rows) or episode_count <= 0:
        raise ValueError(f"Episode count mismatch: summary={episode_count}, csv={len(csv_rows)}")
    if replay3d.get("schema") != "swarm_testbed.replay3d.v1":
        raise ValueError("Unexpected 3D replay schema")

    commit_short = str(provenance.get("git_commit", "unknown"))[:12]
    print(
        f"Verified {len(expected_files)} artifacts | episodes={len(csv_rows)} | "
        f"sig_rows={len(summary['significance_rows'])} | sitl={sitl.get('mode')} | "
        f"commit={commit_short}"
    )

    print("\n--- Aggregated Metrics (HYBRID_SHAC_MAPPO vs CLASSICAL_APN_MPC) ---")
    for row in summary["summary_rows"][:top_n]:
        print(
            f"{row['tier']} | {row['policy']} | {row['ablation']} | "
            f"miss={float(row['mean_miss_distance_m']):.2f}m | "
            f"ttlr={float(row['mean_ttlr_s']):.3f}s | "
            f"wh={float(row['mean_remaining_battery_wh']):.1f}Wh rem | "
            f"rf_risk={float(row['mean_rf_detection_risk']):.2f}"
        )

    print("\n--- Paired Significance Rows (Classical miss minus Hybrid miss) ---")
    for sig in summary["significance_rows"][:top_n]:
        print(
            f"{sig['tier']} | {sig['ablation']} | "
            f"delta_miss={float(sig['miss_reduction_mean_m']):+.3f}m "
            f"(+-{float(sig['miss_reduction_ci95_m']):.3f}m) | "
            f"p={float(sig['p_value']):.4f}"
        )

    if flood.get("rates_hz") and flood.get("anytime_drop_ratio") and flood.get("fixed_drop_ratio"):
        rate_min = float(flood["rates_hz"][0])
        rate_max = float(flood["rates_hz"][-1])
        print(
            f"\n--- Event Flood Sweep ({rate_min:.0e} to {rate_max:.0e} Hz) ---\n"
            f"At 1e7 Hz -> fixed_drop={float(flood['fixed_drop_ratio'][-1]):.3f}, "
            f"anytime_drop={float(flood['anytime_drop_ratio'][-1]):.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify benchmark outputs and inspect metrics and significance rows."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/benchmarks"),
        help="Benchmark output directory to verify and inspect.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=12,
        help="Maximum summary and significance rows to display.",
    )
    args = parser.parse_args()
    verify_and_inspect(out_dir=args.out_dir, top_n=args.top_n)


if __name__ == "__main__":
    main()
