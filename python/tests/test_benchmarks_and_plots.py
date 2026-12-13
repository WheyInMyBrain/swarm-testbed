from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from python.benchmarks.plot_suite import generate_five_engineering_plots
from python.benchmarks.run_benchmarks import run_benchmark_suite
from python.benchmarks.tiers_and_ablations import (
    BenchmarkTier,
    PolicyVariant,
    run_event_flood_sweep,
    standard_ablations,
)


class BenchmarkAndPlotsTests(unittest.TestCase):
    def test_four_tier_zero_shot_benchmark_ablations_and_five_plots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            summary = run_benchmark_suite(
                seeds=[11, 22],
                tiers=list(BenchmarkTier),
                policies=list(PolicyVariant),
                ablations=standard_ablations(),
                output_dir=root,
            )

            self.assertTrue((root / "benchmark_summary.json").exists())
            self.assertTrue((root / "benchmark_episodes.csv").exists())
            self.assertTrue((root / "benchmark_episodes.parquet").exists())
            parquet_bytes = (root / "benchmark_episodes.parquet").read_bytes()
            self.assertTrue(parquet_bytes.startswith(b"PAR1"))
            self.assertTrue(parquet_bytes.endswith(b"PAR1"))
            self.assertTrue((root / "px4_sitl_report.json").exists())
            self.assertTrue((root / "trajectory_replay_3d.json").exists())

            expected_episodes = (
                len(BenchmarkTier) * len(PolicyVariant) * len(standard_ablations()) * 2
            )
            self.assertEqual(len(summary.results), expected_episodes)
            self.assertGreater(len(summary.significance_report()), 0)

            plot_paths = generate_five_engineering_plots(summary, root / "plots")
            self.assertEqual(len(plot_paths), 5)
            for path in plot_paths.values():
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)

    def test_event_flood_sweep_returns_empirical_drop_and_ttlr_metrics(self) -> None:
        rates = np.logspace(5.0, 7.0, 9)
        sweep = run_event_flood_sweep(event_rates_hz=rates)

        expected_keys = {
            "rates_hz",
            "anytime_drop_ratio",
            "fixed_drop_ratio",
            "anytime_ttlr_s",
            "fixed_ttlr_s",
        }
        self.assertTrue(expected_keys.issubset(sweep.keys()))
        self.assertEqual(len(sweep["rates_hz"]), len(rates))
        self.assertAlmostEqual(sweep["rates_hz"][0], 1.0e5, places=3)
        self.assertAlmostEqual(sweep["rates_hz"][-1], 1.0e7, places=3)

        for key in ("anytime_drop_ratio", "fixed_drop_ratio", "anytime_ttlr_s", "fixed_ttlr_s"):
            self.assertEqual(len(sweep[key]), len(rates))
            for val in sweep[key]:
                self.assertTrue(np.isfinite(val))
                self.assertGreaterEqual(val, 0.0)

        for drop_val in (*sweep["anytime_drop_ratio"], *sweep["fixed_drop_ratio"]):
            self.assertLessEqual(drop_val, 1.0)

        self.assertGreater(sweep["fixed_drop_ratio"][-1], 0.25)
        self.assertLessEqual(sweep["anytime_drop_ratio"][-1], sweep["fixed_drop_ratio"][-1])


if __name__ == "__main__":
    unittest.main()
