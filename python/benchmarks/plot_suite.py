from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from python.benchmarks.tiers_and_ablations import BenchmarkSuiteSummary, run_event_flood_sweep


def generate_five_engineering_plots(
    summary: BenchmarkSuiteSummary,
    out_dir: Path,
) -> dict[str, Path]:
    """Renders the 5 core Phase 6 engineering plots and returns output paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = summary.aggregate_by_tier_and_policy()

    tiers = sorted({str(r["tier"]) for r in rows})
    policies = sorted({str(r["policy"]) for r in rows})
    x = np.arange(len(tiers), dtype=np.float64)
    width = 0.35 if len(policies) == 2 else 0.25

    def series_for(pol: str, abl: str, metric: str) -> np.ndarray:
        vals: list[float] = []
        for t in tiers:
            match = next(
                (r for r in rows if r["tier"] == t and r["policy"] == pol and r["ablation"] == abl),
                None,
            )
            vals.append(float(match[metric]) if match is not None else 0.0)
        return np.array(vals, dtype=np.float64)

    # 1. Intercept-per-Watt-Hour (Embodied Efficiency)
    p1_path = out_dir / "01_intercept_per_watt_hour.png"
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for idx, pol in enumerate(policies):
        offset = (idx - 0.5 * (len(policies) - 1)) * width
        ax.bar(x + offset, series_for(pol, "full_stack", "intercept_per_wh"), width, label=pol)
    ax.set_title("Intercept-per-Watt-Hour (Embodied Efficiency)")
    ax.set_ylabel("Intercepts / Wh")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers, rotation=18, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(p1_path, dpi=140)
    plt.close(fig)

    # 2. Bitrate-vs.-Intercept Pareto Frontier
    p2_path = out_dir / "02_bitrate_vs_intercept_pareto.png"
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for pol in policies:
        bitrates = series_for(pol, "full_stack", "mean_bitrate_kbps")
        intercepts = series_for(pol, "full_stack", "intercept_rate")
        ax.scatter(bitrates, intercepts, label=pol)
        ax.plot(bitrates, intercepts, linestyle="--", alpha=0.7)
    ax.set_title("Bitrate-vs.-Intercept Pareto Frontier")
    ax.set_xlabel("Bitrate [kbps]")
    ax.set_ylabel("Intercept Rate")
    ax.set_ylim(0.0, 1.1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p2_path, dpi=140)
    plt.close(fig)

    # 3. Event-Flood Degradation Curve (10^5 to 10^7 events/sec) - empirical budgeter sweep
    p3_path = out_dir / "03_event_flood_degradation_curve.png"
    sweep = run_event_flood_sweep()
    rates = np.asarray(sweep["rates_hz"], dtype=np.float64)
    anytime_drop = np.asarray(sweep["anytime_drop_ratio"], dtype=np.float64)
    fixed_drop = np.asarray(sweep["fixed_drop_ratio"], dtype=np.float64)
    anytime_ttlr = np.asarray(sweep["anytime_ttlr_s"], dtype=np.float64)
    fixed_ttlr = np.asarray(sweep["fixed_ttlr_s"], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.semilogx(rates, fixed_drop, marker="o", markersize=3, label="fixed drop ratio")
    ax.semilogx(rates, anytime_drop, marker="s", markersize=3, label="anytime drop ratio")
    ax.set_title("Event-Flood Degradation Curve (10^5 to 10^7 events/s)")
    ax.set_xlabel("Incoming Event Rate [events/s]")
    ax.set_ylabel("Empirical Drop Ratio")
    ax.set_ylim(0.0, 1.05)

    ax_ttlr = ax.twinx()
    ax_ttlr.semilogx(
        rates, fixed_ttlr, linestyle="--", alpha=0.75, label="fixed TTLR [s]"
    )
    ax_ttlr.semilogx(
        rates, anytime_ttlr, linestyle="--", alpha=0.75, label="anytime TTLR [s]"
    )
    ax_ttlr.set_ylabel("Empirical TTLR [s]")

    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax_ttlr.get_legend_handles_labels()
    ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(p3_path, dpi=140)
    plt.close(fig)

    # 4. Time-to-Lock-Recovery (TTLR) after occlusion/blinding
    p4_path = out_dir / "04_time_to_lock_recovery.png"
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for idx, pol in enumerate(policies):
        offset = (idx - 0.5 * (len(policies) - 1)) * width
        ax.bar(x + offset, series_for(pol, "full_stack", "mean_ttlr_s"), width, label=pol)
    ax.set_title("Time-to-Lock-Recovery (TTLR) After Occlusion/Blinding")
    ax.set_ylabel("TTLR [s]")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers, rotation=18, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(p4_path, dpi=140)
    plt.close(fig)

    # 5. EMCON Trade-Off Surface (comms value vs. RF detection risk)
    p5_path = out_dir / "05_emcon_tradeoff_surface.png"
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    emcon_vals = series_for(policies[0], "full_stack", "mean_comms_value")
    emcon_risks = series_for(policies[0], "full_stack", "mean_rf_detection_risk")
    no_emcon_vals = series_for(policies[0], "emcon_disabled", "mean_comms_value")
    no_emcon_risks = series_for(policies[0], "emcon_disabled", "mean_rf_detection_risk")
    ax.scatter(emcon_risks, emcon_vals, label="emcon_enabled")
    ax.scatter(no_emcon_risks, no_emcon_vals, label="emcon_disabled")
    ax.set_title("EMCON Trade-Off Surface (Comms Value vs. RF Risk)")
    ax.set_xlabel("RF Detection Risk")
    ax.set_ylabel("Comms Value")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p5_path, dpi=140)
    plt.close(fig)

    return {
        "intercept_per_wh": p1_path,
        "bitrate_vs_intercept_pareto": p2_path,
        "event_flood_degradation": p3_path,
        "time_to_lock_recovery": p4_path,
        "emcon_tradeoff_surface": p5_path,
    }
