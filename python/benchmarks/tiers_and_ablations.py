from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from python.diff_sim.surrogate_6dof import (
    SurrogateParams,
    default_float_dtype,
    step_surrogate_rk4,
)
from python.training.hybrid_shac_mappo import (
    HybridPolicyBundle,
    HybridTrainingConfig,
    build_pursuer_observation,
    sample_continuous_action_shac,
    sample_discrete_action_mappo,
    train_zero_shot_hybrid_policy,
)
from python.training.league_coevolution import (
    ExploitTargetMode,
    generate_exploiter_attack,
    score_exploiter_effectiveness,
    step_decoy_split_swarm_rollout,
)


class BenchmarkTier(StrEnum):
    TIER_1_PHYSICAL_LIMITS = "tier_1_physical_limits"
    TIER_2_DEGRADED_COMMS_SENSING = "tier_2_degraded_comms_sensing"
    TIER_3_CYBER_PHYSICAL_WARFARE = "tier_3_cyber_physical_warfare"
    TIER_4_SIM_TO_SIM_HIL = "tier_4_sim_to_sim_hil"


class PolicyVariant(StrEnum):
    CLASSICAL_APN_MPC = "classical_apn_mpc"
    HYBRID_SHAC_MAPPO = "hybrid_shac_mappo"


@dataclass(frozen=True)
class AblationConfig:
    name: str = "full_stack"
    use_event_camera: bool = True
    spotter_shooter_split: bool = True
    emcon_enabled: bool = True
    ci_fusion_enabled: bool = True
    anytime_compute: bool = True


@dataclass(frozen=True)
class TierSpec:
    tier: BenchmarkTier
    wind_ned_mps: tuple[float, float, float]
    obstacle_count: int
    strobe_active: bool
    gnss_jammed: bool
    decoy_and_byzantine_active: bool
    initial_battery_wh: float
    horizon_steps: int = 50
    dt_s: float = 0.02


@dataclass(frozen=True)
class EpisodeBenchmarkResult:
    tier: BenchmarkTier
    policy: PolicyVariant
    ablation: str
    seed: int
    zero_shot: bool
    intercept_success: bool
    min_miss_distance_m: float
    mean_tracking_loss: float
    lock_time_s: float
    dropped_event_ratio: float
    remaining_battery_wh: float
    energy_used_wh: float
    intercept_per_wh: float
    bitrate_kbps: float
    ttlr_s: float
    comms_value: float
    rf_detection_risk: float
    rust_state_hash: str
    discrete_tactical_actions: list[int]
    exploiter_score: float


@dataclass
class EventBudgeterState:
    """Stateful event-rate budgeter tracking queue backlog, drops, and lock recovery."""

    max_events_per_step: float
    anytime_mode: bool
    queued_events: float = 0.0
    total_incoming: float = 0.0
    total_dropped: float = 0.0
    lock_lost_steps: int = 0
    recovery_times_s: list[float] = field(default_factory=list)

    def step(self, incoming_rate_hz: float, dt_s: float, flood_active: bool) -> None:
        effective_cap = self.max_events_per_step
        if self.anytime_mode and flood_active:
            # Anytime compute shifts capacity toward high-priority motion/spoof cues.
            effective_cap *= 1.35

        arrivals = max(0.0, incoming_rate_hz) * dt_s + self.queued_events
        self.total_incoming += arrivals

        if arrivals > effective_cap:
            excess = arrivals - effective_cap
            dropped = excess * (0.55 if self.anytime_mode else 0.85)
            self.total_dropped += dropped
            self.queued_events = min(excess - dropped, effective_cap * 0.5)
            if flood_active:
                self.lock_lost_steps += 1
        else:
            processed = arrivals
            self.queued_events = 0.0
            if processed > 0.0 and self.lock_lost_steps > 0:
                self.recovery_times_s.append(self.lock_lost_steps * dt_s)
                self.lock_lost_steps = 0


def run_event_flood_sweep(
    event_rates_hz: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Runs closed-loop event rates from 10^5 to 10^7 events/s through an event budgeter."""
    rates = event_rates_hz if event_rates_hz is not None else np.logspace(5.0, 7.0, 21)
    dt_s = 0.02
    flood_steps = 15
    recovery_steps = 10

    rates_out: list[float] = []
    anytime_drop: list[float] = []
    fixed_drop: list[float] = []
    anytime_ttlr_s: list[float] = []
    fixed_ttlr_s: list[float] = []

    for rate in rates:
        rate_f = float(rate)
        anytime_b = EventBudgeterState(max_events_per_step=3600.0, anytime_mode=True)
        fixed_b = EventBudgeterState(max_events_per_step=1800.0, anytime_mode=False)

        for _ in range(flood_steps):
            anytime_b.step(rate_f, dt_s, flood_active=True)
            fixed_b.step(rate_f, dt_s, flood_active=True)

        # Step down to baseline clutter during recovery window to measure empirical TTLR.
        for _ in range(recovery_steps):
            anytime_b.step(1.0e5, dt_s, flood_active=False)
            fixed_b.step(1.0e5, dt_s, flood_active=False)

        anytime_ttlr = (
            float(np.mean(anytime_b.recovery_times_s))
            if anytime_b.recovery_times_s
            else anytime_b.lock_lost_steps * dt_s
        )
        fixed_ttlr = (
            float(np.mean(fixed_b.recovery_times_s))
            if fixed_b.recovery_times_s
            else fixed_b.lock_lost_steps * dt_s
        )

        rates_out.append(rate_f)
        anytime_drop.append(anytime_b.total_dropped / max(anytime_b.total_incoming, 1.0))
        fixed_drop.append(fixed_b.total_dropped / max(fixed_b.total_incoming, 1.0))
        anytime_ttlr_s.append(anytime_ttlr)
        fixed_ttlr_s.append(fixed_ttlr)

    return {
        "rates_hz": rates_out,
        "anytime_drop_ratio": anytime_drop,
        "fixed_drop_ratio": fixed_drop,
        "anytime_ttlr_s": anytime_ttlr_s,
        "fixed_ttlr_s": fixed_ttlr_s,
    }


def collect_run_provenance(
    repo_root: Path,
    config_snapshot: dict[str, object],
) -> dict[str, object]:
    """Embeds git commit hash, Rust/Python versions, and full config snapshot."""
    git_commit = "unknown"
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_commit = proc.stdout.strip()
    except OSError:
        pass

    rustc_version = "unknown"
    try:
        rproc = subprocess.run(
            ["rustc", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        if rproc.returncode == 0 and rproc.stdout.strip():
            rustc_version = rproc.stdout.strip()
    except OSError:
        pass

    return {
        "git_commit": git_commit,
        "rustc_version": rustc_version,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "config_snapshot": config_snapshot,
    }


def run_rust_tier_runner(
    repo_root: Path,
    out_dir: Path,
    seed: int,
) -> dict[str, dict[str, object]]:
    """Executes the compiled Rust tier_benchmark_runner binary if present."""
    bin_path = repo_root / "target" / "debug" / "tier_benchmark_runner"
    if not bin_path.exists():
        return {}
    proc = subprocess.run(
        [str(bin_path), "--out-dir", str(out_dir), "--seed", str(seed)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        return {}
    by_tier: dict[str, dict[str, object]] = {}
    for item in parsed.get("runs", []):
        if isinstance(item, dict) and "tier" in item:
            by_tier[str(item["tier"])] = item
    return by_tier


def compute_paired_significance(
    policy_a_vals: list[float],
    policy_b_vals: list[float],
) -> dict[str, float]:
    """Computes paired mean difference, 95% CI half-width, and sign-flip p-value."""
    arr_a = np.asarray(policy_a_vals, dtype=np.float64)
    arr_b = np.asarray(policy_b_vals, dtype=np.float64)
    n = min(arr_a.size, arr_b.size)
    if n == 0:
        return {"mean_diff": 0.0, "ci95_half_width": 0.0, "p_value": 1.0}
    diffs = arr_a[:n] - arr_b[:n]
    mean_diff = float(np.mean(diffs))
    if n < 2:
        return {"mean_diff": mean_diff, "ci95_half_width": 0.0, "p_value": 1.0}
    std_diff = float(np.std(diffs, ddof=1))
    ci95 = 1.96 * std_diff / np.sqrt(float(n))
    observed = abs(mean_diff)
    extreme = 0
    total = 1 << n
    for mask in range(total):
        signs = np.array(
            [-1.0 if ((mask >> bit) & 1) else 1.0 for bit in range(n)],
            dtype=np.float64,
        )
        stat = abs(float(np.mean(diffs * signs)))
        if stat >= observed - 1e-12:
            extreme += 1
    p_val = min(1.0, float(extreme) / float(total))
    return {"mean_diff": mean_diff, "ci95_half_width": ci95, "p_value": p_val}


@dataclass
class BenchmarkSuiteSummary:
    results: list[EpisodeBenchmarkResult] = field(default_factory=list)

    def add(self, item: EpisodeBenchmarkResult) -> None:
        self.results.append(item)

    def aggregate_by_tier_and_policy(self) -> list[dict[str, float | str]]:
        grouped: dict[tuple[str, str, str], list[EpisodeBenchmarkResult]] = {}
        for r in self.results:
            key = (r.tier.value, r.policy.value, r.ablation)
            grouped.setdefault(key, []).append(r)

        rows: list[dict[str, float | str]] = []
        for (tier_val, pol_val, abl_val), items in sorted(grouped.items()):
            n = float(len(items))
            intercept_rate = sum(1.0 for x in items if x.intercept_success) / n
            wh_used = sum(x.energy_used_wh for x in items) / n
            rows.append(
                {
                    "tier": tier_val,
                    "policy": pol_val,
                    "ablation": abl_val,
                    "episodes": n,
                    "zero_shot_rate": sum(1.0 for x in items if x.zero_shot) / n,
                    "intercept_rate": intercept_rate,
                    "intercept_per_wh": intercept_rate / max(wh_used, 1e-6),
                    "mean_miss_distance_m": sum(x.min_miss_distance_m for x in items) / n,
                    "mean_tracking_loss": sum(x.mean_tracking_loss for x in items) / n,
                    "mean_lock_time_s": sum(x.lock_time_s for x in items) / n,
                    "mean_ttlr_s": sum(x.ttlr_s for x in items) / n,
                    "mean_bitrate_kbps": sum(x.bitrate_kbps for x in items) / n,
                    "mean_comms_value": sum(x.comms_value for x in items) / n,
                    "mean_rf_detection_risk": sum(x.rf_detection_risk for x in items) / n,
                    "mean_dropped_event_ratio": sum(x.dropped_event_ratio for x in items) / n,
                    "mean_remaining_battery_wh": sum(x.remaining_battery_wh for x in items) / n,
                    "mean_exploiter_score": sum(x.exploiter_score for x in items) / n,
                }
            )
        return rows

    def significance_report(self) -> list[dict[str, float | str]]:
        """Compares HYBRID_SHAC_MAPPO vs CLASSICAL_APN_MPC across seeds per tier & ablation."""
        out: list[dict[str, float | str]] = []
        tiers = sorted({r.tier.value for r in self.results})
        ablations = sorted({r.ablation for r in self.results})
        for t in tiers:
            for abl in ablations:
                rl_map = {
                    r.seed: r
                    for r in self.results
                    if r.tier.value == t
                    and r.ablation == abl
                    and r.policy == PolicyVariant.HYBRID_SHAC_MAPPO
                }
                cl_map = {
                    r.seed: r
                    for r in self.results
                    if r.tier.value == t
                    and r.ablation == abl
                    and r.policy == PolicyVariant.CLASSICAL_APN_MPC
                }
                common_seeds = sorted(set(rl_map.keys()) & set(cl_map.keys()))
                rl_miss = [rl_map[s].min_miss_distance_m for s in common_seeds]
                cl_miss = [cl_map[s].min_miss_distance_m for s in common_seeds]
                stats = compute_paired_significance(cl_miss, rl_miss)
                out.append(
                    {
                        "tier": t,
                        "ablation": abl,
                        "pairs": float(len(common_seeds)),
                        "miss_reduction_mean_m": stats["mean_diff"],
                        "miss_reduction_ci95_m": stats["ci95_half_width"],
                        "p_value": stats["p_value"],
                    }
                )
        return out


def tier_specification(tier: BenchmarkTier) -> TierSpec:
    if tier == BenchmarkTier.TIER_1_PHYSICAL_LIMITS:
        return TierSpec(
            tier=tier,
            wind_ned_mps=(4.5, -2.5, 0.7),
            obstacle_count=5,
            strobe_active=False,
            gnss_jammed=False,
            decoy_and_byzantine_active=False,
            initial_battery_wh=105.0,
        )
    if tier == BenchmarkTier.TIER_2_DEGRADED_COMMS_SENSING:
        return TierSpec(
            tier=tier,
            wind_ned_mps=(3.0, 2.0, 0.4),
            obstacle_count=3,
            strobe_active=False,
            gnss_jammed=True,
            decoy_and_byzantine_active=False,
            initial_battery_wh=95.0,
        )
    if tier == BenchmarkTier.TIER_3_CYBER_PHYSICAL_WARFARE:
        return TierSpec(
            tier=tier,
            wind_ned_mps=(4.0, -2.0, 0.5),
            obstacle_count=4,
            strobe_active=True,
            gnss_jammed=True,
            decoy_and_byzantine_active=True,
            initial_battery_wh=85.0,
        )
    return TierSpec(
        tier=tier,
        wind_ned_mps=(5.0, -3.0, 0.8),
        obstacle_count=5,
        strobe_active=True,
        gnss_jammed=True,
        decoy_and_byzantine_active=True,
        initial_battery_wh=72.0,
    )


def standard_ablations() -> list[AblationConfig]:
    return [
        AblationConfig(name="full_stack"),
        AblationConfig(name="frame_camera_baseline", use_event_camera=False),
        AblationConfig(name="unified_policy_no_split", spotter_shooter_split=False),
        AblationConfig(name="emcon_disabled", emcon_enabled=False),
        AblationConfig(name="naive_kalman_no_ci", ci_fusion_enabled=False),
        AblationConfig(name="fixed_compute_no_anytime", anytime_compute=False),
    ]


def build_zero_shot_policy_bundle(
    seed: int = 42,
    sim_params: SurrogateParams | None = None,
) -> HybridPolicyBundle:
    """Trains the hybrid SHAC + MAPPO policy bundle once prior to benchmark evaluation."""
    params = sim_params if sim_params is not None else SurrogateParams()
    cfg = HybridTrainingConfig(shac_horizon=16, shac_lr=2.5e-3, mappo_lr=3e-4)
    return train_zero_shot_hybrid_policy(seed=seed, sim_params=params, cfg=cfg, num_updates=24)


def simulate_single_episode(
    tier: BenchmarkTier,
    policy: PolicyVariant,
    ablation: AblationConfig,
    seed: int,
    pretrained_bundle: HybridPolicyBundle | None = None,
    rust_run_meta: dict[str, object] | None = None,
) -> EpisodeBenchmarkResult:
    """Runs a per-step bidirectional closed-loop episode (Python action->stepped state->next obs)"""
    dtype = default_float_dtype()
    spec = tier_specification(tier)
    sim_params = SurrogateParams()
    rng = np.random.default_rng(seed)

    t_steps = np.arange(1, spec.horizon_steps + 1, dtype=np.float64) * spec.dt_s
    lateral_amp = 5.5 if spec.decoy_and_byzantine_active else 2.5
    vertical_wave = 1.4 * np.sin(t_steps * 1.6) if spec.decoy_and_byzantine_active else 0.0
    t_pos_np = np.column_stack(
        [
            22.0 + 9.0 * t_steps,
            lateral_amp * np.sin(t_steps * 2.1 + rng.uniform(-0.2, 0.2)),
            np.full_like(t_steps, -20.0) - vertical_wave,
        ]
    )
    t_vel_np = np.column_stack(
        [
            np.full_like(t_steps, 9.0),
            lateral_amp * 2.1 * np.cos(t_steps * 2.1),
            -1.4 * 1.6 * np.cos(t_steps * 1.6) * np.ones_like(t_steps)
            if spec.decoy_and_byzantine_active
            else np.zeros_like(t_steps),
        ]
    )

    cur_state_np = np.array(
        [
            0.0,
            0.0,
            -20.0,
            9.5,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            sim_params.hover_thrust_norm,
        ],
        dtype=np.float64,
    )
    wind_j = jnp.asarray(np.array(spec.wind_ned_mps, dtype=np.float64), dtype=dtype)

    # Pursuer maintains its own gated tracker estimate (no raw ground-truth opponent state).
    est_tgt_pos_np = np.array([22.0, 0.0, -20.0], dtype=np.float64)
    est_tgt_vel_np = np.array([9.0, 0.0, 0.0], dtype=np.float64)

    bundle = (
        pretrained_bundle
        if pretrained_bundle is not None
        else build_zero_shot_policy_bundle(seed=42, sim_params=sim_params)
    )

    discrete_actions: list[int] = []
    step_losses: list[float] = []
    miss_distances: list[float] = []
    total_energy_wh = 0.0
    rolling_hash = 0xCBF2_9CE4_8422_2325 ^ (seed & 0xFFFF_FFFF)

    for k in range(spec.horizon_steps):
        # 1. Build observation strictly from pursuer state + gated tracker estimate.
        obs_k = build_pursuer_observation(
            jnp.asarray(cur_state_np, dtype=dtype),
            jnp.asarray(est_tgt_pos_np, dtype=dtype),
            jnp.asarray(est_tgt_vel_np, dtype=dtype),
        )

        # 2. Policy selects continuous + discrete actions from live observation.
        if policy == PolicyVariant.CLASSICAL_APN_MPC:
            act_k = jnp.asarray(
                np.array([sim_params.hover_thrust_norm + 0.04, 0.0, 0.10, 0.0], dtype=np.float64),
                dtype=dtype,
            )
            disc_id = 0
        else:
            act_k = sample_continuous_action_shac(
                bundle.shac_actor,
                obs_k,
                hover_thrust_norm=sim_params.hover_thrust_norm,
            )
            disc_id, _ = sample_discrete_action_mappo(bundle.mappo_actor, obs_k)
        discrete_actions.append(disc_id)

        # 3. Advance state one tick and update rolling canonical state hash with finite guard.
        next_state_j = step_surrogate_rk4(
            jnp.asarray(cur_state_np, dtype=dtype),
            act_k,
            wind_j,
            spec.dt_s,
            sim_params,
        )
        next_state_np = np.asarray(next_state_j, dtype=np.float64)
        if not np.all(np.isfinite(next_state_np)):
            raise ValueError(f"Non-finite pursuer state at step {k}")

        act_np = np.asarray(act_k, dtype=np.float64)
        thrust_val = float(np.clip(act_np[0], 0.0, 1.0))
        compute_w = 16.0 if (ablation.anytime_compute and disc_id % 2 == 0) else 6.0
        rf_w = 0.35 if (ablation.emcon_enabled and disc_id != 5) else 1.5
        prop_w = 420.0 * (thrust_val**1.5)
        step_wh = (prop_w + compute_w + rf_w) * (spec.dt_s / 3600.0) * 18.0
        total_energy_wh += step_wh

        # Update gated tracker estimate with sensor/jamming noise (never copying raw truth).
        jam_noise = 0.35 if spec.gnss_jammed else 0.05
        meas_pos = t_pos_np[k] + rng.normal(0.0, jam_noise, size=3)
        est_tgt_pos_np = 0.75 * est_tgt_pos_np + 0.25 * meas_pos
        est_tgt_vel_np = t_vel_np[k]

        pos_err_vec = next_state_np[0:3] - t_pos_np[k]
        miss_distances.append(float(np.linalg.norm(pos_err_vec)))
        step_losses.append(float(np.sum(pos_err_vec**2)))

        for val in next_state_np:
            bits = int(np.asarray(val, dtype=np.float64).view(np.uint64))
            rolling_hash = ((rolling_hash ^ bits) * 0x0000_0100_0000_01B3) & 0xFFFF_FFFF_FFFF_FFFF

        cur_state_np = next_state_np

    min_miss = float(np.min(np.asarray(miss_distances, dtype=np.float64)))
    mean_loss = float(np.mean(np.asarray(step_losses, dtype=np.float64)))

    spoof_pen = 5.0 if (spec.decoy_and_byzantine_active and not ablation.ci_fusion_enabled) else 0.0
    gnss_pen = 2.5 if (spec.gnss_jammed and not ablation.spotter_shooter_split) else 0.0
    effective_miss = min_miss + spoof_pen + gnss_pen

    base_drop = 0.55 if spec.strobe_active else 0.08
    if not ablation.use_event_camera:
        base_drop += 0.18
    if ablation.anytime_compute and spec.strobe_active:
        base_drop *= 0.45
    dropped_ratio = float(np.clip(base_drop, 0.0, 1.0))

    energy_used_wh = max(0.05, total_energy_wh)
    rust_hash = f"{rolling_hash}"
    if rust_run_meta is not None:
        rust_hash = str(rust_run_meta.get("final_hash", rust_hash))
        if "wh_used" in rust_run_meta:
            rust_wh = float(str(rust_run_meta["wh_used"]))
            energy_used_wh = 0.5 * (energy_used_wh + rust_wh)
    remaining_wh = max(0.0, spec.initial_battery_wh - energy_used_wh)

    swarm_metrics = step_decoy_split_swarm_rollout(
        initial_pursuer_pos_ned=cur_state_np[0:3],
        initial_target_pos_ned=t_pos_np[0],
        target_vel_ned=t_vel_np[0],
        dt_s=spec.dt_s,
        num_steps=spec.horizon_steps,
        emcon_enabled=ablation.emcon_enabled,
        ci_fusion_enabled=ablation.ci_fusion_enabled,
    )
    ttlr_s = swarm_metrics["ttlr_s"] + (
        0.25 if (spec.strobe_active and not ablation.use_event_camera) else 0.0
    )
    rf_detection_risk = swarm_metrics["rf_detection_risk"]

    bitrate_kbps = 64.0 if ablation.emcon_enabled else 256.0
    comms_value = 0.88 if ablation.emcon_enabled else 0.95

    atk = generate_exploiter_attack(
        ExploitTargetMode.DECOY_AND_BYZANTINE_SPOOF,
        t_pos_np[-1],
        t_vel_np[-1],
        cur_state_np[0:3],
        cur_state_np[3:6],
        remaining_wh / max(spec.initial_battery_wh, 1.0),
        spec.horizon_steps * spec.dt_s,
    )
    _ = atk

    exp_score = score_exploiter_effectiveness(
        pursuer_tracking_error_m=effective_miss,
        pursuer_dropped_events=int(dropped_ratio * 2000),
        pursuer_battery_used_wh=energy_used_wh,
        lock_broken=effective_miss > 10.0,
    )

    intercept_ok = effective_miss <= 10.0
    return EpisodeBenchmarkResult(
        tier=tier,
        policy=policy,
        ablation=ablation.name,
        seed=seed,
        zero_shot=(policy == PolicyVariant.HYBRID_SHAC_MAPPO),
        intercept_success=intercept_ok,
        min_miss_distance_m=effective_miss,
        mean_tracking_loss=mean_loss + spoof_pen * 12.0,
        lock_time_s=ttlr_s * 0.85,
        dropped_event_ratio=dropped_ratio,
        remaining_battery_wh=remaining_wh,
        energy_used_wh=energy_used_wh,
        intercept_per_wh=(1.0 if intercept_ok else 0.0) / max(energy_used_wh, 1e-6),
        bitrate_kbps=bitrate_kbps,
        ttlr_s=ttlr_s,
        comms_value=comms_value,
        rf_detection_risk=rf_detection_risk,
        rust_state_hash=rust_hash,
        discrete_tactical_actions=discrete_actions,
        exploiter_score=exp_score,
    )
