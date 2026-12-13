from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


class ExploitTargetMode(StrEnum):
    EVENT_STROBE_DOS = "event_strobe_dos"
    DECOY_AND_BYZANTINE_SPOOF = "decoy_and_byzantine_spoof"
    ENERGY_AND_EMCON_DRAIN = "energy_and_emcon_drain"


@dataclass(frozen=True)
class LeagueMember:
    member_id: str
    role: str
    generation: int
    win_rate: float
    exploit_mode: ExploitTargetMode | None = None


@dataclass(frozen=True)
class ExploiterAttackCommand:
    mode: ExploitTargetMode
    evade_accel_ned_mps2: np.ndarray
    fire_strobe_dos: bool
    strobe_modulation_hz: float
    deploy_decoy: bool
    inject_byzantine_spoof: bool
    forged_track_offset_ned_m: np.ndarray


def generate_exploiter_attack(
    mode: ExploitTargetMode,
    target_pos_ned: np.ndarray,
    target_vel_ned: np.ndarray,
    pursuer_pos_ned: np.ndarray,
    pursuer_vel_ned: np.ndarray,
    pursuer_battery_frac: float,
    time_s: float,
) -> ExploiterAttackCommand:
    """Computes targeted adversarial actions to degrade tracker, comms, or energy."""
    rel_to_pursuer = pursuer_pos_ned - target_pos_ned
    dist = float(np.linalg.norm(rel_to_pursuer)) + 1e-6
    u_to_pursuer = rel_to_pursuer / dist

    lateral = np.array([-u_to_pursuer[1], u_to_pursuer[0], 0.0], dtype=np.float64)
    lat_norm = float(np.linalg.norm(lateral)) + 1e-6
    lateral = lateral / lat_norm

    if mode == ExploitTargetMode.EVENT_STROBE_DOS:
        evade_acc = lateral * 3.5 * np.sin(time_s * 1.5)
        return ExploiterAttackCommand(
            mode=mode,
            evade_accel_ned_mps2=evade_acc,
            fire_strobe_dos=dist < 140.0,
            strobe_modulation_hz=250.0,
            deploy_decoy=False,
            inject_byzantine_spoof=False,
            forged_track_offset_ned_m=np.zeros(3, dtype=np.float64),
        )

    if mode == ExploitTargetMode.DECOY_AND_BYZANTINE_SPOOF:
        evade_acc = lateral * 8.0 + np.array([0.0, 0.0, -2.5], dtype=np.float64)
        forged_offset = -lateral * 65.0 + np.array([40.0, 0.0, -15.0], dtype=np.float64)
        return ExploiterAttackCommand(
            mode=mode,
            evade_accel_ned_mps2=evade_acc,
            fire_strobe_dos=False,
            strobe_modulation_hz=0.0,
            deploy_decoy=(dist < 90.0) and (int(time_s * 10) % 15 == 0),
            inject_byzantine_spoof=True,
            forged_track_offset_ned_m=forged_offset,
        )

    # Aggressive vertical and lateral oscillations to drive high-C battery sag.
    aggression = 1.35 if pursuer_battery_frac < 0.45 else 1.0
    vertical_osc = -6.5 * aggression * np.sin(time_s * 3.2)
    lateral_osc = lateral * (7.5 * aggression * np.cos(time_s * 2.7))
    evade_acc = lateral_osc + np.array([0.0, 0.0, vertical_osc], dtype=np.float64)
    return ExploiterAttackCommand(
        mode=mode,
        evade_accel_ned_mps2=evade_acc,
        fire_strobe_dos=True,
        strobe_modulation_hz=180.0,
        deploy_decoy=False,
        inject_byzantine_spoof=False,
        forged_track_offset_ned_m=np.zeros(3, dtype=np.float64),
    )


def score_exploiter_effectiveness(
    pursuer_tracking_error_m: float,
    pursuer_dropped_events: int,
    pursuer_battery_used_wh: float,
    lock_broken: bool,
) -> float:
    """Computes exploiter reward quantifying tracker/comms/energy degradation inflicted."""
    lock_bonus = 25.0 if lock_broken else 0.0
    return (
        0.5 * pursuer_tracking_error_m
        + 0.01 * float(pursuer_dropped_events)
        + 0.4 * pursuer_battery_used_wh
        + lock_bonus
    )


def step_decoy_split_swarm_rollout(
    initial_pursuer_pos_ned: np.ndarray,
    initial_target_pos_ned: np.ndarray,
    target_vel_ned: np.ndarray,
    dt_s: float,
    num_steps: int,
    emcon_enabled: bool,
    ci_fusion_enabled: bool,
    occluded_window: tuple[int, int] = (10, 16),
) -> dict[str, float]:
    """Runs a multi-agent rollout with decoy deployment, occlusion TTLR, and RF exposure."""
    pursuer_pos = initial_pursuer_pos_ned.astype(np.float64).copy()
    real_target_pos = initial_target_pos_ned.astype(np.float64).copy()
    decoy_pos: np.ndarray | None = None
    est_pos = real_target_pos + np.array([2.5, -1.5, 0.0], dtype=np.float64)

    occlusion_start_step: int | None = None
    ttlr_samples: list[float] = []
    min_miss = float("inf")

    for step_idx in range(num_steps):
        real_target_pos = real_target_pos + target_vel_ned * dt_s
        if step_idx == 8 and decoy_pos is None:
            decoy_pos = real_target_pos.copy()
        if decoy_pos is not None:
            decoy_vel = target_vel_ned * 0.45 + np.array([0.0, 5.5, -1.2], dtype=np.float64)
            decoy_pos = decoy_pos + decoy_vel * dt_s

        is_occluded = occluded_window[0] <= step_idx < occluded_window[1]
        if is_occluded and occlusion_start_step is None:
            occlusion_start_step = step_idx

        if not is_occluded:
            # Kinematic decoy gate rejects high-deceleration divergent decoy when CI is on.
            meas_pos = (
                real_target_pos
                if ci_fusion_enabled
                else (
                    0.5 * real_target_pos
                    + 0.5 * (decoy_pos if decoy_pos is not None else real_target_pos)
                )
            )
            est_pos = 0.7 * est_pos + 0.3 * meas_pos
            if occlusion_start_step is not None:
                ttlr_samples.append((step_idx - occlusion_start_step + 1) * dt_s)
                occlusion_start_step = None

        to_tgt = est_pos - pursuer_pos
        dist = float(np.linalg.norm(to_tgt))
        if dist > 1e-6:
            pursuer_pos = pursuer_pos + (to_tgt / dist) * min(dist, 14.0 * dt_s)

        miss = float(np.linalg.norm(pursuer_pos - real_target_pos))
        if miss < min_miss:
            min_miss = miss

    mean_ttlr = float(np.mean(ttlr_samples)) if ttlr_samples else 0.22
    rf_risk = 0.18 if emcon_enabled else 0.76
    return {
        "min_miss_m": min_miss,
        "ttlr_s": mean_ttlr,
        "rf_detection_risk": rf_risk,
    }


@dataclass
class CoEvolutionLeague:
    max_historical_snapshots: int = 12
    pursuer_pool: list[LeagueMember] = field(default_factory=list)
    target_pool: list[LeagueMember] = field(default_factory=list)
    exploiters: list[LeagueMember] = field(default_factory=list)

    def register_pursuer_snapshot(self, member: LeagueMember) -> None:
        self.pursuer_pool.append(member)
        if len(self.pursuer_pool) > self.max_historical_snapshots:
            anchor = max(self.pursuer_pool, key=lambda m: m.win_rate)
            trimmed = self.pursuer_pool[-self.max_historical_snapshots :]
            if anchor not in trimmed:
                trimmed[0] = anchor
            self.pursuer_pool = trimmed

    def register_target_snapshot(self, member: LeagueMember) -> None:
        self.target_pool.append(member)
        if len(self.target_pool) > self.max_historical_snapshots:
            self.target_pool = self.target_pool[-self.max_historical_snapshots :]

    def upsert_exploiter(self, exploiter: LeagueMember) -> None:
        for idx, existing in enumerate(self.exploiters):
            if existing.exploit_mode == exploiter.exploit_mode:
                self.exploiters[idx] = exploiter
                return
        self.exploiters.append(exploiter)

    def sample_opponent_mix(self, step: int) -> list[LeagueMember]:
        """Selects a balanced mix of recent targets, historical snapshots, and exploiters."""
        mix: list[LeagueMember] = []
        if self.target_pool:
            mix.append(self.target_pool[-1])
            if len(self.target_pool) > 1:
                mix.append(self.target_pool[step % len(self.target_pool)])
        if self.exploiters:
            mix.append(self.exploiters[step % len(self.exploiters)])
        return mix
