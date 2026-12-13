from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class ExploitTargetMode(str, Enum):
    EVENT_STROBE_DOS = "event_strobe_dos"
    DECOY_AND_BYZANTINE_SPOOF = "decoy_and_byzantine_spoof"
    ENERGY_AND_EMCON_DRAIN = "energy_and_emcon_drain"


@dataclass(frozen=True)
class LeagueMember:
    member_id: str
    role: str  # "pursuer" | "target" | "exploiter"
    generation: int
    win_rate: float
    exploit_mode: ExploitTargetMode | None = None


@dataclass
class CoEvolutionLeague:
    max_historical_snapshots: int = 12
    pursuer_pool: List[LeagueMember] = field(default_factory=list)
    target_pool: List[LeagueMember] = field(default_factory=list)
    exploiters: List[LeagueMember] = field(default_factory=list)

    def register_pursuer_snapshot(self, member: LeagueMember) -> None:
        self.pursuer_pool.append(member)
        if len(self.pursuer_pool) > self.max_historical_snapshots:
            # Keep newest snapshots while retaining highest win-rate anchor.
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

    def sample_opponent_mix(self, step: int) -> List[LeagueMember]:
        """Selects a balanced training mix of recent targets, historical pursuers, and exploiters."""
        mix: List[LeagueMember] = []
        if self.target_pool:
            mix.append(self.target_pool[-1])
            if len(self.target_pool) > 1:
                mix.append(self.target_pool[step % len(self.target_pool)])
        if self.exploiters:
            mix.append(self.exploiters[step % len(self.exploiters)])
        return mix