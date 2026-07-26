"""Warm-up and block-size schedules (spec section 5).

- block_size_for: ctx_len -> b lookup against ModelConfig.block_size_schedule.
- WarmupSchedule: dense->compressed transition, hard switch or linear gate ramp.
- LengthStages: staged context length 4K -> 16K -> 64K by training step.
"""

from dataclasses import dataclass, field


def block_size_for(schedule: dict, ctx_len: int) -> int:
    """Largest threshold key <= ctx_len wins. Keys are context-length thresholds."""
    if not schedule:
        raise ValueError("block_size_schedule is empty")
    applicable = [k for k in schedule if k <= ctx_len]
    if not applicable:
        # ctx shorter than the smallest threshold: use the smallest threshold's b.
        return schedule[min(schedule)]
    return schedule[max(applicable)]


@dataclass
class WarmupSchedule:
    """Gate value in [0, 1]: 0 = fully dense (bypass compression), 1 = fully LBCA.

    mode="hard": 0 until `steps`, then 1.
    mode="gate": linear ramp 0 -> 1 over `steps` (gentler, default knob).
    """

    mode: str = "gate"
    steps: int = 1000

    def gate(self, step: int) -> float:
        if self.steps <= 0:
            return 1.0
        if self.mode == "hard":
            return 0.0 if step < self.steps else 1.0
        if self.mode == "gate":
            return min(1.0, max(0.0, step / self.steps))
        raise ValueError(f"unknown warmup mode {self.mode!r}")


@dataclass
class LengthStages:
    """step -> ctx_len staging; largest stage-start <= step wins."""

    stages: dict = field(default_factory=lambda: {0: 4096, 2000: 16384, 3500: 65536})

    def ctx_len(self, step: int) -> int:
        applicable = [k for k in self.stages if k <= step]
        if not applicable:
            return self.stages[min(self.stages)]
        return self.stages[max(applicable)]

    def state_dict(self) -> dict:
        return {"stages": dict(self.stages)}

    def load_state_dict(self, state: dict) -> None:
        self.stages = {int(k): int(v) for k, v in state["stages"].items()}
