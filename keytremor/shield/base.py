"""What every shield mode looks like to the runner.

A mode is a small state machine driven by two calls, both on the mach ns clock:
- on_tick(now_ns): tones to fire now (or None); the runner calls it again at next_ns;
- on_key(t_ns, now_ns): a physical key-down was seen at t_ns (kt-keytap); tones to fire now.
Modes never touch the motor: the runner plays what they return through the SafetyGovernor.
"""

from __future__ import annotations

import numpy as np

from keytremor.haptic import Tone
from keytremor.shield.bands import MotorPlan

IDLE_NS = 10**18  # "no tick scheduled"


class Mode:
    name = "base"
    needs_keys = False

    def __init__(self, plan: MotorPlan, rng: np.random.Generator):
        self.plan = plan
        self.rng = rng
        self.next_ns = IDLE_NS

    def on_tick(self, now_ns: int) -> list[Tone] | None:
        return None

    def on_key(self, t_ns: int, now_ns: int) -> list[Tone] | None:
        return None

    def params(self) -> dict:
        """Everything a filtering attacker or a report needs to know about this mode."""
        return {"mode": self.name, "needs_keys": self.needs_keys, **self.plan.as_dict()}

    def pool_tones(self, n: int, total_s: float, d_ms: float, jitter: float) -> list[Tone]:
        """n tones drawn from the motor pool (±jitter), strengths summing to total_s."""
        f = self.rng.choice(self.plan.motor_hz, n) * (1 + self.rng.uniform(-jitter, jitter, n))
        share = self.rng.dirichlet(np.ones(n)) * total_s
        return [Tone(float(fi), float(si), float(d_ms)) for fi, si in zip(f, share)]
