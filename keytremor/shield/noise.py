"""`noise`: continuous random haptic noise.

Each burst plays 1..max_tones tones drawn from the Phase 0 overlap pool (±jitter), with a random
total strength and duration, then waits a random gap. Gaps are scaled so the mean duty cycle is
`duty` (default 0.4), below the governor's 50% cap, so the governor rarely has to truncate.
"""

from __future__ import annotations

from keytremor.haptic import Tone
from keytremor.shield.base import Mode


class Noise(Mode):
    name = "noise"
    strength = (0.3, 1.0)
    d_ms = (20.0, 200.0)
    duty = 0.4
    max_tones = 3
    jitter = 0.05

    def __init__(self, plan, rng):
        super().__init__(plan, rng)
        self.next_ns = 0

    def burst(self, now_ns: int) -> list[Tone]:
        d = float(self.rng.uniform(*self.d_ms))
        gap = d * (1 / self.duty - 1) * float(self.rng.uniform(0.5, 1.5))
        self.next_ns = now_ns + int((d + gap) * 1e6)
        n = int(self.rng.integers(1, self.max_tones + 1))
        return self.pool_tones(n, float(self.rng.uniform(*self.strength)), d, self.jitter)

    def on_tick(self, now_ns):
        return self.burst(now_ns) if now_ns >= self.next_ns else None

    def params(self):
        return {**super().params(), "strength": list(self.strength), "d_ms": list(self.d_ms),
                "duty_target": self.duty, "max_tones": self.max_tones, "jitter": self.jitter}
