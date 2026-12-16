"""`decoy`: fake keystroke-like pulses between real keys, to break keystroke segmentation.

A keystroke is a short, sharp knock, so a decoy is one short (8–25 ms), full-strength pulse:
one tone from the Phase 0 pool plus one low tone (80–160 Hz, where keystroke energy peaks).
Decoys arrive as a Poisson process at `rate_hz` (about a typing rate, so the attacker sees
roughly twice as many "keystrokes" as there are), only while typing is active (key events,
`active_s` after the last key-down), and never within `quiet_ms` after a real key-down so the
real keystroke stays a separate event the attacker must tell apart from the decoys.
"""

from __future__ import annotations

from keytremor.haptic import Tone
from keytremor.shield.base import Mode


class Decoy(Mode):
    name = "decoy"
    needs_keys = True
    rate_hz = 4.0
    d_ms = (8.0, 25.0)
    low_hz = (80.0, 160.0)
    quiet_ms = 60.0
    active_s = 2.0

    def __init__(self, plan, rng):
        super().__init__(plan, rng)
        self.last_key = -(10**18)
        self.next_ns = 0

    def schedule(self, now_ns: int) -> None:
        self.next_ns = now_ns + int(self.rng.exponential(1 / self.rate_hz) * 1e9)

    def pulse(self) -> list[Tone]:
        d = float(self.rng.uniform(*self.d_ms))
        hi = self.pool_tones(1, 0.5, d, 0.05)[0]
        return [hi, Tone(float(self.rng.uniform(*self.low_hz)), 0.5, d)]

    def on_key(self, t_ns, now_ns):
        self.last_key = max(self.last_key, t_ns)
        return None

    def on_tick(self, now_ns):
        if now_ns < self.next_ns:
            return None
        self.schedule(now_ns)
        since = now_ns - self.last_key
        if since > self.active_s * 1e9 or since < self.quiet_ms * 1e6:
            return None
        return self.pulse()

    def params(self):
        return {**super().params(), "rate_hz": self.rate_hz, "d_ms": list(self.d_ms),
                "low_hz": list(self.low_hz), "quiet_ms": self.quiet_ms, "active_s": self.active_s}
