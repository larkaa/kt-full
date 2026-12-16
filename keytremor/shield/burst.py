"""`burst`: the `noise` generator, but only while typing is detected.

Typing detector: **key events** (kt-keytap key-downs), not the IMU. Reasons: the IMU would also
see the motor's own vibration and keep re-triggering itself; key events are exact, while the
Phase 0 IMU onset detector was right only ~80% of the time; and key events arrive without the
IMU's filter delay. Typing counts as active for `hold_s` after the last key-down.
"""

from __future__ import annotations

from keytremor.shield.base import IDLE_NS
from keytremor.shield.noise import Noise


class Burst(Noise):
    name = "burst"
    needs_keys = True
    hold_s = 0.6
    detector = "key-events"

    def __init__(self, plan, rng):
        super().__init__(plan, rng)
        self.active_until = 0
        self.next_ns = IDLE_NS

    def on_key(self, t_ns, now_ns):
        starting = now_ns >= self.active_until
        self.active_until = max(self.active_until, t_ns + int(self.hold_s * 1e9))
        if starting:
            return self.burst(now_ns)
        return None

    def on_tick(self, now_ns):
        if now_ns >= self.active_until:
            self.next_ns = IDLE_NS
            return None
        return super().on_tick(now_ns)

    def params(self):
        return {**super().params(), "hold_s": self.hold_s, "detector": self.detector}
