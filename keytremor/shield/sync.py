"""`sync`: one masking pulse at each key-down.

The pulse is fired as soon as kt-keytap reports the key-down. Whether it is early enough to
mask anything is measured, not assumed: keytremor/shield/latency.py times key-down → send →
actuation → IMU-visible and compares it with when the keystroke's own vibration happens.
"""

from __future__ import annotations

from keytremor.shield.base import Mode


class Sync(Mode):
    name = "sync"
    needs_keys = True
    d_ms = 40.0
    strength = 1.0
    tones = 2
    jitter = 0.05

    def on_key(self, t_ns, now_ns):
        return self.pool_tones(self.tones, self.strength, self.d_ms, self.jitter)

    def params(self):
        return {**super().params(), "d_ms": self.d_ms, "strength": self.strength,
                "tones": self.tones, "jitter": self.jitter}
