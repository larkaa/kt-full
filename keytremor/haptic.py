"""Haptic motor driver. Every actuation goes through SafetyGovernor.

Safety rules (spec, never relaxed):
- strength capped at the motor's normal maximum (per-tone strengths sum to at most 1);
- at most 50% on-time over any 10 s sliding window (commands over budget are truncated or refused);
- kill switch: Ctrl-C / SIGTERM here, plus `keytremor stop` via the pidfile;
- total on-time appended to ~/.keytremor/motor.log.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from keytremor import paths

MAX_STRENGTH = 1.0
DUTY_LIMIT = 0.5
WINDOW_S = 10.0
MAX_COMMAND_MS = 1000.0
MIN_HZ, MAX_HZ = 50.0, 4000.0
MIN_GRANT_MS = 1.0


@dataclass(frozen=True)
class Tone:
    f: float  # Hz
    s: float  # strength 0..1
    d_ms: float


def clamp_tones(tones: list[Tone], max_strength: float = MAX_STRENGTH) -> list[Tone]:
    """Clamp frequency and duration, and scale strengths so they sum to at most max_strength."""
    clean = [Tone(min(MAX_HZ, max(MIN_HZ, t.f)), min(1.0, max(0.0, t.s)),
                  min(MAX_COMMAND_MS, max(0.0, t.d_ms))) for t in tones]
    total = sum(t.s for t in clean)
    if total > max_strength:
        clean = [Tone(t.f, t.s * max_strength / total, t.d_ms) for t in clean]
    return clean


@dataclass
class SafetyGovernor:
    """Strength clamp + sliding-window duty limiter + on-time accounting."""

    duty_limit: float = DUTY_LIMIT
    window_s: float = WINDOW_S
    max_strength: float = MAX_STRENGTH
    clock: callable = time.monotonic
    intervals: list = field(default_factory=list)
    on_time_s: float = 0.0
    refused: int = 0
    truncated: int = 0

    def on_time(self, start: float, end: float) -> float:
        """Seconds of granted on-time inside [start, end], overlaps merged."""
        total, cursor = 0.0, start
        for a, b in sorted(self.intervals):
            lo, hi = max(a, cursor), min(b, end)
            if hi > lo:
                total += hi - lo
                cursor = hi
        return total

    def budget_ms(self, at: float | None = None, want_ms: float = MAX_COMMAND_MS) -> float:
        """How many ms could be granted right now for a command of want_ms."""
        t = self.clock() if at is None else at
        grant = min(want_ms, MAX_COMMAND_MS) / 1000
        # Largest g ≤ want with on_time(t + g - window, t) + g ≤ limit. Shrinking g pulls the
        # window start back and can add past on-time, so iterate down to the fixed point.
        for _ in range(50):
            past = self.on_time(t + grant - self.window_s, t)
            nxt = max(0.0, min(grant, self.duty_limit * self.window_s - past))
            if grant - nxt < 1e-9:
                break
            grant = nxt
        return grant * 1000

    def admit(self, tones: list[Tone]) -> list[Tone]:
        """Return the tones to play (clamped, maybe truncated), or [] if refused."""
        tones = clamp_tones(tones, self.max_strength)
        want = max((t.d_ms for t in tones), default=0.0)
        if want <= 0:
            return []
        t = self.clock()
        self.intervals = [(a, b) for a, b in self.intervals if b >= t - self.window_s]
        start = max([t] + [b for _, b in self.intervals])  # motor still busy → counts after
        grant = self.budget_ms(start, want)
        if grant < MIN_GRANT_MS:
            self.refused += 1
            return []
        if grant < want:
            self.truncated += 1
            tones = [Tone(x.f, x.s, min(x.d_ms, grant)) for x in tones]
        self.intervals.append((start, start + grant / 1000))
        self.on_time_s += grant / 1000
        return tones


def log_on_time(seconds: float, note: str = "") -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with paths.motor_log().open("a") as f:
        f.write(f"{stamp} on_s={seconds:.3f} pid={os.getpid()} {note}".rstrip() + "\n")


def total_logged_on_time() -> float:
    log = paths.motor_log()
    if not log.exists():
        return 0.0
    total = 0.0
    for line in log.read_text().splitlines():
        for part in line.split():
            if part.startswith("on_s="):
                total += float(part[5:])
    return total


class HapticDriver:
    """Owns one kt-haptic process. Use as a context manager."""

    def __init__(self, governor: SafetyGovernor | None = None, helper=None, note: str = ""):
        self.governor = governor or SafetyGovernor()
        self.helper = str(helper or paths.BIN / "kt-haptic")
        self.note = note
        self.proc: subprocess.Popen | None = None
        self.replies: list[dict] = []
        self.sent = 0
        self._reader: threading.Thread | None = None
        self._old_handlers = {}

    def __enter__(self) -> "HapticDriver":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def start(self) -> None:
        self.proc = subprocess.Popen([self.helper], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        paths.haptic_pidfile().write_text(f"{self.proc.pid}\n")
        self._reader = threading.Thread(target=self._read_replies, daemon=True)
        self._reader.start()
        for sig in (signal.SIGINT, signal.SIGTERM):
            if threading.current_thread() is threading.main_thread():
                self._old_handlers[sig] = signal.signal(sig, self._on_signal)

    def _read_replies(self) -> None:
        for line in self.proc.stdout:
            try:
                self.replies.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    def _on_signal(self, signum, frame) -> None:
        self.close()
        raise KeyboardInterrupt

    def play(self, tones: list[Tone]) -> list[Tone]:
        """Send tones through the governor. Returns the tones actually sent ([] if refused or
        the helper is gone). The helper answers each sent command with one reply, in order:
        the n-th sent command's reply is self.replies[n] (self.sent counts them)."""
        if self.proc is None or self.proc.poll() is not None:
            return []
        granted = self.governor.admit(tones)
        if not granted:
            return []
        cmd = {"tones": [{"f": t.f, "s": t.s, "d_ms": t.d_ms} for t in granted]}
        try:
            self.proc.stdin.write(json.dumps(cmd) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            return []
        self.sent += 1
        return granted

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.stdin.write('{"stop":true}\n')
            proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            pass
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        pid = paths.haptic_pidfile()
        if pid.exists() and pid.read_text().strip() == str(proc.pid):
            pid.unlink()
        for sig, old in self._old_handlers.items():
            signal.signal(sig, old)
        self._old_handlers = {}
        log_on_time(self.governor.on_time_s, self.note)
