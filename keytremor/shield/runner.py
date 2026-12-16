"""Run a shield mode: key events in, governed motor commands out, every pulse logged.

shield.jsonl has one row per pulse the mode asked for:
  t_send_ns  when Python sent it (mach ns, same clock as kt-imu / kt-keytap)
  t_act_ns   kt-haptic's timestamp right after the actuation call (absent if no reply)
  t_key_ns   the key-down that caused it (key-driven pulses only)
  cause      "tick" or "key"
  tones      [[f_hz, strength, d_ms], ...] as granted by the SafetyGovernor
  ok, kr     the helper's reply; refused=true when the governor refused it (nothing sent)
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from keytremor import keys
from keytremor.haptic import HapticDriver, Tone
from keytremor.shield.base import Mode

PULSES_FILE = "shield.jsonl"
MAX_WAIT_S = 0.05


def clock_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


class KeyFeed:
    """Reads kt-keytap CSV rows from a process and queues physical key-down times."""

    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self.queue: queue.Queue[int] = queue.Queue()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            text = line.decode() if isinstance(line, bytes) else line
            for e in keys.parse_lines([text]):
                if e["down"]:
                    self.queue.put(int(e["t_ns"]))

    def get(self, timeout: float) -> int | None:
        try:
            return self.queue.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return None

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


@dataclass
class Runner:
    mode: Mode
    driver: HapticDriver
    feed: KeyFeed | None = None
    clock: callable = clock_ns
    rows: list[dict] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event)
    started_ns: int = 0
    ended_ns: int = 0

    def fire(self, tones: list[Tone], cause: str, t_key: int | None = None) -> None:
        row = {"t_send_ns": self.clock(), "cause": cause}
        if t_key is not None:
            row["t_key_ns"] = int(t_key)
        before = self.driver.sent
        granted = self.driver.play(tones)
        if granted:
            row["seq"] = before
            row["tones"] = [[round(t.f, 2), round(t.s, 4), round(t.d_ms, 2)] for t in granted]
        else:
            row["refused"] = True
        self.rows.append(row)

    def step(self, timeout: float) -> None:
        """One loop turn: tick the mode, then wait up to timeout for a key-down."""
        tones = self.mode.on_tick(self.clock())
        if tones:
            self.fire(tones, "tick")
        wait = min(timeout, max(0.0, (self.mode.next_ns - self.clock()) / 1e9))
        if self.feed is None:
            self.stop_event.wait(wait)
            return
        t_key = self.feed.get(wait)
        if t_key is not None:
            tones = self.mode.on_key(t_key, self.clock())
            if tones:
                self.fire(tones, "key", t_key)

    def run(self, seconds: float = 0.0) -> None:
        self.started_ns = self.clock()
        end = self.started_ns + int(seconds * 1e9) if seconds else None
        try:
            while not self.stop_event.is_set():
                now = self.clock()
                if end is not None and now >= end:
                    break
                left = (end - now) / 1e9 if end is not None else MAX_WAIT_S
                self.step(min(MAX_WAIT_S, left))
        finally:
            self.ended_ns = self.clock()

    def merged_rows(self) -> list[dict]:
        """Rows with the helper's replies attached (call after the driver is closed)."""
        out = []
        for row in self.rows:
            row = dict(row)
            seq = row.pop("seq", None)
            if seq is not None and seq < len(self.driver.replies):
                reply = self.driver.replies[seq]
                if "t_ns" in reply:
                    row["t_act_ns"] = int(reply["t_ns"])
                row.update(ok=bool(reply.get("ok", False)), kr=reply.get("kr"))
            out.append(row)
        return out

    def summary(self) -> dict:
        g = self.driver.governor
        elapsed = max(1e-9, (self.ended_ns - self.started_ns) / 1e9)
        sent = [r for r in self.rows if not r.get("refused")]
        return {"pulses": len(sent), "refused": g.refused, "truncated": g.truncated,
                "on_time_s": round(g.on_time_s, 3), "elapsed_s": round(elapsed, 3),
                "duty": round(g.on_time_s / elapsed, 4), "pulses_file": PULSES_FILE}


def write_pulses(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_pulses(path: Path) -> list[dict]:
    path = Path(path)
    if path.is_dir():
        path = path / PULSES_FILE
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
