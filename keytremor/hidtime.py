"""Permission-free keystroke timing from the kt-hidtime helper (HIDIdleTime resets).

kt-hidtime polls the IOHIDSystem `HIDIdleTime` property and, on every reset, emits one CSV row
`t_ns,down_ms,up_ms,ptr_ms`: the event time on the kt-imu clock plus the seconds-since-last
(ms) for keyDown / keyUp / pointer, measured with CGEventSourceSecondsSinceLastEventType at that
instant. The reset's own event type is whichever of the three is ~0 (the argmin). None of this
needs TCC, Input Monitoring, Accessibility or root.

The classification and debounce live HERE (in Python) rather than in Swift so they can be
unit-tested with synthetic streams (tests/test_hidtime.py). The helper just reports each reset.

Deviation from the BRUTUS summary: the summary describes "a 4 ms debounce that merges the
key-down and key-up of one press". Physically a press's down and up are tens of ms apart, so a
4 ms window cannot merge them. Because this helper classifies down vs up per event (via
CGEventSource), we instead keep only the keyDown resets and use the 4 ms debounce to coalesce
duplicate HID reports of the SAME down transition. That yields one onset per physical key-down,
which is exactly the oracle key-down the headline pipeline uses.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

HELPER = Path(__file__).resolve().parent.parent / "bin" / "kt-hidtime"
# t_ns is the event time; the three *_ms are ms-since-last for keyDown / keyUp / pointer.
ROW_DTYPE = np.dtype([("t_ns", "<i8"), ("down_ms", "<f8"), ("up_ms", "<f8"), ("ptr_ms", "<f8")])
KINDS = ("keydown", "keyup", "pointer")
DEBOUNCE_MS = 4.0  # coalesce resets closer than this (one physical transition fires many reports)


def parse_lines(lines) -> np.ndarray:
    """Parse kt-hidtime CSV rows `t_ns,down_ms,up_ms,ptr_ms[,kind]`. Bad lines are skipped."""
    rows = []
    for line in lines:
        parts = line.strip().split(",")
        if len(parts) < 4:
            continue
        try:
            rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
        except ValueError:
            continue
    return np.array(rows, dtype=ROW_DTYPE)


def read_csv(path: Path) -> np.ndarray:
    with open(path) as f:
        return parse_lines(f)


def classify(rows: np.ndarray) -> np.ndarray:
    """Per row, the event kind: the argmin of (down_ms, up_ms, ptr_ms). Shape (N,) of str."""
    if len(rows) == 0:
        return np.array([], dtype="<U7")
    deltas = np.stack([rows["down_ms"], rows["up_ms"], rows["ptr_ms"]], axis=1)
    return np.array(KINDS)[deltas.argmin(axis=1)]


def debounce(t_ns: np.ndarray, debounce_ms: float = DEBOUNCE_MS) -> np.ndarray:
    """Keep the first of every burst of events closer together than debounce_ms (sorted output)."""
    t = np.sort(np.asarray(t_ns, dtype=np.int64))
    if len(t) == 0:
        return t
    gap = int(debounce_ms * 1e6)
    kept = [t[0]]
    for v in t[1:]:
        if v - kept[-1] >= gap:
            kept.append(v)
    return np.array(kept, dtype=np.int64)


def onsets(rows: np.ndarray, kind: str = "key", debounce_ms: float = DEBOUNCE_MS) -> np.ndarray:
    """Keystroke-onset times (t_ns) from the resets of the given kind, after debounce."""
    if len(rows) == 0:
        return np.array([], dtype=np.int64)
    kinds = classify(rows)
    # "key": every non-pointer reset. Measured on macOS 26 / M5 (scripts/compare_onsets.py,
    # 317 key-downs): key-ups almost never reset HIDIdleTime, and at a key-down reset
    # CGEventSourceSecondsSinceLastEventType still reports the previous key-up as most recent,
    # so the argmin labels ~3 in 4 key-downs "keyup". Counting every non-pointer reset as a
    # key-down gave recall 99.7%, precision 99.7%, p95 timing error 2.85 ms vs the tap;
    # "keydown" alone gave recall 24%.
    sel = kinds != "pointer" if kind == "key" else kinds == kind
    return debounce(rows["t_ns"][sel], debounce_ms)


def onset_times_s(rows: np.ndarray, t0_ns: int, kind: str = "key",
                  debounce_ms: float = DEBOUNCE_MS) -> np.ndarray:
    """Onsets as seconds from t0_ns (e.g. the first IMU sample), for cutting IMU windows."""
    return (onsets(rows, kind, debounce_ms).astype(np.int64) - int(t0_ns)) / 1e9


def session_onsets(session_dir: Path, kind: str = "key",
                   debounce_ms: float = DEBOUNCE_MS) -> np.ndarray | None:
    """Onset t_ns from a session's hid.csv, or None if it was recorded without the HID stream."""
    path = Path(session_dir) / "hid.csv"
    if not path.exists():
        return None
    return onsets(read_csv(path), kind, debounce_ms)


def helper_cmd(*, seconds: float = 0.0, max_hz: float = 0.0, classify: bool = False,
               helper: Path = HELPER) -> list[str]:
    cmd = [str(helper)]
    if seconds:
        cmd += ["--seconds", str(seconds)]
    if max_hz:
        cmd += ["--max-hz", str(max_hz)]
    if classify:
        cmd.append("--classify")
    return cmd


def spawn(**kwargs) -> subprocess.Popen:
    """Start the helper streaming to a pipe. The caller owns and must kill it."""
    return subprocess.Popen(helper_cmd(**kwargs), stdout=subprocess.PIPE)


def probe(helper: Path = HELPER) -> str:
    r = subprocess.run([str(helper), "--probe"], capture_output=True, text=True, timeout=15)
    return r.stdout + r.stderr
