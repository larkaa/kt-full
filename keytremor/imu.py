"""Spawn the kt-imu helper and parse its output into numpy arrays.

Records are (t_ns, x, y, z): t_ns is mach_absolute_time in ns, x/y/z are raw
Q16 counts (divide by SCALE for g, or deg/s for the gyro).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SCALE = 65536.0
HELPER = Path(__file__).resolve().parent.parent / "bin" / "kt-imu"
RECORD_DTYPE = np.dtype([("t_ns", "<u8"), ("x", "<i4"), ("y", "<i4"), ("z", "<i4")])


def parse_lines(lines) -> np.ndarray:
    """Parse text records `t_ns,x,y,z`. Blank or malformed lines are skipped."""
    rows = []
    for line in lines:
        parts = line.strip().split(",")
        if len(parts) != 4:
            continue
        try:
            rows.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])))
        except ValueError:
            continue
    return np.array(rows, dtype=RECORD_DTYPE)


def parse_bin(data: bytes) -> np.ndarray:
    """Parse binary records (20 bytes each). A trailing partial record is dropped."""
    usable = len(data) - len(data) % RECORD_DTYPE.itemsize
    return np.frombuffer(data[:usable], dtype=RECORD_DTYPE).copy()


def to_g(records: np.ndarray) -> np.ndarray:
    """Return an (N, 3) float array in g (or deg/s for gyro records)."""
    return np.stack([records["x"], records["y"], records["z"]], axis=1) / SCALE


def sample_rate(records: np.ndarray) -> float:
    """Mean sample rate in Hz from the timestamps."""
    if len(records) < 2:
        return 0.0
    span = (int(records["t_ns"][-1]) - int(records["t_ns"][0])) / 1e9
    return (len(records) - 1) / span if span > 0 else 0.0


def helper_cmd(*, binary=True, gyro=False, seconds=0.0, sudo=False, helper=HELPER) -> list[str]:
    cmd = ["sudo", str(helper)] if sudo else [str(helper)]
    if binary:
        cmd.append("--bin")
    if gyro:
        cmd.append("--gyro")
    if seconds:
        cmd += ["--seconds", str(seconds)]
    return cmd


def spawn(**kwargs) -> subprocess.Popen:
    """Start the helper streaming to a pipe. The caller owns and must kill it."""
    return subprocess.Popen(helper_cmd(**kwargs), stdout=subprocess.PIPE)


def capture(seconds: float, **kwargs) -> np.ndarray:
    """Record for a fixed duration and return the parsed records."""
    out = subprocess.run(helper_cmd(binary=True, seconds=seconds, **kwargs),
                         capture_output=True, check=True, timeout=seconds + 10).stdout
    return parse_bin(out)


def probe(helper=HELPER) -> str:
    """Run `kt-imu --probe` and return its output (stdout + stderr)."""
    r = subprocess.run([str(helper), "--probe"], capture_output=True, text=True, timeout=15)
    return r.stdout + r.stderr
