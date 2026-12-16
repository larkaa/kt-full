"""Stepped motor sweep for the crosstalk test. Every tone goes through HapticDriver's governor.

Writes sweep.csv rows `t_ns,f_hz,d_ms,ok`, t_ns on the same clock as kt-imu (from the
helper's reply), so the IMU can be cut per step.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from keytremor.haptic import HapticDriver, Tone

F0, F1, STEPS, TONE_MS, GAP_MS, STRENGTH = 100.0, 4000.0, 40, 250.0, 350.0, 1.0


def frequencies(f0=F0, f1=F1, steps=STEPS) -> np.ndarray:
    return np.geomspace(f0, f1, steps)


def run(out: Path, f0=F0, f1=F1, steps=STEPS, tone_ms=TONE_MS, gap_ms=GAP_MS,
        strength=STRENGTH, driver_factory=HapticDriver, sleep=time.sleep) -> list[dict]:
    """Play one tone per step (gap ≥ tone keeps duty < 50%). Returns the written rows."""
    freqs = frequencies(f0, f1, steps)
    rows = []
    with driver_factory(note="phase0 sweep") as drv:
        for f in freqs:
            n_before = len(drv.replies)
            sent = drv.play([Tone(float(f), strength, tone_ms)])
            sleep((tone_ms + gap_ms) / 1000)
            reply = drv.replies[n_before] if sent and len(drv.replies) > n_before else {}
            rows.append({"t_ns": int(reply.get("t_ns", 0)), "f_hz": round(float(f), 2),
                         "d_ms": float(reply.get("d_ms", 0)), "ok": bool(reply.get("ok", False))})
    write(out, rows)
    return rows


def write(out: Path, rows: list[dict]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t_ns", "f_hz", "d_ms", "ok"])
        w.writeheader()
        w.writerows(rows)


def load(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [{"t_ns": int(r["t_ns"]), "f_hz": float(r["f_hz"]), "d_ms": float(r["d_ms"]),
                 "ok": r["ok"] == "True"} for r in csv.DictReader(f)]
