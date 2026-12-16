"""Which motor frequencies to play, and which IMU bands they show up in, from results/phase0.json.

Phase 0's crosstalk test played a stepped motor sweep and found the IMU bands where both a
keystroke and some motor step rise above the rest floor (`crosstalk.overlap_bands`). The motor
frequencies that reached those bands are the jammer's tone pool. If no band overlapped, the pool
falls back to the FALLBACK_N sweep steps with the strongest IMU response anywhere, and the plan
says so (`source`), so a report never presents a fallback as a Phase 0 finding.

The IMU bands are what a filtering attacker would band-stop: the overlap bands plus the IMU
frequency where each pool tone peaked (the motor tones alias far below their own frequency at
the IMU's ~800 Hz sample rate).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from keytremor.paths import REPO

PHASE0 = REPO / "results" / "phase0.json"
FALLBACK_N = 3
PEAK_HALF_WIDTH_HZ = 12.5  # one crosstalk PSD bin either side of an aliased peak


@dataclass(frozen=True)
class MotorPlan:
    motor_hz: list[float]  # tone pool for the motor
    imu_bands_hz: list[tuple[float, float]] = field(default_factory=list)  # where they land
    source: str = "phase0 overlap"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["imu_bands_hz"] = [list(b) for b in self.imu_bands_hz]
        return d


def from_crosstalk(ct: dict) -> MotorPlan:
    steps = [s for s in ct.get("steps", []) if s.get("ok")]
    pool = sorted({float(f) for b in ct.get("overlap_bands", []) for f in b["motor_hz"]})
    source = "phase0 overlap"
    if not pool:
        best = sorted(steps, key=lambda s: s["max_excess_db"], reverse=True)[:FALLBACK_N]
        pool = sorted(float(s["f_hz"]) for s in best)
        source = f"fallback: top {FALLBACK_N} sweep steps by IMU response (no overlap band)"
    if not pool:
        raise ValueError("phase0 crosstalk has no usable sweep steps")
    bands = [(float(b["lo_hz"]), float(b["hi_hz"])) for b in ct.get("overlap_bands", [])]
    for s in steps:
        if float(s["f_hz"]) in pool and s.get("peak_imu_hz"):
            pk = float(s["peak_imu_hz"])
            bands.append((max(1.0, pk - PEAK_HALF_WIDTH_HZ), pk + PEAK_HALF_WIDTH_HZ))
    return MotorPlan([round(f, 2) for f in pool], merge(bands), source)


def merge(bands: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sorted, overlapping bands merged."""
    out: list[tuple[float, float]] = []
    for lo, hi in sorted(bands):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((round(lo, 2), round(hi, 2)))
    return [(round(lo, 2), round(hi, 2)) for lo, hi in out]


def load(path: Path = PHASE0) -> MotorPlan:
    return from_crosstalk(json.loads(Path(path).read_text())["crosstalk"])
