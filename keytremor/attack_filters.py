"""The filtering attacker's pre-processing: the best simple filter against each shield mode.

The attacker knows the mode and its parameters (meta.json `shield_run`) and, for decoys,
the pulse times (shield.jsonl), so the bench tests the defense against that knowledge:
- noise, burst, sync: band-stop the IMU bands the jammer tones land in (`imu_bands_hz`);
- decoy: blank the IMU samples during each known decoy pulse plus its ring-down.
Each filter has the features.from_session transform signature: (t_s, hp, rate, sess) -> hp.
"""

from __future__ import annotations

import numpy as np

from keytremor import signal as ks
from keytremor.shield import load_pulses

RING_MS = 80.0  # a pulse's IMU ring-down after the motor stops (synthetic keystroke ring: 80 ms)
MIN_HZ = 1.0


def shield_params(sess) -> dict:
    return (sess.meta.get("shield_run") or {}).get("params") or {}


def usable_bands(bands, rate: float) -> list[tuple[float, float]]:
    """Bands clipped below Nyquist; bands that start above it are dropped."""
    top = rate / 2 - 1.0
    return [(max(MIN_HZ, float(lo)), min(float(hi), top)) for lo, hi in bands
            if float(lo) < top and min(float(hi), top) > max(MIN_HZ, float(lo))]


def bandstop(t_s, hp, rate, sess):
    out = hp
    for lo, hi in usable_bands(shield_params(sess).get("imu_bands_hz", []), rate):
        out = ks.bandstop(out, rate, lo, hi)
    return out


def pulse_spans_s(sess) -> list[tuple[float, float]]:
    """[start, end) of every actuated pulse, in seconds from the session's first IMU sample."""
    t0 = int(sess.imu["t_ns"][0])
    spans = []
    for row in load_pulses(sess.path):
        if row.get("refused") or not row.get("tones"):
            continue
        at = row.get("t_act_ns", row.get("t_send_ns"))
        d_ms = max(t[2] for t in row["tones"])
        a = (int(at) - t0) / 1e9
        spans.append((a, a + (d_ms + RING_MS) / 1000))
    return spans


def drop_pulses(t_s, hp, rate, sess):
    out = hp.copy()
    for a, b in pulse_spans_s(sess):
        out[(t_s >= a) & (t_s < b)] = 0.0
    return out


FILTERS = {"noise": bandstop, "burst": bandstop, "sync": bandstop, "decoy": drop_pulses}
DESCRIBE = {"noise": "band-stop at the jammer's IMU bands", "burst": "band-stop at the jammer's IMU bands",
            "sync": "band-stop at the jammer's IMU bands",
            "decoy": f"IMU blanked during each known decoy pulse + {RING_MS:.0f} ms ring-down"}


def for_mode(mode: str):
    return FILTERS[mode]


def blanked_fraction(sess) -> float:
    """Share of the session's time the decoy filter blanks (what the attacker throws away)."""
    t = (sess.imu["t_ns"].astype(np.int64) - int(sess.imu["t_ns"][0])) / 1e9
    if not len(t) or t[-1] <= 0:
        return 0.0
    keep = np.ones(len(t), bool)
    for a, b in pulse_spans_s(sess):
        keep[(t >= a) & (t < b)] = False
    return float(1 - keep.mean())
