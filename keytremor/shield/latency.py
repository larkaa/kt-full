"""How late is the `sync` pulse? Measured, not assumed.

Chain, all on the mach ns clock (keys.csv t_ns is kt-keytap's callback time, "key-down" below):
  key-down → send      Python saw the key and sent the command (shield.jsonl t_key → t_send)
  send → actuation     kt-haptic returned from the actuation call (t_send → t_act)
  actuation → visible  the motor's vibration shows up in the IMU (measured by `probe` at rest,
                       because during typing the keystroke itself already fills the IMU)
Plus, when kt-keytap's raw CGEvent timestamp can be put on the same clock, the event → callback
lag (how long macOS took to deliver the key-down to the tap).

The keystroke's own vibration is timed on a shield-off reference session: the median time of
its energy peak and of its decay back to the floor, relative to the same key-down timestamps.

Verdict rule (printed with the result): "overlaps the peak" if the median key-down → visible
delay is ≤ the keystroke's peak time; "overlaps the tail only" if ≤ its end time; "too late"
otherwise; "not visible" if the probe saw fewer than half of its pulses in the IMU.
IMU timestamps are when kt-imu received each report; the sensor's own pipeline delay is not
known and is not subtracted.
"""

from __future__ import annotations

import csv
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from keytremor import dataset, imu, keys
from keytremor.paths import REPO
from keytremor import signal as ks
from keytremor.haptic import HapticDriver, Tone
from keytremor.shield import bands
from keytremor.shield.runner import clock_ns, load_pulses

WIN_MS = 5.0
K_MAD = 6.0
BASE_MS = 100.0
SEARCH_MS = (-20.0, 150.0)
KEY_WIN_MS = (-20.0, 200.0)
TICKS_PER_NS = (1.0, 3 / 125)  # CGEventTimestamp as ns, or as 24 MHz mach ticks
RESULTS = REPO / "results" / "shield_latency.json"
PROBE_N, PROBE_D_MS, PROBE_GAP_MS = 20, 40.0, 120.0  # motor on 0.8 s over ~3.2 s


def envelope(records: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(t_ns float, high-passed |a| moving RMS, rate) on a uniform grid."""
    t, g, rate = ks.resample_uniform(records)
    env = ks.moving_rms(ks.magnitude(ks.highpass(g, rate)), WIN_MS * rate / 1000)
    t0 = int(records["t_ns"][0])
    return t0 + np.asarray(t) * 1e9, env, rate


def threshold(env: np.ndarray) -> float:
    med = np.median(env)
    return float(med + K_MAD * (np.median(np.abs(env - med)) * 1.4826 + 1e-12))


def onset_ms(t_ns, env, at_ns: float) -> float:
    """First crossing of the local (pre-event) threshold after at_ns, in ms; nan if none."""
    base = env[(t_ns >= at_ns - BASE_MS * 1e6) & (t_ns < at_ns + SEARCH_MS[0] * 1e6)]
    if len(base) < 5:
        return float("nan")
    win = (t_ns >= at_ns + SEARCH_MS[0] * 1e6) & (t_ns <= at_ns + SEARCH_MS[1] * 1e6)
    hit = np.flatnonzero(env[win] > threshold(base))
    return float((t_ns[win][hit[0]] - at_ns) / 1e6) if len(hit) else float("nan")


def stats(x) -> dict:
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median": float(np.median(x)), "p10": float(np.percentile(x, 10)),
            "p90": float(np.percentile(x, 90))}


def keystroke_timing(sess: dataset.Session) -> dict:
    """Median peak and decay time of the keystroke vibration after each key-down (ms)."""
    t_ns, env, _ = envelope(sess.imu)
    floor = threshold(env)
    peaks, ends = [], []
    for k in keys.keydowns(sess.keys)["t_ns"].astype(float):
        sel = np.flatnonzero((t_ns >= k + KEY_WIN_MS[0] * 1e6) & (t_ns <= k + KEY_WIN_MS[1] * 1e6))
        if len(sel) < 5:
            continue
        i = sel[np.argmax(env[sel])]
        peaks.append((t_ns[i] - k) / 1e6)
        below = np.flatnonzero(env[i:sel[-1] + 1] < floor)
        ends.append((t_ns[i + below[0]] - k) / 1e6 if len(below) else KEY_WIN_MS[1])
    return {"session": sess.id, "peak_ms": stats(peaks), "end_ms": stats(ends)}


def ev_lag_ms(keys_csv: Path) -> dict:
    """event → callback lag from kt-keytap's ev_ts column, if a unit puts it on our clock."""
    t, ev = [], []
    with open(keys_csv, newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 5 and row[1] == "down" and row[4].strip().isdigit():
                t.append(int(row[0]))
                ev.append(int(row[4]))
    if not t:
        return {"n": 0, "unit": None}
    t, ev = np.array(t, dtype=float), np.array(ev, dtype=float)
    for scale in TICKS_PER_NS:
        lag = (t - ev / scale) / 1e6
        if 0 <= np.median(lag) <= 1000:
            return {**stats(lag), "unit": "ns" if scale == 1.0 else "mach ticks"}
    return {"n": int(len(t)), "unit": None, "note": "ev_ts is on another clock; not used"}


def verdict(key_to_visible: dict, timing: dict | None, probe: dict | None) -> str:
    if probe is not None and probe.get("visible_fraction", 0) < 0.5:
        return "not visible"
    if not timing or "median" not in key_to_visible or "median" not in timing["peak_ms"]:
        return "unknown (needs a probe and a shield-off reference session)"
    d = key_to_visible["median"]
    if d <= timing["peak_ms"]["median"]:
        return "overlaps the peak"
    if d <= timing["end_ms"]["median"]:
        return "overlaps the tail only"
    return "too late"


def measure(session_dir: Path, probe: dict | None = None,
            reference: dataset.Session | None = None) -> dict:
    """Latency chain for a recorded `sync` session."""
    sess = dataset.load_session(session_dir)
    rows = [r for r in load_pulses(session_dir) if r.get("cause") == "key" and not r.get("refused")]
    key_send = [(r["t_send_ns"] - r["t_key_ns"]) / 1e6 for r in rows]
    send_act = [(r["t_act_ns"] - r["t_send_ns"]) / 1e6 for r in rows if "t_act_ns" in r]
    key_act = [(r["t_act_ns"] - r["t_key_ns"]) / 1e6 for r in rows if "t_act_ns" in r]
    vis = probe["act_to_visible_ms"].get("median") if probe else None
    key_vis = [d + vis for d in key_act] if vis is not None else []
    timing = keystroke_timing(reference) if reference is not None else None
    out = {"session": sess.id, "pulses": len(rows), "keydowns": int(len(keys.keydowns(sess.keys))),
           "event_to_callback_ms": ev_lag_ms(Path(session_dir) / dataset.KEYS_FILE),
           "key_to_send_ms": stats(key_send), "send_to_act_ms": stats(send_act),
           "key_to_act_ms": stats(key_act), "key_to_visible_ms": stats(key_vis),
           "keystroke": timing, "probe": probe}
    if timing and key_vis:
        out["before_peak"] = float(np.mean(np.array(key_vis) <= timing["peak_ms"].get("median", -1e9)))
        out["before_end"] = float(np.mean(np.array(key_vis) <= timing["end_ms"].get("median", -1e9)))
    out["verdict"] = verdict(out["key_to_visible_ms"], timing, probe)
    return out


def probe_from(records: np.ndarray, replies: list[dict], sends: list[int]) -> dict:
    """Actuation → IMU-visible delays for pulses fired at rest."""
    t_ns, env, rate = envelope(records)
    acts = [int(r["t_ns"]) for r in replies if r.get("ok") and "t_ns" in r]
    vis = [onset_ms(t_ns, env, a) for a in acts]
    send_act = [(int(r["t_ns"]) - s) / 1e6 for s, r in zip(sends, replies) if "t_ns" in r]
    seen = sum(np.isfinite(v) for v in vis)
    return {"pulses": len(sends), "actuated": len(acts), "imu_rate_hz": round(float(rate), 1),
            "visible_fraction": seen / len(acts) if acts else 0.0,
            "act_to_visible_ms": stats(vis), "send_to_act_ms": stats(send_act)}


def probe(n=PROBE_N, d_ms=PROBE_D_MS, gap_ms=PROBE_GAP_MS, *, plan=None, imu_cmd=None,
          helper=None, sleep=time.sleep) -> dict:
    """At rest: record the IMU (no sudo) while firing n short pulses. Motor on n·d_ms total."""
    plan = plan or bands.load()
    tone = [Tone(plan.motor_hz[0], 1.0, d_ms)]
    cmd = imu_cmd or imu.helper_cmd(binary=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    chunks: list[bytes] = []
    reader = threading.Thread(target=lambda: chunks.extend(iter(
        lambda: proc.stdout.read(4096), b"")), daemon=True)
    reader.start()
    sends: list[int] = []
    try:
        sleep(0.5)  # baseline before the first pulse
        with HapticDriver(helper=helper, note="shield latency probe") as drv:
            for _ in range(n):
                sends.append(clock_ns())
                if not drv.play(tone):
                    sends.pop()
                sleep((d_ms + gap_ms) / 1000)
            sleep(0.2)
            replies = list(drv.replies)
    finally:
        proc.terminate()
        try:
            proc.wait(2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        reader.join(2)
    records = imu.parse_bin(b"".join(chunks))
    if len(records) < 100:
        raise RuntimeError(f"kt-imu gave {len(records)} samples (needs sudo on this machine?)")
    return {**probe_from(records, replies, sends), "tone_hz": tone[0].f, "d_ms": d_ms,
            "gap_ms": gap_ms}


def find_reference(session_dir: Path) -> dataset.Session | None:
    """A shield-off typing session of the same typist and surface, if one exists."""
    from keytremor import features

    meta = dataset.load_session(session_dir).meta
    root = Path(session_dir).parents[2]
    for s in dataset.load_all(root, typist=meta.get("typist"), surface=meta.get("surface")):
        if features.is_typing(s):
            return s
    return None


def main(args) -> int:
    if args.latency_probe:
        out = probe(n=args.probe_pulses, plan=bands.load(args.phase0))
    else:
        probe_path = Path(args.out or RESULTS)
        saved = json.loads(probe_path.read_text()).get("probe") if probe_path.exists() else None
        out = measure(args.latency, probe=saved, reference=find_reference(args.latency))
        out["rule"] = __doc__.split("Verdict rule (printed with the result): ")[1].split("\nIMU")[0]
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        prev = json.loads(args.out.read_text()) if args.out.exists() else {}
        key = "probe" if args.latency_probe else "sync"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**prev, key: out}, indent=2) + "\n")
    return 0
