"""`keytremor costs`: what a shield mode costs while it runs (spec Phase 2) → results/costs.json.

One run per mode (run `--mode off` too: it is the baseline the report subtracts):
- loudness: the Mac's own mic, RMS dBFS while the shield runs minus a shield-off room floor
  recorded just before (`sounddevice`; needs the Microphone permission for the terminal);
- CPU: this process (the shield runs in-process) plus its children (kt-haptic, the key feed),
  sampled every second with `psutil`, in % of one core;
- battery: `ioreg AppleSmartBattery` sampled every second, drain in %/h and W from the
  instantaneous current and voltage (null when on the charger: `pmset -g batt` says why);
- duty: motor on-time added to ~/.keytremor/motor.log during the run ÷ run time (plus the
  governor's own figure);
- annoyance: your own 1–5 rating, passed with --annoyance.
Key-driven modes (burst, decoy, sync) get synthetic key-downs at --key-rate from a fake
kt-keytap (`python -m keytremor.costs --fake-keys`), so no typing noise reaches the mic.

    keytremor costs --mode noise [--seconds 60] [--annoyance 3]
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from keytremor import haptic, paths
from keytremor.paths import REPO

RESULTS = REPO / "results" / "costs.json"
MODES = ("off", "noise", "burst", "decoy", "sync")
MIC_RATE = 48000
FAKE_KEYCODE = 14  # "e"
SAMPLE_S = 1.0


# ---- loudness --------------------------------------------------------------------------------

def level_dbfs(samples: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(np.asarray(samples, float))))) if len(samples) else 0.0
    return 20 * np.log10(max(rms, 1e-12))


def start_mic(seconds: float, rate: int = MIC_RATE):
    """Start a non-blocking mic recording; returns a callable that waits and gives the samples."""
    import sounddevice as sd

    buf = sd.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="float32")

    def finish() -> np.ndarray:
        sd.wait()
        return buf[:, 0]

    return finish


# ---- battery ---------------------------------------------------------------------------------

def signed64(v: int) -> int:
    return v - 2**64 if v >= 2**63 else v


def parse_battery(text: str) -> dict:
    """Top-level AppleSmartBattery fields from `ioreg -rn AppleSmartBattery`."""
    def field(name):
        m = re.search(rf'^\s*"{name}" = (\S+)', text, re.M)
        return m.group(1) if m else None

    amp, volt, cap = field("InstantAmperage") or field("Amperage"), field("Voltage"), field("AppleRawMaxCapacity")
    return {"amperage_ma": signed64(int(amp)) if amp else None, "voltage_mv": int(volt) if volt else None,
            "capacity_mah": int(cap) if cap else None, "external": field("ExternalConnected") == "Yes",
            "percent": int(field("CurrentCapacity")) if field("CurrentCapacity") else None}


def read_battery() -> dict:
    out = subprocess.run(["ioreg", "-rn", "AppleSmartBattery"], capture_output=True, text=True).stdout
    return parse_battery(out)


def battery_summary(samples: list[dict]) -> dict:
    ok = [s for s in samples if s.get("amperage_ma") is not None and s.get("voltage_mv") is not None]
    if not ok:
        return {"drain_pct_per_h": None, "power_w": None, "why": "no battery readings"}
    if any(s["external"] for s in ok):
        why = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.strip()
        return {"drain_pct_per_h": None, "power_w": None, "why": f"on external power: {why}"}
    amps = np.array([s["amperage_ma"] for s in ok], float)
    power = np.array([s["amperage_ma"] * s["voltage_mv"] / 1e6 for s in ok], float)
    cap = ok[0]["capacity_mah"]
    return {"drain_pct_per_h": float(-amps.mean() / cap * 100) if cap else None,
            "power_w": float(-power.mean()), "samples": len(ok), "why": None}


# ---- CPU -------------------------------------------------------------------------------------

class CpuSampler:
    """% of one core used by this process and its children since the last sample."""

    def __init__(self):
        import psutil

        self.psutil = psutil
        self.me = psutil.Process()
        self.seen: dict[int, object] = {}
        self.values: list[float] = []
        self.sample(record=False)

    def procs(self):
        out = [self.me]
        try:
            out += self.me.children(recursive=True)
        except self.psutil.Error:
            pass
        return out

    def sample(self, record: bool = True) -> None:
        total = 0.0
        for p in self.procs():
            p = self.seen.setdefault(p.pid, p)
            try:
                total += p.cpu_percent(None)
            except self.psutil.Error:
                continue
        if record:
            self.values.append(total)

    def summary(self) -> dict:
        v = np.array(self.values, float)
        return {"cpu_pct_one_core": float(v.mean()) if len(v) else None,
                "cpu_pct_one_core_max": float(v.max()) if len(v) else None,
                "cores": self.psutil.cpu_count(), "samples": len(v)}


# ---- fake key feed ---------------------------------------------------------------------------

def fake_keys(rate_hz: float, out=sys.stdout, clock=None, sleep=time.sleep, limit: int | None = None) -> None:
    """kt-keytap-style CSV key down/up rows at rate_hz (mach ns clock) until killed."""
    from keytremor.shield.runner import clock_ns

    clock = clock or clock_ns
    n = 0
    while limit is None or n < limit:
        t = clock()
        out.write(f"{t},down,{FAKE_KEYCODE},e\n{t + 80_000_000},up,{FAKE_KEYCODE},e\n")
        out.flush()
        n += 1
        sleep(1.0 / rate_hz)


def fake_keytap_cmd(rate_hz: float) -> list[str]:
    return [sys.executable, "-m", "keytremor.costs", "--fake-keys", str(rate_hz)]


# ---- one run ---------------------------------------------------------------------------------

def start_shield(mode: str, seconds: float, key_rate: float):
    from keytremor import shield

    if mode == "off":
        return None
    log = paths.home() / f"costs-{mode}.jsonl"
    return shield.Running(mode, log, keytap_cmd=fake_keytap_cmd(key_rate))


def measure(mode: str, seconds: float = 60.0, floor_s: float = 10.0, key_rate: float = 5.0, *,
            mic=start_mic, battery=read_battery, shield_factory=start_shield, cpu=None,
            sleep=time.sleep) -> dict:
    out: dict = {"mode": mode, "seconds": seconds, "key_rate_hz": key_rate if mode in ("burst", "decoy", "sync") else None}
    floor = None
    try:
        floor = level_dbfs(mic(floor_s)())
    except Exception as e:  # noqa: BLE001 - no mic or no permission: record why, keep the rest
        out["mic_error"] = f"{type(e).__name__}: {e}"
    log_before = haptic.total_logged_on_time()
    cpu = cpu or CpuSampler()
    finish = None
    if floor is not None:
        finish = mic(seconds)
    running = shield_factory(mode, seconds, key_rate)
    t0 = time.monotonic()
    bat = []
    try:
        while time.monotonic() - t0 < seconds:
            sleep(SAMPLE_S)
            cpu.sample()
            bat.append(battery())
    finally:
        summary = running.stop() if running is not None else None
    elapsed = time.monotonic() - t0
    level = level_dbfs(finish()) if finish else None
    on_s = haptic.total_logged_on_time() - log_before
    out.update(
        floor_dbfs=floor, level_dbfs=level,
        db_over_floor=(level - floor) if level is not None and floor is not None else None,
        **cpu.summary(), battery=battery_summary(bat), elapsed_s=elapsed,
        motor_on_s=on_s, duty_motor_log=on_s / elapsed if elapsed else None,
        duty_governor=(summary or {}).get("duty", 0.0 if mode == "off" else None),
        refused=(summary or {}).get("refused"))
    return out


def save(entry: dict, path: Path = RESULTS) -> dict:
    """Merge one mode's entry into costs.json (annoyance kept when a rerun omits it)."""
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {"modes": {}}
    prev = data["modes"].get(entry["mode"], {})
    if entry.get("annoyance") is None and prev.get("annoyance") is not None:
        entry["annoyance"] = prev["annoyance"]
    data["modes"][entry["mode"]] = entry
    data.update(generated=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                os=f"macOS {platform.mac_ver()[0]}", synthetic=bool(data.get("synthetic", False)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    return data


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=MODES, default="off")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--floor-seconds", type=float, default=10.0, help="room floor before the run")
    p.add_argument("--key-rate", type=float, default=5.0, help="fake key-downs/s for key-driven modes")
    p.add_argument("--annoyance", type=int, choices=range(1, 6), help="your own 1–5 annoyance rating")
    p.add_argument("--rating-only", action="store_true", help="store --annoyance without measuring")
    p.add_argument("--out", type=Path, default=RESULTS)


def main(args) -> int:
    if args.rating_only:
        if args.annoyance is None:
            print("--rating-only needs --annoyance", file=sys.stderr)
            return 2
        path = Path(args.out)
        data = json.loads(path.read_text()) if path.exists() else {"modes": {}}
        entry = {**data["modes"].get(args.mode, {"mode": args.mode}), "annoyance": args.annoyance}
        save(entry, path)
        return 0
    entry = measure(args.mode, args.seconds, args.floor_seconds, args.key_rate)
    entry["annoyance"] = args.annoyance
    save(entry, args.out)
    print(json.dumps(entry, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--fake-keys":
        try:
            fake_keys(float(sys.argv[2]))
        except (BrokenPipeError, KeyboardInterrupt):
            pass
