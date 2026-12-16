"""`keytremor shield`: haptic countermeasures while you type (Phase 2).

Modes (`off` is the baseline and never touches the motor):
  noise  continuous random tones from the Phase 0 overlap bands (shield/noise.py)
  burst  the same noise, only while typing is detected from key events (shield/burst.py)
  decoy  fake keystroke-like pulses between real keys (shield/decoy.py)
  sync   one masking pulse at each key-down; latency measured by shield/latency.py

Every pulse goes through the SafetyGovernor (keytremor/haptic.py). Ctrl-C or `keytremor stop`
ends it. During `keytremor record --shield <mode>` the shield runs in-process and its parameters
and pulse log (shield.jsonl) are saved with the session for the defense eval.

    keytremor shield --mode noise [--seconds 60] [--seed 1] [--log pulses.jsonl]
    keytremor shield --latency-probe            # rest only: actuation → IMU-visible delay
    keytremor shield --latency data/v1/me/<sync session>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from keytremor import paths
from keytremor.haptic import HapticDriver
from keytremor.shield import bands
from keytremor.shield.burst import Burst
from keytremor.shield.decoy import Decoy
from keytremor.shield.noise import Noise
from keytremor.shield.runner import KeyFeed, Runner, load_pulses, write_pulses  # noqa: F401
from keytremor.shield.sync import Sync

MODES = {"noise": Noise, "burst": Burst, "decoy": Decoy, "sync": Sync}
OFF = ("off", "none")
KEYTAP = paths.BIN / "kt-keytap"


def make(mode: str, plan: bands.MotorPlan | None = None, seed: int | None = None):
    if mode not in MODES:
        raise ValueError(f"unknown shield mode {mode!r} (choose from {', '.join(MODES)})")
    return MODES[mode](plan or bands.load(), np.random.default_rng(seed))


class Running:
    """A shield running in a background thread. stop() ends it and saves the pulse log."""

    def __init__(self, mode: str, out: Path, *, seed=None, plan=None, helper=None, keytap_cmd=None):
        self.mode = make(mode, plan, seed)
        self.out = Path(out)
        self.seed = seed
        self.driver = HapticDriver(helper=helper, note=f"shield {mode}")
        feed = None
        if self.mode.needs_keys:
            cmd = keytap_cmd or [str(KEYTAP)]
            feed = KeyFeed(subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL))
        self.driver.start()  # main thread: installs the Ctrl-C / SIGTERM kill switch
        self.runner = Runner(self.mode, self.driver, feed)
        self.thread = threading.Thread(target=self.runner.run, daemon=True)
        self.thread.start()

    def stop(self) -> dict:
        """Stop, kill helpers, write the pulse log. Returns the summary for meta.json."""
        self.runner.stop_event.set()
        self.thread.join(timeout=3)
        if self.runner.feed is not None:
            self.runner.feed.close()
        self.driver.close()
        write_pulses(self.out, self.runner.merged_rows())
        return {"mode": self.mode.name, "seed": self.seed, "params": self.mode.params(),
                **self.runner.summary(), "pulses_file": self.out.name}


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=list(MODES) + ["off"], default="off")
    p.add_argument("--seconds", type=float, default=0.0, help="stop after S seconds (0 = Ctrl-C)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--log", type=Path, default=None, help="pulse log (default ~/.keytremor/)")
    p.add_argument("--phase0", type=Path, default=bands.PHASE0, help="Phase 0 results file")
    p.add_argument("--latency-probe", action="store_true",
                   help="fire a few pulses at rest and time actuation → IMU-visible")
    p.add_argument("--probe-pulses", type=int, default=20, help="pulses fired by --latency-probe")
    p.add_argument("--latency", type=Path, metavar="SESSION",
                   help="time key-down → pulse → IMU for a recorded sync session")
    p.add_argument("--out", type=Path, default=None, help="write latency results here (json)")


def run_mode(args) -> int:
    if args.mode in OFF:
        print("shield off: baseline, the motor is not used")
        return 0
    plan = bands.load(args.phase0)
    log = args.log or paths.home() / f"shield-{args.mode}.jsonl"
    if MODES[args.mode].needs_keys and not KEYTAP.exists():
        print(f"missing {KEYTAP}; run `make helpers`", file=sys.stderr)
        return 1
    if not (paths.BIN / "kt-haptic").exists():
        print(f"missing {paths.BIN / 'kt-haptic'}; run `make helpers`", file=sys.stderr)
        return 1
    # without Input Monitoring the key feed ends at once and sync/decoy would run
    # "on" while firing nothing: refuse instead of giving false protection
    if MODES[args.mode].needs_keys:
        from keytremor import record

        if not record.check_keytap():
            return 3
    print(f"shield {args.mode}: tones {plan.motor_hz} Hz ({plan.source}); Ctrl-C to stop")
    running = Running(args.mode, log, seed=args.seed, plan=plan)
    try:
        running.thread.join(args.seconds or None)
    except KeyboardInterrupt:
        pass
    summary = running.stop()
    print(json.dumps({k: v for k, v in summary.items() if k != "params"}))
    print(f"pulses → {log}")
    return 0


def main(args) -> int:
    from keytremor.shield import latency

    if args.latency_probe or args.latency:
        return latency.main(args)
    return run_mode(args)
