"""`keytremor stop`: kill any running kt-haptic helper and verify it is gone."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

from keytremor import paths

HELPER_NAME = "kt-haptic"


def is_helper(pid: int) -> bool:
    """True if pid is alive and is a kt-haptic process (guards against PID reuse)."""
    r = subprocess.run(["ps", "-p", str(pid), "-o", "comm="], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip().endswith(HELPER_NAME)


def helper_pids() -> list[int]:
    r = subprocess.run(["pgrep", "-x", HELPER_NAME], capture_output=True, text=True)
    return [int(p) for p in r.stdout.split()]


def kill(pid: int, grace_s: float = 2.0) -> bool:
    """SIGTERM, then SIGKILL after grace_s. Returns True if the process is gone."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return True
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if not is_helper(pid):
                return True
            time.sleep(0.05)
    return not is_helper(pid)


def stop() -> int:
    """Kill the pidfile helper and any stray kt-haptic. 0 if none is left."""
    targets = set(helper_pids())
    pidfile = paths.haptic_pidfile()
    if pidfile.exists():
        try:
            pid = int(pidfile.read_text().strip())
            if is_helper(pid):
                targets.add(pid)
        except ValueError:
            pass
        pidfile.unlink()
    for pid in sorted(targets):
        kill(pid)
    left = helper_pids()
    if left:
        print(f"keytremor stop: still running: {left}", file=sys.stderr)
        return 1
    print(f"keytremor stop: killed {len(targets)} helper(s); none running")
    return 0


def main(argv=None) -> int:
    return stop()
