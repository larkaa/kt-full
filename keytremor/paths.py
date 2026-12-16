"""Per-user state directory (~/.keytremor, override with KEYTREMOR_HOME)."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin"


def home() -> Path:
    path = Path(os.environ.get("KEYTREMOR_HOME", Path.home() / ".keytremor"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def motor_log() -> Path:
    return home() / "motor.log"


def haptic_pidfile() -> Path:
    return home() / "haptic.pid"
