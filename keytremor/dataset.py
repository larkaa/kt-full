"""Dataset layout: data/<version>/<typist>/<session_id>/{imu.bin,gyro.bin,keys.csv,meta.json}.

imu.bin holds raw kt-imu accelerometer records; gyro.bin (optional, sessions recorded
in newer recordings) holds kt-imu --gyro records in the same format; keys.csv holds kt-keytap
rows (t_ns,down|up,keycode,char). All share the mach_absolute_time ns clock.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from keytremor import imu, keys
from keytremor.paths import REPO

DATA_ROOT = REPO / "data"
VERSION = "v1"
IMU_FILE, GYRO_FILE, KEYS_FILE, META_FILE = "imu.bin", "gyro.bin", "keys.csv", "meta.json"
HID_FILE = "hid.csv"  # permission-free HIDIdleTime onset stream (kt-hidtime), when recorded


@dataclass
class Session:
    path: Path
    imu: np.ndarray  # imu.RECORD_DTYPE
    keys: np.ndarray  # keys.EVENT_DTYPE
    meta: dict = field(default_factory=dict)
    gyro: np.ndarray | None = None  # imu.RECORD_DTYPE in deg/s counts; None for old sessions

    @property
    def id(self) -> str:
        return f"{self.meta.get('typist', '?')}/{self.path.name}"


def new_session_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def session_dir(typist: str, session_id: str, *, root: Path = DATA_ROOT,
                version: str = VERSION) -> Path:
    return Path(root) / version / typist / session_id


def write_keys(path: Path, events: np.ndarray, layout: str = keys.DEFAULT_LAYOUT) -> None:
    """Write key events as kt-keytap CSV rows (char column = the label on `layout`)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        for e in events:
            lab = keys.label(int(e["keycode"]), layout) or ""
            w.writerow([int(e["t_ns"]), "down" if e["down"] else "up", int(e["keycode"]), lab])


def write_meta(directory: Path, meta: dict) -> None:
    (directory / META_FILE).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def write_session(directory: Path, imu_records: np.ndarray, events: np.ndarray,
                  meta: dict, gyro: np.ndarray | None = None) -> Path:
    """Write a full session from arrays (used by tests and post-processing)."""
    directory.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(imu_records, dtype=imu.RECORD_DTYPE).tofile(directory / IMU_FILE)
    if gyro is not None:
        np.ascontiguousarray(gyro, dtype=imu.RECORD_DTYPE).tofile(directory / GYRO_FILE)
    write_keys(directory / KEYS_FILE, events, meta.get("layout", keys.DEFAULT_LAYOUT))
    write_meta(directory, meta)
    return directory


def load_session(directory: Path) -> Session:
    directory = Path(directory)
    imu_path = directory / IMU_FILE
    if imu_path.exists():
        records = imu.parse_bin(imu_path.read_bytes())
    else:  # text fallback
        with open(directory / "imu.csv") as f:
            records = imu.parse_lines(f)
    gyro_path = directory / GYRO_FILE
    gyro = imu.parse_bin(gyro_path.read_bytes()) if gyro_path.exists() else None
    meta_path = directory / META_FILE
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    rows = keys.read_rows(directory / KEYS_FILE)
    layout = meta.get("layout") or keys.detect_layout(rows)  # old sessions: detect
    events = keys.parse_rows(rows, layout)
    return Session(directory, records, events, {**meta, "layout": layout}, gyro)


def find_sessions(root: Path = DATA_ROOT, version: str = VERSION, **match) -> list[Path]:
    """Session dirs under root/version, filtered by meta fields (e.g. surface='desk')."""
    out = []
    for meta_path in sorted(Path(root, version).glob(f"*/*/{META_FILE}")):
        meta = json.loads(meta_path.read_text())
        if all(meta.get(k) == v for k, v in match.items()):
            out.append(meta_path.parent)
    return out


def load_all(root: Path = DATA_ROOT, version: str = VERSION, **match) -> list[Session]:
    return [load_session(p) for p in find_sessions(root, version, **match)]
