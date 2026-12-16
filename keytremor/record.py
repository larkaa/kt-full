"""`keytremor record`: IMU + key events into one dataset session, typing corpus prompts.

kt-imu (accel), a second kt-imu --gyro instance and kt-keytap write straight to
imu.bin / gyro.bin / keys.csv; this process shows prompts,
logs each prompt line with what was actually typed to prompts.jsonl (same clock as the
helpers), writes meta.json and edits.csv (typos and corrections, see keytremor/edits.py).
All helpers are always killed on exit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from keytremor import corpus, dataset, edits, hidtime, imu, keys
from keytremor.paths import BIN, REPO

SURFACES = ("desk", "lap", "towel")
SHIELDS = ("none", "noise", "burst", "decoy", "sync")
KEYTAP = BIN / "kt-keytap"
KEYTAP_DENIED = 3
PROSE_ID = "v1"


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--typist", required=True, help="typist ID (no names; e.g. me, t2)")
    p.add_argument("--surface", choices=SURFACES, default="desk")
    p.add_argument("--shield", default="none", choices=SHIELDS,
                   help="run this shield mode during the session (keytremor/shield)")
    p.add_argument("--shield-seed", type=int, default=None, help="shield RNG seed")
    p.add_argument("--corpus", default=corpus.DEFAULT_ID)
    p.add_argument("--session", help="session ID (default: timestamp)")
    p.add_argument("--first-line", type=int, default=0, help="start at this prompt line")
    p.add_argument("--lines", type=int, default=0, help="stop after N prompt lines (0 = all)")
    p.add_argument("--prose-lines", type=int, default=0,
                   help="then N lines of natural prose (--prose-corpus), for honest word/CER scoring")
    p.add_argument("--prose-corpus", default=PROSE_ID)
    p.add_argument("--prose-first", type=int, default=0, help="first prose line")
    p.add_argument("--seconds", type=float, default=0.0,
                   help="no prompts: record for S seconds (rest, sweeps, isolated keys)")
    p.add_argument("--note", default="", help="free-text tag stored in meta.json")
    p.add_argument("--sudo", action="store_true", help="run kt-imu through sudo")
    p.add_argument("--no-gyro", action="store_true", help="record the accelerometer only")
    p.add_argument("--no-hid", action="store_true",
                   help="do not record the permission-free HIDIdleTime onset stream (hid.csv)")
    p.add_argument("--layout", default="auto", choices=["auto", *keys.LAYOUTS],
                   help="keyboard layout for labels (auto: detect from the typed characters)")
    p.add_argument("--root", type=Path, default=dataset.DATA_ROOT)


def helper_versions() -> dict:
    """Short sha256 of each helper's Swift source: identifies the build that recorded."""
    out = {}
    for src in sorted((REPO / "swift").glob("*.swift")):
        out[src.stem] = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    return out


def machine() -> str:
    r = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True)
    return r.stdout.strip() or platform.machine()


def base_meta(args) -> dict:
    return {
        "typist": args.typist, "surface": args.surface, "shield": args.shield,
        "corpus": args.corpus if not args.seconds else None, "note": args.note,
        "prose_corpus": args.prose_corpus if getattr(args, "prose_lines", 0) and not args.seconds else None,
        "prose_lines": getattr(args, "prose_lines", 0) if not args.seconds else 0,
        "prose_first": getattr(args, "prose_first", 0),
        "dataset_version": dataset.VERSION, "synthetic": False,
        "os": f"macOS {platform.mac_ver()[0]}", "machine": machine(),
        "helpers": helper_versions(), "sudo": args.sudo,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def start(cmd: list[str], out_path: Path) -> subprocess.Popen:
    with open(out_path, "wb") as f:
        return subprocess.Popen(cmd, stdout=f, stdin=subprocess.DEVNULL)


def kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def clock_ns() -> int:
    """mach_absolute_time in ns: the clock kt-imu and kt-keytap stamp with."""
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


def prompt_lines(args) -> list[tuple[str, str]]:
    """[(corpus id, line)]: --lines of --corpus from --first-line, then --prose-lines of
    --prose-corpus from --prose-first."""
    lines = corpus.prompts(corpus.load(args.corpus))[args.first_line:]
    lines = lines[:args.lines] if args.lines else lines
    out = [(args.corpus, line) for line in lines]
    n = getattr(args, "prose_lines", 0)
    if n:
        pid, first = getattr(args, "prose_corpus", PROSE_ID), getattr(args, "prose_first", 0)
        out += [(pid, line) for line in corpus.prompts(corpus.load(pid))[first:first + n]]
    return out


def type_prompts(lines: list, log_path: Path, ask=input) -> int:
    """Show each line, wait for Enter, log prompt + typed text + time window to prompts.jsonl.
    lines: strings, or (corpus id, line) pairs (the id is logged as `corpus`).
    Returns the number of lines completed (also correct after Ctrl-C)."""
    done = 0
    with open(log_path, "a") as log:
        for i, item in enumerate(lines, 1):
            source, line = item if isinstance(item, tuple) else (None, item)
            print(f"\n[{i}/{len(lines)}]  {line}")
            shown = clock_ns()
            typed = ask("> ")
            row = {"prompt": line, "typed": typed if isinstance(typed, str) else None,
                   "t_shown_ns": shown, "t_done_ns": clock_ns()}
            if source:
                row["corpus"] = source
            log.write(json.dumps(row) + "\n")
            log.flush()
            done += 1
    return done


def start_shield(args, d: Path):
    """Start the session's shield mode in-process (None for `none`)."""
    if getattr(args, "shield", "none") == "none":
        return None
    from keytremor import shield

    return shield.Running(args.shield, d / shield.runner.PULSES_FILE,
                          seed=getattr(args, "shield_seed", None))


def run(args, imu_cmd: list[str], keys_cmd: list[str], ask=input, shield_factory=start_shield,
        gyro_cmd: list[str] | None = None, hid_cmd: list[str] | None = None) -> Path:
    """Record one session. Helpers (and the shield) are stopped however this exits.
    gyro_cmd (a second kt-imu instance with --gyro) writes gyro.bin when given.
    hid_cmd (kt-hidtime) writes the permission-free HIDIdleTime onset stream to hid.csv."""
    d = dataset.session_dir(args.typist, args.session or dataset.new_session_id(), root=args.root)
    d.mkdir(parents=True, exist_ok=False)
    meta = {**base_meta(args), "sensors": ["accel", "gyro"] if gyro_cmd else ["accel"],
            "hid_timing": bool(hid_cmd)}
    dataset.write_meta(d, {**meta, "complete": False})
    procs = [start(imu_cmd, d / dataset.IMU_FILE), start(keys_cmd, d / dataset.KEYS_FILE)]
    if gyro_cmd:
        procs.append(start(gyro_cmd, d / dataset.GYRO_FILE))
    if hid_cmd:
        procs.append(start(hid_cmd, d / dataset.HID_FILE))
    done, interrupted, shield_run, shield_info = 0, False, None, None
    try:
        time.sleep(1.0)  # settle + baseline before the first key
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"helper exited early ({p.args[0]}, code {p.returncode})")
        shield_run = shield_factory(args, d)
        if args.seconds:
            time.sleep(args.seconds)
        else:
            lines = prompt_lines(args)
            print("Type each line as shown, then press Enter. Mistakes are fine: correct them as you\n"
                  "normally would (backspace), or leave them. Ctrl-C ends early.")
            done = type_prompts(lines, d / edits.PROMPTS_FILE, ask)
        time.sleep(0.5)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if shield_run is not None:
            shield_info = shield_run.stop()
        for p in procs:
            kill(p)
    if not args.seconds:
        done = len(edits.read_prompts(d / edits.PROMPTS_FILE))
    rec = imu.parse_bin((d / dataset.IMU_FILE).read_bytes())
    meta.update(layout=session_layout(args, d))
    dataset.write_meta(d, {**meta, "complete": False})  # edits reads the layout from meta.json
    meta.update(edits=edits.write_session(d))
    if gyro_cmd:
        gyro = imu.parse_bin((d / dataset.GYRO_FILE).read_bytes())
        meta.update(gyro_samples=len(gyro), gyro_rate_hz=round(imu.sample_rate(gyro), 1))
    if shield_info is not None:
        meta.update(shield_run=shield_info)
    meta.update(complete=not interrupted, prompt_lines=done, first_line=args.first_line,
                seconds=args.seconds, imu_samples=len(rec), imu_rate_hz=round(imu.sample_rate(rec), 1),
                ended=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    dataset.write_meta(d, meta)
    return d


def session_layout(args, d: Path) -> str:
    """--layout, or (auto) the layout detected from the recorded keys.csv."""
    chosen = getattr(args, "layout", "auto")
    if chosen != "auto":
        return chosen
    return keys.detect_layout(keys.read_rows(d / dataset.KEYS_FILE))


def check_keytap() -> bool:
    try:
        r = subprocess.run([str(KEYTAP), "--probe"], capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        print("kt-keytap --probe hung; check Input Monitoring for your terminal", file=sys.stderr)
        return False
    if r.returncode == KEYTAP_DENIED:
        print(r.stdout + r.stderr, file=sys.stderr)
        return False
    return True


def main(args) -> int:
    for helper in (imu.HELPER, KEYTAP):
        if not helper.exists():
            print(f"missing {helper}; run `make helpers`", file=sys.stderr)
            return 1
    if not check_keytap():
        return 3
    imu_cmd = imu.helper_cmd(binary=True, sudo=args.sudo)
    gyro_cmd = None if args.no_gyro else imu.helper_cmd(binary=True, gyro=True, sudo=args.sudo)
    hid_cmd = None if args.no_hid else (hidtime.helper_cmd() if hidtime.HELPER.exists() else None)
    if not args.no_hid and hid_cmd is None:
        print("note: bin/kt-hidtime missing (run `make helpers`); recording without hid.csv",
              file=sys.stderr)
    d = run(args, imu_cmd, [str(KEYTAP)], gyro_cmd=gyro_cmd, hid_cmd=hid_cmd)
    print(f"\nsaved {d}")
    return 0
