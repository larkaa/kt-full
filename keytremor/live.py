"""`keytremor live`: split-screen terminal that decodes keystrokes from the IMU as you type.

Right pane: decoded text, each character shaded by the classifier's confidence (bold ≥ 60%,
normal ≥ 30%, dim below). `m` toggles raw (classifier only) and LM-decoded output, so the
LM's share of the result is always visible. Left pane: the true text, only with --show-truth
(needs kt-keytap and Input Monitoring). `q` quits.

Keystrokes are found from the IMU alone (energy detector over the last BUFFER_S seconds) and
each one is classified as soon as its window (features.PRE_MS + POST_MS) is complete. Training
windows are centred on the real key-down; live windows are centred on the detected onset
minus --lead-ms.

    keytremor live [--model cnn] [--model-path data/models/cnn.pt] [--sudo] [--show-truth]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from keytremor import features, imu, keys, lm, models, record, train
from keytremor import signal as ks

try:  # absent on Windows Python: only `keytremor live` needs it, other subcommands must import this
    import curses
except ImportError:  # pragma: no cover
    curses = None

BUFFER_S = 3.0
EDGE_S = 0.25  # ignore onsets this close to the buffer edges (filter edge effects)
TICK_MS = 100
BOLD_AT, NORMAL_AT = 0.6, 0.3


class LiveDecoder:
    """IMU records in, (key-down time, class probabilities) out."""

    def __init__(self, model, k: float = 6.0, refractory_ms: float = 80.0, lead_ms: float = 0.0):
        self.model, self.k, self.refractory_ms, self.lead_ms = model, k, refractory_ms, lead_ms
        self.buf = np.zeros(0, dtype=imu.RECORD_DTYPE)
        self.t_ns: list[int] = []
        self.probas: list[np.ndarray] = []
        self._lm_cache: dict[tuple[int, int], list] = {}

    def push(self, records: np.ndarray) -> None:
        self.buf = np.concatenate([self.buf, records])
        if len(self.buf):
            cut = int(self.buf["t_ns"][-1]) - int(BUFFER_S * 1e9)
            self.buf = self.buf[self.buf["t_ns"].astype(np.int64) >= cut]

    def step(self) -> int:
        """Classify every onset whose window is now complete. Returns how many were added."""
        if len(self.buf) < 2 or imu.sample_rate(self.buf) <= 0:
            return 0
        t, g, rate = ks.resample_uniform(self.buf, features.RATE)
        if t[-1] < 2 * EDGE_S + features.POST_MS / 1000:
            return 0
        t0 = int(self.buf["t_ns"][0])
        onsets = t[ks.detect_onsets(g, rate, k=self.k, refractory_ms=self.refractory_ms)]
        last_ok = t[-1] - EDGE_S - features.POST_MS / 1000
        hp = ks.highpass(g, rate)
        added = 0
        for o in onsets:
            o_ns = t0 + int(o * 1e9)
            if o < EDGE_S or o > last_ok:
                continue
            if self.t_ns and o_ns - self.t_ns[-1] < self.refractory_ms * 1e6:
                continue
            centre = o - self.lead_ms / 1000
            x, keep = ks.windows(hp, rate, np.array([centre]), features.PRE_MS, features.POST_MS, t_s=t)
            if not keep.any():
                continue
            self.t_ns.append(o_ns)
            self.probas.append(self.model.predict_proba(x.astype(np.float32))[0])
            added += 1
        return added

    def lines(self) -> list[np.ndarray]:
        """Keystroke probabilities split into lines at each decoded ⏎ (kept with its line)."""
        if not self.probas:
            return []
        p = np.array(self.probas)
        ends = np.flatnonzero(p.argmax(axis=1) == lm.I_ENTER) + 1
        return [p[a:b] for a, b in zip(np.r_[0, ends], np.r_[ends, len(p)]) if b > a]

    def text(self, use_lm: bool) -> list[list[tuple[str, float]]]:
        """Decoded lines of (char, confidence). Finished lines are LM-decoded once and cached."""
        out, start, lines = [], 0, self.lines()
        for i, part in enumerate(lines):
            key, start = (start, start + len(part)), start + len(part)
            if not use_lm:
                out.append(lm.raw_conf(part))
                continue
            if key not in self._lm_cache:
                decoded = lm.decode_conf(part)
                if i == len(lines) - 1:  # still being typed: decode again next time
                    out.append(decoded)
                    continue
                self._lm_cache[key] = decoded
            out.append(self._lm_cache[key])
        return out


def truth_lines(events: np.ndarray) -> list[str]:
    """What was really typed: key-downs replayed with ⌫ erasing and ⏎ starting a new line."""
    lines = [""]
    for lab in keys.keydowns(events)["label"]:
        c = keys.CLASSES[int(lab)]
        if c == keys.BACKSPACE:
            lines[-1] = lines[-1][:-1]
        elif c == keys.ENTER:
            lines.append("")
        else:
            lines[-1] += c
    return lines


def shade(conf: float) -> int:
    if conf >= BOLD_AT:
        return curses.A_BOLD
    return curses.A_NORMAL if conf >= NORMAL_AT else curses.A_DIM


def wrap(lines: list[list[tuple[str, float]]], width: int, height: int) -> list[list[tuple[str, float]]]:
    """Wrap (char, conf) lines to width and keep the last `height` rows."""
    rows = []
    for line in lines:
        rows += [line[i:i + width] for i in range(0, max(len(line), 1), max(width, 1))] or [[]]
    return rows[-height:] if height > 0 else []


class Reader:
    """Background reader: kt-imu binary records and (optionally) kt-keytap CSV rows."""

    def __init__(self, imu_proc: subprocess.Popen, tap_proc: subprocess.Popen | None = None):
        self.lock = threading.Lock()
        self.records: list[np.ndarray] = []
        self.key_rows: list[list[str]] = []
        threading.Thread(target=self._imu, args=(imu_proc.stdout,), daemon=True).start()
        if tap_proc is not None:
            threading.Thread(target=self._tap, args=(tap_proc.stdout,), daemon=True).start()

    def _imu(self, pipe) -> None:
        rest = b""
        size = imu.RECORD_DTYPE.itemsize
        while chunk := os.read(pipe.fileno(), size * 256):
            data = rest + chunk
            cut = len(data) - len(data) % size
            rest = data[cut:]
            with self.lock:
                self.records.append(imu.parse_bin(data[:cut]))

    def _tap(self, pipe) -> None:
        for line in iter(pipe.readline, b""):
            with self.lock:
                self.key_rows.append(line.decode(errors="replace").strip().split(","))

    def take(self) -> np.ndarray:
        with self.lock:
            recs, self.records = self.records, []
        return np.concatenate(recs) if recs else np.zeros(0, dtype=imu.RECORD_DTYPE)

    def events(self) -> np.ndarray:
        with self.lock:
            return keys.parse_rows(list(self.key_rows))


def draw(scr, dec: LiveDecoder, truth: list[str] | None, use_lm: bool, model_name: str) -> None:
    scr.erase()
    h, w = scr.getmaxyx()
    half = w // 2
    mode = "LM-decoded" if use_lm else "raw (no LM)"
    scr.addnstr(0, 0, f" keytremor live · {model_name} · {len(dec.probas)} keystrokes · "
                      f"[m] {mode} · [q] quit", w - 1, curses.A_REVERSE)
    scr.addnstr(1, 0, "TRUE TEXT" if truth is not None else "TRUE TEXT (hidden: --show-truth)",
                half - 1, curses.A_UNDERLINE)
    scr.addnstr(1, half, f"DECODED, {mode} (bold ≥{BOLD_AT:.0%}, dim <{NORMAL_AT:.0%})",
                w - half - 1, curses.A_UNDERLINE)
    body = h - 2
    if truth is not None:
        for r, row in enumerate(wrap([[(c, 1.0) for c in s] for s in truth], half - 2, body)):
            scr.addnstr(2 + r, 0, "".join(c for c, _ in row), half - 2)
    for r, row in enumerate(wrap(dec.text(use_lm), w - half - 1, body)):
        for col, (c, conf) in enumerate(row):
            scr.addstr(2 + r, half + col, "·" if c == " " and conf < NORMAL_AT else c, shade(conf))
    scr.refresh()


def ui(scr, dec: LiveDecoder, reader: Reader, show_truth: bool, model_name: str) -> None:
    curses.curs_set(0)
    scr.timeout(TICK_MS)
    use_lm = False
    while True:
        dec.push(reader.take())
        dec.step()
        draw(scr, dec, truth_lines(reader.events()) if show_truth else None, use_lm, model_name)
        ch = scr.getch()
        if ch in (ord("q"), 27):
            return
        if ch == ord("m"):
            use_lm = not use_lm


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", choices=sorted(models.MODELS), default="cnn")
    p.add_argument("--model-path", type=Path, help="default data/models/<model>.<ext>")
    p.add_argument("--show-truth", action="store_true",
                   help="show the real text on the left (kt-keytap, needs Input Monitoring)")
    p.add_argument("--sudo", action="store_true", help="run kt-imu through sudo")
    p.add_argument("--k", type=float, default=6.0, help="detector threshold (median + k·MAD)")
    p.add_argument("--refractory-ms", type=float, default=80.0)
    p.add_argument("--lead-ms", type=float, default=0.0,
                   help="centre windows this long before the detected onset")


def main(args) -> int:
    if curses is None:
        print("keytremor live needs curses (not available in this Python)", file=sys.stderr)
        return 1
    path = args.model_path or train.MODEL_DIR / f"{args.model}.{train.EXT[args.model]}"
    if not path.exists():
        print(f"no model at {path}; run `keytremor train --model {args.model}` first", file=sys.stderr)
        return 1
    if not imu.HELPER.exists() or (args.show_truth and not record.KEYTAP.exists()):
        print("missing helpers; run `make helpers`", file=sys.stderr)
        return 1
    if args.show_truth and not record.check_keytap():
        return 3
    if args.sudo and subprocess.run(["sudo", "-v"]).returncode != 0:
        return 1
    dec = LiveDecoder(models.load(args.model, path), args.k, args.refractory_ms, args.lead_ms)
    procs = [imu.spawn(binary=True, sudo=args.sudo)]
    if args.show_truth:
        procs.append(subprocess.Popen([str(record.KEYTAP)], stdout=subprocess.PIPE,
                                      stdin=subprocess.DEVNULL))
    try:
        reader = Reader(procs[0], procs[1] if args.show_truth else None)
        curses.wrapper(ui, dec, reader, args.show_truth, args.model)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            record.kill(p)
    print(f"decoded {len(dec.probas)} keystrokes")
    return 0
