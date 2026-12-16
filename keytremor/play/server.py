"""Web server and game logic for `keytremor play` (see keytremor/play/__init__.py).

Threads:
- two readers: kt-imu (accelerometer) and kt-imu --gyro, binary records into a rolling buffer
  (and into the calibration recording while calibrating);
- the HTTP server: static files, POST /api/* from the page, GET /api/stream (Server-Sent Events);
- the game loop (TICK_S): sends the new waveform samples and classifies every keystroke whose
  vibration window is complete.

Clock: kt-imu stamps records with mach_absolute_time in ns; key events are stamped on arrival
with the same clock (record.clock_ns). Browser-to-server latency is a few ms; training and play
windows are both re-centred on the vibration onset nearest the key (features.onsets), so that
latency does not matter.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import platform
import queue
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import replace
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from keytremor import corpus, dataset, features, hidtime, imu, keys, lm, models, record
from keytremor import signal as ks

STATIC = Path(__file__).resolve().parent / "static"
TYPIST = "you"
MODEL_PATH = dataset.DATA_ROOT / "models" / "play.pt"
SPEC = replace(features.DEFAULT, align="onset", gyro=True)
SPEC_ACCEL = replace(features.DEFAULT, align="onset")
MODEL_KW = {"arch": "rescnn", "aug": True, "seeds": 2}
BUFFER_S = 4.0
TICK_S = 0.04
WAVE_DECIMATE = 4  # 800 Hz → 200 points per second on the trace
SETTLE_S = 0.06  # wait this long after a window ends before classifying (filter edge)
CAL_MIN_S = 180.0  # typing time before training is allowed (3 minutes)
CAL_GOAL_S = 900.0  # recommended typing time (15 minutes): the model gets much better with more
CAL_MIN = 50  # and never fewer keystrokes than this
CAL_IDLE_S = 2.0  # a pause longer than this does not count as typing time
CAL_WIDTH = 44  # characters per prompt line on screen
MATCH_S = (-0.04, 0.09)  # sensor-only mode: a detected onset matches a key within this range

# Browser KeyboardEvent.code (a physical position) → macOS virtual keycode (keys.US). The class
# comes from the layout, detected from the typed characters exactly as for kt-keytap sessions.
CODE_TO_KEYCODE = {f"Key{c.upper()}": k for k, c in keys.US.items() if len(c) == 1 and c.isalpha()} | {
    "Space": 49, "Period": 47, "Comma": 43, "Enter": 36, "NumpadEnter": 76, "Backspace": 51,
    "Semicolon": 41, "Quote": 39, "Slash": 44, "Minus": 27, "Equal": 24, "BracketLeft": 33,
    "BracketRight": 30, "Backslash": 42, "Backquote": 50, "IntlBackslash": 10,
    # The classes this fork adds. Without these the play UI silently drops every digit, symbol and
    # shift press: `key()` ignores unknown codes, so calibration would collect prose-only data and
    # the new classes would never get a training sample. `test_every_class_has_a_browser_code` guards it.
    "Digit1": 18, "Digit2": 19, "Digit3": 20, "Digit4": 21, "Digit5": 23, "Digit6": 22,
    "Digit7": 26, "Digit8": 28, "Digit9": 25, "Digit0": 29,
    "Tab": 48, "Escape": 53, "CapsLock": 57, "Delete": 117,
    "ShiftLeft": 56, "ShiftRight": 60, "OptionLeft": 58, "OptionRight": 61,
}
CHAR_OF_KEY = {"Enter": "⏎", "Backspace": "⌫", " ": " "}


def clock_ns() -> int:
    return record.clock_ns()


class Sensor:
    """Accelerometer + gyroscope readers with a rolling buffer and an optional full recording."""

    def __init__(self, sudo: bool = False):
        self.lock = threading.Lock()
        self.procs = {"accel": imu.spawn(binary=True, sudo=sudo),
                      "gyro": imu.spawn(binary=True, gyro=True, sudo=sudo)}
        self.buf = {n: np.zeros(0, imu.RECORD_DTYPE) for n in self.procs}
        self.rec: dict[str, list] | None = None
        for name, p in self.procs.items():
            threading.Thread(target=self._read, args=(name, p.stdout), daemon=True).start()

    def _read(self, name: str, pipe) -> None:
        size, rest = imu.RECORD_DTYPE.itemsize, b""
        while chunk := os.read(pipe.fileno(), size * 64):
            data = rest + chunk
            cut = len(data) - len(data) % size
            rest = data[cut:]
            r = imu.parse_bin(data[:cut])
            if not len(r):  # a short read: indexing b["t_ns"][-1] would kill this thread
                continue
            with self.lock:
                b = np.concatenate([self.buf[name], r])
                keep = int(b["t_ns"][-1]) - int(BUFFER_S * 1e9)
                self.buf[name] = b[b["t_ns"].astype(np.int64) >= keep]
                if self.rec is not None:
                    self.rec[name].append(r)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        with self.lock:
            return self.buf["accel"].copy(), self.buf["gyro"].copy()

    def start_recording(self) -> None:
        with self.lock:
            self.rec = {n: [] for n in self.procs}

    def stop_recording(self) -> dict[str, np.ndarray]:
        with self.lock:
            rec, self.rec = self.rec or {}, None
        return {n: np.concatenate(v) if v else np.zeros(0, imu.RECORD_DTYPE) for n, v in rec.items()}

    def alive(self) -> bool:
        return all(p.poll() is None for p in self.procs.values())

    def close(self) -> None:
        for p in self.procs.values():
            record.kill(p)


class HidReader:
    """Permission-free keystroke timing for --hid-timing: kt-hidtime's debounced keyDown onsets,
    on the same mach_absolute_time clock as the IMU. No Input Monitoring, no browser timing."""

    def __init__(self):
        self.proc = hidtime.spawn()
        self.lock = threading.Lock()
        self.rows: list = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for raw in self.proc.stdout:
            arr = hidtime.parse_lines([raw.decode(errors="ignore")])
            if len(arr):
                with self.lock:
                    self.rows.append(arr[0])
                    if len(self.rows) > 4000:
                        self.rows = self.rows[-2000:]

    def onsets_ns(self) -> np.ndarray:
        with self.lock:
            if not self.rows:
                return np.zeros(0, dtype=np.int64)
            arr = np.array(self.rows, dtype=hidtime.ROW_DTYPE)
        return hidtime.onsets(arr)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def close(self) -> None:
        record.kill(self.proc)


class ReplaySensor:
    """Plays a recorded session back in real time, as if it came from the sensor right now.
    Its key-downs are fed to the game at their recorded times (as the browser would send them),
    so the page shows what was typed next to what the model reads from the recording."""

    def __init__(self, session_dir: Path, speed: float = 1.0, prose_first: bool = True):
        s = dataset.load_session(Path(session_dir))
        self.sess, self.speed, self.lock = s, speed, threading.Lock()
        self.start_ns = clock_ns()
        first = int(s.imu["t_ns"][0])
        downs = keys.keydowns(s.keys)
        if len(downs):  # start 2 s before the first key
            first = max(first, int(downs["t_ns"][0]) - 2_000_000_000)
        prompts = Path(session_dir) / "prompts.jsonl"
        if prose_first and prompts.exists():  # jump to the first real-prose line, if the session has one
            for row in map(json.loads, prompts.read_text().splitlines()):
                if row.get("corpus") == "v1":
                    first = int(row["t_shown_ns"]) - 1_000_000_000
                    break
        self.offset = first
        self.game = None
        self._key_i = 0
        self.downs = downs[np.argsort(downs["t_ns"], kind="stable")]

    def _now_rec_ns(self) -> int:
        return self.offset + int((clock_ns() - self.start_ns) * self.speed)

    def _shift(self, r: np.ndarray) -> np.ndarray:
        r = r.copy()
        r["t_ns"] = (r["t_ns"].astype(np.int64) - self.offset) // 1 + self.start_ns
        return r

    def snapshot(self):
        now = self._now_rec_ns()
        lo = now - int(BUFFER_S * 1e9)
        out = []
        for arr in (self.sess.imu, self.sess.gyro if self.sess.gyro is not None else np.zeros(0, imu.RECORD_DTYPE)):
            t = arr["t_ns"].astype(np.int64)
            a, b = np.searchsorted(t, lo), np.searchsorted(t, now)
            out.append(self._shift(arr[a:b]))
        self._feed_keys(now)
        return out[0], out[1]

    def _feed_keys(self, now: int) -> None:
        while self.game is not None and self._key_i < len(self.downs) and int(self.downs["t_ns"][self._key_i]) <= now:
            d = self.downs[self._key_i]
            self._key_i += 1
            truth = keys.CLASSES[int(d["label"])]
            t = int(d["t_ns"]) - self.offset + self.start_ns
            with self.game.lock:
                self.game.pending.append({"t_ns": t, "truth": truth})
            self.game.publish("typed", {"key": truth})

    def start_recording(self):
        pass

    def stop_recording(self):
        return {"accel": np.zeros(0, imu.RECORD_DTYPE), "gyro": np.zeros(0, imu.RECORD_DTYPE)}

    def alive(self) -> bool:
        return self._now_rec_ns() < int(self.sess.imu["t_ns"][-1])

    def close(self) -> None:
        pass


def filtered(acc: np.ndarray, gyr: np.ndarray, gyro: bool):
    """Uniform 800 Hz grid, high-passed accel (+ gyro): (t seconds from acc[0], hp, rate)."""
    t, g, rate = ks.resample_uniform(acc, features.RATE)
    hp = ks.highpass(g, rate)
    if gyro and len(gyr) > 1:
        sess = dataset.Session(Path("."), acc, np.zeros(0, keys.EVENT_DTYPE), {}, gyr)
        hp = np.concatenate([hp, features.gyro_hp(sess, t, rate)], axis=1)
    return t, hp, rate


class Game:
    """Everything the page sees goes through publish(); everything it does comes in via handle()."""

    def __init__(self, sensor, sensor_only: bool, retrain: bool, model_path: Path = MODEL_PATH,
                 hid_timing: bool = False, hid_source=None):
        self.sensor, self.sensor_only = sensor, sensor_only
        # --hid-timing: onsets from kt-hidtime (HIDIdleTime, permission-free) instead of the
        # browser's key-down times. Keys from the page are used only to score, as in sensor-only.
        self.hid_timing, self.hid = hid_timing, hid_source
        self.lock = threading.RLock()
        self.clients: list[queue.Queue] = []
        self.model = None if retrain or not model_path.exists() else models.load("cnn", model_path)
        self.gyro = self.model is None or self.model.scale.shape[0] == 6
        self.phase = "play" if self.model is not None else "calibrate"
        self.cal_events: list[tuple[int, str, str]] = []
        self.cal_prompts = self._prompts()
        self.pending: list[dict] = []  # play-mode keys waiting for their window
        self.line: list[dict] = []  # classified keys of the current line
        self.score = {"keys": 0, "hits": 0, "top3": 0}
        self.detected_ns: list[int] = []
        self.last_wave_ns = 0
        self.t0_ns = clock_ns()
        self.train_info: dict = {}
        self.lags: list[float] = []
        self.debug = False
        self.skip_training = None  # test mode: a ready model that "training" just loads

    # ---- page I/O -------------------------------------------------------------------------
    def publish(self, kind: str, data: dict) -> None:
        msg = f"event: {kind}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()
        for q in list(self.clients):
            q.put(msg)

    def state(self) -> dict:
        with self.lock:
            return {"phase": self.phase, "sensorOnly": self.sensor_only, "hidTiming": self.hid_timing,
                    "replay": isinstance(self.sensor, ReplaySensor), "gyro": self.gyro,
                    "calMinS": CAL_MIN_S, "calGoalS": CAL_GOAL_S, "calSeconds": round(self._cal_seconds(), 1),
                    "calCount": self._cal_count(),
                    "prompts": self.cal_prompts, "score": self.score, "train": self.train_info,
                    "sessions": len(self._sessions())}

    def handle(self, path: str, body: dict) -> dict:
        if path == "/api/key":
            return self.key(body)
        if path == "/api/sync":
            return {"t": clock_ns()}
        if path == "/api/calibrate/finish":
            return self.finish_calibration()
        if path == "/api/calibrate/restart":
            with self.lock:
                self.phase, self.cal_events = "calibrate", []
                self.cal_prompts = self._prompts()
                self.sensor.stop_recording()
            self.publish("state", self.state())
            return {"ok": True}
        if path == "/api/play/reset":
            with self.lock:
                self.line, self.pending, self.score = [], [], {"keys": 0, "hits": 0, "top3": 0}
            self.publish("state", self.state())
            return {"ok": True}
        return {"error": "unknown endpoint"}

    # ---- calibration ----------------------------------------------------------------------
    def _prompts(self) -> list[str]:
        text = corpus.load("v1")  # real sentences: they read well on screen
        lines = corpus.prompts(text, CAL_WIDTH)
        start = len(self._sessions()) * 40 % len(lines)  # new sentences each round
        return (lines[start:] + lines[:start]) * 3  # enough for a long session (the page wraps)

    def _sessions(self) -> list[Path]:
        return dataset.find_sessions(dataset.DATA_ROOT, typist=TYPIST)

    def _cal_seconds(self) -> float:
        """Active typing time: gaps between keys, each capped at CAL_IDLE_S (breaks do not count)."""
        t = np.array([e[0] for e in self.cal_events], dtype=np.int64)
        return float(np.minimum(np.diff(t) / 1e9, CAL_IDLE_S).sum()) if len(t) > 1 else 0.0

    def _cal_count(self) -> int:
        return sum(1 for _, code, _ in self.cal_events if code in CODE_TO_KEYCODE)

    def key(self, body: dict) -> dict:
        t = clock_ns()
        bt = body.get("t")  # the browser's event time, already on our clock (page synced with /api/sync)
        if isinstance(bt, (int, float)) and -5_000_000 <= t - int(bt) < 500_000_000:
            self.lags.append((t - int(bt)) / 1e6)
            if self.debug and len(self.lags) % 50 == 0:
                lag = np.array(self.lags[-50:])
                print(f"key arrival delay, last 50 keys: median {np.median(lag):.1f} ms, "
                      f"90th percentile {np.percentile(lag, 90):.1f} ms (now corrected)", flush=True)
            t = int(bt)
        code, char = str(body.get("code", "")), str(body.get("key", ""))
        with self.lock:
            if self.phase == "calibrate":
                if not self.cal_events:
                    self.sensor.start_recording()
                self.cal_events.append((t, code, char))
                return {"ok": True, "count": self._cal_count(), "seconds": round(self._cal_seconds(), 1)}
            if self.phase == "play" and code in CODE_TO_KEYCODE:
                truth = CHAR_OF_KEY.get(char, char.lower())
                self.pending.append({"t_ns": t, "truth": truth})
            return {"ok": True}

    def finish_calibration(self) -> dict:
        with self.lock:
            if self.phase != "calibrate" or self._cal_count() < CAL_MIN or self._cal_seconds() < CAL_MIN_S:
                return {"error": f"type for at least {CAL_MIN_S / 60:.0f} minutes first"}
            events, self.cal_events = self.cal_events, []
            self.phase = "training"
        rec = self.sensor.stop_recording()
        self.publish("state", self.state())
        if self.skip_training is not None:  # test mode: nothing is saved or trained
            threading.Thread(target=self._fake_train, daemon=True).start()
            return {"ok": True}
        threading.Thread(target=self._save_and_train, args=(rec, events), daemon=True).start()
        return {"ok": True}

    def _save_and_train(self, rec: dict, events: list) -> None:
        try:
            rows = [[str(t), "down", str(CODE_TO_KEYCODE[c]), k if len(k) == 1 else ""]
                    for t, c, k in events if c in CODE_TO_KEYCODE]
            layout = keys.detect_layout(rows)
            ev = keys.parse_rows(rows, layout)
            meta = {"typist": TYPIST, "surface": "play", "shield": "none", "source": "keytremor play",
                    "layout": layout, "sensors": ["accel", "gyro"], "dataset_version": dataset.VERSION,
                    "synthetic": False, "os": f"macOS {platform.mac_ver()[0]}", "machine": record.machine(),
                    "started": datetime.now().astimezone().isoformat(timespec="seconds")}
            d = dataset.session_dir(TYPIST, "play-" + dataset.new_session_id(), root=dataset.DATA_ROOT)
            dataset.write_session(d, rec["accel"], ev, meta, rec["gyro"] if len(rec["gyro"]) > 1 else None)
            self.train()
        except Exception as e:  # shown on the page instead of killing the server thread
            with self.lock:
                self.phase = "calibrate"
                self.train_info = {"error": f"{type(e).__name__}: {e}"}
            self.publish("state", self.state())

    def _fake_train(self) -> None:
        self.train_info = {"keystrokes": self._cal_count() or 0, "sessions": 0, "started": time.time()}
        self.publish("state", self.state())
        time.sleep(2.0)
        with self.lock:
            self.model, self.gyro, self.phase = self.skip_training, True, "play"
            self.line, self.pending, self.score = [], [], {"keys": 0, "hits": 0, "top3": 0}
        self.publish("state", self.state())

    def train(self) -> None:
        sessions = [dataset.load_session(p) for p in self._sessions()]
        gyro = all(s.gyro is not None and len(s.gyro) > 1 for s in sessions)
        spec = SPEC if gyro else SPEC_ACCEL
        w = features.load(sessions, spec=spec)
        if len(w) < CAL_MIN // 2:
            raise RuntimeError(f"only {len(w)} keystrokes lined up with the sensor recording; type a bit more")
        self.train_info = {"keystrokes": int(len(w)), "sessions": len(sessions), "started": time.time()}
        self.publish("state", self.state())
        model = models.make("cnn", **MODEL_KW).fit(w.x, w.y)
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(MODEL_PATH)
        with self.lock:
            self.model, self.gyro, self.phase = model, gyro, "play"
            self.train_info["seconds"] = round(time.time() - self.train_info["started"], 1)
            self.line, self.pending, self.score = [], [], {"keys": 0, "hits": 0, "top3": 0}
        self.publish("state", self.state())

    # ---- game loop ------------------------------------------------------------------------
    def tick(self) -> None:
        acc, gyr = self.sensor.snapshot()
        if len(acc) < 400:
            return
        need_gyro = self.phase == "play" and self.gyro
        t, hp, rate = filtered(acc, gyr, need_gyro)
        t0 = int(acc["t_ns"][0])
        self._send_wave(t, hp, t0)
        if self.phase == "play" and self.model is not None:
            self._classify(t, hp, rate, t0)

    def _send_wave(self, t: np.ndarray, hp: np.ndarray, t0: int) -> None:
        abs_ns = t0 + (t * 1e9).astype(np.int64)
        new = abs_ns > max(self.last_wave_ns, abs_ns[0] + int(0.3 * 1e9))  # skip filter edge
        new &= abs_ns < abs_ns[-1] - int(0.05 * 1e9)
        idx = np.flatnonzero(new)
        n = len(idx) // WAVE_DECIMATE * WAVE_DECIMATE
        if n == 0:
            return
        idx = idx[:n]
        z = hp[idx, :3]
        mag = np.sign(z[:, 2]) * np.linalg.norm(z, axis=1)  # signed so the trace swings both ways
        blocks = mag.reshape(-1, WAVE_DECIMATE)
        pick = blocks[np.arange(len(blocks)), np.abs(blocks).argmax(axis=1)]
        self.last_wave_ns = int(abs_ns[idx[-1]])
        self.publish("wave", {"t": round((abs_ns[idx[0]] - self.t0_ns) / 1e9, 4),
                              "dt": WAVE_DECIMATE / features.RATE,
                              "v": [round(float(v) * 1000, 2) for v in pick]})  # milli-g

    def _centres(self, t, hp, rate, t0) -> list[tuple[float, dict | None]]:
        """(window centre in s, key info or None) for every keystroke ready to classify."""
        ready_s = t[-1] - (features.POST_MS / 1000 + SETTLE_S)
        out = []
        with self.lock:
            if not self.sensor_only and not self.hid_timing:
                ready, keep = [], []
                for k in self.pending:
                    s = (k["t_ns"] - t0) / 1e9
                    if s < 0.35:  # its window is already gone from the buffer
                        continue
                    if s <= ready_s:
                        ready.append((s, k))
                    else:
                        keep.append(k)
                self.pending = keep
                return [(float(features.onsets(hp, t, rate, np.array([s]))[0]), k) for s, k in ready]
            # onset-driven: --hid-timing uses kt-hidtime key-downs; else the vibration detector.
            # Browser keys (self.pending) are used only to score, never to place windows.
            if self.hid_timing and self.hid is not None:
                on = (self.hid.onsets_ns().astype(np.int64) - t0) / 1e9
                on = on[on >= 0]
            else:
                on = t[ks.detect_onsets(hp[:, :3], rate, k=6.0, refractory_ms=80.0)]
            for o in on:
                o_ns = t0 + int(o * 1e9)
                if o < 0.35 or o > ready_s or (self.detected_ns and o_ns - self.detected_ns[-1] < 8e7):
                    continue
                self.detected_ns.append(o_ns)
                match = None
                for k in self.pending:
                    dt = (k["t_ns"] - o_ns) / 1e9
                    if MATCH_S[0] <= -dt <= MATCH_S[1] or MATCH_S[0] <= dt <= MATCH_S[1]:
                        match = k
                        break
                if match:
                    self.pending.remove(match)
                out.append((float(o), match))
            cut = t0 + int((ready_s - 1.0) * 1e9)
            self.pending = [k for k in self.pending if k["t_ns"] > cut]  # never sensed: dropped
            return out

    def _classify(self, t, hp, rate, t0) -> None:
        items = self._centres(t, hp, rate, t0)
        if not items:
            return
        x, keep = ks.windows(hp, rate, np.array([c for c, _ in items]), features.PRE_MS, features.POST_MS,
                             t_s=t)
        p = self.model.predict_proba(x.astype(np.float32)) if len(x) else np.zeros((0, len(keys.CLASSES)))
        kept = [it for it, ok in zip(items, keep) if ok]
        for (centre, k), pr in zip(kept, p):
            order = np.argsort(pr)[::-1]
            guess = keys.CLASSES[order[0]]
            truth = k["truth"] if k else None
            hit = truth is not None and guess == truth
            in3 = truth is not None and truth in [keys.CLASSES[i] for i in order[:3]]
            with self.lock:
                if truth is not None and truth in keys.CLASS_INDEX:
                    self.score["keys"] += 1
                    self.score["hits"] += hit
                    self.score["top3"] += in3
                self.line.append({"p": pr})
                lm_line = self._lm_line(guess)
            self.publish("key", {
                "t": round((t0 + int(centre * 1e9) - self.t0_ns) / 1e9, 4), "guess": guess,
                "conf": round(float(pr[order[0]]), 3), "truth": truth, "hit": bool(hit),
                "top": [[keys.CLASSES[i], round(float(pr[i]), 3)] for i in order[:5]],
                "score": self.score, "lm": lm_line})

    def _lm_line(self, guess: str) -> str | None:
        """Language-model reading of the current line, refreshed at each word break."""
        if guess == keys.ENTER:  # new line: the page keeps showing the finished one until the next word
            line, self.line = self.line[:-1], []
            return self._decode(line)
        if guess not in (" ", ".", ",") or len(self.line) < 2:
            return None
        return self._decode(self.line)

    @staticmethod
    def _decode(line: list[dict]) -> str | None:
        if len(line) < 2:
            return None
        try:
            return "".join(c for c, _ in lm.decode_conf(np.array([k["p"] for k in line]))).strip() or None
        except Exception:
            return None


LOCAL_HOSTS = {"127.0.0.1", "localhost"}
MAX_BODY = 64 * 1024


def make_handler(game: Game):
    class Handler(BaseHTTPRequestHandler):
        def _local(self) -> bool:
            # DNS rebinding: a remote page can resolve its own name to 127.0.0.1, so the
            # Host header, not the socket, is what proves the request targets us
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in LOCAL_HOSTS:
                self._send(403, b"forbidden", "text/plain")
                return False
            return True

        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._local():
                return
            path = self.path.split("?")[0]
            if path == "/api/stream":
                return self._stream()
            if path == "/api/state":
                return self._send(200, json.dumps(game.state()).encode(), "application/json")
            f = (STATIC / (path.lstrip("/") or "index.html")).resolve()
            if not f.is_file() or STATIC not in f.parents:
                return self._send(404, b"not found", "text/plain")
            self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")

        def do_POST(self):
            if not self._local():
                return
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self._send(403, b"forbidden", "text/plain")  # only our own page may post
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if not 0 <= n <= MAX_BODY:
                return self._send(413, b"too large", "text/plain")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                body = {}
            self._send(200, json.dumps(game.handle(self.path, body)).encode(), "application/json")

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            q: queue.Queue = queue.Queue()
            game.clients.append(q)
            try:
                self.wfile.write(f"event: state\ndata: {json.dumps(game.state())}\n\n".encode())
                self.wfile.flush()
                while True:
                    try:
                        msg = q.get(timeout=10)
                    except queue.Empty:
                        msg = b": ping\n\n"
                    self.wfile.write(msg)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                game.clients.remove(q)

    return Handler


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.add_argument("--sensor-only", action="store_true",
                   help="find keystrokes from the vibrations too (harder; the browser is used only to score)")
    p.add_argument("--hid-timing", action="store_true",
                   help="take key-down timing from kt-hidtime (HIDIdleTime, no permission prompt) "
                        "instead of the browser; the browser is used only to score")
    p.add_argument("--retrain", action="store_true", help="calibrate again even if a model exists")
    p.add_argument("--sudo", action="store_true", help="run kt-imu through sudo")
    p.add_argument("--model-path", type=Path, default=MODEL_PATH, help="model to play with")
    p.add_argument("--debug", action="store_true", help="print timing diagnostics")
    p.add_argument("--skip-training", type=Path, metavar="MODEL", help=argparse.SUPPRESS)  # test the flow
    p.add_argument("--replay", type=Path, metavar="SESSION_DIR",
                   help="play a recorded session back instead of reading the sensor (needs --model-path "
                        "trained WITHOUT that session)")


def main(args) -> int:
    if args.replay:
        sensor = ReplaySensor(args.replay)
        game = Game(sensor, args.sensor_only, False, args.model_path)
        if game.model is None:
            print(f"--replay needs a trained model at {args.model_path}", file=sys.stderr)
            return 1
        sensor.game = game
        return serve(game, sensor, args)
    if not imu.HELPER.exists():
        print("missing bin/kt-imu: run `make helpers` first", file=sys.stderr)
        return 1
    if args.sudo and subprocess.run(["sudo", "-v"]).returncode != 0:
        return 1
    sensor = Sensor(sudo=args.sudo)
    time.sleep(0.6)
    acc, _ = sensor.snapshot()
    if not sensor.alive() or len(acc) < 50:
        sensor.close()
        print("the motion sensor gave no data. This needs an Apple Silicon MacBook (tested on M5;"
              " if yours is not detected, try --sudo and run bin/kt-imu --probe).", file=sys.stderr)
        return 1
    hid = None
    if getattr(args, "hid_timing", False):
        if not hidtime.HELPER.exists():
            sensor.close()
            print("missing bin/kt-hidtime: run `make helpers` first", file=sys.stderr)
            return 1
        hid = HidReader()
    if args.skip_training:
        global CAL_MIN, CAL_MIN_S
        CAL_MIN, CAL_MIN_S = 30, 0.0
        game = Game(sensor, args.sensor_only, True, hid_timing=bool(hid), hid_source=hid)
        game.skip_training = models.load("cnn", args.skip_training)
        return serve(game, sensor, args)
    return serve(Game(sensor, args.sensor_only, args.retrain, args.model_path,
                      hid_timing=bool(hid), hid_source=hid), sensor, args)


def serve(game: Game, sensor, args) -> int:
    game.debug = getattr(args, "debug", False)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(game))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"keytremor play: {url}  (Ctrl-C to quit)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while True:
            t = time.monotonic()
            try:
                game.tick()
            except Exception as e:  # keep the game running; report once per error type
                print(f"tick: {type(e).__name__}: {e}", file=sys.stderr)
            time.sleep(max(0.0, TICK_S - (time.monotonic() - t)))
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        sensor.close()
        if getattr(game, "hid", None) is not None:
            game.hid.close()
    return 0
