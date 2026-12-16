"""Keystroke windows for training and eval: one high-passed window per key-down.

Every session is resampled to RATE so all windows share one length, whatever the session's
measured IMU rate. Each window carries its label, time, session, typist, surface and edit status
(keytremor/edits.py), so eval can split metrics by any of them.

A Spec picks how windows are cut (the default is the original 20 + 110 ms accel-only window
centred on the key-down; model candidates vary it):
- pre_ms / post_ms: window length around the centre;
- align: "key" centres on the HID key-down; "onset" centres on the IMU onset nearest it (first
  sample in [-30, +15] ms whose 3 ms RMS reaches half that range's peak; the chassis tends to
  move a few ms before the key-down is reported);
- gyro: append the 3 high-passed gyro axes (deg/s) when the session has gyro.bin → 6 channels;
- norm: "session" divides each channel by that session's own high-passed std (unsupervised, so
  an attacker can do the same on a victim's recording);
- context: stack [previous, current, next] key-down windows of the same session on the channel
  axis (zeros when there is no neighbour within CONTEXT_GAP_S), for the sequence-context model.

Cache: load(..., cache=True) keeps each spec's windows as .npy files under cache_dir()
(KT_CACHE, default data/cache: windows are derived from private typing, so they stay gitignored).
The key hashes the spec, the session contents (IMU, gyro, keys, meta, edit files) and the source
of the modules that cut windows, so any change of data or code misses the cache.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from keytremor import dataset, edits, imu, keys
from keytremor import signal as ks

RATE = 800.0
PRE_MS, POST_MS = 20.0, 110.0
MIN_KEYS = 50  # sessions with fewer key-downs (rest, sweep, isolated) are not typing sessions
ONSET_SEARCH_MS = (-30.0, 15.0)
ONSET_RMS_MS = 3.0
CONTEXT_GAP_S = 1.0


@dataclass(frozen=True)
class Spec:
    pre_ms: float = PRE_MS
    post_ms: float = POST_MS
    align: str = "key"  # key | onset
    gyro: bool = False
    norm: str = "none"  # none | session
    context: bool = False


DEFAULT = Spec()


@dataclass
class Windows:
    x: np.ndarray  # (n, L, C) high-passed signal
    y: np.ndarray  # (n,) class index
    t_ns: np.ndarray  # (n,) key-down time (session clock)
    session: np.ndarray  # (n,) session id
    typist: np.ndarray
    surface: np.ndarray
    status: np.ndarray  # edit status per key-down

    def __len__(self) -> int:
        return len(self.y)

    def take(self, idx) -> "Windows":
        return Windows(*(a[idx] for a in (self.x, self.y, self.t_ns, self.session, self.typist,
                                          self.surface, self.status)))


def window_len(spec: Spec = DEFAULT) -> int:
    return int(spec.pre_ms * RATE / 1000) + int(spec.post_ms * RATE / 1000)


def gyro_hp(sess: dataset.Session, t: np.ndarray, rate: float) -> np.ndarray:
    """Gyro (deg/s) interpolated on the accel grid t (s from the first accel sample), high-passed."""
    gt = (sess.gyro["t_ns"].astype(np.int64) - int(sess.imu["t_ns"][0])) / 1e9
    g = imu.to_g(sess.gyro)
    return ks.highpass(np.stack([np.interp(t, gt, g[:, i]) for i in range(3)], axis=1), rate)


def onsets(hp: np.ndarray, t: np.ndarray, rate: float, centers_s: np.ndarray) -> np.ndarray:
    """Centre times moved to the IMU onset nearest each key-down (see module doc)."""
    rms = ks.moving_rms(ks.magnitude(hp[:, :3]), max(1, int(ONSET_RMS_MS * rate / 1000)))
    lo, hi = (int(ms * rate / 1000) for ms in ONSET_SEARCH_MS)
    out = centers_s.astype(float).copy()
    for k, i in enumerate(np.searchsorted(t, centers_s)):
        a, b = max(0, i + lo), min(len(rms), i + hi + 1)
        if b - a < 2 or rms[a:b].max() <= 0:
            continue
        seg = rms[a:b]
        j = a + int(np.argmax(seg >= 0.5 * seg.max()))
        out[k] = t[j]
    return out


def add_context(x: np.ndarray, t_ns: np.ndarray) -> np.ndarray:
    """(n, L, C) in time order → (n, L, 3C) = [prev, cur, next]; zero-filled at gaps and edges."""
    gap = np.diff(t_ns.astype(np.int64)) / 1e9 <= CONTEXT_GAP_S
    prev, nxt = np.zeros_like(x), np.zeros_like(x)
    prev[1:][gap] = x[:-1][gap]
    nxt[:-1][gap] = x[1:][gap]
    return np.concatenate([prev, x, nxt], axis=2)


def from_session(sess: dataset.Session, transform=None, spec: Spec = DEFAULT) -> Windows:
    """transform(t_s, hp, rate, sess) -> hp: an attacker's filter on the accel, before windowing."""
    t, g, rate = ks.resample_uniform(sess.imu, RATE)
    hp = ks.highpass(g, rate)
    if transform is not None:
        hp = transform(t, hp, rate, sess)
    if spec.gyro and sess.gyro is not None and len(sess.gyro) > 1:
        hp = np.concatenate([hp, gyro_hp(sess, t, rate)], axis=1)
    if spec.norm == "session":
        hp = hp / (hp.std(axis=0) + 1e-12)
    downs = keys.keydowns(sess.keys)
    downs = downs[np.argsort(downs["t_ns"], kind="stable")]
    t_s = (downs["t_ns"].astype(np.int64) - int(sess.imu["t_ns"][0])) / 1e9
    centers = onsets(hp, t, rate, t_s) if spec.align == "onset" else t_s
    x, keep = ks.windows(hp, rate, centers, spec.pre_ms, spec.post_ms, t_s=t)
    downs = downs[keep]
    if spec.context and len(x):
        x = add_context(x, downs["t_ns"])
    status_of = edits.status_by_time(sess.path)
    n = len(downs)
    meta = sess.meta
    return Windows(
        x=x.astype(np.float32), y=downs["label"].astype(int), t_ns=downs["t_ns"].astype(np.int64),
        session=np.full(n, sess.id, dtype=object), typist=np.full(n, meta.get("typist", "?"), dtype=object),
        surface=np.full(n, meta.get("surface", "?"), dtype=object),
        status=np.array([status_of.get(int(t), "other") for t in downs["t_ns"]], dtype=object))


def concat(parts: list[Windows], spec: Spec = DEFAULT) -> Windows:
    if not parts:
        return Windows(np.zeros((0, window_len(spec), 3), np.float32), *(np.zeros(0, dt) for dt in
                       (int, np.int64, object, object, object, object)))
    return Windows(*(np.concatenate([getattr(p, f) for p in parts]) for f in
                     ("x", "y", "t_ns", "session", "typist", "surface", "status")))


def is_typing(sess: dataset.Session, shield: str = "none") -> bool:
    """A typing session recorded with the given shield mode (attack eval uses shield=none)."""
    return (sess.meta.get("shield", "none") == shield
            and len(keys.keydowns(sess.keys)) >= MIN_KEYS)


def has_gyro(sessions: list[dataset.Session]) -> bool:
    return bool(sessions) and all(s.gyro is not None and len(s.gyro) > 1 for s in sessions)


def load(sessions: list[dataset.Session], transform=None, spec: Spec = DEFAULT, cache: bool = False) -> Windows:
    """cache=True: reuse/store the windows under cache_dir() (ignored with a transform)."""
    if not cache or transform is not None:
        return concat([from_session(s, transform, spec) for s in sessions], spec)
    d = cache_dir() / "windows" / cache_key(sessions, spec)
    if (d / "y.npy").exists():
        return load_windows(d)
    w = concat([from_session(s, None, spec) for s in sessions], spec)
    save_windows(w, d)
    return w


# ---- disk cache ------------------------------------------------------------------------------

FIELDS = ("x", "y", "t_ns", "session", "typist", "surface", "status")
TEXT_FIELDS = ("session", "typist", "surface", "status")  # object arrays, stored as unicode
CODE = ("features.py", "signal.py", "edits.py", "keys.py", "dataset.py", "imu.py")


def cache_dir() -> Path:
    return Path(os.environ.get("KT_CACHE") or dataset.DATA_ROOT / "cache")


def cache_key(sessions: list[dataset.Session], spec: Spec) -> str:
    h = hashlib.sha1(json.dumps(asdict(spec), sort_keys=True).encode())
    here = Path(__file__).parent
    for name in CODE:
        h.update((here / name).read_bytes())
    for s in sessions:
        h.update(s.id.encode())
        for arr in (s.imu, s.keys, s.gyro):
            h.update(b"-" if arr is None else np.ascontiguousarray(arr).tobytes())
        h.update(json.dumps(s.meta, sort_keys=True, default=str).encode())
        for f in sorted(Path(s.path).glob("*")):
            if f.suffix in (".csv", ".jsonl") and f.name != "keys.csv":
                h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:20]


def save_windows(w: Windows, d: Path) -> None:
    """Atomic: written to a temp dir, then renamed (parallel writers just race to the same content)."""
    d = Path(d)
    if (d / "y.npy").exists():
        return
    tmp = d.with_name(f"{d.name}.tmp{os.getpid()}")
    tmp.mkdir(parents=True, exist_ok=True)
    for f in FIELDS:
        a = getattr(w, f)
        np.save(tmp / f"{f}.npy", a.astype(str) if f in TEXT_FIELDS else np.ascontiguousarray(a))
    try:
        os.replace(tmp, d)
    except OSError:  # another process won the race
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()


def load_windows(d: Path, mmap: bool = False) -> Windows:
    mode = "r" if mmap else None
    arrs = {f: np.load(Path(d) / f"{f}.npy", mmap_mode=mode if f == "x" else None) for f in FIELDS}
    for f in TEXT_FIELDS:
        arrs[f] = arrs[f].astype(object)
    return Windows(**arrs)


def common(ws: dict) -> dict:
    """Restrict several Windows of the same sessions (different specs) to the key-downs every one
    of them kept, in the same order, so one set of fold indices fits them all."""
    keysets = [set(zip(w.session, w.t_ns)) for w in ws.values()]
    shared = set.intersection(*keysets) if keysets else set()
    out = {}
    for name, w in ws.items():
        idx = np.array([i for i, k in enumerate(zip(w.session, w.t_ns)) if k in shared], dtype=int)
        out[name] = w.take(idx)
    return out
