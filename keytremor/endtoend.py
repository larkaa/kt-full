"""Sensor-only keystroke windows: cut at onsets found by the IMU energy detector, not the keyboard.

The headline eval (eval.py, ablation.py) cuts every window at the keyboard's true key-down time
(oracle segmentation). Here the windows are cut at detected onsets instead, with the same
preprocessing as features.from_session, so a model trained on keyboard-labelled windows can
classify them. What needs ground truth (the detector setting and the onset → key-down offset)
is calibrated on training sessions only. scripts/sensor_only.py runs the evaluation.
"""

from __future__ import annotations

import numpy as np

from keytremor import features, phase0
from keytremor import signal as ks

OFFSET_WINDOW_S = 0.040


def session_signal(sess, spec: features.Spec = features.DEFAULT) -> tuple:
    """(t_s, raw g, high-passed signal, rate), built exactly as features.from_session does."""
    if spec.align != "key" or spec.context:
        raise ValueError("only key-aligned, context-free specs can be cut at arbitrary times")
    t, g, rate = ks.resample_uniform(sess.imu, features.RATE)
    hp = ks.highpass(g, rate)
    if spec.gyro and sess.gyro is not None and len(sess.gyro) > 1:
        hp = np.concatenate([hp, features.gyro_hp(sess, t, rate)], axis=1)
    if spec.norm == "session":
        hp = hp / (hp.std(axis=0) + 1e-12)
    return t, g, hp, rate


def cut(sig: tuple, centers_s: np.ndarray, spec: features.Spec = features.DEFAULT) -> tuple:
    """Windows around any centre times (s from the first accel sample) → (x, mask of kept centres)."""
    t, _, hp, rate = sig
    x, keep = ks.windows(hp, rate, np.asarray(centers_s, float), spec.pre_ms, spec.post_ms, t_s=t)
    return x.astype(np.float32), keep


def detect_all(sig: tuple) -> dict:
    """Detected onset times (s) at every (k, refractory) setting of phase0's grid. Label-free,
    so running it on a test session's whole recording uses no test truth."""
    t, g, _, rate = sig
    return {(k, ref): t[ks.detect_onsets(g, rate, k=k, refractory_ms=ref)]
            for k in phase0.DETECT_K for ref in phase0.DETECT_REFRACTORY_MS}


def calibrate(train: list[tuple[dict, np.ndarray]]) -> dict:
    """train: [(detect_all output, true key-down times)] of the TRAINING sessions only.
    Picks the setting with the best pooled F1 (phase0's criterion), then the median offset
    detected onset − key-down at that setting: training windows are centred on the key-down,
    so detected onsets are shifted back by it before cutting."""
    best = None
    for setting in train[0][0]:
        hits = [ks.match_events(found[setting], truth) for found, truth in train]
        score = ks.prf(sum(h[0] for h in hits), sum(len(f[setting]) for f, _ in train),
                       sum(len(tr) for _, tr in train))
        if best is None or score["f1"] > best[1]["f1"]:
            best = (setting, score)
    (k, ref), score = best
    # phase0's match window (-30, +80 ms) also pairs key-downs with a second bump ~50 ms later
    # (bottoming out / release): the offsets are bimodal and their median lands between the two
    # modes. The symmetric ±OFFSET_WINDOW_S window keeps only the onset mode.
    offsets = np.concatenate([ks.match_events(found[(k, ref)], truth, -OFFSET_WINDOW_S, OFFSET_WINDOW_S)[1]
                              for found, truth in train])
    return {"k": k, "refractory_ms": ref, "offset_ms": float(np.median(offsets) * 1000),
            "train_precision": score["precision"], "train_recall": score["recall"], "train_f1": score["f1"]}
