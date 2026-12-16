"""Signal helpers shared by Phase 0, training and defense eval: filters, PSD, windows, onsets.

Arrays are (N, 3) in g with a matching (N,) time vector in seconds.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from keytremor import imu


def times_s(records: np.ndarray, t0_ns: int | None = None) -> np.ndarray:
    """Sample times in seconds relative to t0_ns (default: first sample)."""
    t = records["t_ns"].astype(np.int64)
    return (t - (int(t[0]) if t0_ns is None else int(t0_ns))) / 1e9


def highpass(g: np.ndarray, rate: float, fc: float = 20.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth high-pass along axis 0 (removes gravity and drift)."""
    if len(g) <= 3 * (order + 1) * 2:
        return g - g.mean(axis=0)
    sos = sps.butter(order, fc, btype="highpass", fs=rate, output="sos")
    return sps.sosfiltfilt(sos, g, axis=0)


def bandstop(g: np.ndarray, rate: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    sos = sps.butter(order, [lo, hi], btype="bandstop", fs=rate, output="sos")
    return sps.sosfiltfilt(sos, g, axis=0)


def magnitude(g: np.ndarray) -> np.ndarray:
    return np.linalg.norm(g, axis=1)


def moving_rms(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, int(n))
    return np.sqrt(np.convolve(x * x, np.ones(n) / n, mode="same"))


def psd(g: np.ndarray, rate: float, nperseg: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD summed over axes. Returns (freqs, power in g^2/Hz)."""
    nper = min(nperseg, len(g))
    f, p = sps.welch(g, fs=rate, nperseg=nper, axis=0, detrend="constant")
    return f, p.sum(axis=1) if p.ndim == 2 else p


def resample_uniform(records: np.ndarray, rate: float | None = None):
    """Linear-interpolate onto a uniform grid. Returns (t_s from first sample, g, rate)."""
    rate = rate or imu.sample_rate(records)
    t = times_s(records)
    grid = np.arange(0.0, t[-1], 1.0 / rate)
    g = imu.to_g(records)
    return grid, np.stack([np.interp(grid, t, g[:, i]) for i in range(3)], axis=1), rate


def detect_onsets(g: np.ndarray, rate: float, *, k: float = 6.0, win_ms: float = 10.0,
                  refractory_ms: float = 80.0, fc: float = 20.0) -> np.ndarray:
    """Sample indices where high-passed energy crosses median + k·MAD (energy detector)."""
    env = moving_rms(magnitude(highpass(g, rate, fc)), win_ms * rate / 1000)
    med = np.median(env)
    mad = np.median(np.abs(env - med)) * 1.4826 + 1e-12
    above = env > med + k * mad
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    out, last = [], -np.inf
    gap = refractory_ms * rate / 1000
    for i in starts:
        if i - last >= gap:
            out.append(i)
            last = i
    return np.array(out, dtype=int)


def match_events(detected_s: np.ndarray, truth_s: np.ndarray, lo_s=-0.03, hi_s=0.08):
    """Greedy one-to-one match of detections to truth within [truth+lo, truth+hi].

    Returns (true_positives, offsets_s of the matched detections)."""
    used = np.zeros(len(detected_s), bool)
    offsets = []
    for t in np.sort(truth_s):
        cand = np.flatnonzero(~used & (detected_s >= t + lo_s) & (detected_s <= t + hi_s))
        if len(cand):
            j = cand[np.argmin(np.abs(detected_s[cand] - t))]
            used[j] = True
            offsets.append(detected_s[j] - t)
    return len(offsets), np.array(offsets)


def prf(tp: int, n_detected: int, n_truth: int) -> dict:
    p = tp / n_detected if n_detected else 0.0
    r = tp / n_truth if n_truth else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "detected": n_detected,
            "truth": n_truth}


def windows(g: np.ndarray, rate: float, centers_s: np.ndarray, pre_ms=20.0, post_ms=110.0,
            t_s: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cut (n, L, 3) windows around event times. Returns (windows, mask of events kept)."""
    pre, post = int(pre_ms * rate / 1000), int(post_ms * rate / 1000)
    idx = np.searchsorted(t_s, centers_s) if t_s is not None else np.round(centers_s * rate).astype(int)
    keep = (idx - pre >= 0) & (idx + post <= len(g))
    cut = np.stack([g[i - pre:i + post] for i in idx[keep]]) if keep.any() else np.zeros((0, pre + post, 3))
    return cut, keep


def spectral_features(w: np.ndarray) -> np.ndarray:
    """Per-window features: log FFT magnitude per axis + signed axis peaks. (n, F)."""
    w = w - w.mean(axis=1, keepdims=True)
    spec = np.log1p(np.abs(np.fft.rfft(w * np.hanning(w.shape[1])[None, :, None], axis=1)) * 1e3)
    peaks = w[np.arange(len(w))[:, None], np.abs(w).argmax(axis=1), np.arange(3)[None, :]]
    return np.concatenate([spec.reshape(len(w), -1), peaks * 1e2], axis=1)
