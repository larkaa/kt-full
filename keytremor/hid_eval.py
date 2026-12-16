"""Evaluate HIDIdleTime onsets as a timing source: metrics vs the tap, and a timing simulation.

Two honest situations:
- REAL: a session recorded with `keytremor record` has both keys.csv (CGEventTap ground truth)
  and hid.csv (permission-free HIDIdleTime onsets). onset_metrics() scores the HID onsets
  against the tap's key-downs (precision / recall / timing error). scripts/hid_timing.py then
  runs the attack with HID onsets and reports end-to-end character accuracy.
- SIMULATION (no hid.csv yet): perturb the tap's true key-downs with a chosen timing jitter,
  miss rate and false-onset rate, to ESTIMATE how a HID-timing onset source would move the
  headline 87.9%. Always reported as a simulation, never as a measurement.

These are pure functions over time arrays so they unit-test without a Mac or any recording.
"""

from __future__ import annotations

import numpy as np

from keytremor import signal as ks


def perturb_onsets(true_s: np.ndarray, *, jitter_ms: float = 0.0, miss_rate: float = 0.0,
                   false_rate: float = 0.0, rng: np.random.Generator | None = None) -> dict:
    """Simulate a noisy onset source over true key-down times (seconds).

    - jitter_ms: Gaussian timing error (std) added to every surviving onset;
    - miss_rate: fraction of true key-downs the source fails to fire on (false negatives);
    - false_rate: extra spurious onsets, as a fraction of len(true_s), uniformly over the span.

    Returns {onset_s, kept (bool mask over true_s), n_false}.
    """
    rng = rng or np.random.default_rng(0)
    true_s = np.sort(np.asarray(true_s, dtype=float))
    kept = rng.random(len(true_s)) >= miss_rate
    survived = true_s[kept] + rng.normal(0.0, jitter_ms / 1000.0, kept.sum())
    n_false = int(round(false_rate * len(true_s)))
    if n_false and len(true_s) > 1:
        false = rng.uniform(true_s[0], true_s[-1], n_false)
    else:
        false = np.zeros(0)
        n_false = 0
    onset = np.sort(np.concatenate([survived, false]))
    return {"onset_s": onset, "kept": kept, "n_false": n_false}


def onset_metrics(onset_s: np.ndarray, true_s: np.ndarray, tol_s: float = 0.04) -> dict:
    """Precision / recall / F1 and timing-error percentiles of onsets vs true key-downs.

    A detection matches a key-down within ±tol_s (greedy, nearest first). Timing error is
    detected − true, in ms, over matched pairs.
    """
    onset_s = np.sort(np.asarray(onset_s, dtype=float))
    true_s = np.sort(np.asarray(true_s, dtype=float))
    tp, offs = ks.match_events(onset_s, true_s, -tol_s, tol_s)
    m = ks.prf(tp, len(onset_s), len(true_s))
    err = (offs * 1000) if len(offs) else np.zeros(0)
    m["timing_error_ms_p25_p50_p75"] = (np.percentile(err, [25, 50, 75]).tolist()
                                        if len(err) else [None, None, None])
    m["timing_error_ms_mean_abs"] = float(np.abs(err).mean()) if len(err) else None
    return m


def onset_label_accuracy(sig, spec, predict, true_s: np.ndarray, labels: np.ndarray,
                         onset_s: np.ndarray, tol_s: float = 0.04) -> dict:
    """Top-1 key accuracy when windows are cut at onset_s instead of the true key-downs.

    sig: endtoend.session_signal output; spec: its features.Spec; predict: a callable
    (windows (n,L,C)) -> array of label ints; true_s/labels: the session's true key-down times
    (s) and class labels; onset_s: the onset times to cut at. Each cut window is matched to the
    nearest true key-down within ±tol_s; top-1 is over matched windows. Isolates the effect of
    timing error on classification, independent of the detector. Pure given `predict`.
    """
    from keytremor import endtoend as e2e
    from keytremor import endtoend_score as sc

    onset_s = np.sort(np.asarray(onset_s, dtype=float))
    x, keep = e2e.cut(sig, onset_s, spec)
    kept = onset_s[keep]
    if len(kept) == 0:
        return {"matched": 0, "top1": None, "cut": 0}
    pred = np.asarray(predict(x))
    pairs = sc.match(kept, np.asarray(true_s, float), tol_s)
    if len(pairs) == 0:
        return {"matched": 0, "top1": None, "cut": int(len(kept))}
    hits = int((pred[pairs[:, 0]] == np.asarray(labels)[pairs[:, 1]]).sum())
    return {"matched": int(len(pairs)), "top1": hits / len(pairs), "cut": int(len(kept))}
