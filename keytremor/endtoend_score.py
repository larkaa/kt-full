"""Scoring for the sensor-only attack (keytremor/endtoend.py): text per prose prompt.

With detected keystrokes there are no true Enter keys to cut lines at, so each prose prompt's
time span (prompt shown → next prompt shown; the last one ends when it was submitted) is decoded
as one keystroke stream. The prompt times only group the decoded text for scoring against the
same lines eval.word_accuracy scores; they never choose, drop or order keystrokes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from keytremor import dataset, edits
from keytremor import eval as ev


def prose_spans(sess) -> list[tuple[float, float, str]]:
    """[(start_s, end_s, final typed text)] for every prose prompt (corpora in eval.FLAT skipped)."""
    d = Path(sess.path)
    meta = json.loads((d / dataset.META_FILE).read_text()) if (d / dataset.META_FILE).exists() else {}
    rows = edits.read_prompts(d / edits.PROMPTS_FILE)
    t0 = int(sess.imu["t_ns"][0])
    out = []
    for i, r in enumerate(rows):
        if r.get("corpus", meta.get("corpus")) in ev.FLAT or not isinstance(r.get("typed"), str):
            continue
        end = rows[i + 1]["t_shown_ns"] if i + 1 < len(rows) else r["t_done_ns"]
        out.append(((r["t_shown_ns"] - t0) / 1e9, (end - t0) / 1e9, r["typed"].lower()))
    return out


def match(pred_s: np.ndarray, true_s: np.ndarray, tol_s: float) -> np.ndarray:
    """Greedy one-to-one (pred index, true index) pairs within ±tol_s, nearest first."""
    used, pairs = np.zeros(len(pred_s), bool), []
    for j, t in enumerate(true_s):
        cand = np.flatnonzero(~used & (np.abs(pred_s - t) <= tol_s))
        if len(cand):
            i = cand[np.argmin(np.abs(pred_s[cand] - t))]
            used[i] = True
            pairs.append((i, j))
    return np.array(pairs, int).reshape(-1, 2)


def decode_spans(times_s: np.ndarray, proba: np.ndarray, spans, decode) -> list[tuple]:
    """(truth, LM text, raw top-1 text, keystrokes used) per span, keystrokes in time order."""
    order = np.argsort(times_s, kind="stable")
    times_s, proba = times_s[order], proba[order]
    out = []
    for a, b, truth in spans:
        p = proba[(times_s >= a) & (times_s < b)]
        lm_text = decode(p) if len(p) and decode else ""
        out.append((truth, lm_text, ev.apply_keys(p.argmax(axis=1)) if len(p) else "", len(p)))
    return out


def text_counts(rows: list[tuple]) -> dict:
    """Summable counts; rates are derived after pooling (char accuracy = 1 − edits / chars)."""
    c = {"lines": len(rows), "words": 0, "word_hits_lm": 0, "chars": 0, "edits_lm": 0, "edits_raw": 0,
         "keystrokes_used": 0}
    for truth, lm_text, raw_text, n in rows:
        hits, words = ev.word_hits(truth, lm_text)
        e_lm, chars = ev.char_errors(truth, lm_text)
        c["words"] += words
        c["word_hits_lm"] += hits
        c["chars"] += chars
        c["edits_lm"] += e_lm
        c["edits_raw"] += ev.char_errors(truth, raw_text)[0]
        c["keystrokes_used"] += n
    return c
