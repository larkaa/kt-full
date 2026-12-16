"""End-to-end, sensor-only accuracy: keystrokes found AND classified from the IMU alone.

    python scripts/sensor_only.py [--root data] [--typist owner] [--seeds 3] [--folds N]

Same sessions, model, folds and seeds as `keytremor ablation --part gyro`, accel+gyro arm (the
7 gyro sessions, leave one session out, MODEL ensemble of SEEDS seeds trained on the other
sessions' keyboard-labelled windows). On the held-out session:
- oracle: the headline pipeline, windows at the keyboard's true key-downs, scored both by
  eval.word_accuracy (lines cut at true Enters) and per prose prompt span (keytremor/endtoend_score.py);
- sensor: windows at the energy detector's onsets (keytremor/endtoend.py), detector setting and
  onset offset calibrated on the training sessions only, each prose prompt span LM-decoded as
  one stream: no keystroke count from the keyboard. Prompt display times (set by Enter)
  still group the text into lines, so line breaks are known.
Writes results/sensor_only.json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from keytremor import ablation as ab
from keytremor import dataset, endtoend as e2e, models, phase0, train
from keytremor import endtoend_score as sc
from keytremor.endtoend_summary import summarize
from keytremor import eval as ev
from keytremor import select as sel
from keytremor import signal as ks
from keytremor.paths import REPO

MATCH_S = 0.040  # a detection counts as a given keystroke within ±40 ms of its key-down


def run_fold(test, gs, w, pre: dict, cand, seeds: int) -> dict:
    """Fit the ensemble on the other sessions; classify the test session's oracle windows and
    its detected-onset windows with the very same nets."""
    cal = e2e.calibrate([(pre[s.id]["found"], pre[s.id]["truth"]) for s in gs if s.id != test.id])
    sig, t0 = pre[test.id]["sig"], int(test.imu["t_ns"][0])
    onsets = pre[test.id]["found"][(cal["k"], cal["refractory_ms"])]
    centres = onsets - cal["offset_ms"] / 1000
    x_det, keep = e2e.cut(sig, centres, cand.spec)
    te, tr = np.flatnonzero(w.session == test.id), np.flatnonzero(w.session != test.id)
    t_or = (w.t_ns[te] - t0) / 1e9
    x_or, _ = e2e.cut(sig, t_or, cand.spec)
    if x_or.shape != w.x[te].shape or not np.allclose(x_or, w.x[te], atol=1e-5):
        raise RuntimeError("endtoend.cut does not reproduce features.from_session windows")
    p_or, p_det = [], []
    for s in range(seeds):
        m = models.make(cand.model, **{**cand.kw, "seed": cand.kw.get("seed", 0) + s}).fit(w.x[tr], w.y[tr])
        p_or.append(m.predict_proba(w.x[te]))
        p_det.append(m.predict_proba(x_det))
    return {"te": te, "t_or": t_or, "p_or": np.mean(p_or, axis=0), "t_det": centres[keep],
            "p_det": np.mean(p_det, axis=0), "onsets": onsets, "truth": pre[test.id]["truth"], "cal": cal}


def session_metrics(sess, w, f: dict, decode) -> dict:
    spans = sc.prose_spans(sess)
    y = w.y[f["te"]]
    pairs = sc.match(f["t_det"], f["t_or"], MATCH_S)
    tp, offs = ks.match_events(f["onsets"], f["truth"])
    in_prose = lambda t: sum(int(((t >= a) & (t < b)).sum()) for a, b, _ in spans)
    return {"calibration": f["cal"],
            "oracle": sc.text_counts(sc.decode_spans(f["t_or"], f["p_or"], spans, decode)),
            "sensor": sc.text_counts(sc.decode_spans(f["t_det"], f["p_det"], spans, decode)),
            "detection": {"tp": tp, "detected": int(len(f["onsets"])), "truth": int(len(f["truth"])),
                          "tp_40ms_after_offset": int(len(pairs)),
                          "prose_true_keys": in_prose(f["t_or"]), "prose_detected": in_prose(f["t_det"])},
            "top1": {"oracle_n": int(len(y)), "oracle_hits": int((f["p_or"].argmax(1) == y).sum()),
                     "matched_n": int(len(pairs)),
                     "matched_hits": int((f["p_det"][pairs[:, 0]].argmax(1) == y[pairs[:, 1]]).sum()),
                     # same keystrokes, oracle windows: separates timing jitter from detection misses
                     "matched_oracle_hits": int((f["p_or"][pairs[:, 1]].argmax(1) == y[pairs[:, 1]]).sum())},
            "timing_error_ms_p25_p50_p75": (np.percentile(f["t_det"][pairs[:, 0]] - f["t_or"][pairs[:, 1]],
                                                          [25, 50, 75]) * 1000).tolist()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=dataset.DATA_ROOT)
    p.add_argument("--typist", default=None)
    p.add_argument("--seeds", type=int, default=ab.SEEDS)
    p.add_argument("--folds", type=int, default=None, help="only the first N folds (smoke test)")
    p.add_argument("--out", type=Path, default=REPO / "results" / "sensor_only.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    start, decode = time.monotonic(), ev.lm_decoder()
    gs = ab.gyro_sessions(train.typing_sessions(args.root, **({"typist": args.typist} if args.typist else {})))
    cand = ab.arms()["accel+gyro"]
    w = sel.windows(gs, {"c": cand})[cand.spec]
    pre = {s.id: {"sig": (sig := e2e.session_signal(s, cand.spec)), "found": e2e.detect_all(sig),
                  "truth": phase0.keydown_times(s)} for s in gs}
    per, folds = {}, {}
    for test in gs[:args.folds]:
        folds[test.id] = run_fold(test, gs, w, pre, cand, args.seeds)
        per[test.id] = session_metrics(test, w, folds[test.id], decode)
        one = summarize({test.id: per[test.id]})
        print(f"{test.id}: chars oracle {one['oracle']['char_accuracy_lm']:.3f} sensor "
              f"{one['sensor']['char_accuracy_lm']:.3f}, {time.monotonic() - start:.0f} s", flush=True)
    headline = ev.word_accuracy(w.take(np.concatenate([f["te"] for f in folds.values()])),
                                np.concatenate([f["p_or"] for f in folds.values()]), {s.id: s.path for s in gs}, decode)
    res = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": ab.MODEL, "arm": "accel+gyro",
           "seeds": args.seeds, "sessions": list(per), "match_tolerance_ms": MATCH_S * 1000,
           "oracle_eval_word_accuracy": {**headline, "char_accuracy_lm": 1 - headline["cer_lm"]},
           **summarize(per), "per_session": per, "runtime_s": time.monotonic() - start}
    args.out.write_text(json.dumps(res, indent=1, default=lambda o: o.item()) + "\n")
    print(f"wrote {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
