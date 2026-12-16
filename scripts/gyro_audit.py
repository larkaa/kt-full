"""Gyro leakage audit: is the accel+gyro gain physical, or leakage?

    python scripts/gyro_audit.py [--typist me]

Same model, folds, seeds and keystrokes as `keytremor ablation --part gyro`, plus control arms:
- gyro only: channels 3:6 of the accel+gyro windows, accel zeroed.
- accel + gyro shifted: each session's gyro timestamps moved by SHIFT_S, so gyro no longer lines up
  with the keystrokes but keeps its own statistics. A physical signal loses its gain here;
  a leak through session-level or timing artefacts would not.
- accel + gyro shuffled: gyro channels permuted among the keystrokes of the same session.
Writes results/gyro_audit.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np

from keytremor import ablation as ab
from keytremor import eval as ev
from keytremor import features, jobs, train
from keytremor import select as sel
from keytremor.paths import REPO

SHIFT_S = 7.3
SEEDS = 3


def swap_x(w: features.Windows, x) -> features.Windows:
    return features.Windows(x.astype(np.float32), w.y, w.t_ns, w.session, w.typist, w.surface, w.status)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--typist", default="me")
    sessions = train.typing_sessions(typist=ap.parse_args().typist)
    gs = ab.gyro_sessions(sessions)
    a = ab.arms()
    cg = a["accel+gyro"]
    ws = sel.windows(gs, a)
    _, folds = train.session_folds(ws[features.DEFAULT])
    wg = ws[cg.spec]
    rng = np.random.default_rng(0)

    # shifted gyro: rebuild windows from sessions whose gyro clock is moved, then keep the same key-downs
    shifted = []
    for s in gs:
        g = s.gyro.copy()
        span = int(g["t_ns"][-1]) - int(g["t_ns"][0])
        sh = int(SHIFT_S * 1e9) % span
        t = g["t_ns"].astype(np.int64) - int(g["t_ns"][0])
        t = (t + sh) % span  # circular shift: same samples, misaligned in time
        order = np.argsort(t, kind="stable")
        g = g[order]
        g["t_ns"] = (np.sort(t) + int(s.gyro["t_ns"][0])).astype(g["t_ns"].dtype)
        shifted.append(replace(s, gyro=g))
    wsh = features.common({features.DEFAULT: features.load(shifted, spec=features.DEFAULT),
                           cg.spec: features.load(shifted, spec=cg.spec)})[cg.spec]
    assert np.array_equal(wsh.t_ns, wg.t_ns), "shifted windows must cover the same key-downs"

    x = wg.x.copy()
    shuf = x.copy()
    for sid in np.unique(wg.session):
        i = np.flatnonzero(wg.session == sid)
        shuf[i, :, 3:6] = x[rng.permutation(i), :, 3:6]
    gonly = x.copy()
    gonly[:, :, :3] = 0

    arms = {"accel": (a["accel"], ws[a["accel"].spec]), "accel+gyro": (cg, wg),
            "gyro only": (cg, swap_x(wg, gonly)),
            f"accel+gyro shifted {SHIFT_S}s": (cg, wsh),
            "accel+gyro shuffled within session": (cg, swap_x(wg, shuf))}
    paths = {s.id: s.path for s in gs}
    decode = ev.lm_decoder()
    out = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": ab.MODEL,
           "seeds": SEEDS, "scheme": "leave-one-session-out", "sessions": [s.id for s in gs], "arms": {}}
    for i, (name, (c, w)) in enumerate(arms.items(), 1):
        wsd = {features.DEFAULT: ws[features.DEFAULT], c.spec: w}
        tasks = ab.ensemble_tasks(c, folds, SEEDS)
        print(f"[{i}/{len(arms)}] {name}: {len(tasks)} fits", flush=True)
        with jobs.Runner(wsd) as r:
            p = sel.run_all(tasks, wsd, r)
        idx, proba = ab.gather(folds, p, SEEDS)
        rep = ab.slim(ev.report(w, idx, proba, paths, decode))
        out["arms"][name] = rep
        print("   ", rep["overall"], "char_acc_lm", rep["char_accuracy_lm"], flush=True)
    dst = REPO / "results" / "gyro_audit.json"
    dst.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("wrote", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
