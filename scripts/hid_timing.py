"""End-to-end accuracy with PERMISSION-FREE key-down timing (HIDIdleTime), and a timing simulation.

Same sessions/model/folds/seeds as scripts/sensor_only.py (the accel+gyro arm, leave one session
out). It swaps the onset source. For each held-out session it scores:

- oracle: windows at the keyboard's true key-downs (the 87.9% headline pipeline);
- hid:    windows at kt-hidtime's HIDIdleTime key-down onsets (hid.csv), if the session was
          recorded with one. Onset offset calibrated on the training sessions only (median
          hid-onset − tap key-down). This is the real, fully permission-free attack timing.
- sim:J:  SIMULATION — windows at the true key-downs perturbed with Gaussian jitter J ms (and
          optional miss/false rates). Clearly a simulation: it estimates how much timing error
          alone would move the headline, when no hid.csv exists yet. NOT a measurement.

    python scripts/hid_timing.py [--root data] [--typist owner] [--seeds 3] [--folds N]
                                 [--sim-jitter-ms 5 10 20] [--sim-miss 0.0] [--sim-false 0.0]

Writes results/hid_timing.json. With no session carrying hid.csv the "hid" arm is reported as
skipped (record one with `keytremor record` to populate it).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import sensor_only as so  # sibling script: reuse its fold scoring and summary
from keytremor import ablation as ab
from keytremor import dataset, endtoend as e2e, hid_eval, hidtime, models, phase0, train
from keytremor import eval as ev
from keytremor import select as sel
from keytremor import signal as ks
from keytremor.paths import REPO

OFFSET_WINDOW_S = 0.040


def fold_for_onsets(test, gs, w, pre, cand, seeds: int, onsets_s: np.ndarray,
                    offset_ms: float, cal: dict) -> dict:
    """sensor_only.run_fold, but window centres come from the supplied onsets (HID or simulated)."""
    sig, t0 = pre[test.id]["sig"], int(test.imu["t_ns"][0])
    centres = onsets_s - offset_ms / 1000
    x_det, keep = e2e.cut(sig, centres, cand.spec)
    te, tr = np.flatnonzero(w.session == test.id), np.flatnonzero(w.session != test.id)
    t_or = (w.t_ns[te] - t0) / 1e9
    x_or, _ = e2e.cut(sig, t_or, cand.spec)
    p_or, p_det = [], []
    for s in range(seeds):
        m = models.make(cand.model, **{**cand.kw, "seed": cand.kw.get("seed", 0) + s}).fit(w.x[tr], w.y[tr])
        p_or.append(m.predict_proba(w.x[te]))
        p_det.append(m.predict_proba(x_det))
    return {"te": te, "t_or": t_or, "p_or": np.mean(p_or, axis=0), "t_det": centres[keep],
            "p_det": np.mean(p_det, axis=0), "onsets": onsets_s, "truth": pre[test.id]["truth"],
            "cal": cal}


def calibrate_hid_offset(train_sessions, pre) -> dict:
    """Median (hid onset − tap key-down) over training sessions, within ±OFFSET_WINDOW_S."""
    offs = []
    for s in train_sessions:
        hid = pre[s.id].get("hid")
        if hid is None:
            continue
        offs.append(ks.match_events(hid, pre[s.id]["truth"], -OFFSET_WINDOW_S, OFFSET_WINDOW_S)[1])
    offs = np.concatenate(offs) if offs else np.zeros(0)
    return {"source": "hid", "offset_ms": float(np.median(offs) * 1000) if len(offs) else 0.0,
            "n_offset_matches": int(len(offs))}


def sim_onsets(true_s: np.ndarray, jitter_ms: float, miss: float, false: float, seed: int) -> np.ndarray:
    return hid_eval.perturb_onsets(true_s, jitter_ms=jitter_ms, miss_rate=miss, false_rate=false,
                                   rng=np.random.default_rng(seed))["onset_s"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=dataset.DATA_ROOT)
    p.add_argument("--typist", default=None)
    p.add_argument("--seeds", type=int, default=ab.SEEDS)
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--sim-jitter-ms", type=float, nargs="*", default=[5.0, 10.0, 20.0])
    p.add_argument("--sim-miss", type=float, default=0.0, help="simulated missed-keystroke rate")
    p.add_argument("--sim-false", type=float, default=0.0, help="simulated spurious-onset rate")
    p.add_argument("--no-sim", action="store_true", help="only the real hid / oracle arms")
    p.add_argument("--out", type=Path, default=REPO / "results" / "hid_timing.json")
    return p.parse_args()


def arm_metrics(sess, w, f, decode) -> dict:
    return so.session_metrics(sess, w, f, decode)


def main() -> int:
    args = parse_args()
    start, decode = time.monotonic(), ev.lm_decoder()
    gs = ab.gyro_sessions(train.typing_sessions(args.root, **({"typist": args.typist} if args.typist else {})))
    if not gs:
        print(f"no gyro typing sessions under {args.root}; record some with `keytremor record` first",
              flush=True)
        return 1
    cand = ab.arms()["accel+gyro"]
    w = sel.windows(gs, {"c": cand})[cand.spec]
    pre = {}
    for s in gs:
        sig = e2e.session_signal(s, cand.spec)
        t0 = int(s.imu["t_ns"][0])
        hid_ns = hidtime.session_onsets(s.path)
        pre[s.id] = {"sig": sig, "truth": phase0.keydown_times(s),
                     "hid": None if hid_ns is None else (hid_ns.astype(np.int64) - t0) / 1e9}
    have_hid = [s for s in gs if pre[s.id]["hid"] is not None]

    arms = ["oracle"]
    if have_hid:
        arms.append("hid")
    sims = [] if args.no_sim else [("sim:%g" % j, j) for j in args.sim_jitter_ms]
    per = {a: {} for a in arms + [name for name, _ in sims]}

    for test in gs[:args.folds]:
        tr_sessions = [s for s in gs if s.id != test.id]
        truth = pre[test.id]["truth"]
        # oracle + each source share the same trained ensemble per fold via fold_for_onsets.
        jobs = [("oracle", truth, 0.0, {"source": "oracle", "offset_ms": 0.0})]
        if "hid" in arms and pre[test.id]["hid"] is not None:
            cal = calibrate_hid_offset(tr_sessions, pre)
            jobs.append(("hid", pre[test.id]["hid"], cal["offset_ms"], cal))
        for name, j in sims:
            jobs.append((name, sim_onsets(truth, j, args.sim_miss, args.sim_false, seed=hash(test.id) % 2**32),
                         0.0, {"source": name, "jitter_ms": j, "miss": args.sim_miss, "false": args.sim_false}))
        for name, onsets_s, off, cal in jobs:
            f = fold_for_onsets(test, gs, w, pre, cand, args.seeds, np.asarray(onsets_s, float), off, cal)
            per[name][test.id] = arm_metrics(test, w, f, decode)
        done = {a: so.summarize({test.id: per[a][test.id]}) for a in per if test.id in per[a]}
        msg = ", ".join(f"{a} {done[a][('sensor' if a != 'oracle' else 'oracle')]['char_accuracy_lm']:.3f}"
                        for a in done)
        print(f"{test.id}: {msg}  ({time.monotonic() - start:.0f}s)", flush=True)

    res = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": ab.MODEL,
           "arm": "accel+gyro", "seeds": args.seeds, "sessions": [s.id for s in gs],
           "match_tolerance_ms": so.MATCH_S * 1000, "hid_sessions": [s.id for s in have_hid],
           "simulation_note": "sim:* arms are SIMULATIONS: true key-downs perturbed with Gaussian "
                              "jitter (and --sim-miss/--sim-false), not a measurement.",
           "arms": {}}
    for a in per:
        if not per[a]:
            continue
        res["arms"][a] = {**so.summarize(per[a]), "per_session": per[a],
                          "is_simulation": a.startswith("sim:")}
    if not have_hid:
        res["hid_skipped"] = ("no session has hid.csv; record one with `keytremor record` "
                              "(writes hid.csv) to measure the real permission-free timing arm")
    res["runtime_s"] = time.monotonic() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=lambda o: o.item()) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
