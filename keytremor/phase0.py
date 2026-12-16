"""Phase 0 feasibility analysis: IMU timing, noise floor, motor↔IMU
crosstalk vs keystroke energy, keystroke detection, quick kNN per-key and hand accuracy,
and typing errors/corrections (keytremor/edits.py): can the attack see the backspaces, and
how does it do on mistyped keys vs correct ones.

`keytremor phase0 sweep --out DIR/sweep.csv` plays the motor sweep (governed).
`keytremor phase0 analyze ...` writes results/phase0.json for scripts/report_phase0.py.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import signal as sps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from keytremor import dataset, edits, imu, keys, sweep
from keytremor import signal as ks
from keytremor.paths import REPO

NPERSEG = 64
GRID_BINS = 33
OVERLAP_DB = 6.0
EDGE_S = 0.02
FOLDS = 5
DETECT_K = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
DETECT_REFRACTORY_MS = (30.0, 50.0, 80.0)


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-20))


def timing(rec: np.ndarray) -> dict:
    dt = np.diff(rec["t_ns"].astype(np.int64)) / 1e6
    return {"rate_hz": imu.sample_rate(rec), "samples": len(rec),
            "dt_ms": {"median": float(np.median(dt)), "std": float(dt.std()),
                      "p99": float(np.percentile(dt, 99)), "max": float(dt.max())}}


def noise_floor(rec: np.ndarray) -> dict:
    _, g, rate = ks.resample_uniform(rec)
    hp = ks.highpass(g, rate)
    axes = "xyz"
    return {"std_g": {a: float(g[:, i].std()) for i, a in enumerate(axes)},
            "std_hp20_g": {a: float(hp[:, i].std()) for i, a in enumerate(axes)},
            "mean_g": {a: float(g[:, i].mean()) for i, a in enumerate(axes)}}


def psd_on(grid, g, rate):
    f, p = ks.psd(g, rate, NPERSEG)
    return np.interp(grid, f, p)


def keydown_times(sess, all_keys=False) -> np.ndarray:
    ev = sess.keys[sess.keys["down"]] if all_keys else keys.keydowns(sess.keys)
    return (ev["t_ns"].astype(np.int64) - int(sess.imu["t_ns"][0])) / 1e9


def key_windows(sess, pre_ms=20.0, post_ms=110.0, all_keys=False):
    t, g, rate = ks.resample_uniform(sess.imu)
    hp = ks.highpass(g, rate)
    w, keep = ks.windows(hp, rate, keydown_times(sess, all_keys), pre_ms, post_ms, t_s=t)
    return w, keep, rate


def keystroke_psd(grid, sess) -> np.ndarray:
    w, _, rate = key_windows(sess, 0.0, 120.0)
    return np.mean([psd_on(grid, x, rate) for x in w], axis=0)


def sweep_steps(grid, sess, rows, rest_psd) -> list[dict]:
    t, g, rate = ks.resample_uniform(sess.imu)
    hp = ks.highpass(g, rate)
    t0 = int(sess.imu["t_ns"][0])
    out = []
    for r in rows:
        a = (r["t_ns"] - t0) / 1e9 + EDGE_S
        b = a + r["d_ms"] / 1000 - 2 * EDGE_S
        sel = (t >= a) & (t < b)
        if not r["ok"] or sel.sum() < NPERSEG // 2:
            out.append({"f_hz": r["f_hz"], "ok": False})
            continue
        ex = db(psd_on(grid, hp[sel], rate)) - db(rest_psd)
        out.append({"f_hz": r["f_hz"], "ok": True, "excess_db": np.round(ex, 2).tolist(),
                    "max_excess_db": float(ex.max()), "peak_imu_hz": float(grid[ex.argmax()])})
    return out


def bands(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of True as (first, last) bin indices."""
    runs, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i - 1))
            start = None
    return runs


def overlap(grid, key_ex, steps, min_hz=20.0) -> list[dict]:
    """IMU bands (above the high-pass) where keystrokes and some motor step both exceed rest."""
    ok = [s for s in steps if s["ok"]]
    if not ok:
        return []
    motor = np.array([s["excess_db"] for s in ok])
    motor_max = motor.max(axis=0)
    out = []
    both = (key_ex >= OVERLAP_DB) & (motor_max >= OVERLAP_DB) & (grid >= min_hz)
    for i, j in bands(both):
        reach = [s["f_hz"] for s, row in zip(ok, motor) if row[i:j + 1].max() >= OVERLAP_DB]
        out.append({"lo_hz": float(grid[i]), "hi_hz": float(grid[j]), "motor_hz": reach,
                    "key_excess_db": float(key_ex[i:j + 1].mean()),
                    "motor_excess_db": float(motor_max[i:j + 1].mean())})
    return out


def spectrogram(sess, max_cols=200) -> dict:
    _, g, rate = ks.resample_uniform(sess.imu)
    f, t, s = sps.spectrogram(ks.magnitude(ks.highpass(g, rate)), fs=rate, nperseg=NPERSEG)
    step = max(1, len(t) // max_cols)
    return {"f_hz": f.round(1).tolist(), "t_s": t[::step].round(2).tolist(),
            "db": np.round(db(s[:, ::step]), 1).tolist()}


def crosstalk(rest, sweep_sess, rows, typing) -> dict:
    rate = imu.sample_rate(rest.imu)
    grid = np.linspace(0, rate / 2, GRID_BINS)
    _, g, r = ks.resample_uniform(rest.imu)
    rest_psd = psd_on(grid, ks.highpass(g, r), r)
    key_ex = db(keystroke_psd(grid, typing)) - db(rest_psd)
    steps = sweep_steps(grid, sweep_sess, rows, rest_psd)
    return {"freqs_hz": grid.round(2).tolist(), "rest_psd_db": np.round(db(rest_psd), 2).tolist(),
            "key_excess_db": np.round(key_ex, 2).tolist(), "steps": steps,
            "steps_ok": sum(s["ok"] for s in steps), "threshold_db": OVERLAP_DB,
            "overlap_bands": overlap(grid, key_ex, steps), "spectrogram": spectrogram(sweep_sess)}


def keystroke_energy(sess, rest) -> dict:
    """Peak 10 ms RMS of each key-down vs the rest-session median RMS (SNR in dB)."""
    w, _, rate = key_windows(sess, 0.0, 120.0, all_keys=True)
    _, g, r = ks.resample_uniform(rest.imu)
    floor = np.median(ks.moving_rms(ks.magnitude(ks.highpass(g, r)), 0.01 * r))
    peaks = np.array([ks.moving_rms(ks.magnitude(x), 0.01 * rate).max() for x in w])
    snr = db(peaks**2) - db(floor**2)
    return {"n": len(w), "snr_db_median": float(np.median(snr)) if len(w) else None,
            "snr_db_min": float(snr.min()) if len(w) else None, "floor_rms_g": float(floor)}


def detection_curve(t, g, rate, truth) -> list[dict]:
    """Detector at every (k, refractory) setting; label-free, so run once on the whole session."""
    out = []
    for k in DETECT_K:
        for ref in DETECT_REFRACTORY_MS:
            out.append({"k": k, "refractory_ms": ref,
                        "found": t[ks.detect_onsets(g, rate, k=k, refractory_ms=ref)]})
    return out


def score_block(found, truth, lo, hi) -> tuple[int, int, int, np.ndarray]:
    f, tr = found[(found >= lo) & (found < hi)], truth[(truth >= lo) & (truth < hi)]
    tp, off = ks.match_events(f, tr)
    return tp, len(f), len(tr), off


def detection(sess) -> dict:
    """Energy detector. The (k, refractory) setting is chosen on 4 time blocks by F1 and scored
    on the 5th (blocked CV), so the headline number is not tuned on the data it reports."""
    t, g, rate = ks.resample_uniform(sess.imu)
    truth = keydown_times(sess)
    curve = detection_curve(t, g, rate, truth)
    edges = np.linspace(t[0], t[-1] + 1e-9, FOLDS + 1)
    tp = nd = nt = 0
    offs, picks = [], []
    for i in range(FOLDS):
        def f1_out(c):
            s = [score_block(c["found"], truth, edges[j], edges[j + 1]) for j in range(FOLDS) if j != i]
            return ks.prf(sum(x[0] for x in s), sum(x[1] for x in s), sum(x[2] for x in s))["f1"]
        best = max(curve, key=f1_out)
        picks.append({"k": best["k"], "refractory_ms": best["refractory_ms"]})
        a, b, c, off = score_block(best["found"], truth, edges[i], edges[i + 1])
        tp, nd, nt = tp + a, nd + b, nt + c
        offs.append(off)
    out = ks.prf(tp, nd, nt)
    off = np.concatenate(offs)
    out["latency_ms_median"] = float(np.median(off) * 1000) if len(off) else None
    out["picks"] = picks
    out["curve"] = []
    for c in curve:
        a, _ = ks.match_events(c["found"], truth)
        out["curve"].append({"k": c["k"], "refractory_ms": c["refractory_ms"],
                             **ks.prf(a, len(c["found"]), len(truth))})
    return out


def blocked_predict(x, y, folds=FOLDS, k=5, model=None) -> np.ndarray:
    """Out-of-fold predictions, contiguous time blocks as folds (no neighbouring-keystroke leakage)."""
    pred = np.empty_like(y)
    for test in np.array_split(np.arange(len(y)), folds):
        train = np.setdiff1d(np.arange(len(y)), test)
        clf = model() if model else make_pipeline(
            StandardScaler(), KNeighborsClassifier(min(k, len(train))))
        clf.fit(x[train], y[train])
        pred[test] = clf.predict(x[test])
    return pred


def logreg():
    """Fixed, strongly regularised linear model (no hyperparameter search)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))


def blocked_cv(x, y, folds=FOLDS, k=5, model=None) -> float:
    return float((blocked_predict(x, y, folds, k, model) == y).mean())


def recall_of(y, pred, label: str) -> dict:
    i = keys.CLASS_INDEX[label]
    n = int((y == i).sum())
    hit = int(((y == i) & (pred == i)).sum())
    fp = int(((y != i) & (pred == i)).sum())
    return {"n": n, "recall": hit / n if n else None,
            "precision": hit / (hit + fp) if hit + fp else None}


def by_status(sess, t_ns, y, pred) -> dict:
    """Per-key top-1 split by what the keystroke was (ok / typo / fixed / erased / ...)."""
    status = edits.status_by_time(sess.path)
    st = np.array([status.get(int(t), "other") for t in t_ns])
    out = {}
    for s in edits.STATUSES:
        m = st == s
        if m.any():
            out[s] = {"n": int(m.sum()), "top1": float((pred[m] == y[m]).mean())}
    return out


def typing_errors(sess) -> dict:
    downs, lines = edits.annotate(sess.path)
    return edits.summary(downs, lines)


def chance(y) -> float:
    return float(np.bincount(y).max() / len(y)) if len(y) else 0.0


def scores(y, pred) -> dict:
    return {"top1": float((pred == y).mean()),
            "balanced": float(balanced_accuracy_score(y, pred)) if len(y) else 0.0}


def knn(sess) -> dict:
    """Spec's quick kNN on spectral features, plus a linear model on the raw high-passed
    waveform as a second, untuned reference. Chance: majority class and 1/classes."""
    w, keep, _ = key_windows(sess)
    downs = keys.keydowns(sess.keys)[keep]
    y = downs["label"].astype(int)
    x = ks.spectral_features(w)
    raw = w.reshape(len(w), -1)
    pred = blocked_predict(x, y)
    pred_lin = blocked_predict(raw, y, model=logreg)
    hands = np.array([keys.hand(keys.CLASSES[i]) for i in y])
    lr = hands != "T"
    yh = (hands[lr] == "R").astype(int)
    n_cls = int(len(np.unique(y)))
    return {"per_key": {**scores(y, pred), "chance": chance(y), "n": len(y), "classes": n_cls,
                        "classes_total": len(keys.CLASSES), "uniform_chance": 1 / max(n_cls, 1),
                        "folds": FOLDS, "k": 5},
            "linear": scores(y, pred_lin),
            "backspace": recall_of(y, pred, keys.BACKSPACE),
            "enter": recall_of(y, pred, keys.ENTER),
            "by_status": by_status(sess, downs["t_ns"], y, pred),
            "hand": {"acc": blocked_cv(x[lr], yh), "acc_linear": blocked_cv(raw[lr], yh, model=logreg),
                     "chance": chance(yh), "n": int(lr.sum())}}


def sudo_check(path: Path | None) -> dict:
    if path is None or not Path(path).exists():
        return {"checked": False}
    n = len(imu.parse_bin(Path(path).read_bytes()))
    return {"checked": True, "unprivileged_samples": n, "sudo_required": n == 0}


def analyze(rest_dir, sweep_dir, typing_dir, isolated_dir=None, nosudo=None) -> dict:
    rest, swp, typing = (dataset.load_session(d) for d in (rest_dir, sweep_dir, typing_dir))
    iso = dataset.load_session(isolated_dir) if isolated_dir else typing
    rows = sweep.load(Path(sweep_dir) / "sweep.csv")
    synthetic = any(s.meta.get("synthetic") for s in (rest, swp, typing, iso))
    return {
        "synthetic": synthetic,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": rest.meta.get("os"), "machine": rest.meta.get("machine"),
        "sessions": {k: s.id for k, s in
                     {"rest": rest, "sweep": swp, "isolated": iso, "typing": typing}.items()},
        "sudo": sudo_check(nosudo), "timing": timing(rest.imu), "noise_floor": noise_floor(rest.imu),
        "keystroke_energy": keystroke_energy(iso, rest), "crosstalk": crosstalk(rest, swp, rows, typing),
        "detection": detection(typing), "knn": knn(typing), "typing_errors": typing_errors(typing),
    }


def add_args(p: argparse.ArgumentParser) -> None:
    sub = p.add_subparsers(dest="phase0_cmd", required=True)
    s = sub.add_parser("sweep", help="play the governed motor sweep, write sweep.csv")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--f0", type=float, default=sweep.F0)
    s.add_argument("--f1", type=float, default=sweep.F1)
    s.add_argument("--steps", type=int, default=sweep.STEPS)
    a = sub.add_parser("analyze", help="write results/phase0.json from recorded sessions")
    for name in ("rest", "sweep", "typing"):
        a.add_argument(f"--{name}", type=Path, required=True, help=f"{name} session dir")
    a.add_argument("--isolated", type=Path, help="isolated-keystrokes session dir")
    a.add_argument("--nosudo", type=Path, help="kt-imu --bin capture taken without sudo")
    a.add_argument("--out", type=Path, default=REPO / "results" / "phase0.json")


def main(args) -> int:
    if args.phase0_cmd == "sweep":
        rows = sweep.run(args.out, args.f0, args.f1, args.steps)
        print(f"sweep: {sum(r['ok'] for r in rows)}/{len(rows)} steps ok → {args.out}")
        return 0
    res = analyze(args.rest, args.sweep, args.typing, args.isolated, args.nosudo)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0
