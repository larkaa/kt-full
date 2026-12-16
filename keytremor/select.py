"""Lot X2: candidate models and honest (nested, by session) model selection.

A candidate is (feature Spec, model name, model kwargs). For each outer fold (leave one session
out, as in eval), the candidate is chosen ONLY from the outer fold's training sessions: those are
split by session into INNER_K groups, every candidate is trained on all groups but one and scored
on the held-out group, and the one with the best pooled balanced accuracy wins (ties go to the
earlier candidate, the baseline first). The winner is retrained on the whole outer training set
as an ensemble of ENSEMBLE_SEEDS seeds (fixed in advance, not tuned) and scored on the untouched
test session.

Each candidate is also scored on the outer folds directly (single seed). That table is for the
report only: picking the best row of it would be tuning on the test folds.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from keytremor import features, models

INNER_K = 2
ENSEMBLE_SEEDS = 3
BASELINE = "cnn"


@dataclass(frozen=True)
class Candidate:
    spec: features.Spec
    model: str
    kw: dict = field(default_factory=dict)
    note: str = ""


def candidates(gyro: bool = False) -> dict[str, Candidate]:
    """The fixed candidate list (written before any X2 number was seen). The `+gyro` variants
    are added only when every session has gyro.bin."""
    s, aug = features.DEFAULT, {"aug": True}
    out = {
        BASELINE: Candidate(s, "cnn", {}, "baseline: 3-block CNN, 20+110 ms, key-aligned"),
        "cnn+aug": Candidate(s, "cnn", aug, "gain/noise/time-warp augmentation"),
        "cnn+aug+norm": Candidate(replace(s, norm="session"), "cnn", aug, "per-session normalisation"),
        "cnn+aug+onset": Candidate(replace(s, align="onset"), "cnn", aug, "windows on the IMU onset"),
        "cnn+aug+long": Candidate(replace(s, pre_ms=30.0, post_ms=170.0), "cnn", aug, "30+170 ms window"),
        "rescnn+aug": Candidate(s, "cnn", {"arch": "rescnn", **aug}, "residual CNN"),
        "inception+aug": Candidate(s, "cnn", {"arch": "inception", **aug},
                                   "InceptionTime, as in BRUTUS (arXiv 2609.21569)"),
        "ctx+aug": Candidate(replace(s, context=True), "cnn", {"arch": "ctx", **aug},
                             "shared encoder over previous/current/next keystroke"),
        "gbm": Candidate(s, "gbm", {}, "STFT log-power + gradient boosting"),
    }
    if gyro:
        for name in ("cnn+aug", "inception+aug"):
            c = out[name]
            out[f"{name}+gyro"] = Candidate(replace(c.spec, gyro=True), c.model, c.kw,
                                            c.note + ", 6 axes (accel + gyro)")
    return out


def with_overrides(cands: dict[str, Candidate], model_kw: dict | None) -> dict[str, Candidate]:
    """Merge per-model kwargs (e.g. {"cnn": {"epochs": 5, "device": "cpu"}}) into candidates."""
    if not model_kw:
        return cands
    return {n: replace(c, kw={**c.kw, **model_kw.get(c.model, {})}) for n, c in cands.items()}


def windows(sessions, cands: dict[str, Candidate]) -> dict[features.Spec, features.Windows]:
    """One Windows per distinct spec (plus the default), restricted to shared key-downs."""
    specs = {features.DEFAULT, *(c.spec for c in cands.values())}
    return features.common({sp: features.load(sessions, spec=sp, cache=True) for sp in specs})


Task = tuple  # (spec, model name, model kwargs, train idx, test idx)

# rough relative cost of one fit per training keystroke (MPS, M5): longest tasks start first
ARCH_COST = {"inception": 12.0, "rescnn": 4.0, "ctx": 3.0, "cnn": 1.0}
MODEL_COST = {"gbm": 3.0, "knn": 0.05}


def task(c: Candidate, tr, te, **extra) -> Task:
    return (c.spec, c.model, {**c.kw, **extra}, tr, te)


def run_task(t: Task, ws: dict) -> np.ndarray:
    """Fit on the task's training indices, return probabilities on its test indices."""
    spec, model, kw, tr, te = t
    w = ws[spec]
    return models.make(model, **kw).fit(w.x[tr], w.y[tr]).predict_proba(w.x[te])


def task_cost(t: Task) -> float:
    _, model, kw, tr, _ = t
    unit = ARCH_COST.get(kw.get("arch", "cnn"), 1.0) * kw.get("epochs", 40) / 40 * kw.get("seeds", 1) \
        if model == "cnn" else MODEL_COST.get(model, 1.0)
    return unit * len(tr)


def task_lane(t: Task) -> str:
    """Torch nets go to the GPU lane unless pinned to the CPU; everything else is CPU work."""
    _, model, kw, _, _ = t
    return "gpu" if model == "cnn" and kw.get("device", "auto") != "cpu" else "cpu"


def run_all(tasks: list, ws: dict, runner=None) -> list:
    if runner is None:
        return [run_task(t, ws) for t in tasks]
    return runner.map(run_task, tasks, cost=task_cost, lane=task_lane)


def fit_predict(c: Candidate, w: features.Windows, tr, te, **extra) -> np.ndarray:
    return run_task(task(c, tr, te, **extra), {c.spec: w})


def inner_folds(w: features.Windows, tr: np.ndarray, k: int = INNER_K) -> list[tuple[np.ndarray, np.ndarray]]:
    """Session-disjoint folds inside the training indices: sessions dealt round-robin into k
    groups. With one training session: k contiguous time blocks of it."""
    sess = sorted(set(w.session[tr]))
    if len(sess) >= 2:
        groups = [set(sess[i::k]) for i in range(min(k, len(sess)))]
        masks = [np.isin(w.session[tr], list(g)) for g in groups]
    else:
        order = tr[np.argsort(w.t_ns[tr], kind="stable")]
        blocks = np.array_split(order, k)
        masks = [np.isin(tr, b) for b in blocks]
    return [(tr[~m], tr[m]) for m in masks if m.any() and (~m).any()]


def balanced(y, proba) -> float:
    return float(balanced_accuracy_score(y, proba.argmax(axis=1))) if len(y) else 0.0


def inner_tasks(ws, cands, tr) -> list[tuple[str, Task]]:
    """(candidate name, task) for every inner fit of the selection inside training indices tr."""
    folds = inner_folds(ws[features.DEFAULT], tr)
    return [(name, task(c, itr, ite)) for name, c in cands.items() for itr, ite in folds]


def pick(ws, cands, named: list[tuple[str, Task]], probas: list) -> tuple[str, dict]:
    """Best candidate by pooled inner balanced accuracy (ties: earlier candidate)."""
    scores = {}
    for name in cands:
        got = [(ws[t[0]].y[t[4]], p) for (n, t), p in zip(named, probas) if n == name]
        scores[name] = balanced(np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])) \
            if got else 0.0
    best = max(cands, key=lambda n: (scores[n], -list(cands).index(n)))
    return best, scores


def choose(ws, cands, tr, runner=None) -> tuple[str, dict]:
    """Pick a candidate using only the training indices tr. Returns (name, inner scores)."""
    named = inner_tasks(ws, cands, tr)
    return pick(ws, cands, named, run_all([t for _, t in named], ws, runner))


def curve_tasks(ws, cands, folds, chosen: dict, fractions, prefix) -> list[tuple[float, Task]]:
    w0 = ws[features.DEFAULT]
    return [(f, task(cands[chosen[name]], prefix(w0, tr, f) if f < 1.0 else tr, te))
            for f in sorted(fractions) for name, tr, te in folds]


def nested(ws, cands, folds, seeds: int = ENSEMBLE_SEEDS, log=print, runner=None,
           fractions=(), prefix=None) -> dict:
    """Run selection + outer scoring over folds [(name, train idx, test idx)].

    Stage 1 (one parallel batch): every inner fit of every fold, and every candidate on every
    outer fold. Stage 2: the chosen candidate's extra ensemble seeds, plus (when fractions and
    prefix are given) the learning curve of the chosen candidate at those fractions.

    Returns {"idx", "proba" (ensemble), "proba_single" (chosen, seed 0), "per_candidate":
    {name: proba over idx}, "folds": [{test, chosen, inner}], "curve": [(fraction, idx, proba,
    mean train size)]}."""
    inner = [inner_tasks(ws, cands, tr) for _, tr, _ in folds]
    outer = [[task(c, tr, te) for c in cands.values()] for _, tr, te in folds]
    flat = [t for named in inner for _, t in named] + [t for row in outer for t in row]
    res = run_all(flat, ws, runner)
    n_inner = sum(len(named) for named in inner)
    it, ot = iter(res[:n_inner]), iter(res[n_inner:])
    picks = [pick(ws, cands, named, [next(it) for _ in named]) for named in inner]
    per = {n: [] for n in cands}
    for _ in folds:
        for n in cands:
            per[n].append(next(ot))
    chosen = {name: picks[i][0] for i, (name, _, _) in enumerate(folds)}
    for (name, _, _), (c, sc) in zip(folds, picks):
        log(f"  fold {name}: chose {c} " + " ".join(f"{k}={v:.3f}" for k, v in sc.items()))
    extra = [[task(cands[chosen[name]], tr, te, seed=cands[chosen[name]].kw.get("seed", 0) + k)
              for k in range(1, seeds)] if cands[chosen[name]].model == "cnn" else []
             for name, tr, te in folds]
    ctasks = curve_tasks(ws, cands, folds, chosen, fractions, prefix) if prefix else []
    res2 = run_all([t for row in extra for t in row] + [t for _, t in ctasks], ws, runner)
    it2 = iter(res2)
    idx, ens, single, info = [], [], [], []
    for i, (name, tr, te) in enumerate(folds):
        p0 = per[chosen[name]][i]
        more = [next(it2) for _ in extra[i]]
        ens.append(np.mean([p0, *more], axis=0))
        single.append(p0)
        idx.append(te)
        info.append({"test": name, "chosen": chosen[name], "inner_balanced": picks[i][1],
                     "ensemble_seeds": 1 + len(more)})
    curve = []
    for f in sorted(set(f for f, _ in ctasks)):
        rows = [(t, next(it2)) for g, t in ctasks if g == f]
        curve.append((f, np.concatenate([t[4] for t, _ in rows]), np.concatenate([p for _, p in rows]),
                      float(np.mean([len(t[3]) for t, _ in rows]))))
    return {"idx": np.concatenate(idx), "proba": np.concatenate(ens), "proba_single": np.concatenate(single),
            "per_candidate": {n: np.concatenate(p) for n, p in per.items()}, "folds": info, "curve": curve}


def curve_rows(ws, curve) -> list[dict]:
    """nested()["curve"] → learning-curve rows (top-1 / balanced of the chosen candidate)."""
    y = ws[features.DEFAULT].y
    return [{"fraction": f, "train_keystrokes": n, "top1": float((p.argmax(axis=1) == y[i]).mean()),
             "balanced": balanced(y[i], p)} for f, i, p, n in curve]
