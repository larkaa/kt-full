"""Lot X4: gyro ablation and a paper-style (within-session) score → results/attack_extra.json,
rendered into reports/attack.md by scripts/report_attack.py.

Both use one fixed model, MODEL (the candidate the nested selection chose most often in the outer folds of
the 12-session eval), as a SEEDS-seed ensemble. Nothing here picks a model or a hyperparameter.

1. Gyro ablation: only the sessions that have gyro.bin, leave-one-session-out, the same folds and
   the same seeds for both arms: accel only (3 axes) vs accel + gyro (6 axes). Both arms are scored
   on the same keystrokes (features.common).
2. Paper-style score, for comparison with papers that split keystrokes at random (e.g. BRUTUS,
   arXiv 2609.21569): K-fold stratified by key, keystrokes shuffled across all sessions, so every
   test keystroke's own session is also in the training set. That is an EASIER task than leave one
   session out (same day, same posture, same chassis contact) and is never the headline. Every
   keystroke is tested once, so whole lines can be LM-decoded; character accuracy = 1 - CER.
   Setups: all sessions accel only; gyro sessions accel only; gyro sessions accel + gyro.

    keytremor ablation [--part gyro|paper|all] [--seeds 3] [--out results/attack_extra.json]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from keytremor import dataset, features, jobs, train
from keytremor import eval as ev
from keytremor import select as sel
from keytremor.paths import REPO

MODEL = "rescnn+aug"
SEEDS = 3
K = 5
SPLIT_SEED = 0


def arms(model_kw=None) -> dict[str, sel.Candidate]:
    c = sel.with_overrides({MODEL: sel.candidates()[MODEL]}, model_kw)[MODEL]
    return {"accel": c, "accel+gyro": replace(c, spec=replace(c.spec, gyro=True))}


def stratified_folds(w: features.Windows, k: int = K, seed: int = SPLIT_SEED) -> list:
    """K folds over all keystrokes, stratified by key (classes rarer than k go wherever they fall)."""
    y = w.y.copy()
    counts = np.bincount(y)
    y[counts[y] < k] = -1  # pooled so StratifiedKFold does not refuse them
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(f"split{i}", tr, te) for i, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y))]


def ensemble_tasks(c: sel.Candidate, folds, seeds: int) -> list:
    return [sel.task(c, tr, te, seed=c.kw.get("seed", 0) + s) for _, tr, te in folds for s in range(seeds)]


def gather(folds, probas, seeds: int) -> tuple[np.ndarray, np.ndarray]:
    """Per fold: mean of its `seeds` probability arrays. → (tested idx, proba)."""
    it = iter(probas)
    idx, out = [], []
    for _, _, te in folds:
        out.append(np.mean([next(it) for _ in range(seeds)], axis=0))
        idx.append(te)
    return np.concatenate(idx), np.concatenate(out)


def slim(rep: dict) -> dict:
    """report() without the confusion matrix (the main eval keeps that)."""
    rep = {k: v for k, v in rep.items() if k != "confusion"}
    w = rep["words"]
    rep["char_accuracy_lm"] = None if w.get("cer_lm") is None else 1 - w["cer_lm"]
    rep["char_accuracy_raw"] = None if w.get("cer") is None else 1 - w["cer"]
    return rep


def gyro_sessions(sessions) -> list:
    return [s for s in sessions if s.gyro is not None and len(s.gyro) > 1]


def plan(sessions, parts, seeds, model_kw=None) -> list[dict]:
    """Every job: {part, name, sessions, cand, ws, folds}. Windows are built per session set."""
    a, gs = arms(model_kw), gyro_sessions(sessions)
    jobs_ = []
    if "gyro" in parts and len(gs) >= 2:
        ws = sel.windows(gs, a)
        _, folds = train.session_folds(ws[features.DEFAULT])
        jobs_ += [{"part": "gyro", "name": n, "sessions": gs, "cand": c, "ws": ws, "folds": folds}
                  for n, c in a.items()]
    if "paper" in parts:
        ws_all = sel.windows(sessions, {"accel": a["accel"]})
        jobs_.append({"part": "paper", "name": "all sessions, accel", "sessions": sessions, "cand": a["accel"],
                      "ws": ws_all, "folds": stratified_folds(ws_all[features.DEFAULT])})
        if len(gs) >= 2:
            ws = sel.windows(gs, a)
            folds = stratified_folds(ws[features.DEFAULT])
            jobs_ += [{"part": "paper", "name": f"gyro sessions, {n}", "sessions": gs, "cand": c, "ws": ws,
                       "folds": folds} for n, c in a.items()]
    for j in jobs_:
        j["tasks"] = ensemble_tasks(j["cand"], j["folds"], seeds)
    return jobs_


def run_jobs(jobs_, log=print) -> list:
    """All fits of every job; each job's windows get their own Runner (one shared-array set)."""
    out = []
    for i, j in enumerate(jobs_, 1):
        log(f"[{i}/{len(jobs_)}] {j['part']}: {j['name']} — {len(j['folds'])} folds × "
            f"{len(j['tasks']) // len(j['folds'])} seeds = {len(j['tasks'])} fits")
        with jobs.Runner(j["ws"]) as runner:
            out.append(sel.run_all(j["tasks"], j["ws"], runner))
    return out


def describe(j, seeds) -> dict:
    w = j["ws"][features.DEFAULT]
    return {"sessions": [s.id for s in j["sessions"]], "keystrokes": int(len(w)), "folds": len(j["folds"]),
            "seeds": seeds, "channels": int(j["ws"][j["cand"].spec].x.shape[2])}


def run(sessions, parts=("gyro", "paper"), seeds=SEEDS, model_kw=None, decode="auto", log=print) -> dict:
    decode = ev.lm_decoder() if decode == "auto" else decode
    paths = {s.id: s.path for s in sessions}
    jobs_ = plan(sessions, parts, seeds, model_kw)
    probas = run_jobs(jobs_, log)
    first = sessions[0].meta
    res = {"synthetic": any(s.meta.get("synthetic") for s in sessions),
           "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "os": first.get("os"), "machine": first.get("machine"), "model": MODEL, "seeds": seeds,
           "lm_available": decode is not None, "gyro_ablation": None, "paper_style": None}
    for j, p in zip(jobs_, probas):
        w = j["ws"][j["cand"].spec]
        idx, proba = gather(j["folds"], p, seeds)
        entry = {**describe(j, seeds), "report": slim(ev.report(w, idx, proba, paths, decode))}
        if j["part"] == "gyro":
            res["gyro_ablation"] = res["gyro_ablation"] or {"scheme": "leave-one-session-out", "arms": {}}
            res["gyro_ablation"]["arms"][j["name"]] = entry
        else:
            res["paper_style"] = res["paper_style"] or {
                "scheme": f"{K}-fold stratified by key, keystrokes shuffled across sessions (seed {SPLIT_SEED})",
                "setups": {}}
            res["paper_style"]["setups"][j["name"]] = entry
    return res


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--root", type=Path, default=dataset.DATA_ROOT)
    p.add_argument("--typist", default="me")
    p.add_argument("--part", choices=("gyro", "paper", "all"), default="all")
    p.add_argument("--seeds", type=int, default=SEEDS)
    p.add_argument("--out", type=Path, default=REPO / "results" / "attack_extra.json")


def main(args) -> int:
    sessions = train.typing_sessions(args.root, typist=args.typist)
    if len(sessions) < 2:
        print("need ≥2 typing sessions of one typist")
        return 1
    parts = ("gyro", "paper") if args.part == "all" else (args.part,)
    res = run(sessions, parts, args.seeds)
    if args.part != "all" and args.out.exists():  # keep the other part from an earlier run
        old = json.loads(args.out.read_text())
        key = "paper_style" if args.part == "gyro" else "gyro_ablation"
        res[key] = old.get(key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0
