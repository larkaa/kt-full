"""Train a per-key model on typing sessions, and the hold-out splits eval uses.

Splits never mix keystrokes of one session across train and test (spec: hold out by
session). With a single session there is nothing to hold out, so eval falls back to
contiguous time blocks inside it and says so (scheme "blocked-within-session").

    keytremor train --model cnn [--surface desk] [--typist me] [--out data/models/cnn.pt]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from keytremor import dataset, features, models

BLOCKS = 5
MODEL_DIR = dataset.DATA_ROOT / "models"  # under data/: weights learned from private typing
EXT = {"knn": "pkl", "cnn": "pt", "gbm": "pkl"}


def typing_sessions(root: Path = dataset.DATA_ROOT, version: str = dataset.VERSION,
                    shield: str = "none", **match) -> list[dataset.Session]:
    return [s for s in dataset.load_all(root, version, **match) if features.is_typing(s, shield)]


def fit(name: str, w: features.Windows, **kw):
    return models.make(name, **kw).fit(w.x, w.y)


def session_folds(w: features.Windows) -> tuple[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    """Same-typist folds: leave one session out, training only on that typist's other sessions.
    Returns (scheme, [(test name, train idx, test idx)])."""
    folds = []
    for s in np.unique(w.session):
        test = np.flatnonzero(w.session == s)
        typist = w.typist[test[0]]
        train = np.flatnonzero((w.session != s) & (w.typist == typist))
        if len(train):
            folds.append((str(s), train, test))
    if folds:
        return "leave-one-session-out", folds
    return "blocked-within-session", blocked_folds(w)


def blocked_folds(w: features.Windows, blocks: int = BLOCKS):
    folds = []
    for s in np.unique(w.session):
        idx = np.flatnonzero(w.session == s)
        idx = idx[np.argsort(w.t_ns[idx], kind="stable")]
        for i, test in enumerate(np.array_split(idx, blocks)):
            folds.append((f"{s}#{i}", np.setdiff1d(idx, test), test))
    return folds


def typist_folds(w: features.Windows):
    """Cross-typist folds: train on every other typist, test on one. Empty with one typist."""
    typists = np.unique(w.typist)
    if len(typists) < 2:
        return []
    return [(str(t), np.flatnonzero(w.typist != t), np.flatnonzero(w.typist == t)) for t in typists]


def prefix(w: features.Windows, idx: np.ndarray, frac: float) -> np.ndarray:
    """The first `frac` of each session's keystrokes in idx (time order): a smaller training set
    that keeps every session, for the learning curve."""
    out = []
    for s in np.unique(w.session[idx]):
        part = idx[w.session[idx] == s]
        part = part[np.argsort(w.t_ns[part], kind="stable")]
        out.append(part[:max(1, int(round(frac * len(part))))])
    return np.sort(np.concatenate(out)) if out else idx[:0]


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", choices=sorted(models.MODELS), default="cnn")
    p.add_argument("--surface", help="only sessions on this surface (desk, lap, ...)")
    p.add_argument("--typist", help="only this typist's sessions")
    p.add_argument("--root", type=Path, default=dataset.DATA_ROOT)
    p.add_argument("--out", type=Path, help="model file (default data/models/<model>.<ext>)")


def main(args) -> int:
    match = {k: v for k, v in (("surface", args.surface), ("typist", args.typist)) if v}
    sessions = typing_sessions(args.root, **match)
    if not sessions:
        print("no typing sessions match", flush=True)
        return 1
    w = features.load(sessions)
    model = fit(args.model, w)
    out = args.out or MODEL_DIR / f"{args.model}.{EXT[args.model]}"
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"trained {args.model} on {len(w)} keystrokes from {len(sessions)} sessions → {out}")
    return 0
