"""Attack evaluation → results/attack.json for scripts/report_attack.py.

For each model (kNN baseline, 1D-CNN):
- per-key top-1 / top-3 / balanced accuracy, majority and uniform chance;
- split by surface, by edit status (ok / typo / fixed / erased / backspace ...), backspace
  recall and precision;
- word accuracy and character error rate (CER), raw and LM-decoded. Decoded ⌫ erases the previous character before scoring,
  and words are scored against the final typed text (prompts.jsonl `typed`). Lines are cut at
  the true Enter keys (segmentation is not what is being measured here; detection F1 is);
- same-typist (leave one session out) and, with ≥2 typists, cross-typist (leave one typist out);
- a learning curve: each training fold cut to 10/20/50/100% of every session's keystrokes;
- nested model selection (keytremor/select.py) → models["nested"], plus a comparison
  table of every candidate vs the baseline CNN on the same outer folds (results["selection"]).
Keystroke detection F1 per session uses phase0.detection (threshold picked by blocked CV).

The LM decoder comes from keytremor.lm: lm.decode(probas (n, 31)) -> str. Until it
exists, LM word accuracy is null.
"""

from __future__ import annotations

import argparse
import difflib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from keytremor import dataset, edits, features, jobs, keys, phase0, train
from keytremor import select as sel
from keytremor import signal as ks
from keytremor.paths import REPO

MODELS = ("knn", "cnn")
FRACTIONS = (0.1, 0.2, 0.5, 1.0)
PLATEAU_PP = 1.0  # balanced-accuracy gain from 50% → 100% below this many points = levelled off
N_CLASSES = len(keys.CLASSES)
# Letter-flattened corpora (corpus/v2.txt): word salad, so their lines train the per-key
# model but are left out of word accuracy / CER, which stay scored on natural prose only.
FLAT = {"v2"}
UNKNOWN = "?"


def lm_decoder():
    try:
        from keytremor import lm
    except ImportError:
        return None
    return getattr(lm, "decode", None)


# ---- per-key metrics -------------------------------------------------------------------------

def topk(y, proba, k) -> float:
    if not len(y):
        return 0.0
    best = np.argsort(-proba, axis=1)[:, :k]
    return float((best == y[:, None]).any(axis=1).mean())


def per_key(y, proba) -> dict:
    pred = proba.argmax(axis=1)
    present = np.unique(y)
    return {"n": int(len(y)), "top1": topk(y, proba, 1), "top3": topk(y, proba, 3),
            "balanced": float(balanced_accuracy_score(y, pred)) if len(y) else 0.0,
            "chance": phase0.chance(y), "uniform_chance": 1 / max(len(present), 1),
            "classes": int(len(present)), "classes_total": N_CLASSES}


def split_by(groups, y, proba) -> dict:
    return {str(g): per_key(y[groups == g], proba[groups == g]) for g in np.unique(groups)}


def by_status(status, y, proba) -> dict:
    pred = proba.argmax(axis=1)
    return {s: {"n": int((status == s).sum()), "top1": float((pred[status == s] == y[status == s]).mean())}
            for s in edits.STATUSES if (status == s).any()}


def confusion(y, pred) -> list[list[int]]:
    m = np.zeros((N_CLASSES, N_CLASSES), int)
    np.add.at(m, (y, pred), 1)
    return m.tolist()


# ---- words -----------------------------------------------------------------------------------

def apply_keys(labels) -> str:
    """Type class indices into a buffer: ⌫ erases the previous character, ⏎ types nothing."""
    buf: list[str] = []
    for i in labels:
        c = keys.CLASSES[int(i)]
        if c == keys.BACKSPACE:
            if buf:
                buf.pop()
        elif c != keys.ENTER:
            buf.append(c)
    return "".join(buf)


def line_spans(y) -> list[tuple[int, int]]:
    """[start, end) keystroke spans, each line ending at (and including) a true Enter."""
    spans, start = [], 0
    for i, lab in enumerate(y):
        if keys.CLASSES[int(lab)] == keys.ENTER:
            spans.append((start, i + 1))
            start = i + 1
    if start < len(y):
        spans.append((start, len(y)))
    return spans


def word_hits(truth: str, decoded: str) -> tuple[int, int]:
    t, d = truth.split(), decoded.split()
    sm = difflib.SequenceMatcher(None, t, d, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()), len(t)


def char_errors(truth: str, decoded: str) -> tuple[int, int]:
    """(Levenshtein edits, truth length): summed over lines this gives the character error rate."""
    prev = list(range(len(decoded) + 1))
    for i, a in enumerate(truth, 1):
        cur = [i]
        for j, b in enumerate(decoded, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1], len(truth)


def truth_lines(session_dir, y, spans) -> list[str]:
    """Final typed text per line: prompts.jsonl `typed` when it lines up, else the replay."""
    typed = [p.get("typed") for p in edits.read_prompts(Path(session_dir) / edits.PROMPTS_FILE)]
    if len(typed) == len(spans) and all(isinstance(s, str) for s in typed):
        return [s.lower() for s in typed]
    return [apply_keys(y[a:b]) for a, b in spans]


def line_sources(session_dir, n_lines: int) -> list:
    """Corpus id of each line (prompts.jsonl `corpus`, else meta.json `corpus`). A session that
    mixes corpora but whose prompts do not line up with the Enter keys gives UNKNOWN (not scored)."""
    d = Path(session_dir)
    meta = json.loads((d / dataset.META_FILE).read_text()) if (d / dataset.META_FILE).exists() else {}
    rows = edits.read_prompts(d / edits.PROMPTS_FILE)
    if len(rows) == n_lines:
        return [r.get("corpus", meta.get("corpus")) for r in rows]
    return [UNKNOWN if meta.get("prose_lines") else meta.get("corpus")] * n_lines


def word_accuracy(w: features.Windows, proba: np.ndarray, paths: dict, decode=None) -> dict:
    """Word accuracy and character error rate per decoder: raw (top-1 keys), lm (the decode
    hook) and, with the shipped LM, lm_chars for comparison."""
    decoders = {"raw": lambda p: apply_keys(p.argmax(axis=1))}
    if decode:
        decoders["lm"] = decode
        from keytremor import lm as klm

        if decode is klm.decode:
            decoders["lm_chars"] = klm.decode_chars
    hits = {k: [0, 0, 0, 0] for k in decoders}  # word hits, words, char edits, chars
    scored = skipped = 0
    for s in np.unique(w.session):
        idx = np.flatnonzero(w.session == s)
        idx = idx[np.argsort(w.t_ns[idx], kind="stable")]
        y, p = w.y[idx], proba[idx]
        spans = line_spans(y)
        truths = truth_lines(paths[str(s)], y, spans)
        for (a, b), truth, src in zip(spans, truths, line_sources(paths[str(s)], len(spans))):
            if src in FLAT or src == UNKNOWN:
                skipped += 1
                continue
            scored += 1
            for k, fn in decoders.items():
                text = fn(p[a:b])
                acc = hits[k]
                acc[0:2] = np.add(acc[0:2], word_hits(truth, text)).tolist()
                acc[2:4] = np.add(acc[2:4], char_errors(truth, text)).tolist()
    out = {"words": hits["raw"][1], "chars": hits["raw"][3], "lm": None, "cer_lm": None,
           "lines": scored, "lines_skipped": skipped, "flat_corpora": sorted(FLAT)}
    for k, (h, n, e, c) in hits.items():
        out[k] = h / n if n else None
        out["cer" if k == "raw" else f"cer_{k}"] = e / c if c else None
    return out


# ---- folds -----------------------------------------------------------------------------------

def oof_tasks(name, w, folds, frac=1.0, model_kw=None) -> list:
    return [(features.DEFAULT, name, dict(model_kw or {}), train.prefix(w, tr, frac) if frac < 1.0 else tr, te)
            for _, tr, te in folds]


def gather(tasks, probas):
    """→ (tested idx, proba, mean train size) for one batch of fold tasks."""
    return (np.concatenate([t[4] for t in tasks]), np.concatenate(probas),
            float(np.mean([len(t[3]) for t in tasks])))


def out_of_fold(name, w, folds, frac=1.0, model_kw=None, runner=None):
    """Out-of-fold probabilities for every tested keystroke. Returns (tested idx, proba, n_train).
    With a runner, w must be the runner's shared windows for features.DEFAULT."""
    tasks = oof_tasks(name, w, folds, frac, model_kw)
    return gather(tasks, sel.run_all(tasks, {features.DEFAULT: w}, runner))


def report(w: features.Windows, idx, proba, paths, decode) -> dict:
    sub = w.take(idx)
    pred = proba.argmax(axis=1)
    return {"overall": per_key(sub.y, proba), "by_surface": split_by(sub.surface, sub.y, proba),
            "by_status": by_status(sub.status, sub.y, proba),
            "backspace": phase0.recall_of(sub.y, pred, keys.BACKSPACE),
            "enter": phase0.recall_of(sub.y, pred, keys.ENTER),
            "words": word_accuracy(sub, proba, paths, decode), "confusion": confusion(sub.y, pred)}


def plateau(curve: list[dict]) -> dict:
    by = {c["fraction"]: c for c in curve}
    if 0.5 not in by or 1.0 not in by:
        return {"verdict": None}
    gain = 100 * (by[1.0]["balanced"] - by[0.5]["balanced"])
    return {"gain_pp_50_to_100": gain, "threshold_pp": PLATEAU_PP,
            "verdict": "levelled off" if gain < PLATEAU_PP else "more data still helps"}


def evaluate_model(name, w, folds, cross, fractions, paths, decode, model_kw=None, full=None,
                   runner=None) -> dict:
    """full: (idx, proba, n_train) already computed for fraction 1.0 (reused, not refitted).
    Every fraction (and the cross-typist folds) goes to the runner as one batch."""
    fracs = sorted(set(fractions) | {1.0})
    groups = [(f, oof_tasks(name, w, folds, f, model_kw)) for f in fracs if not (f == 1.0 and full is not None)]
    if cross:
        groups.append(("cross", oof_tasks(name, w, cross, 1.0, model_kw)))
    res = iter(sel.run_all([t for _, g in groups for t in g], {features.DEFAULT: w}, runner))
    got = {f: gather(g, [next(res) for _ in g]) for f, g in groups}
    if full is not None:
        got[1.0] = full
    curve = []
    for f in sorted(fractions):
        idx, proba, n_train = got[f]
        k = per_key(w.y[idx], proba)
        curve.append({"fraction": f, "train_keystrokes": n_train, "top1": k["top1"], "balanced": k["balanced"]})
    out = {"same_typist": report(w, *got[1.0][:2], paths, decode), "learning_curve": curve,
           "plateau": plateau(curve), "cross_typist": None}
    if cross:
        out["cross_typist"] = report(w, *got["cross"][:2], paths, decode)
    return out


def detection(sessions) -> dict:
    per, tp, nd, nt = {}, 0, 0, 0
    for s in sessions:
        d = phase0.detection(s)
        per[s.id] = {k: d[k] for k in ("precision", "recall", "f1", "latency_ms_median")}
        tp, nd, nt = tp + d["tp"], nd + d["detected"], nt + d["truth"]
    return {"overall": ks.prf(tp, nd, nt), "per_session": per}


def describe(sessions, w) -> list[dict]:
    return [{"id": s.id, "typist": s.meta.get("typist"), "surface": s.meta.get("surface"),
             "keystrokes": int((w.session == s.id).sum()), "corpus": s.meta.get("corpus"),
             "first_line": s.meta.get("first_line"), "prompt_lines": s.meta.get("prompt_lines")}
            for s in sessions]


def comparison(w, nest, cands, paths) -> list[dict]:
    """One row per candidate (outer folds, single seed) + the nested rows, each vs the baseline."""
    idx = nest["idx"]
    sub = w.take(idx)
    rows = [(n, nest["per_candidate"][n], cands[n].note) for n in cands]
    rows += [("nested (single seed)", nest["proba_single"], "chosen per fold on training sessions only"),
             ("nested + ensemble", nest["proba"], f"chosen model, {sel.ENSEMBLE_SEEDS}-seed ensemble")]
    base = per_key(sub.y, nest["per_candidate"][sel.BASELINE])
    out = []
    for name, proba, note in rows:
        k = per_key(sub.y, proba)
        out.append({"name": name, "note": note, "top1": k["top1"], "top3": k["top3"],
                    "balanced": k["balanced"], "delta_top1_pp": 100 * (k["top1"] - base["top1"]),
                    "delta_balanced_pp": 100 * (k["balanced"] - base["balanced"]),
                    "by_surface_balanced": {g: v["balanced"] for g, v in split_by(sub.surface, sub.y, proba).items()}})
    return out


def describe_candidates(cands) -> dict:
    return {n: {"model": c.model, "kw": {k: v for k, v in c.kw.items() if k != "device"},
                "spec": vars(c.spec), "note": c.note} for n, c in cands.items()}


def evaluate_nested(ws, folds, cross, cands, fractions, paths, decode, log=print,
                    runner=None) -> tuple[dict, dict, dict]:
    """→ (models["nested"] entry, results["selection"], raw nested output)."""
    w = ws[features.DEFAULT]
    log(f"nested selection over {len(cands)} candidates, {len(folds)} outer folds")
    nest = sel.nested(ws, cands, folds, log=log, runner=runner,
                      fractions=[f for f in fractions if f < 1.0], prefix=train.prefix)
    curve = sel.curve_rows(ws, nest["curve"])
    k = per_key(w.y[nest["idx"]], nest["proba_single"])
    n_train = float(np.mean([len(tr) for _, tr, _ in folds]))
    curve.append({"fraction": 1.0, "train_keystrokes": n_train, "top1": k["top1"], "balanced": k["balanced"]})
    entry = {"same_typist": report(w, nest["idx"], nest["proba"], paths, decode), "learning_curve": curve,
             "learning_curve_note": "chosen candidate per fold, single seed (headline uses the ensemble)",
             "plateau": plateau(curve), "cross_typist": None}
    if cross:
        log("nested selection, cross-typist folds")
        cn = sel.nested(ws, cands, cross, log=log, runner=runner)
        entry["cross_typist"] = report(w, cn["idx"], cn["proba"], paths, decode)
    selection = {"inner_k": sel.INNER_K, "ensemble_seeds": sel.ENSEMBLE_SEEDS, "metric": "balanced",
                 "baseline": sel.BASELINE, "candidates": describe_candidates(cands),
                 "folds": nest["folds"], "comparison": comparison(w, nest, cands, paths)}
    return entry, selection, nest


def _baselines(models, w, folds, cross, fractions, paths, decode, model_kw, cands, nest, runner) -> dict:
    """The fixed-recipe kNN / CNN entries; the CNN reuses the nested baseline's outer folds."""
    reuse = {}
    if nest is not None and sel.BASELINE in nest["per_candidate"] and "cnn" in models \
            and cands[sel.BASELINE].kw == (model_kw or {}).get("cnn", {}):
        reuse["cnn"] = (nest["idx"], nest["per_candidate"][sel.BASELINE],
                        float(np.mean([len(tr) for _, tr, _ in folds])))
    return {m: evaluate_model(m, w, folds, cross, fractions, paths, decode, (model_kw or {}).get(m),
                              reuse.get(m), runner) for m in models}


def evaluate(sessions, models=MODELS, fractions=FRACTIONS, model_kw=None, decode="auto",
             select=True, candidates=None, log=print) -> dict:
    """Full attack evaluation on typing sessions. model_kw: {model name: constructor kwargs}
    (also merged into the X2 candidates). select=False skips the nested selection."""
    decode = lm_decoder() if decode == "auto" else decode
    paths = {s.id: s.path for s in sessions}
    cands = sel.with_overrides(candidates or sel.candidates(features.has_gyro(sessions)), model_kw)
    ws = sel.windows(sessions, cands if select else {})
    w = ws[features.DEFAULT]
    scheme, folds = train.session_folds(w)
    cross = train.typist_folds(w)
    first = sessions[0].meta
    with jobs.Runner(ws) as runner:
        log(f"{runner.jobs} worker process(es) (KT_JOBS)")
        nested_entry, selection, nest = evaluate_nested(ws, folds, cross, cands, fractions, paths, decode, log,
                                                        runner) if select else (None, None, None)
        models_out = _baselines(models, w, folds, cross, fractions, paths, decode, model_kw, cands, nest, runner)
    res = {
        "synthetic": any(s.meta.get("synthetic") for s in sessions),
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": first.get("os"), "machine": first.get("machine"),
        "window_ms": [features.PRE_MS, features.POST_MS], "rate_hz": features.RATE,
        "sessions": describe(sessions, w), "typists": sorted(set(map(str, w.typist))),
        "surfaces": sorted(set(map(str, w.surface))), "scheme": scheme,
        "folds": [f[0] for f in folds], "cross_typist_folds": [f[0] for f in cross],
        "lm_available": decode is not None, "plateau_rule_pp": PLATEAU_PP,
        "detection": detection(sessions),
        "gyro": features.has_gyro(sessions),
        "models": models_out,
        "selection": selection,
    }
    if nested_entry is not None:
        res["models"]["nested"] = nested_entry
    return res


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--root", type=Path, default=dataset.DATA_ROOT)
    p.add_argument("--typist", help="only this typist's sessions")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--no-select", action="store_true", help="skip the X2 nested model selection")
    p.add_argument("--out", type=Path, default=None,
                   help="default results/attack.json (results/defense.json with --defense)")
    from keytremor import defense_eval

    defense_eval.add_args(p)


def main(args) -> int:
    if getattr(args, "defense", False):
        from keytremor import defense_eval

        return defense_eval.main(args)
    args.out = args.out or REPO / "results" / "attack.json"
    match = {"typist": args.typist} if args.typist else {}
    sessions = train.typing_sessions(args.root, **match)
    if not sessions:
        print("no typing sessions found (shield=none, ≥50 keys)")
        return 1
    res = evaluate(sessions, args.models, select=not args.no_select)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0
