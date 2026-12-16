"""Defense evaluation (spec Phase 2) → results/defense.json for scripts/report_defense.py.

Per shield mode (sessions recorded with `record --shield <mode>`), three attackers:
- naive: trained on clean sessions (shield none, same typist and surface), tested on shielded ones;
- adaptive: trained and tested on shielded sessions, never the same session. Sessions tagged
  `--note defense-train` / `defense-test` split train/test; untagged, it is leave-one-session-out;
- filtering: the adaptive split with keytremor/attack_filters.py applied to train and test.
Every number is per test session, then mean ± spread (std, min, max) over sessions.
Physical mitigations: clean sessions by surface (desk, lap, towel), each surface attacked by a
model trained on that surface (adaptive) and by one trained on desk (naive).

Verdict rule (printed in the report): a mode "blocks" the attack only if, under the adaptive
attacker, per-key top-1 accuracy is at most 2× chance AND LM-decoded word accuracy is below
10%. Otherwise "degrades" when adaptive top-1 is below the shield-off top-1 by more than the
larger of the two spreads (std over sessions), else "no effect". Chance is the majority-class
rate of the test keys (what top-1 scores with no information). The attacker is the strongest
model (highest adaptive top-1). No LM result means "blocks" cannot be claimed. Never rounded up.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from keytremor import attack_filters, dataset, eval as ev, features, phase0, train
from keytremor.paths import REPO

MODES = ("noise", "burst", "decoy", "sync")
MODELS = ("knn", "cnn")
SURFACES = ("desk", "lap", "towel")
MIN_SESSIONS = 3
BLOCK_CHANCE_X = 2.0
BLOCK_LM_WORD = 0.10
METRICS = ("top1", "balanced", "chance", "uniform_chance", "words_raw", "words_lm")
RULE = __doc__.split("Verdict rule (printed in the report): ")[1].split("\n\"\"\"")[0].replace("\n", " ").strip()


# ---- per-session scores ----------------------------------------------------------------------

def session_scores(w: features.Windows, proba, paths, decode) -> list[dict]:
    out = []
    for s in np.unique(w.session):
        idx = np.flatnonzero(w.session == s)
        sub, p = w.take(idx), proba[idx]
        k = ev.per_key(sub.y, p)
        words = ev.word_accuracy(sub, p, paths, decode)
        out.append({"session": str(s), "n": k["n"], "top1": k["top1"], "balanced": k["balanced"],
                    "chance": k["chance"], "uniform_chance": k["uniform_chance"],
                    "words_raw": words["raw"], "words_lm": words["lm"]})
    return out


def aggregate(rows: list[dict]) -> dict:
    """mean / std / min / max over test sessions for every metric (None when no values)."""
    out = {"sessions": len(rows), "keys": int(sum(r["n"] for r in rows)), "per_session": rows}
    for m in METRICS:
        v = np.array([r[m] for r in rows if r.get(m) is not None], float)
        out[m] = ({"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
                   "max": float(v.max())} if len(v) else None)
    return out


def attack(name, train_w, test_w, paths, decode, model_kw=None) -> list[dict]:
    if not len(train_w) or not len(test_w):
        return []
    model = train.fit(name, train_w, **(model_kw or {}))
    return session_scores(test_w, model.predict_proba(test_w.x), paths, decode)


def loso(name, w, paths, decode, model_kw=None) -> list[dict]:
    """Leave one session out within w (all of w is one condition)."""
    rows = []
    for s in np.unique(w.session):
        te, tr = np.flatnonzero(w.session == s), np.flatnonzero(w.session != s)
        rows += attack(name, w.take(tr), w.take(te), paths, decode, model_kw)
    return rows


# ---- session selection -----------------------------------------------------------------------

def role(sess) -> str | None:
    note = str(sess.meta.get("note", ""))
    return "train" if "defense-train" in note else "test" if "defense-test" in note else None


def split(sessions) -> tuple[str, list, list]:
    """(scheme, adaptive train sessions, test sessions)."""
    tr = [s for s in sessions if role(s) == "train"]
    te = [s for s in sessions if role(s) == "test"]
    if tr and te:
        return "tagged train/test sessions", tr, te
    return "leave-one-session-out", sessions, sessions


def matching_clean(clean, shielded):
    """Clean sessions of the shielded sessions' typists and surfaces (all clean if none match)."""
    keys = {(s.meta.get("typist"), s.meta.get("surface")) for s in shielded}
    same = [s for s in clean if (s.meta.get("typist"), s.meta.get("surface")) in keys]
    return same or clean


def condition(name, train_s, test_s, scheme, paths, decode, model_kw, transform=None) -> dict:
    if scheme == "leave-one-session-out":
        return aggregate(loso(name, features.load(test_s, transform), paths, decode, model_kw))
    return aggregate(attack(name, features.load(train_s, transform), features.load(test_s, transform),
                            paths, decode, model_kw))


# ---- verdict ---------------------------------------------------------------------------------

def mean(agg, metric):
    return (agg.get(metric) or {}).get("mean") if agg else None


def std(agg, metric):
    return (agg.get(metric) or {}).get("std", 0.0) if agg else 0.0


def verdict(adaptive: dict, baseline: dict | None) -> dict:
    top1, chance, lm = mean(adaptive, "top1"), mean(adaptive, "chance"), mean(adaptive, "words_lm")
    if top1 is None:
        return {"verdict": None, "why": "no adaptive result"}
    ratio = top1 / chance if chance else None
    near_chance = ratio is not None and ratio <= BLOCK_CHANCE_X
    words_low = lm is not None and lm < BLOCK_LM_WORD
    out = {"top1": top1, "chance": chance, "top1_over_chance": ratio, "lm_words": lm,
           "near_chance": near_chance, "words_low": words_low}
    if near_chance and words_low:
        return {**out, "verdict": "blocks", "why": "adaptive top-1 ≤ 2× chance and LM words < 10%"}
    base = mean(baseline, "top1")
    if base is None:
        return {**out, "verdict": "degrades" if near_chance else "no effect",
                "why": "no shield-off baseline to compare with"}
    margin = max(std(baseline, "top1"), std(adaptive, "top1"))
    out.update(baseline_top1=base, drop=base - top1, margin=margin)
    if base - top1 > margin:
        why = "top-1 drop exceeds the spread" + ("" if lm is not None else "; no LM result, cannot block")
        return {**out, "verdict": "degrades", "why": why}
    return {**out, "verdict": "no effect", "why": "top-1 drop within the spread"}


def strongest(models_out: dict, part: str = "adaptive") -> str | None:
    scored = {m: mean(r[part], "top1") for m, r in models_out.items() if mean(r[part], "top1") is not None}
    return max(scored, key=scored.get) if scored else None


# ---- per mode / surface ----------------------------------------------------------------------

def detection(sessions) -> dict:
    f1 = [phase0.detection(s)["f1"] for s in sessions]
    return {"f1_mean": float(np.mean(f1)), "f1_std": float(np.std(f1)), "sessions": len(f1)} if f1 else {}


def shield_summary(sessions) -> dict:
    runs = [s.meta.get("shield_run") or {} for s in sessions]
    duty = [r["duty"] for r in runs if r.get("duty") is not None]
    first = next((r for r in runs if r.get("params")), {})
    return {"params": first.get("params"), "duty_mean": float(np.mean(duty)) if duty else None,
            "refused": int(sum(r.get("refused", 0) for r in runs)),
            "truncated": int(sum(r.get("truncated", 0) for r in runs))}


def evaluate_mode(mode, shielded, clean, models, paths, decode, model_kw, baseline) -> dict:
    scheme, tr, te = split(shielded)
    clean_m = matching_clean(clean, shielded)
    filt = attack_filters.for_mode(mode)
    out_models = {}
    for m in models:
        kw = (model_kw or {}).get(m)
        out_models[m] = {
            "naive": aggregate(attack(m, features.load(clean_m), features.load(te), paths, decode, kw)),
            "adaptive": condition(m, tr, te, scheme, paths, decode, kw),
            "filtering": condition(m, tr, te, scheme, paths, decode, kw, filt),
        }
    best = strongest(out_models)
    v = verdict(out_models[best]["adaptive"], (baseline or {}).get(best)) if best else {"verdict": None}
    filt_best = out_models[best]["filtering"] if best else None
    v["filtering_recovers"] = bool(v.get("verdict") == "blocks" and mean(filt_best, "top1") is not None
                                   and mean(filt_best, "top1") > BLOCK_CHANCE_X * (mean(filt_best, "chance") or 1))
    tagged = scheme != "leave-one-session-out"
    enough = (len(tr) >= MIN_SESSIONS and len(te) >= MIN_SESSIONS) if tagged else len(te) >= MIN_SESSIONS
    return {"scheme": scheme, "train_sessions": [s.id for s in tr] if tagged else None,
            "test_sessions": [s.id for s in te], "clean_sessions": [s.id for s in clean_m],
            "enough_sessions": enough,
            "filter": attack_filters.DESCRIBE[mode],
            "blanked_fraction": (float(np.mean([attack_filters.blanked_fraction(s) for s in te]))
                                 if mode == "decoy" else None),
            "shield": shield_summary(shielded), "detection": detection(te),
            "models": out_models, "attacker": best, "verdict": v}


def evaluate_physical(clean, models, paths, decode, model_kw) -> dict:
    by = {s_: [s for s in clean if s.meta.get("surface") == s_] for s_ in SURFACES}
    desk = by["desk"]
    out = {}
    for surface, sess in by.items():
        if not sess:
            continue
        res = {}
        for m in models:
            kw = (model_kw or {}).get(m)
            adaptive = aggregate(loso(m, features.load(sess), paths, decode, kw)) if len(sess) > 1 else aggregate([])
            naive = (adaptive if surface == "desk" else
                     aggregate(attack(m, features.load(desk), features.load(sess), paths, decode, kw)))
            res[m] = {"naive": naive, "adaptive": adaptive}
        best = strongest(res)
        base = None
        if surface != "desk" and "desk" in out and best:
            base = out["desk"]["models"][best]["adaptive"]
        out[surface] = {"sessions": [s.id for s in sess], "enough_sessions": len(sess) >= MIN_SESSIONS,
                        "models": res, "attacker": best,
                        "verdict": (verdict(res[best]["adaptive"], base) if best and surface != "desk"
                                    else {"verdict": "reference" if surface == "desk" else None})}
    return out


def evaluate(root: Path = dataset.DATA_ROOT, models=MODELS, modes=MODES, model_kw=None, decode="auto",
             typist: str | None = None) -> dict:
    decode = ev.lm_decoder() if decode == "auto" else decode
    match = {"typist": typist} if typist else {}
    clean = train.typing_sessions(root, **match)
    by_mode = {m: train.typing_sessions(root, shield=m, **match) for m in modes}
    every = clean + [s for v in by_mode.values() for s in v]
    paths = {s.id: s.path for s in every}
    desk_clean = [s for s in clean if s.meta.get("surface") == "desk"] or clean
    baseline = {m: aggregate(loso(m, features.load(desk_clean), paths, decode, (model_kw or {}).get(m)))
                for m in models} if len(desk_clean) > 1 else {}
    first = every[0].meta if every else {}
    return {
        "synthetic": any(s.meta.get("synthetic") for s in every),
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": first.get("os"), "machine": first.get("machine"), "rule": RULE,
        "block_chance_x": BLOCK_CHANCE_X, "block_lm_word": BLOCK_LM_WORD, "min_sessions": MIN_SESSIONS,
        "lm_available": decode is not None, "models_run": list(models),
        "baseline": {"sessions": [s.id for s in desk_clean], "models": baseline},
        "modes": {m: evaluate_mode(m, s, clean, models, paths, decode, model_kw, baseline)
                  for m, s in by_mode.items() if s},
        "missing_modes": [m for m, s in by_mode.items() if not s],
        "physical": evaluate_physical(clean, models, paths, decode, model_kw),
    }


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--defense", action="store_true", help="evaluate shield modes and surfaces instead")
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES), help="with --defense")


def main(args) -> int:
    res = evaluate(args.root, args.models, args.modes, typist=args.typist)
    if not res["modes"] and not res["physical"]:
        print("no shielded or clean typing sessions found")
        return 1
    out = args.out or REPO / "results" / "defense.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {out}")
    return 0
