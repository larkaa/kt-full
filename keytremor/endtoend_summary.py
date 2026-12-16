"""Pooling of the per-session counts of scripts/sensor_only.py into rates."""

from __future__ import annotations

from keytremor import signal as ks


def rates(c: dict) -> dict:
    return {"char_accuracy_lm": 1 - c["edits_lm"] / c["chars"], "char_accuracy_raw": 1 - c["edits_raw"] / c["chars"],
            "word_accuracy_lm": c["word_hits_lm"] / c["words"], "lines": c["lines"], "chars": c["chars"],
            "keystrokes_used": c["keystrokes_used"]}


def total(per: dict, part: str) -> dict:
    return {k: sum(p[part][k] for p in per.values()) for k in next(iter(per.values()))[part]}


def summarize(per: dict) -> dict:
    """Pooled rates (sums over sessions, as eval pools lines) plus the per-session spread."""
    out = {}
    for arm in ("oracle", "sensor"):
        each = {s: rates(p[arm]) for s, p in per.items()}
        accs = [r["char_accuracy_lm"] for r in each.values()]
        out[arm] = {**rates(total(per, arm)), "per_session": each, "char_accuracy_lm_min": min(accs),
                    "char_accuracy_lm_max": max(accs)}
    d = total(per, "detection")
    out["detection"] = {**ks.prf(d["tp"], d["detected"], d["truth"]), **d,
                        "per_session_f1": {s: ks.prf(p["detection"]["tp"], p["detection"]["detected"],
                                                     p["detection"]["truth"])["f1"] for s, p in per.items()}}
    t = total(per, "top1")
    out["top1"] = {"oracle": t["oracle_hits"] / t["oracle_n"], "matched_detections": t["matched_hits"] / t["matched_n"],
                   "matched_keys_oracle_windows": t["matched_oracle_hits"] / t["matched_n"], **t}
    return out
