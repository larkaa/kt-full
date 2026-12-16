"""Lot X4 sections of reports/attack.md: plain-language summary, baseline vs best, gyro ablation and the
paper-style (within-session) score. Every number comes from results/attack.json and
results/attack_extra.json (written by `keytremor ablation`)."""

from __future__ import annotations


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _baseline(r):
    s = r.get("selection") or {}
    return next((row for row in s.get("comparison", []) if row["delta_balanced_pp"] == 0
                 and "baseline" in row.get("note", "")), None)


def _headline_model(r) -> str:
    return "nested" if "nested" in r["models"] else max(
        r["models"], key=lambda k: r["models"][k]["same_typist"]["overall"]["balanced"])


def summary(r, extra=None) -> list[str]:
    """Plain-language answer: how much of what the typist types could an attacker read?"""
    name = _headline_model(r)
    m = r["models"][name]["same_typist"]
    k, w = m["overall"], m["words"]
    out = [f"**In plain words.** An attacker who already has a recording of this typist (other sessions, "
           f"same laptop) and listens to the accelerometer during a new session guesses the right key "
           f"{pct(k['top1'])} of the time (the right key is in its top 3 guesses {pct(k['top3'])} of the time; "
           f"guessing blindly gives {pct(k['uniform_chance'])}). After the language model, "
           f"{pct(w.get('lm'))} of whole words come out right and the character error rate is "
           f"{pct(w.get('cer_lm'))}."]
    by = m.get("by_surface", {})
    if by:
        parts = ", ".join(f"{s} {pct(v['balanced'])}" for s, v in by.items())
        out.append(f"Balanced accuracy by surface: {parts}.")
    g = extra and extra.get("gyro_ablation")
    if g and "accel+gyro" in g["arms"]:
        e = g["arms"]["accel+gyro"]
        out.append(f"With the gyroscope as well (the {len(e['sessions'])} sessions that recorded it, same strict "
                   f"hold-out), top-1 is {pct(e['report']['overall']['top1'])}, {pct(e['report']['words'].get('lm'))} "
                   f"of words come out right and character accuracy after the LM is "
                   f"{pct(e['report'].get('char_accuracy_lm'))}.")
    if extra and extra.get("paper_style"):
        p = extra["paper_style"]["setups"]
        best = max(p.values(), key=lambda e: e["report"]["overall"]["top1"])
        out.append(f"On the easier paper-style split (the test session is also in training), per-key top-1 "
                   f"reaches {pct(best['report']['overall']['top1'])} and character accuracy after the LM "
                   f"{pct(best['report'].get('char_accuracy_lm'))}; that is not the headline (see below).")
    return [" ".join(out), ""]


def baseline_table(r) -> list[str]:
    b = _baseline(r)
    name = _headline_model(r)
    best = r["models"][name]["same_typist"]["overall"]
    if b is None:
        return ["No baseline row (selection not run).", ""]
    return ["| | top-1 | top-3 | balanced |", "|---|---|---|---|",
            f"| baseline ({b['name']}) | {pct(b['top1'])} | {pct(b['top3'])} | {pct(b['balanced'])} |",
            f"| best ({name}) | {pct(best['top1'])} | {pct(best['top3'])} | {pct(best['balanced'])} |", ""]


def _row(label, e) -> str:
    o, w = e["report"]["overall"], e["report"]["words"]
    return (f"| {label} | {len(e['sessions'])} | {e['keystrokes']} | {e['channels']} | {pct(o['top1'])} "
            f"| {pct(o['top3'])} | {pct(o['balanced'])} | {pct(w.get('lm'))} "
            f"| {pct(e['report'].get('char_accuracy_lm'))} |")


HEAD = ["| setup | sessions | keystrokes | channels | top-1 | top-3 | balanced | words (LM) | char acc (LM) |",
        "|---|---|---|---|---|---|---|---|---|"]


def gyro_section(extra) -> list[str]:
    g = extra and extra.get("gyro_ablation")
    if not g:
        return ["Not run (`keytremor ablation --part gyro`).", ""]
    out = [f"Model `{extra['model']}`, {extra['seeds']}-seed ensemble, {g['scheme']} over the sessions that "
           "recorded the gyroscope; both arms use the same folds, seeds and keystrokes. Generated "
           f"{extra['generated']}.", "", *HEAD]
    out += [_row(n, e) for n, e in g["arms"].items()]
    a, b = g["arms"].get("accel"), g["arms"].get("accel+gyro")
    if a and b:
        d = 100 * (b["report"]["overall"]["balanced"] - a["report"]["overall"]["balanced"])
        out += ["", f"Adding the gyroscope changes balanced accuracy by {d:+.1f} points."]
    return out + [""]


def paper_section(extra) -> list[str]:
    p = extra and extra.get("paper_style")
    if not p:
        return ["Not run (`keytremor ablation --part paper`).", ""]
    out = ["**Paper-style (easier: same session seen in training).** For comparison with papers that split "
           "keystrokes at random (e.g. BRUTUS, arXiv 2609.21569). Split: "
           f"{p['scheme']}. Every test keystroke's own session (same day, posture and chassis contact) is in "
           "the training set, so these numbers are higher than the leave-one-session-out headline and must "
           "be read next to it.", "", *HEAD]
    out += [_row(n, e) for n, e in p["setups"].items()]
    return out + [""]
