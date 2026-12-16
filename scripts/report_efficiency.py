"""The "Data-collection efficiency" section of reports/attack.md, from results/efficiency.json
(`keytremor efficiency`, dev repo only). Every number comes from the JSON; imported by report_attack.py."""

from __future__ import annotations

HELPS_PP = 1.0  # a gap below this many balanced-accuracy points counts as no clear gain


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def row_at(rows, mode, f):
    return next((r for r in rows if r["mode"] == mode and abs(r["fraction"] - f) < 1e-9), None)


def best_uniform(r) -> float:
    """The uniform run's balanced accuracy, raw or prior-corrected, whichever is higher: the
    baseline a balanced training set has to beat (prior correction is free, but it can hurt)."""
    return max(r["balanced"], r["balanced_prior"])


def gap_pp(rows, f) -> float | None:
    """Balanced-subsample minus the best uniform-subsample balanced accuracy, in points."""
    b, u = row_at(rows, "balanced", f), row_at(rows, "uniform", f)
    return None if b is None or u is None else 100 * (b["balanced"] - best_uniform(u))


def equivalent(rows, f) -> tuple[float, bool] | None:
    """How many uniform (prose-mix) training keystrokes reach the balanced run's accuracy at f,
    read off the uniform curve (linear between points). (keystrokes, beyond the full set?)."""
    b = row_at(rows, "balanced", f)
    pts = sorted((r["train_keystrokes"], best_uniform(r)) for r in rows if r["mode"] in ("uniform", "full"))
    if b is None or not pts:
        return None
    if b["balanced"] >= pts[-1][1]:
        return pts[-1][0], True
    for (n0, a0), (n1, a1) in zip(pts, pts[1:]):
        if a0 <= b["balanced"] <= a1 and a1 > a0:
            return n0 + (b["balanced"] - a0) / (a1 - a0) * (n1 - n0), False
    return (pts[0][0], False) if b["balanced"] <= pts[0][1] else None


def verdict(gap: float | None) -> str:
    if gap is None:
        return "not measured"
    if gap >= HELPS_PP:
        return f"class-balanced data wins by {gap:+.1f} pp"
    if gap <= -HELPS_PP:
        return f"class-balanced data loses by {gap:+.1f} pp"
    return f"no clear difference ({gap:+.1f} pp, threshold ±{HELPS_PP:.0f} pp)"


def curves(e) -> list[str]:
    out = ["| model | training set | fraction | training keystrokes | top-1 | balanced | balanced, prior-corrected |",
           "|---|---|---|---|---|---|---|"]
    for m, rows in e["curves"].items():
        for r in sorted(rows, key=lambda r: (r["fraction"], r["mode"])):
            out.append(f"| {m} | {r['mode']} | {100 * r['fraction']:.0f}% | {r['train_keystrokes']:.0f} "
                       f"| {pct(r['top1'])} | {pct(r['balanced'])} ± {100 * r['balanced_sd']:.1f} "
                       f"| {pct(r['balanced_prior'])} |")
    out.append("")
    for m, rows in e["curves"].items():
        for f in e["fractions"]:
            b, eq = row_at(rows, "balanced", f), equivalent(rows, f)
            worth = "" if eq is None or b is None else (
                f"; uniform data needs {'more than ' if eq[1] else ''}{eq[0]:.0f} keystrokes "
                f"for the same balanced accuracy ({'>' if eq[1] else ''}{eq[0] / b['train_keystrokes']:.2f}× "
                f"the {b['train_keystrokes']:.0f})")
            out.append(f"- **{m}, {100 * f:.0f}% of the data: {verdict(gap_pp(rows, f))}** "
                       f"(balanced subsample vs the better of uniform raw / prior-corrected{worth}).")
    return out + [""]


def surfaces(e) -> list[str]:
    rows = e["curves"].get("cnn") or next(iter(e["curves"].values()))
    names = sorted(rows[0]["by_surface_balanced"])
    out = ["| fraction | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for r in sorted((r for r in rows if r["mode"] in ("uniform", "full")), key=lambda r: r["fraction"]):
        out.append(f"| {100 * r['fraction']:.0f}% | " +
                   " | ".join(pct(r["by_surface_balanced"].get(s)) for s in names) + " |")
    counts = {}
    for s in e["sessions"]:
        counts[s["surface"]] = counts.get(s["surface"], 0) + 1
    out += ["", "Sessions per surface: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) +
            ". A surface with one session is only ever tested by a model trained on the other surfaces.", ""]
    return out


def ablation(e) -> list[str]:
    rows = e["ablation"]["rows"]
    if not rows:
        return ["Not enough sessions.", ""]
    out = ["| training sessions | keystrokes each | total | runs | top-1 | balanced |", "|---|---|---|---|---|---|"]
    out += [f"| {r['sessions']} | {r['per_session']} | {r['train_keystrokes']} | {r['runs']} | {pct(r['top1'])} "
            f"| {pct(r['balanced'])} ± {100 * r['balanced_sd']:.1f} |" for r in rows]
    gain = 100 * (rows[-1]["balanced"] - rows[0]["balanced"])
    word = "more, shorter sessions win" if gain >= HELPS_PP else \
        "fewer, longer sessions win" if gain <= -HELPS_PP else "no clear difference"
    return out + ["", f"- **{word}** ({rows[-1]['sessions']} vs {rows[0]['sessions']} sessions at equal "
                      f"total: {gain:+.1f} pp balanced).", ""]


def coverage(e) -> list[str]:
    cov = e["coverage"]
    rare = list(next(iter(cov.values()))["rare_neighbours"])
    out = ["| corpus | characters | prompt lines | rarest class | rarest share / mean share | " +
           " | ".join(f"`{c}` neighbours" for c in rare) + " |", "|---" * (5 + len(rare)) + "|"]
    for cid, c in cov.items():
        out.append(f"| {cid} | {c['chars']} | {c['prompt_lines']} | `{c['rarest']}` | {c['min_share_over_mean']:.2f} | " +
                   " | ".join(str(c["rare_neighbours"][k]) for k in rare) + " |")
    return out + [""]


def section(e) -> list[str]:
    head = ["Generated by `keytremor efficiency` "
            f"{e['generated']}; {e['scheme']}, mean of {e['seeds']} seeds (± = sd over seeds). "
            "Question: per minute of typing, which data helps most? Nothing here picks a model.", "",
            "### Class-balanced vs prose-distributed training data", "",
            "Each training fold is cut to a fraction, either uniformly at random (the prose mix) or spread "
            "as evenly as possible over the 31 keys (what the letter-flattened corpus v2 gives). Training on "
            "balanced data also shifts the model's class prior, which can raise balanced accuracy by itself; "
            "the *prior-corrected* column divides the uniform runs' probabilities by their training prior "
            "(free, no new data). Each verdict's baseline is the better of the uniform run's raw and "
            "prior-corrected scores. The balanced subsample can only reuse the few rare-key windows prose "
            "produced, so it understates what a corpus that really types more rare keys would give.", "",
            *curves(e),
            "### By surface (uniform subsample)", "", *surfaces(e),
            "### Same minutes, more sessions", "",
            "Fixed number of training keystrokes, taken from the start of 1, 2 or 4 training sessions "
            f"(cnn, {e['ablation']['seeds']} seeds, rotating session choices).", "", *ablation(e),
            "### Typing corpora", "",
            "Class shares if every prompt line is copied exactly (⏎ once per line, ⌫ not counted). "
            "*Neighbours*: distinct keys typed right before or after a rare letter.", "", *coverage(e)]
    return head


def words_note(r) -> list[str]:
    """How many prose lines backed the word numbers (flattened v2 lines are left out)."""
    w = next((m["same_typist"]["words"] for m in r["models"].values() if "lines" in m["same_typist"]["words"]), None)
    if w is None:
        return []
    return [f"Word accuracy and CER are scored on {w['lines']} natural-prose lines; "
            f"{w['lines_skipped']} lines of the letter-flattened corpus ({', '.join(w['flat_corpora'])}) "
            "are left out (they train the per-key model, but they are word salad).", ""]
