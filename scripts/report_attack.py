#!/usr/bin/env python3
"""Write reports/attack.md + reports/img/attack_*.png from results/attack.json.

Every number in the report comes from the JSON. Usage:
    python scripts/report_attack.py [--results results/attack.json] [--out reports]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import report_attack_extra as rx  # noqa: E402
import report_efficiency  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CLASSES = list("abcdefghijklmnopqrstuvwxyz") + ["␣", ".", ",", "⏎", "⌫"]
BANNER = ("> **SYNTHETIC DATA.** This report was generated from fake sessions "
          "(`tests/synth.py`) to exercise the pipeline. None of these numbers describe real hardware.\n")
SCHEMES = {
    "leave-one-session-out": "each session is tested by a model trained on the same typist's other sessions",
    "blocked-within-session": "only one session per typist: it is cut into 5 contiguous time blocks, "
                              "each tested by a model trained on the other 4 (weaker than holding out a session)",
}


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def plot_learning_curve(r, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, m in r["models"].items():
        c = m["learning_curve"]
        n = [p["train_keystrokes"] for p in c]
        ax.plot(n, [100 * p["top1"] for p in c], "o-", label=f"{name} top-1")
        ax.plot(n, [100 * p["balanced"] for p in c], "s--", label=f"{name} balanced")
    first = next(iter(r["models"].values()))["same_typist"]["overall"]
    ax.axhline(100 * first["uniform_chance"], color="grey", ls=":", lw=1, label="uniform chance")
    ax.set(xscale="log", xlabel="training keystrokes per fold", ylabel="accuracy (%)",
           title="Learning curve (same-typist folds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_confusion(m, name, out: Path) -> None:
    c = np.array(m["same_typist"]["confusion"], float)
    rows = c.sum(axis=1, keepdims=True)
    norm = np.divide(c, rows, out=np.zeros_like(c), where=rows > 0)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, fontsize=7)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=7)
    ax.set(xlabel="predicted", ylabel="true key", title=f"{name}: confusion (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def best_model(r) -> str:
    return max(r["models"], key=lambda k: r["models"][k]["same_typist"]["overall"]["balanced"])


def key_table(r, part: str) -> list[str]:
    out = ["| model | n | top-1 | top-3 | balanced | majority chance | uniform chance |",
           "|---|---|---|---|---|---|---|"]
    for name, m in r["models"].items():
        k = m[part]["overall"]
        out.append(f"| {name} | {k['n']} | {pct(k['top1'])} | {pct(k['top3'])} | {pct(k['balanced'])} "
                   f"| {pct(k['chance'])} | {pct(k['uniform_chance'])} |")
    return out + [""]


def words_table(r, part: str, lm: bool) -> list[str]:
    """Word accuracy (higher is better) and character error rate (lower is better) per decoder:
    raw top-1 keys, the character beam, and the word-level decoder."""
    if not lm:
        out = ["| model | words | word accuracy, raw |", "|---|---|---|"]
        return out + [f"| {n} | {m[part]['words']['words']} | {pct(m[part]['words']['raw'])} |"
                      for n, m in r["models"].items()] + ["", "LM not built yet.", ""]
    out = ["| model | words | word acc, raw | word acc, char beam | word acc, word LM "
           "| CER, raw | CER, char beam | CER, word LM |", "|---|---|---|---|---|---|---|---|"]
    for name, m in r["models"].items():
        w = m[part]["words"]
        out.append(f"| {name} | {w['words']} | {pct(w['raw'])} | {pct(w.get('lm_chars'))} | {pct(w['lm'])} "
                   f"| {pct(w.get('cer'))} | {pct(w.get('cer_lm_chars'))} | {pct(w.get('cer_lm'))} |")
    return out + [""]


def surface_table(r) -> list[str]:
    out = ["| model | surface | n | top-1 | balanced |", "|---|---|---|---|---|"]
    for name, m in r["models"].items():
        for s, k in m["same_typist"]["by_surface"].items():
            out.append(f"| {name} | {s} | {k['n']} | {pct(k['top1'])} | {pct(k['balanced'])} |")
    return out + [""]


def status_table(r) -> list[str]:
    names = list(r["models"])
    statuses = list(next(iter(r["models"].values()))["same_typist"]["by_status"])
    out = ["| keystroke type | n | " + " | ".join(f"{n} top-1" for n in names) + " |",
           "|---|---|" + "---|" * len(names)]
    for s in statuses:
        cells = [pct(r["models"][n]["same_typist"]["by_status"][s]["top1"]) for n in names]
        n = r["models"][names[0]]["same_typist"]["by_status"][s]["n"]
        out.append(f"| {s} | {n} | " + " | ".join(cells) + " |")
    out += ["", "| model | backspace recall | backspace precision | enter recall | enter precision |",
            "|---|---|---|---|---|"]
    for name, m in r["models"].items():
        b, e = m["same_typist"]["backspace"], m["same_typist"]["enter"]
        out.append(f"| {name} | {pct(b['recall'])} (n={b['n']}) | {pct(b['precision'])} "
                   f"| {pct(e['recall'])} (n={e['n']}) | {pct(e['precision'])} |")
    return out + [""]


def curve_section(r) -> list[str]:
    out = ["| model | fraction | training keystrokes | top-1 | balanced |", "|---|---|---|---|---|"]
    for name, m in r["models"].items():
        for p in m["learning_curve"]:
            out.append(f"| {name} | {100 * p['fraction']:.0f}% | {p['train_keystrokes']:.0f} "
                       f"| {pct(p['top1'])} | {pct(p['balanced'])} |")
    out += ["", f"Rule: if balanced accuracy gains less than {r['plateau_rule_pp']:.1f} points from 50% to "
            "100% of the training data, the curve has levelled off; otherwise more data still helps.", ""]
    for name, m in r["models"].items():
        p = m["plateau"]
        if p.get("verdict"):
            out.append(f"- **{name}: {p['verdict']}** (+{p['gain_pp_50_to_100']:.1f} points from 50% to 100%).")
    return out + ["", "![learning curve](img/attack_learning_curve.png)", ""]


def cross_section(r) -> list[str]:
    if not r["cross_typist_folds"]:
        return [f"Only one typist ({', '.join(r['typists'])}): no cross-typist result.", ""]
    return ["Train on every other typist, test on the held-out one "
            f"({len(r['cross_typist_folds'])} folds).", "", *key_table(r, "cross_typist"),
            *words_table(r, "cross_typist", r["lm_available"])]


def sessions_table(r) -> list[str]:
    out = ["| session | typist | surface | keystrokes |", "|---|---|---|---|"]
    out += [f"| `{s['id']}` | {s['typist']} | {s['surface']} | {s['keystrokes']} |" for s in r["sessions"]]
    return out + [""]


MIN_SESSIONS_PER_SURFACE = 3  # the spec asks for >=3 sessions on each surface


def limitations(r) -> list[str]:
    counts: dict[str, int] = {}
    for s in r["sessions"]:
        counts[s["surface"]] = counts.get(s["surface"], 0) + 1
    out = []
    for surface, n in sorted(counts.items()):
        if n < MIN_SESSIONS_PER_SURFACE:
            others = sum(c for k, c in counts.items() if k != surface)
            out.append(f"- **{surface}: only {n} session{'s' if n != 1 else ''}** (the protocol asks for "
                       f"{MIN_SESSIONS_PER_SURFACE}). Its held-out test used a model trained {'only' if n == 1 else 'mostly'} on "
                       f"the {others} other-surface session{'s' if others != 1 else ''}, so the {surface} row "
                       "measures cross-surface transfer more than same-surface accuracy.")
    if len(r["typists"]) < 2:
        out.append("- **One typist.** Every number is same-typist; nothing here says how the attack "
                   "transfers to a stranger.")
    return (out or ["None flagged."]) + [""]


def selection_section(r) -> list[str]:
    s = r.get("selection")
    if not s:
        return ["Not run (`keytremor eval --no-select`).", ""]
    out = [f"Each outer fold picks one candidate using only its training sessions ({s['inner_k']} "
           f"session-disjoint inner folds, metric: {s['metric']} accuracy); the pick is retrained as a "
           f"{s['ensemble_seeds']}-seed ensemble and scored once on the held-out session. Candidate rows are "
           "single-seed scores on the same outer folds, for comparison only: choosing the best row would be "
           "tuning on the test folds.", "",
           "| Model | Top-1 | Top-3 | Balanced | Δ balanced vs baseline | Note |", "|---|---|---|---|---|---|"]
    for row in s["comparison"]:
        out.append(f"| {row['name']} | {pct(row['top1'])} | {pct(row['top3'])} | {pct(row['balanced'])} | "
                   f"{row['delta_balanced_pp']:+.1f} pp | {row['note']} |")
    picks = ", ".join(f"{f['test']} → {f['chosen']}" for f in s["folds"])
    return out + ["", f"Chosen per fold: {picks}.", ""]


def render(r, eff=None, extra=None) -> str:
    d = r["detection"]["overall"]
    best = best_model(r)
    lines = ["# Phase 1: attack report", ""]
    if r["synthetic"]:
        lines.append(BANNER)
    lines += [
        f"Generated {r['generated']} by `scripts/report_attack.py` from `results/attack.json`.",
        f"Machine: {r['machine']}, {r['os']}. Windows: {r['window_ms'][0]:.0f} ms before to "
        f"{r['window_ms'][1]:.0f} ms after each key-down, resampled to {r['rate_hz']:.0f} Hz, high-passed at 20 Hz.", "",
        "", *rx.summary(r, extra),
        "## Baseline vs best", "", *rx.baseline_table(r),
        "## Data", "", *sessions_table(r),
        f"Hold-out scheme: **{r['scheme']}**: {SCHEMES.get(r['scheme'], '')}.", "",
        "## Per-key accuracy (same typist)", "", *key_table(r, "same_typist"),
        "Top-1 is inflated by the most common key (space); balanced accuracy (mean per-class recall) "
        "is the number to compare with uniform chance. knn and cnn use a fixed recipe; `nested` picks its model "
        "on the training sessions only (next section). Nothing was tuned on these folds.", "",
        f"![confusion](img/attack_confusion_{best}.png)", "",
        "## Model selection (nested, by session)", "", *selection_section(r),
        "## Gyroscope ablation", "", *rx.gyro_section(extra),
        "## Paper-style score", "", *rx.paper_section(extra),
        "## Words", "",
        "Decoded backspaces erase the previous character before scoring; words are scored against "
        "the final typed text, lines cut at the true Enter keys. CER = character edits (Levenshtein) "
        "over typed characters. *Char beam*: character n-gram beam search. *Word LM*: a dynamic "
        "program that places word boundaries where the classifier's space/comma/period probability and "
        "the words on both sides agree, then picks each word from a word-frequency list built from "
        "public-domain Gutenberg novels (never from the typing corpus); unlisted words fall back to the "
        "top letters. LM weights were set on simulated classifier noise, not on these sessions.", "",
        *words_table(r, "same_typist", r["lm_available"]), *report_efficiency.words_note(r),
        "## Keystroke detection", "",
        f"Energy detector, threshold picked by blocked CV per session (see phase0): precision "
        f"{pct(d['precision'])}, recall {pct(d['recall'])}, F1 {pct(d['f1'])} (n={d['truth']}).", "",
        "## By surface", "", *surface_table(r),
        "## Typing errors and corrections", "", *status_table(r),
        "## Cross-typist", "", *cross_section(r),
        "## Learning curve", "", *curve_section(r),
    ]
    if eff is not None:
        lines += ["## Data-collection efficiency", "", *report_efficiency.section(eff)]
    lines += ["## Limitations", "", *limitations(r)]
    return "\n".join(lines)


def main(results: Path, out: Path, efficiency: Path | None = None, extra: Path | None = None) -> Path:
    r = json.loads(Path(results).read_text())
    ex = json.loads(Path(extra).read_text()) if extra and Path(extra).exists() else None
    eff = json.loads(Path(efficiency).read_text()) if efficiency and Path(efficiency).exists() else None
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(r, img / "attack_learning_curve.png")
    plot_confusion(r["models"][best_model(r)], best_model(r), img / f"attack_confusion_{best_model(r)}.png")
    md = out / "attack.md"
    md.write_text(render(r, eff, ex))
    return md


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=REPO / "results" / "attack.json")
    ap.add_argument("--efficiency", type=Path, default=REPO / "results" / "efficiency.json",
                    help="results (section skipped when the file does not exist)")
    ap.add_argument("--extra", type=Path, default=REPO / "results" / "attack_extra.json",
                    help="ablation results (sections say 'not run' when missing)")
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    a = ap.parse_args()
    print(f"wrote {main(a.results, a.out, a.efficiency, a.extra)}")
