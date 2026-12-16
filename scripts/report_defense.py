#!/usr/bin/env python3
"""Write reports/defense.md + reports/img/defense_*.png from the defense bench's results.

Inputs (every number in the report comes from them):
  results/defense.json         keytremor eval --defense (attackers per mode, physical mitigations)
  results/costs.json           keytremor costs --mode <m> (loudness, CPU, battery, duty, annoyance)
  results/shield_latency.json  keytremor shield --latency-probe / --latency (sync timing)
  results/phase0.json          the Phase 0 crosstalk prior
Missing optional files become a "not measured yet" line. Usage:
    python scripts/report_defense.py [--results results] [--out reports]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_phase0 import COMPARABLE_DB, crosstalk_level  # noqa: E402

CONDITIONS = ("naive", "adaptive", "filtering")
BANNER = ("> **SYNTHETIC DATA.** This report was generated from fake sessions "
          "(`tests/synth_shield.py`) to exercise the pipeline. None of these numbers describe real hardware.\n")


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def stat(a, scale=100.0, unit="%"):
    """'mean ± std (min–max)' of an aggregate metric."""
    if not a:
        return "n/a"
    return (f"{scale * a['mean']:.1f}{unit} ± {scale * a['std']:.1f} "
            f"({scale * a['min']:.1f}–{scale * a['max']:.1f})")


def num(x, fmt="{:.1f}", none="n/a"):
    return none if x is None else fmt.format(x)


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# ---- plots -----------------------------------------------------------------------------------

def plot_modes(d, out: Path) -> None:
    modes = list(d["modes"])
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.25
    for i, c in enumerate(CONDITIONS):
        means, errs = [], []
        for m in modes:
            a = d["modes"][m]["models"][d["modes"][m]["attacker"]][c]["top1"] or {"mean": 0, "std": 0}
            means.append(100 * a["mean"])
            errs.append(100 * a["std"])
        ax.bar(np.arange(len(modes)) + (i - 1) * width, means, width, yerr=errs, capsize=3, label=c)
    for j, m in enumerate(modes):
        ch = d["modes"][m]["verdict"].get("chance")
        if ch:
            ax.hlines(100 * d["block_chance_x"] * ch, j - 1.5 * width, j + 1.5 * width, colors="k",
                      linestyles=":", label="2× chance" if j == 0 else None)
    base = baseline_top1(d)
    if base is not None:
        ax.axhline(100 * base, color="grey", ls="--", lw=1, label="shield off (adaptive LOSO)")
    ax.set_xticks(range(len(modes)), modes)
    ax.set(ylabel="per-key top-1 (%)", title="Attack accuracy per shield mode (mean ± std over sessions)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_physical(d, out: Path) -> None:
    surf = list(d["physical"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, c in enumerate(("naive", "adaptive")):
        vals = [(d["physical"][s]["models"][d["physical"][s]["attacker"]][c]["top1"] or {"mean": 0, "std": 0})
                for s in surf]
        ax.bar(np.arange(len(surf)) + (i - 0.5) * 0.35, [100 * v["mean"] for v in vals], 0.35,
               yerr=[100 * v["std"] for v in vals], capsize=3, label=c)
    ax.set_xticks(range(len(surf)), surf)
    ax.set(ylabel="per-key top-1 (%)", title="Physical damping: attack accuracy per surface")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# ---- sections --------------------------------------------------------------------------------

def baseline_top1(d):
    models = d["baseline"]["models"]
    vals = [m["top1"]["mean"] for m in models.values() if m.get("top1")]
    return max(vals) if vals else None


def prior(p0) -> list[str]:
    if not p0:
        return ["results/phase0.json not found: no Phase 0 prior.", ""]
    c = p0["crosstalk"]
    level = crosstalk_level(c)
    pool = sorted({f for b in c["overlap_bands"] for f in b["motor_hz"]})
    out = [f"Phase 0 crosstalk verdict: **{level}** (motor tones reaching a keystroke band: {len(pool)} of "
           f"{c['steps_ok']} sweep steps; *yes* needs the motor within {COMPARABLE_DB:.0f} dB of the keystroke excess)."]
    if c["overlap_bands"]:
        out += ["", "| IMU band | keystroke excess | motor excess |", "|---|---|---|"]
        out += [f"| {b['lo_hz']:.0f}–{b['hi_hz']:.0f} Hz | {b['key_excess_db']:.1f} dB | {b['motor_excess_db']:.1f} dB |"
                for b in c["overlap_bands"]]
    out += ["", "So the prior is that jamming " + ("can" if level == "yes" else "cannot") +
            " mask keystrokes on this machine. The modes below test that prior instead of assuming it.", ""]
    return out


def verdict_table(d) -> list[str]:
    out = ["| mode | attacker | adaptive top-1 | chance | top-1 ÷ chance | LM word accuracy | verdict | why |",
           "|---|---|---|---|---|---|---|---|"]
    for m, r in d["modes"].items():
        v = r["verdict"]
        a = r["models"][r["attacker"]]["adaptive"] if r["attacker"] else None
        flag = "" if r["enough_sessions"] else f" (fewer than {d['min_sessions']} sessions)"
        if v.get("filtering_recovers"):
            flag += "; the filtering attacker recovers above 2× chance"
        out.append(f"| {m} | {r['attacker']} | {stat(a and a['top1'])} | {pct(v.get('chance'))} "
                   f"| {num(v.get('top1_over_chance'), '{:.2f}×')} | {pct(v.get('lm_words'))} "
                   f"| **{v.get('verdict')}** | {v.get('why')}{flag} |")
    if d["missing_modes"]:
        out += ["", "Not recorded yet: " + ", ".join(d["missing_modes"]) + "."]
    return out + [""]


def mode_section(d, m, r) -> list[str]:
    s = r["shield"]
    out = [f"### {m}", "",
           f"Split: {r['scheme']}; {len(r['test_sessions'])} test sessions, naive model trained on "
           f"{len(r['clean_sessions'])} clean sessions. Filtering attacker: {r['filter']}."]
    if r.get("blanked_fraction") is not None:
        out.append(f"The decoy filter blanks {pct(r['blanked_fraction'])} of each test session's IMU samples.")
    out.append(f"Shield duty cycle while recording: {pct(s.get('duty_mean'))}; governor refusals {s['refused']}, "
               f"truncations {s['truncated']}.")
    det = r.get("detection") or {}
    if det:
        out.append(f"Keystroke detection F1 on the shielded test sessions: {pct(det['f1_mean'])} ± "
                   f"{100 * det['f1_std']:.1f}" + (" (segmentation is what decoys attack)." if m == "decoy" else "."))
    out += ["", "| model | attacker | top-1 | balanced | word acc. raw | word acc. LM |", "|---|---|---|---|---|---|"]
    for name, mr in r["models"].items():
        for c in CONDITIONS:
            a = mr[c]
            out.append(f"| {name} | {c} | {stat(a['top1'])} | {stat(a['balanced'])} "
                       f"| {stat(a['words_raw'])} | {stat(a['words_lm']) if d['lm_available'] else 'no LM'} |")
    return out + [""]


def latency_section(lat) -> list[str]:
    if not lat:
        return ["Not measured yet (`keytremor shield --latency-probe` then `--latency <sync session>`).", ""]
    out = []
    p = lat.get("probe")
    if p:
        out.append("At rest, actuation → IMU-visible: " + json.dumps(p.get("act_to_visible_ms")) + " ms.")
    s = lat.get("sync")
    if s:
        out += ["", "Sync session key-down → visible: " + json.dumps(s.get("key_to_visible_ms")) + " ms.", "",
                f"Verdict: **{s.get('verdict')}**", "", f"Rule: {s.get('rule', '')}"]
    return out + [""]


def costs_section(c) -> list[str]:
    if not c:
        return ["Not measured yet (`keytremor costs --mode <mode>`).", ""]
    modes = c["modes"]
    off = (modes.get("off") or {}).get("battery") or {}
    out = ["| mode | loudness over room floor | CPU (% of one core) | battery drain | drain over off | "
           "power | motor duty (motor.log) | annoyance (1–5) |", "|---|---|---|---|---|---|---|---|"]
    for m, e in modes.items():
        b = e.get("battery") or {}
        over = (b["drain_pct_per_h"] - off["drain_pct_per_h"]
                if b.get("drain_pct_per_h") is not None and off.get("drain_pct_per_h") is not None and m != "off" else None)
        out.append(f"| {m} | {num(e.get('db_over_floor'), '{:+.1f} dB')} | {num(e.get('cpu_pct_one_core'))} "
                   f"| {num(b.get('drain_pct_per_h'), '{:.1f} %/h')} | {num(over, '{:+.1f} %/h')} "
                   f"| {num(b.get('power_w'), '{:.2f} W')} | {pct(e.get('duty_motor_log'))} | {num(e.get('annoyance'), '{}')} |")
    notes = [f"- {m}: battery not measured ({e['battery']['why']})" for m, e in modes.items()
             if (e.get("battery") or {}).get("why")]
    notes += [f"- {m}: mic not measured ({e['mic_error']})" for m, e in modes.items() if e.get("mic_error")]
    return out + [""] + notes + ([""] if notes else [])


def physical_section(d) -> list[str]:
    if not d["physical"]:
        return ["No clean sessions per surface yet.", ""]
    out = ["Clean typing (shield off). *adaptive* = trained on the same surface (leave one session out); "
           "*naive* = trained on desk. Desk is the reference; the verdict rule is the same as for the shield modes.", "",
           "| surface | sessions | attacker | naive top-1 | adaptive top-1 | LM word accuracy | verdict |",
           "|---|---|---|---|---|---|---|"]
    for s, r in d["physical"].items():
        mr = r["models"][r["attacker"]] if r["attacker"] else {}
        flag = "" if r["enough_sessions"] else f" (fewer than {d['min_sessions']} sessions)"
        out.append(f"| {s} | {len(r['sessions'])} | {r['attacker']} | {stat((mr.get('naive') or {}).get('top1'))} "
                   f"| {stat((mr.get('adaptive') or {}).get('top1'))} | {stat((mr.get('adaptive') or {}).get('words_lm'))} "
                   f"| **{r['verdict'].get('verdict')}**{flag} |")
    return out + ["", "![physical](img/defense_physical.png)", ""]


def render(d, costs, lat, p0) -> str:
    lines = ["# Phase 2: defense report", ""]
    if d["synthetic"] or (costs or {}).get("synthetic"):
        lines.append(BANNER)
    base = d["baseline"]
    lines += [
        f"Generated {d['generated']} by `scripts/report_defense.py` from `results/defense.json`"
        + (", `results/costs.json`" if costs else "") + (", `results/shield_latency.json`" if lat else "") + ".",
        f"Machine: {d['machine']}, {d['os']}. Models: {', '.join(d['models_run'])}; the verdict uses the "
        "strongest one (highest adaptive top-1).", "",
        "## Prior from Phase 0", "", *prior(p0),
        "## Verdict rule", "", d["rule"], "",
        "## Verdicts", "", *verdict_table(d),
        f"Shield-off reference: {len(base['sessions'])} clean desk sessions, leave one session out, "
        f"best top-1 {pct(baseline_top1(d))}.", "",
        "![modes](img/defense_modes.png)", "",
        "## Per mode", "", *[x for m, r in d["modes"].items() for x in mode_section(d, m, r)],
        "## Sync latency", "", *latency_section(lat),
        "## Costs", "", *costs_section(costs),
        "## Physical mitigations", "", *physical_section(d),
    ]
    return "\n".join(lines)


def main(results: Path, out: Path) -> Path:
    d = json.loads((results / "defense.json").read_text())
    costs, lat, p0 = (load(results / f) for f in ("costs.json", "shield_latency.json", "phase0.json"))
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    if d["modes"]:
        plot_modes(d, img / "defense_modes.png")
    if d["physical"]:
        plot_physical(d, img / "defense_physical.png")
    md = out / "defense.md"
    md.write_text(render(d, costs, lat, p0))
    return md


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    a = ap.parse_args()
    print(f"wrote {main(a.results, a.out)}")
