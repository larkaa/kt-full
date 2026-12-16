#!/usr/bin/env python3
"""Write reports/phase0.md + reports/img/phase0_*.png from results/phase0.json.

Every number in the report comes from the JSON. Usage:
    python scripts/report_phase0.py [--results results/phase0.json] [--out reports]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
BANNER = ("> **SYNTHETIC DATA.** This report was generated from fake sessions "
          "(`tests/synth.py`) to exercise the pipeline. None of these numbers describe real hardware.\n")


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def num(x, fmt=".2f"):
    return "n/a" if x is None else format(x, fmt)


def plot_spectrogram(r, out: Path) -> None:
    sp = r["crosstalk"]["spectrogram"]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    m = ax.pcolormesh(sp["t_s"], sp["f_hz"], np.array(sp["db"]), shading="auto", cmap="magma")
    ax.set(xlabel="time in sweep session (s)", ylabel="IMU frequency (Hz)",
           title="IMU spectrogram during the motor sweep (|a|, high-passed)")
    fig.colorbar(m, ax=ax, label="dB")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_crosstalk(r, out: Path) -> None:
    c = r["crosstalk"]
    ok = [s for s in c["steps"] if s["ok"]]
    fig, ax = plt.subplots(figsize=(9, 4))
    if ok:
        mat = np.array([s["excess_db"] for s in ok])
        m = ax.pcolormesh(c["freqs_hz"], np.arange(len(ok)), mat, shading="auto", cmap="viridis")
        ax.set_yticks(np.arange(len(ok))[::3], [f"{s['f_hz']:.0f}" for s in ok][::3])
        fig.colorbar(m, ax=ax, label="excess over rest (dB)")
    ax.set(xlabel="IMU frequency (Hz)", ylabel="motor tone (Hz)",
           title="Motor tone → IMU response (excess power over rest)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_spectra(r, out: Path) -> None:
    c = r["crosstalk"]
    f = np.array(c["freqs_hz"])
    ok = [s for s in c["steps"] if s["ok"]]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(f, c["key_excess_db"], label="keystroke (mean of key-down windows)")
    if ok:
        ax.plot(f, np.max([s["excess_db"] for s in ok], axis=0), label="motor (max over tones)")
    ax.axhline(c["threshold_db"], color="grey", ls="--", lw=1, label="overlap threshold")
    for b in c["overlap_bands"]:
        ax.axvspan(b["lo_hz"] - 1, b["hi_hz"] + 1, color="red", alpha=0.15)
    ax.set(xlabel="IMU frequency (Hz)", ylabel="excess over rest (dB)",
           title="Where keystrokes and motor both show up (shaded = overlap)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def bands_table(c) -> str:
    if not c["overlap_bands"]:
        return ("No IMU band has both keystroke energy and motor energy "
                f"≥ {c['threshold_db']:.0f} dB over rest. **On this data, jamming cannot work.**\n")
    rows = ["| IMU band (Hz) | keystroke excess (dB) | motor excess (dB) | motor tones reaching it (Hz) |",
            "|---|---|---|---|"]
    for b in c["overlap_bands"]:
        tones = ", ".join(f"{x:.0f}" for x in b["motor_hz"])
        rows.append(f"| {b['lo_hz']:.0f}–{b['hi_hz']:.0f} | {b['key_excess_db']:.1f} | "
                    f"{b['motor_excess_db']:.1f} | {tones} |")
    return "\n".join(rows) + "\n"


def sudo_line(s) -> str:
    if not s.get("checked"):
        return "not checked"
    need = "yes" if s["sudo_required"] else "no"
    return f"{need} (unprivileged 2 s capture got {s['unprivileged_samples']} samples)"


IMU_MIN_HZ = 100.0
COMPARABLE_DB = 3.0  # motor within this many dB of the keystroke excess counts as "yes"


def crosstalk_level(c) -> str:
    bands = c["overlap_bands"]
    if not bands:
        return "no"
    if any(b["motor_excess_db"] >= b["key_excess_db"] - COMPARABLE_DB for b in bands):
        return "yes"
    return "partial"


def tones_reaching(c) -> int:
    return sum(1 for s in c["steps"] if s["ok"] and s["max_excess_db"] >= c["threshold_db"])


def attack_signal(k) -> bool:
    pk = k["per_key"]
    best = max(pk["balanced"], k["linear"]["balanced"])
    return best >= 2 * pk["uniform_chance"] or k["hand"]["acc"] >= k["hand"]["chance"] + 0.05


def gate(r) -> dict:
    """Gate verdict, derived by rule from the JSON (rules printed in the report)."""
    t, c, k = r["timing"], r["crosstalk"], r["knn"]
    level = crosstalk_level(c)
    return {"imu": t["samples"] > 0 and t["rate_hz"] >= IMU_MIN_HZ,
            "motor": len(c["steps"]) > 0 and c["steps_ok"] == len(c["steps"]),
            "crosstalk": level, "jamming": level == "yes", "attack": attack_signal(k)}


def yn(b) -> str:
    return "yes" if b else "no"


def next_steps(v) -> list[str]:
    out = []
    if not v["imu"]:
        return ["- The IMU gate failed: stop here; nothing else in the bench can run."]
    out.append("- Phase 1 (attack pipeline): go. The typing session carries per-key and hand information above chance."
               if v["attack"] else
               "- Phase 1 (attack pipeline): the quick models are not above chance; run it only as a negative-result check.")
    if v["jamming"]:
        out.append("- Phase 2 jamming: go, with `noise`/`burst`/`sync` tones restricted to the overlap bands above.")
    else:
        out.append("- Phase 2 jamming: per the spec, jamming cannot mask keystrokes on this machine "
                   "(the motor's energy in the IMU is far below a keystroke's, or absent). Move the effort to the "
                   "alternative defenses (Phase 3: `whoreads`, `leakcheck`, physical damping). Optionally keep one "
                   "jamming mode as a measured negative result, so the README can show it.")
    out.append("- Owner (O2): confirm or override this verdict, and decide whether any jamming mode stays in scope.")
    return out


def gate_section(r) -> list[str]:
    v, c = gate(r), r["crosstalk"]
    reach = f"{tones_reaching(c)}/{len(c['steps'])} sweep tones raise any IMU band ≥ {c['threshold_db']:.0f} dB over rest"
    return [
        "## Gate verdict", "",
        "| check | result |", "|---|---|",
        f"| IMU OK (streams, ≥ {IMU_MIN_HZ:.0f} Hz) | {yn(v['imu'])} |",
        f"| motor OK (every sweep tone accepted) | {yn(v['motor'])} |",
        f"| crosstalk overlap with keystroke bands | {v['crosstalk']} ({reach}) |",
        f"| **jamming viable** | **{yn(v['jamming'])}** |",
        f"| attack signal above chance | {yn(v['attack'])} |", "",
        "Rules: crosstalk is *yes* if some overlap band has motor excess within "
        f"{COMPARABLE_DB:.0f} dB of the keystroke excess, *partial* if overlap bands exist but the motor is weaker, "
        "*no* if there is no overlap band. Jamming is viable only on *yes*. Attack signal: best per-key balanced "
        "accuracy ≥ 2× uniform chance, or hand accuracy ≥ chance + 5 points.", "",
        "Next steps:", "", *next_steps(v), "",
    ]


def detection_rows(d) -> list[str]:
    if not d.get("curve"):
        return []
    picks = ", ".join(f"k={p['k']:g}/{p['refractory_ms']:.0f} ms" for p in d["picks"])
    out = ["Detector setting chosen per fold on the other 4 time blocks (by F1): " + picks + ".", "",
           "Operating curve on the whole session (for reading, not for the headline):", "",
           "| k (×MAD) | refractory (ms) | precision | recall | F1 |", "|---|---|---|---|---|"]
    out += [f"| {c['k']:g} | {c['refractory_ms']:.0f} | {pct(c['precision'])} | {pct(c['recall'])} | {pct(c['f1'])} |"
            for c in d["curve"]]
    return out + [""]


def errors_section(r) -> list[str]:
    e, k = r.get("typing_errors"), r["knn"]
    if not e:
        return []
    b, bs = e["by_status"], k.get("backspace", {})
    out = [
        "## 5. Typing errors and corrections", "",
        "Each key-down is replayed like a text field and compared with the prompt "
        "(`keytremor/edits.py`). Labels are always the key physically pressed.", "",
        "| metric | value |", "|---|---|",
        f"| physical keystrokes (auto-repeats excluded) | {e['keystrokes']} ({e['auto_repeats']} auto-repeats) |",
        f"| backspace presses | {b['backspace']} |",
        f"| mistakes corrected (typed wrong, then erased) | {b['fixed']} |",
        f"| right characters erased along with a correction | {b['erased']} |",
        f"| mistakes left uncorrected | {b['typo']} |",
        f"| error rate (corrected + uncorrected) / uncorrected | {pct(e['error_rate'])} / {pct(e['uncorrected_rate'])} |",
        f"| lines where the replay can't be trusted (arrows, word-delete, paste) | {e['unreliable_lines']} of {e['lines']} |",
        f"| attack sees backspace: recall / precision | {pct(bs.get('recall'))} / {pct(bs.get('precision'))} (n={bs.get('n', 0)}) |",
        "",
        "kNN per-key top-1 by keystroke type:", "",
        "| keystroke type | n | top-1 |", "|---|---|---|",
    ]
    out += [f"| {s} | {v['n']} | {pct(v['top1'])} |" for s, v in k.get("by_status", {}).items()]
    return out + [""]


def render(r) -> str:
    t, n, k = r["timing"], r["noise_floor"], r["knn"]
    d, e, c = r["detection"], r["keystroke_energy"], r["crosstalk"]
    std = n["std_g"]
    lines = ["# Phase 0: feasibility report", ""]
    if r["synthetic"]:
        lines += [BANNER]
    lines += gate_section(r)
    lines += [
        f"Generated {r['generated']} by `scripts/report_phase0.py` from `results/phase0.json`.",
        f"Machine: {r['machine']}, {r['os']}. Sessions: "
        + ", ".join(f"{k_}=`{v}`" for k_, v in r["sessions"].items()) + ".", "",
        "## 1. IMU stream", "",
        "| metric | value |", "|---|---|",
        f"| sample rate | {t['rate_hz']:.1f} Hz |",
        f"| sample interval median / p99 / max | {t['dt_ms']['median']:.3f} / {t['dt_ms']['p99']:.3f} / {t['dt_ms']['max']:.3f} ms |",
        f"| noise floor at rest, std x / y / z | {1e3 * std['x']:.3f} / {1e3 * std['y']:.3f} / {1e3 * std['z']:.3f} mg |",
        f"| sudo required | {sudo_line(r['sudo'])} |", "",
        "## 2–3. Motor sweep and crosstalk", "",
        f"{c['steps_ok']}/{len(c['steps'])} sweep tones were accepted by the motor (through the safety governor).",
        f"Isolated keystrokes: median peak SNR {num(e['snr_db_median'], '.1f')} dB over the rest floor "
        f"(min {num(e['snr_db_min'], '.1f')} dB, n={e['n']}).", "",
        "![spectrogram](img/phase0_spectrogram.png)", "",
        "![crosstalk](img/phase0_crosstalk.png)", "",
        "![spectra](img/phase0_spectra.png)", "",
        bands_table(c),
        "## 4. Typing session", "",
        "| metric | value |", "|---|---|",
        f"| keystroke detection precision / recall / F1 (blocked CV) | {pct(d['precision'])} / {pct(d['recall'])} / {pct(d['f1'])} (n={d['truth']}) |",
        f"| detection latency (median, detection − key-down) | {num(d['latency_ms_median'], '.1f')} ms |",
        *([] if d["latency_ms_median"] is None or d["latency_ms_median"] >= 0 else [
            "| ↳ negative latency | the chassis moves before the key-down event: the finger lands and the "
            "keycap travels before the switch registers |"]),
        f"| kNN per-key top-1 / balanced ({k['per_key']['classes']} of {k['per_key'].get('classes_total', k['per_key']['classes'])} classes present, {k['per_key']['folds']} time-blocked folds) | {pct(k['per_key']['top1'])} / {pct(k['per_key'].get('balanced'))} (n={k['per_key']['n']}) |",
        f"| linear model on raw waveform, top-1 / balanced | {pct(k.get('linear', {}).get('top1'))} / {pct(k.get('linear', {}).get('balanced'))} |",
        f"| chance: majority class / uniform | {pct(k['per_key']['chance'])} / {pct(k['per_key'].get('uniform_chance'))} |",
        f"| left vs right hand, kNN / linear | {pct(k['hand']['acc'])} / {pct(k['hand'].get('acc_linear'))} (chance {pct(k['hand']['chance'])}, n={k['hand']['n']}) |", "",
        "Top-1 is dominated by the most common key (space); balanced accuracy (mean per-class recall) "
        "is the fairer number against uniform chance. Both models are fixed in advance; nothing was tuned on these folds.", "",
        *detection_rows(d),
        *errors_section(r),
    ]
    return "\n".join(lines)


def main(results: Path, out: Path) -> Path:
    r = json.loads(Path(results).read_text())
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    plot_spectrogram(r, img / "phase0_spectrogram.png")
    plot_crosstalk(r, img / "phase0_crosstalk.png")
    plot_spectra(r, img / "phase0_spectra.png")
    md = out / "phase0.md"
    md.write_text(render(r))
    return md


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=REPO / "results" / "phase0.json")
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    a = ap.parse_args()
    print(f"wrote {main(a.results, a.out)}")
