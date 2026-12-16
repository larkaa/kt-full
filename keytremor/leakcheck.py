"""`keytremor leakcheck`: a one-minute self-test of how much this Mac's accelerometer leaks.

You type a few short prompt lines (about 60 s). The tool records the IMU and your key events,
then measures, on that recording alone:
- keystroke detection: how many key presses an energy detector finds from the IMU
  (threshold picked on other time blocks, phase0.detection);
- left vs right hand: kNN accuracy on held-out time blocks, against chance;
- exact key: the same for all 31 keys (a hint only: one minute is little training data).
and prints a plain-language verdict. The recording goes to a temporary folder and is deleted,
unless --keep stores it under data/.

Pass --shield <mode> to run that shield mode during the check (in-process, through the
SafetyGovernor) and see what it changes on your machine.

    keytremor leakcheck [--sudo] [--lines 4] [--shield noise] [--keep]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from keytremor import corpus, dataset, imu, keys, phase0, record

LINES = 4
FIRST_PROMPT = "the quick brown fox"  # pangrams: every letter in a few lines
MIN_KEYS = 30
HIGH = {"recall": 0.8, "hand_lift": 0.15}
LOW = {"recall": 0.5, "hand_lift": 0.05}
VERDICTS = {
    "high": "HIGH LEAK. Any process that can read the accelerometer (today: one running as root) "
            "can tell when you type and, often, with which hand. Treat typing on this setup as "
            "observable. Try a softer surface or a shield mode, then run leakcheck again.",
    "moderate": "SOME LEAK. Typing shows up in the accelerometer, but it is only partly "
                "readable. A model trained on more of your typing would likely do better than "
                "this one-minute test.",
    "low": "LOW LEAK. In this test the accelerometer gave little away: keystrokes were hard to "
           "find and the hand guess was close to chance.",
    "unreadable": "NO DATA. The accelerometer could not be read (try --sudo). Without root, "
                  "this is also what other unprivileged apps get.",
    "short": f"NOT ENOUGH TYPING. Fewer than {MIN_KEYS} key presses were recorded; run it again "
             "and type every line.",
}


def first_line(corpus_id: str = corpus.DEFAULT_ID) -> int:
    lines = corpus.prompts(corpus.load(corpus_id))
    return next((i for i, s in enumerate(lines) if FIRST_PROMPT in s), 0)


def analyze(sess: dataset.Session) -> dict:
    n = len(keys.keydowns(sess.keys))
    out = {"keystrokes": n, "imu_samples": len(sess.imu), "seconds": None,
           "detection": None, "hand": None, "per_key": None}
    if len(sess.imu) > 1:
        out["seconds"] = (int(sess.imu["t_ns"][-1]) - int(sess.imu["t_ns"][0])) / 1e9
    if len(sess.imu) < 2 or imu.sample_rate(sess.imu) <= 0 or n < MIN_KEYS:
        return out
    d = phase0.detection(sess)
    out["detection"] = {k: d[k] for k in ("precision", "recall", "f1")}
    k = phase0.knn(sess)
    out["hand"] = k["hand"]
    out["per_key"] = k["per_key"]
    return out


def verdict(r: dict) -> str:
    if r["imu_samples"] < 2:
        return "unreadable"
    if r["detection"] is None:
        return "short"
    recall = r["detection"]["recall"]
    lift = r["hand"]["acc"] - r["hand"]["chance"]
    if recall >= HIGH["recall"] and lift >= HIGH["hand_lift"]:
        return "high"
    if recall < LOW["recall"] and lift < LOW["hand_lift"]:
        return "low"
    return "moderate"


def pct(x) -> str:
    return f"{100 * x:.0f}%"


def summary(r: dict, meta: dict) -> str:
    v = verdict(r)
    out = [f"keytremor leakcheck · {r['keystrokes']} key presses"
           + (f" in {r['seconds']:.0f} s" if r["seconds"] else "")
           + f" · {meta.get('os', '?')} · {meta.get('machine', '?')} · surface {meta.get('surface', '?')}"
           + f" · shield {meta.get('shield', 'none')}"]
    if r["detection"]:
        d, h, k = r["detection"], r["hand"], r["per_key"]
        out += [f"  Keystrokes found from the IMU: {pct(d['recall'])} of key presses "
                f"(precision {pct(d['precision'])})",
                f"  Left vs right hand:            {pct(h['acc'])} correct (chance {pct(h['chance'])}, "
                f"{h['n']} keys)",
                f"  Exact key, 31 classes:         {pct(k['top1'])} correct (chance {pct(k['chance'])}; "
                "one minute of data, a lower bound)"]
    out += ["", f"Verdict: {VERDICTS[v]}",
            f"(high: ≥{pct(HIGH['recall'])} found and hand ≥{pct(HIGH['hand_lift'])} over chance; "
            f"low: <{pct(LOW['recall'])} found and hand <{pct(LOW['hand_lift'])} over chance)"]
    return "\n".join(out)


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sudo", action="store_true", help="run kt-imu through sudo")
    p.add_argument("--lines", type=int, default=LINES, help="prompt lines to type")
    p.add_argument("--surface", choices=record.SURFACES, default="desk")
    p.add_argument("--shield", default="none", choices=record.SHIELDS,
                   help="run this shield mode during the check")
    p.add_argument("--keep", action="store_true", help="keep the recording under data/")


def run(args, root: Path) -> int:
    rec_args = SimpleNamespace(typist="leakcheck", surface=args.surface, shield=args.shield,
                               corpus=corpus.DEFAULT_ID, session=None, first_line=first_line(),
                               lines=args.lines, seconds=0.0, note="leakcheck", sudo=args.sudo,
                               root=root, shield_seed=None)
    d = record.run(rec_args, imu.helper_cmd(binary=True, sudo=args.sudo), [str(record.KEYTAP)])
    sess = dataset.load_session(d)
    print("\n" + summary(analyze(sess), sess.meta))
    if args.keep:
        print(f"\nsaved {d}")
    return 0


def main(args) -> int:
    for helper in (imu.HELPER, record.KEYTAP):
        if not helper.exists():
            print(f"missing {helper}; run `make helpers`", file=sys.stderr)
            return 1
    if not record.check_keytap():
        return 3
    if args.sudo and subprocess.run(["sudo", "-v"]).returncode != 0:
        return 1
    print(f"leakcheck: type the {args.lines} lines below (about a minute). Nothing leaves this Mac.")
    if args.keep:
        return run(args, dataset.DATA_ROOT)
    with tempfile.TemporaryDirectory(prefix="keytremor-leakcheck-") as tmp:
        return run(args, Path(tmp))

