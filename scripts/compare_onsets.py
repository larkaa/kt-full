"""Compare permission-free HIDIdleTime key-downs with the keyboard tap's, live.

Runs bin/kt-keytap (ground truth, needs Input Monitoring) and bin/kt-hidtime (no permission)
side by side on the same mach_absolute_time clock while you type, then matches each tap
key-down to the nearest HID onset.

    .venv/bin/python scripts/compare_onsets.py            # type ~100 keys, then press Ctrl-C
    .venv/bin/python scripts/compare_onsets.py --seconds 60

Reports recall (tap key-downs that HID found), precision (HID onsets that match a real key),
and the timing difference HID - tap (median, spread, p95). Auto-repeat key-downs are ignored.
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from keytremor import hidtime  # noqa: E402

MATCH_MS = 50.0


def _reader(proc, sink):
    for line in proc.stdout:
        sink.append(line)


def tap_downs(lines) -> np.ndarray:
    import csv
    out = []
    for row in csv.reader(lines):
        if len(row) >= 6 and row[1] == "down" and row[5].strip() == "0":
            out.append(int(row[0]))
    return np.array(sorted(out), dtype=np.int64)


def match(tap: np.ndarray, hid: np.ndarray, win_ns: float):
    """Greedy one-to-one nearest match within win_ns. Returns (pairs dt_ns, unmatched tap, unmatched hid)."""
    used = np.zeros(len(hid), bool)
    dts, miss = [], 0
    for t in tap:
        if len(hid) == 0:
            miss += 1
            continue
        i = np.searchsorted(hid, t)
        best = None
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(hid) and not used[j] and abs(hid[j] - t) <= win_ns:
                if best is None or abs(hid[j] - t) < abs(hid[best] - t):
                    best = j
        if best is None:
            miss += 1
        else:
            used[best] = True
            dts.append(hid[best] - t)
    return np.array(dts, dtype=np.float64), miss, int((~used).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=0, help="stop after S seconds (default: Ctrl-C)")
    ap.add_argument("--keep-raw", action="store_true",
                    help="also save both raw streams next to --out (the tap file is a key log: do not commit)")
    ap.add_argument("--out", default=str(REPO / "results" / "compare_onsets.json"))
    a = ap.parse_args()

    tap_p = subprocess.Popen([str(REPO / "bin/kt-keytap")], stdout=subprocess.PIPE, text=True)
    hid_p = subprocess.Popen([str(REPO / "bin/kt-hidtime")], stdout=subprocess.PIPE, text=True)
    tap_l, hid_l = [], []
    for p, s in ((tap_p, tap_l), (hid_p, hid_l)):
        threading.Thread(target=_reader, args=(p, s), daemon=True).start()

    time.sleep(0.5)
    if tap_p.poll() is not None:
        print("kt-keytap exited: grant Input Monitoring to this terminal (needed for ground truth only).")
        hid_p.terminate()
        return 3
    print("Recording. Type normally (~100 keys, a sentence or two), avoid the trackpad. "
          + ("Stops by itself." if a.seconds else "Ctrl-C when done."))
    try:
        if a.seconds:
            time.sleep(a.seconds)
        else:
            signal.pause()
    except KeyboardInterrupt:
        pass
    for p in (tap_p, hid_p):
        p.terminate()
    for p in (tap_p, hid_p):
        p.wait(timeout=3)
    time.sleep(0.2)

    tap = tap_downs(tap_l)
    hid = np.sort(hidtime.onsets(hidtime.parse_lines(hid_l))).astype(np.int64)
    dt, miss, extra = match(tap, hid, MATCH_MS * 1e6)
    n = len(tap)
    if n == 0:
        print("No key-downs from the tap; nothing to compare.")
        return 1
    ms = dt / 1e6
    res = {
        "tap_keydowns": n, "hid_onsets": int(len(hid)), "matched": int(len(dt)),
        "recall": len(dt) / n, "precision": (len(dt) / len(hid)) if len(hid) else 0.0,
        "missed": miss, "extra": extra, "match_window_ms": MATCH_MS,
    }
    if len(ms):
        med = float(np.median(ms))
        res.update({
            "offset_median_ms": med,
            "abs_err_after_offset_median_ms": float(np.median(np.abs(ms - med))),
            "abs_err_after_offset_p95_ms": float(np.percentile(np.abs(ms - med), 95)),
            "abs_err_after_offset_max_ms": float(np.max(np.abs(ms - med))),
            "within_1ms": float(np.mean(np.abs(ms - med) <= 1)),
            "within_5ms": float(np.mean(np.abs(ms - med) <= 5)),
        })
    rows = hidtime.parse_lines(hid_l)
    kinds = hidtime.classify(rows)
    res["hid_resets_total"] = int(len(rows))
    res["hid_resets_by_kind"] = {k: int((kinds == k).sum()) for k in hidtime.KINDS}
    raw = Path(a.out).with_suffix("")
    if a.keep_raw:
      (raw.parent / (raw.name + "_tap.csv")).write_text("".join(tap_l))
      (raw.parent / (raw.name + "_hid.csv")).write_text("".join(hid_l))
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
