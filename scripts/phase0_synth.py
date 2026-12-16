#!/usr/bin/env python3
"""Run the Phase 0 pipeline end to end on synthetic sessions (placeholder report, SYNTHETIC)."""

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))

import report_phase0  # noqa: E402
import synth  # noqa: E402

from keytremor import phase0  # noqa: E402


def main(results: Path = REPO / "results" / "phase0.json", reports: Path = REPO / "reports") -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        s = synth.write_phase0_sessions(Path(tmp))
        r = phase0.analyze(s["rest"], s["sweep"], s["typing"], s["isolated"], s["nosudo"])
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps(r, indent=1) + "\n")
    return report_phase0.main(results, reports)


if __name__ == "__main__":
    print(f"wrote {main()}")
