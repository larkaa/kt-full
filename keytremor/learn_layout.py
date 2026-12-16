"""`keytremor learn-layout`: rebuild the keycode→character table from a recorded session.

Why this is needed rather than a good keyboard diagram: the built-in `fr-azerty` table is a guess
assembled from photographs and vendor docs, and it disagrees with itself between macOS and Windows,
between ISO and ANSI, and between the classic AZERTY and the 2019 NF standard. `keytremor.layout.UNVERIFIED`
lists the entries that are not trustworthy -- which is most of the symbols, i.e. exactly the characters
a password is made of.

A recorded session already contains the answer. `kt-keytap` writes the typed character next to every
keycode, so typing a known text once turns the layout table from an assumption into a measurement.
This command reads those rows, groups them by (keycode, modifier layer) and reports where the built-in
table disagrees.

    keytremor learn-layout data/sessions/<dir> --write my-mac
    keytremor --layout my-mazerty ...        # or LAYOUT=my-mazerty in the environment
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from keytremor import dataset, keys, layout as L

LAYOUT_DIR = dataset.DATA_ROOT / "layouts"


def add_args(parser) -> None:
    parser.add_argument("session", nargs="+", help="session dir(s) or keys.csv file(s)")
    parser.add_argument("--layout", default=None,
                        help="layout the sessions were typed on (default: detect per session)")
    parser.add_argument("--write", metavar="NAME", help="write data/layouts/NAME.json")
    parser.add_argument("--json", action="store_true", help="machine-readable output")


def keys_files(specs: list[str]) -> list[Path]:
    out = []
    for spec in specs:
        p = Path(spec)
        if p.is_dir():
            f = p / dataset.KEYS_FILE
            if not f.exists():
                raise SystemExit(f"{p}: no {dataset.KEYS_FILE}")
            out.append(f)
        elif p.exists():
            out.append(p)
        else:
            raise SystemExit(f"no such session: {spec}")
    return out


def observe(paths: list[Path], layout: str | None) -> tuple[dict[tuple[int, int], dict[str, int]],
                                                           dict[int, int], list[str]]:
    """(keycode, layer) -> {char: count}, keycode -> times seen, layouts detected.

    The typed-character column is ground truth; the modifier layer comes from the shift/option state
    tracked by `keys.parse_rows`, so `Shift+2` on AZERTY lands in layer 1 of the `é` key and not in
    some other key's layer 0.
    """
    obs: dict[tuple[int, int], dict[str, int]] = {}
    seen: dict[int, int] = {}
    two_mods: dict[str, int] = {}
    detected: list[str] = []
    for path in paths:
        rows = list(csv.reader(path.read_text().splitlines()))
        lay = layout or keys.detect_layout(rows)
        detected.append(lay)
        events = keys.parse_rows(rows, lay)
        # t_ns -> typed char, for the rows that have one
        chars = {}
        for row in rows:
            if len(row) > 3 and row[1] == "down" and row[3]:
                try:
                    chars[int(row[0])] = row[3]
                except ValueError:
                    pass
        for ev in events:
            if not ev["down"]:
                continue
            code, mods = int(ev["keycode"]), int(ev["mods"])
            ch = chars.get(int(ev["t_ns"]))
            if not ch or len(ch) != 1:
                continue  # control keys and dead-key composites carry no single character
            if keys.key_id(code) in keys.MODIFIER_KEYS:
                continue  # a modifier press is state, not a character: it has no layer to learn
            # The class space has three layers (plain / shift / option). A character that needs
            # Option AND Shift -- macOS French puts `[ ] { } |` there -- has no layer to be stored in,
            # so it is counted separately instead of being folded into layer 2 and believed.
            if (mods & keys.M_OPTION) and (mods & keys.M_SHIFT):
                two_mods[ch] = two_mods.get(ch, 0) + 1
                continue
            layer = 2 if mods & keys.M_OPTION else (1 if mods & keys.M_SHIFT else 0)
            seen[code] = seen.get(code, 0) + 1
            cell = obs.setdefault((code, layer), {})
            cell[ch] = cell.get(ch, 0) + 1
    if two_mods:
        print(f"note: {sum(two_mods.values())} characters need Option+Shift, which the three-layer "
              f"class space cannot express: "
              + " ".join(f"{c!r}×{n}" for c, n in sorted(two_mods.items())))
    return obs, seen, detected


def compare(obs: dict, layout: str) -> list[dict]:
    """One record per (keycode, layer) the session observed, with the built-in table's answer."""
    out = []
    for (code, layer), chars in sorted(obs.items()):
        kid = L.KEYCODE_NAMES.get(code)
        best = max(chars, key=chars.get)
        conflict = len(chars) > 1
        claimed = ""
        if kid:
            glyphs = L.all_glyphs(kid, layout)
            claimed = glyphs[layer] if layer < len(glyphs) else ""
        out.append({"keycode": code, "key": kid, "layer": layer, "observed": best,
                    "counts": chars, "conflict": conflict, "builtin": claimed,
                    "agree": (not conflict) and claimed == best})
    return out


def table_from(obs: dict) -> dict[str, list[str]]:
    """keycode -> [plain, shift, option], most-observed character per cell, "" where unobserved."""
    out: dict[str, list[str]] = {}
    for (code, layer), chars in obs.items():
        cell = out.setdefault(str(code), ["", "", ""])
        cell[layer] = max(chars, key=chars.get)
    return out


def main(args) -> int:
    paths = keys_files(args.session)
    obs, seen, detected = observe(paths, args.layout)
    layout = args.layout or (detected[0] if detected else keys.DEFAULT_LAYOUT)
    rows = compare(obs, layout)
    if args.json:
        print(json.dumps({"layout": layout, "sessions": [str(p) for p in paths],
                          "observations": rows, "table": table_from(obs)}, indent=1,
                         ensure_ascii=False))
    else:
        print(f"{len(paths)} session(s), layout {layout}, {len(seen)} distinct keycodes, "
              f"{sum(seen.values())} typed characters observed\n")
        bad = [r for r in rows if not r["agree"]]
        for r in rows:
            mark = "  ok" if r["agree"] else ("  CONFLICT" if r["conflict"] else "  DIFFERS")
            print(f"  {r['keycode']:>4} L{r['layer']} {str(r['key']):<18} "
                  f"typed {r['observed']!r:<6} built-in {r['builtin']!r:<6}{mark}")
            if r["conflict"]:
                print(f"        same key+layer typed {r['counts']}")
        never = sorted(set(keys.LAYOUT_KEYCODES[layout]) - set(seen))
        if never:
            print(f"\nnever typed in these sessions ({len(never)}): "
                  + " ".join(str(c) for c in never))
        print(f"\n{len(rows) - len([r for r in rows if not r['agree']])}/{len(rows)} cells agree "
              f"with the built-in table")
        if any(r["key"] is None for r in rows):
            print("note: some observed keycodes are not in keytremor.layout.KEYCODE_NAMES at all "
                  "-- add them before trusting a model on this board")
    if args.write:
        LAYOUT_DIR.mkdir(parents=True, exist_ok=True)
        dest = LAYOUT_DIR / f"{args.write}.json"
        dest.write_text(json.dumps({"layout": layout, "keys": table_from(obs)}, indent=1,
                                   ensure_ascii=False) + "\n")
        print(f"wrote {dest}")
    return 0
