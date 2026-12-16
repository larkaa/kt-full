"""Typing errors and corrections: label every key-down with what it did to the text.

kt-keytap logs physical key presses. This module replays them line by line (a line ends at
Enter) the way a text field would, then compares the result with the prompt the typist saw:

    ok          kept in the final text and matches the prompt
    typo        kept in the final text but wrong (an uncorrected mistake)
    fixed       a wrong character that was later erased with backspace (a corrected mistake)
    erased      a right character erased anyway (collateral of a correction)
    backspace   a backspace / forward-delete press
    enter       end of line
    nav         arrows, home/end, tab, escape...: cursor moved, the replay may be off
    other       keys that type nothing (function keys etc.)

Held keys: OS auto-repeats (rep=1) erase or type text like real presses, so the replay uses
them, but they are tagged `repeat` and never count as physical keystrokes.

The replay can't see Option/Cmd+Backspace (word delete), mouse edits or paste. When the
replayed line differs from what the prompt actually returned (`typed`, from prompts.jsonl),
the line is marked unreliable and its typo/fixed tags should be treated with care.
"""

from __future__ import annotations

import csv
import difflib
import json
from dataclasses import dataclass, field
from pathlib import Path

from keytremor import keys
from keytremor import layout as L

BACKSPACE_CODES = {51, 117}  # delete, forward delete
ENTER_CODES = {36, 76}
NAV_CODES = {123, 124, 125, 126, 115, 119, 116, 121, 48, 53}  # arrows, home/end, pgup/dn, tab, esc
PROMPTS_FILE, EDITS_FILE = "prompts.jsonl", "edits.csv"
STATUSES = ("ok", "typo", "fixed", "erased", "backspace", "enter", "nav", "other")


@dataclass
class Key:
    t_ns: int
    keycode: int
    char: str
    rep: bool
    layout: str = keys.DEFAULT_LAYOUT
    line: int = -1
    pos: int = -1  # cursor position when the character was typed
    status: str = "other"
    mods: int = 0  # modifier bitmask at key-down, from keys.parse_rows

    @property
    def key_id(self) -> str:
        """Physical key, i.e. what the classifier's class index names."""
        return keys.key_id(self.keycode) or ""

    @property
    def label(self) -> str:
        """Ground-truth character: the typed char if the stream carried one, else the key resolved
        against the layout AND the modifier state.

        Resolving without `mods` would log `Shift+a` as `a`, which is exactly the character a
        password depends on. Upstream could ignore this: its alphabet was lowercase-only.
        """
        kid = keys.key_id(self.keycode)
        if kid in ("return", "keypad_return"):
            return keys.ENTER
        if kid in ("delete", "forward_delete"):
            return keys.BACKSPACE
        if not kid:
            return ""
        m = self.mods
        return L.resolve(kid, self.layout, shift=bool(m & keys.M_SHIFT), caps=bool(m & keys.M_CAPS),
                         option=bool(m & keys.M_OPTION))


@dataclass
class Line:
    index: int
    prompt: str | None = None
    typed: str | None = None
    replayed: str = ""
    keys: list = field(default_factory=list)
    nav: bool = False

    @property
    def reliable(self) -> bool:
        if self.nav:
            return False
        return self.typed is None or self.typed.lower() == self.replayed.lower()


def read_keydowns(path: Path, layout: str | None = None) -> list[Key]:
    """Key-downs from a kt-keytap CSV, keeping auto-repeats (flagged) and typed characters.
    layout=None: detected from the typed characters (keys.detect_layout)."""
    rows = keys.read_rows(path)
    layout = layout or keys.detect_layout(rows)
    # One pass through keys.parse_rows to get modifier state per event, keyed by timestamp, rather
    # than re-deriving shift/caps state here and disagreeing with keys.py about the rules.
    events = keys.parse_rows(rows, layout)
    mods_at = {int(e["t_ns"]): int(e["mods"]) for e in events if e["down"]}
    out = []
    for row in rows:
        if len(row) < 3 or row[1] != "down":
            continue
        try:
            t, code = int(row[0]), int(row[2])
        except ValueError:
            continue
        char = row[3] if len(row) > 3 else ""
        if char in (keys.ENTER, keys.BACKSPACE):
            char = ""
        rep = len(row) >= 6 and row[5].strip() == "1"
        out.append(Key(t, code, char, rep, layout, mods=mods_at.get(t, 0)))
    return out


def read_prompts(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def split_lines(downs: list[Key], prompts: list[dict]) -> list[Line]:
    """Group key-downs into lines: by prompt time window when known, else by Enter."""
    if prompts:
        lines = [Line(i, p.get("prompt"), p.get("typed")) for i, p in enumerate(prompts)]
        for k in downs:
            for ln, p in zip(lines, prompts):
                if p["t_shown_ns"] <= k.t_ns <= p["t_done_ns"]:
                    ln.keys.append(k)
                    break
        return lines
    lines, cur = [], Line(0)
    for k in downs:
        cur.keys.append(k)
        if k.keycode in ENTER_CODES and not k.rep:
            lines.append(cur)
            cur = Line(len(lines))
    if cur.keys:
        lines.append(cur)
    return lines


def replay(line: Line) -> None:
    """Type the line's keys into a buffer, tagging erased keys and the final text."""
    buf: list[Key] = []
    for k in line.keys:
        k.line = line.index
        if k.keycode in BACKSPACE_CODES:
            k.status = "backspace"
            if buf:
                buf.pop().status = "erased"  # refined to fixed/erased below
        elif k.keycode in ENTER_CODES:
            k.status = "enter"
        elif k.keycode in NAV_CODES:
            k.status, line.nav = "nav", True
        elif k.char:
            k.pos, k.status = len(buf), "kept"
            buf.append(k)
        else:
            k.status = "other"
    line.replayed = "".join(k.char for k in buf)
    judge(line, buf)


def judge(line: Line, kept: list[Key]) -> None:
    """Compare against the prompt: kept keys → ok/typo, erased keys → fixed/erased."""
    prompt = (line.prompt or "").lower()
    if line.prompt is None:
        for k in kept:
            k.status = "ok"
        for k in line.keys:
            if k.status == "erased":
                k.status = "fixed"  # no prompt: an erased key is assumed to be a mistake
        return
    final = line.replayed.lower()
    good = set()
    for a, _, n in difflib.SequenceMatcher(None, final, prompt, autojunk=False).get_matching_blocks():
        good.update(range(a, a + n))
    for i, k in enumerate(kept):
        k.status = "ok" if i in good else "typo"
    for k in line.keys:
        if k.status == "erased":
            right = 0 <= k.pos < len(prompt) and prompt[k.pos] == k.char.lower()
            k.status = "erased" if right else "fixed"


def annotate(session_dir: Path) -> tuple[list[Key], list[Line]]:
    d = Path(session_dir)
    meta = d / "meta.json"
    layout = json.loads(meta.read_text()).get("layout") if meta.exists() else None
    downs = read_keydowns(d / "keys.csv", layout)
    lines = split_lines(downs, read_prompts(d / PROMPTS_FILE))
    for ln in lines:
        replay(ln)
    return downs, lines


def summary(downs: list[Key], lines: list[Line]) -> dict:
    phys = [k for k in downs if not k.rep]
    count = {s: sum(k.status == s for k in phys) for s in STATUSES}
    chars = count["ok"] + count["typo"] + count["fixed"] + count["erased"]
    return {
        "keystrokes": len(phys), "auto_repeats": len(downs) - len(phys), "by_status": count,
        "typed_chars": chars,
        "error_rate": round((count["typo"] + count["fixed"]) / chars, 4) if chars else None,
        "uncorrected_rate": round(count["typo"] / chars, 4) if chars else None,
        "lines": len(lines), "unreliable_lines": sum(not ln.reliable for ln in lines),
    }


def write_csv(path: Path, downs: list[Key], lines: list[Line]) -> None:
    unreliable = {ln.index for ln in lines if not ln.reliable}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ns", "keycode", "char", "label", "status", "repeat", "line", "line_reliable"])
        for k in downs:
            w.writerow([k.t_ns, k.keycode, k.char, k.label, k.status, int(k.rep), k.line,
                        int(k.line not in unreliable)])


def write_session(session_dir: Path) -> dict:
    """Annotate a recorded session in place: writes edits.csv, returns the summary."""
    downs, lines = annotate(session_dir)
    write_csv(Path(session_dir) / EDITS_FILE, downs, lines)
    return summary(downs, lines)


def status_by_time(session_dir: Path) -> dict[int, str]:
    """t_ns → status for physical key-downs (to split metrics by error type)."""
    downs, _ = annotate(session_dir)
    return {k.t_ns: k.status for k in downs if not k.rep}
