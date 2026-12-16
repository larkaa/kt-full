"""Fixed typing corpus: load, normalize to the class space, split into prompts.

Two alphabets live here and they must not be confused:

* `normalize()` — upstream's lowercase `a-z .,` space, used by `v1`/`v2`. Frozen: sessions recorded
  against v1 stay comparable forever.
* `normalize_full()` — the whole board (upper case, digits, symbols, accents), used by `v3-tech` and
  `v4-pw`. It keeps only characters one key press can produce on a given layout, because a character
  that needs a dead key is TWO keystrokes and would desynchronise the recorded ground truth from the
  counted key-downs.

A corpus file is written in real characters (that is what the typist reads on screen); the class
sequence the model trains on is derived per layout by `keypresses()`.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

from keytremor.paths import REPO

CORPUS_DIR = REPO / "corpus"
DEFAULT_ID = "v1"
ALLOWED = set("abcdefghijklmnopqrstuvwxyz .,")

# Corpora typed in the full class space. `load()` must not lowercase or strip these.
FULL_IDS = ("v3-tech", "v4-pw")
# Layout the full corpora are checked against by default: the target machine is a French MacBook.
FULL_LAYOUT = "fr-azerty"

# Punctuation outside the 31 classes is folded onto the nearest typed key.
FOLD = {";": ",", ":": ",", "!": ".", "?": ".", "-": " ", "\n": " ", "\t": " "}


def normalize(text: str) -> str:
    """Lowercase, fold punctuation, drop anything outside the classes, collapse spaces."""
    text = "".join(FOLD.get(c, c) for c in text.lower())
    text = "".join(c for c in text if c in ALLOWED)
    return re.sub(" +", " ", text).strip()


def normalize_full(text: str, layout: str = FULL_LAYOUT) -> str:
    """Keep only characters one key press types on `layout`; leave case and spacing alone.

    Dropped characters are not silently lost: `dropped()` reports them so `keytremor coverage` can say
    which glyphs a corpus wanted that the board cannot deliver in one press.
    """
    from keytremor import keys

    ok = keys.L.typeable(layout)
    return "".join(c for c in text if c in ok or c == "\n")


def dropped(text: str, layout: str = FULL_LAYOUT) -> dict[str, int]:
    """Characters in `text` that need a dead key / two modifiers, with counts."""
    from keytremor import keys

    ok = keys.L.typeable(layout)
    out: dict[str, int] = {}
    for c in text:
        if c not in ok and c != "\n":
            out[c] = out.get(c, 0) + 1
    return out


def keypresses(text: str, layout: str = FULL_LAYOUT) -> list[tuple[str, int]]:
    """(class display name, modifier bitmask) per keystroke, in typing order.

    A shifted character becomes TWO entries: the shift key, then the key. That is what the sensor
    actually sees -- in a sensor-only attack the attacker must classify the shift press like any other
    key, which is the reason shift/caps are classes at all.
    """
    from keytremor import keys

    out: list[tuple[str, int]] = []
    for ch in text:
        if ch == "\n":
            out.append((keys.ENTER, 0))
            continue
        hit = keys.keypress_for_char(ch, layout)
        if hit is None:
            continue
        cls, mods = hit
        # Hold the modifier down first, exactly as a hand does. Left-hand variants are assumed: this
        # is a practice text, and the real stream contains whichever side the typist actually used.
        for mask, mod_key in ((keys.M_SHIFT, "⇧L"), (keys.M_OPTION, "⌥L")):
            if mods & mask:
                out.append((mod_key, mask))
        out.append((cls, mods))
    return out


def path(corpus_id: str = DEFAULT_ID) -> Path:
    return CORPUS_DIR / f"{corpus_id}.txt"


def is_full(corpus_id: str) -> bool:
    return corpus_id in FULL_IDS


def load(corpus_id: str = DEFAULT_ID, layout: str = FULL_LAYOUT) -> str:
    """The shipped corpus text, normalized for its own class space.

    v1/v2 go through the lowercase fold (frozen). v3/v4 keep case, digits and symbols and are only
    filtered against the board, so a typo in a corpus file shows up as a dropped character in
    `keytremor coverage` rather than as a silent lowercase.
    """
    raw = path(corpus_id).read_text()
    return normalize_full(raw, layout) if is_full(corpus_id) else normalize(raw)


def prompts(text: str, width: int = 60) -> list[str]:
    """Split corpus text into prompt lines of at most `width` characters, on word breaks."""
    return textwrap.wrap(text, width=width, break_long_words=False)


def class_counts(text: str, width: int = 60, layout: str | None = None) -> dict[str, int]:
    """Key-down count per class when every prompt line is copied exactly and ended with Enter (⏎).

    `layout=None` keeps upstream's behaviour: characters ARE class names, so a lowercase-only corpus
    counts directly. With a layout, the text is resolved to keystrokes first, which is the only way to
    count the shift, digit and symbol classes at all. Backspace is never counted: it only comes from
    the typist's own corrections.
    """
    from keytremor import keys

    lines = prompts(text, width)
    out = {c: 0 for c in keys.CLASSES if c != keys.BACKSPACE}
    if layout is None:
        for line in lines:
            for ch in line:
                out[ch] += 1
        out[keys.ENTER] += len(lines)
        return out
    for line in lines:
        for cls, _mods in keypresses(line, layout):
            out[cls] += 1
        out[keys.ENTER] += 1
    return out


def coverage(text: str, width: int = 60, layout: str = FULL_LAYOUT,
             min_count: int = 30) -> dict[str, object]:
    """What a corpus actually trains: per-class counts, the thin classes, and the untypeable glyphs.

    `min_count` is the floor below which a class is effectively untrained -- a class seen 3 times in
    calibration is a coin flip, and the point of v3/v4 is that no class is left there.
    """
    from keytremor import keys

    counts = class_counts(text, width, layout)
    total = sum(counts.values())
    return {
        "layout": layout,
        "keystrokes": total,
        "classes": len(keys.CLASSES),
        "counts": counts,
        "zero": sorted(c for c, n in counts.items() if n == 0),
        "thin": {c: n for c, n in sorted(counts.items(), key=lambda kv: kv[1]) if 0 < n < min_count},
        "untypeable": dropped(text, layout),
    }


def class_shares(text: str, width: int = 60) -> dict[str, float]:
    counts = class_counts(text, width)
    total = sum(counts.values())
    return {c: n / total for c, n in counts.items()}
