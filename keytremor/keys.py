"""Key events from kt-keytap: macOS keycodes -> physical-key classes, modifier state, characters.

Upstream classified 31 CHARACTERS (a-z, space, `.`, `,`, enter, backspace). That worked because with a
lowercase-only alphabet a character and a key are the same thing. It breaks as soon as shift, digits
and accents come in, because `a` and `A` are ONE keystroke with ONE vibration signature -- splitting
them into two classes would divide the training data of a single physical event between two labels the
sensor cannot tell apart.

So here a class is a PHYSICAL KEY (`KEY_IDS`, from `keytremor/layout.py`) and the character is resolved
after classification from the modifier state that was in effect:

    events = keys.parse_lines(lines, layout="fr-azerty")
    downs  = keys.keydowns(events)
    for e in downs:
        key_id   = keys.KEY_IDS[e["label"]]                 # what the model classifies
        char     = keys.char_of(e, "fr-azerty")             # what the user actually typed
        shift_on = bool(e["mods"] & keys.M_SHIFT)

Modifier state is measured, not guessed: shift and caps-lock are keystrokes in the same stream, so
their down/up and the caps toggle are tracked while parsing (`M_SHIFT`/`M_CAPS`/`M_OPTION` on each
event). In the sensor-only attack those events have to be *classified* rather than read, which is
weaker -- see `SHIFT_MODES` in layout.py and the notes in CHANGES.md.

`CLASSES` is kept as a list of display glyphs so existing call sites keep rendering something
sensible, but it is a NAME for a class, not the answer: for a real session use `char_of()` or
`display()`, which apply the session's layout and modifier state.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from keytremor import layout as L

ENTER, BACKSPACE = "⏎", "⌫"

KEY_IDS: list[str] = L.KEY_IDS
KEY_INDEX: dict[str, int] = L.KEY_INDEX

# Display glyph per class, from the US layer, so the list is layout-independent the way upstream's
# was. `⏎`/`⌫` are kept because edits.py and the UI key off them.
_DISPLAY_OVERRIDE = {"return": ENTER, "delete": BACKSPACE,
                     "space": " ", "tab": "⇥", "escape": "⎋",
                     "shift_left": "⇧L", "shift_right": "⇧R", "caps_lock": "⇪",
                     "option_left": "⌥L", "option_right": "⌥R"}
# ⇧L/⇧R are DISTINCT strings on purpose: CLASS_INDEX is built from CLASSES, so two classes sharing a
# display name would collapse to one index and one of the shift keys would never be trainable.


def _display_glyphs(layout: str = "us") -> list[str]:
    out = []
    for kid in KEY_IDS:
        if kid in _DISPLAY_OVERRIDE:
            out.append(_DISPLAY_OVERRIDE[kid])
            continue
        glyphs = L.all_glyphs(kid, layout)
        out.append(glyphs[0] if glyphs else kid)
    return out


CLASSES: list[str] = _display_glyphs("us")
CLASS_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
# class display name -> key id. Injective because every class has a unique display glyph.
_DISPLAY_TO_KEY: dict[str, str] = {}
for _c, _k in zip(CLASSES, KEY_IDS):
    _DISPLAY_TO_KEY.setdefault(_c, _k)

# Modifier bitmask stored per event.
M_SHIFT, M_CAPS, M_OPTION, M_CONTROL, M_COMMAND = 1, 2, 4, 8, 16
_MOD_FOR = {
    frozenset(L.SHIFT_KEYS): M_SHIFT, frozenset(L.OPTION_KEYS): M_OPTION,
    frozenset(L.CONTROL_KEYS): M_CONTROL, frozenset(L.COMMAND_KEYS): M_COMMAND,
}
_MOD_KEYS = {k: v for keys_, v in _MOD_FOR.items() for k in keys_}
# Key ids that are modifier STATE rather than characters. Callers resolving text skip these: a shift
# press has no layer to learn and no character to emit, it only changes the next key's meaning.
MODIFIER_KEYS = set(_MOD_KEYS) | {L.CAPS_KEY}

KEYCODE_NAMES: dict[int, str] = L.KEYCODE_NAMES
DEFAULT_LAYOUT = L.DEFAULT_LAYOUT

# Physical key per keycode, for the layouts keytremor knows. Names are positions, not glyphs.
LAYOUT_KEYCODES: dict[str, dict[int, str]] = {
    name: {code: kid for code, kid in L.KEYCODE_NAMES.items() if kid in L.KEY_INDEX}
    for name in L.LAYOUTS
}


def _plain_glyphs(layout: str) -> dict[int, str]:
    """keycode -> plain-layer glyph. Upstream's `US`/`FR_AZERTY`/`LAYOUTS` shape, kept because
    play/server.py builds the browser-code map from it and tests/synth.py inverts it.

    Keys with no glyph (return, delete, tab, shift, caps) fall back to their class display name, the
    way upstream mapped those keycodes to the sentinels `⏎`/`⌫`. Without the fallback, inverting this
    map loses enter and backspace entirely and every synthetic-event test fails to build.
    """
    out = {}
    for code, kid in sorted(LAYOUT_KEYCODES[layout].items()):
        glyphs = L.all_glyphs(kid, layout)
        out[code] = glyphs[0] if glyphs else CLASSES[KEY_INDEX[kid]]
    return out


US: dict[int, str] = _plain_glyphs("us")
FR_AZERTY: dict[int, str] = _plain_glyphs("fr-azerty")
LAYOUTS: dict[str, dict[int, str]] = {"us": US, "fr-azerty": FR_AZERTY}
KEYCODES = US  # default layout (kept for older callers)

# Hand-map sets of display glyphs, upstream's shape. `hand()` is the API; these are for callers that
# imported the sets directly.
LEFT = {c for k in L.LEFT_KEYS for c in L.all_glyphs(k, "us")[:1]}
RIGHT = {c for k in L.RIGHT_KEYS for c in L.all_glyphs(k, "us")[:1]}
THUMB = {" "}

EVENT_DTYPE = np.dtype([
    ("t_ns", "<u8"), ("down", "?"), ("keycode", "<i4"), ("label", "<i2"), ("mods", "<u1"),
])


def label(keycode: int, layout: str = L.DEFAULT_LAYOUT) -> str | None:
    """Glyph this key types on `layout` (plain layer), or None if the key is not a class.

    Upstream's meaning, kept deliberately: this is layout-DEPENDENT (`label(12, "us") == "q"`,
    `label(12, "fr-azerty") == "a"`), whereas `CLASSES[class_index(...)]` is the layout-INDEPENDENT
    class name. Conflating them is what makes an AZERTY session decode as "qwerty" from someone who
    typed "azerty". Control keys return their sentinel (`⏎`/`⌫`/`⇧`), as upstream did.
    """
    kid = LAYOUT_KEYCODES.get(layout, {}).get(int(keycode))
    if kid is None:
        return None
    glyphs = L.all_glyphs(kid, layout)
    return glyphs[0] if glyphs else CLASSES[KEY_INDEX[kid]]


def class_name(keycode: int) -> str | None:
    """Layout-independent class name for a keycode (the US-canonical display glyph)."""
    i = class_index(keycode)
    return CLASSES[i] if i >= 0 else None


def key_id(keycode: int) -> str | None:
    """Stable physical key id for a keycode, independent of layout."""
    return L.KEYCODE_NAMES.get(int(keycode))


def class_index(keycode: int, layout: str = L.DEFAULT_LAYOUT) -> int:
    """Class index for a keycode, -1 if the key is not one of the classes.

    `layout` is accepted for call-site compatibility. The class space is physical, so the index does
    not actually depend on it -- which is the point: one model serves every layout.
    """
    return KEY_INDEX.get(L.KEYCODE_NAMES.get(int(keycode), ""), -1)


def display(index: int, layout: str = L.DEFAULT_LAYOUT, *, shift: bool = False,
            caps: bool = False, option: bool = False) -> str:
    """Glyph for a class index on a layout, honouring modifier state."""
    if not 0 <= index < len(KEY_IDS):
        return "?"
    return L.resolve(KEY_IDS[index], layout, shift=shift, caps=caps, option=option)


def char_of(event, layout: str = L.DEFAULT_LAYOUT) -> str:
    """Character a parsed event typed, using the modifier state recorded with it.

    Modifiers and keys with no glyph on this layer return "", so a caller building a string skips
    them; `edits.py` handles backspace separately.
    """
    i = int(event["label"])
    if not 0 <= i < len(KEY_IDS):
        return ""
    m = int(event["mods"])
    return L.resolve(KEY_IDS[i], layout, shift=bool(m & M_SHIFT), caps=bool(m & M_CAPS),
                     option=bool(m & M_OPTION))


_LAYER_MODS = (0, M_SHIFT, M_OPTION)


def keypress_for_char(ch: str, layout: str = L.DEFAULT_LAYOUT) -> tuple[str, int] | None:
    """(class display name, modifier bitmask) needed to type `ch`, or None if it needs a dead key.

    This is the inverse of `char_of`, and it is what lets a corpus be written in real characters
    while the model is trained on physical-key classes. Uppercase letters come back with M_SHIFT set,
    which is the whole reason the shift keys are classes: without them a sensor-only attacker cannot
    tell `Password1` from `password1`.
    """
    hit = L.layer_of(ch, layout)
    if hit is None:
        return None
    kid, layer = hit
    return CLASSES[KEY_INDEX[kid]], _LAYER_MODS[layer]


def detect_layout(rows) -> str:
    """Layout whose glyph layers best match the typed-char column of kt-keytap rows.

    Votes per layer, not just per plain glyph, so a session that types digits and capitals (which on
    AZERTY live on the shift layer) still votes correctly. Only keys where the layouts disagree count.
    """
    votes = dict.fromkeys(L.LAYOUTS, 0)
    for row in rows:
        if len(row) < 4 or row[1] != "down" or not row[3]:
            continue
        try:
            code = int(row[2])
        except ValueError:
            continue
        char = row[3]
        kid = L.KEYCODE_NAMES.get(code)
        if kid is None:
            continue
        for name, tab in L.LAYOUTS.items():
            votes[name] += char in tab.get(kid, ("", "", ""))
    best = max(votes.values())
    if best == 0:
        return L.DEFAULT_LAYOUT
    return max((n for n in L.LAYOUTS if votes[n] == best), key=lambda n: n == L.DEFAULT_LAYOUT)


def parse_rows(rows, layout: str | None = None) -> np.ndarray:
    """Parse kt-keytap CSV rows (t_ns,down|up,keycode,char[,ev_ts[,rep]]) into EVENT_DTYPE.

    layout=None: detect it from the rows' typed characters (detect_layout).
    OS auto-repeat key-downs (rep == 1, key held) are dropped: they have no physical keystroke.

    Modifier state is carried on every event, so `char_of` can resolve a character without re-walking
    the stream. Caps lock TOGGLES (only on key-down, since the LED state is what matters); shift is
    held between down and up.
    """
    rows = list(rows)
    layout = layout or detect_layout(rows)
    out = []
    mods = 0
    for row in rows:
        if len(row) < 3 or row[1] not in ("down", "up"):
            continue
        if len(row) >= 6 and row[5].strip() == "1":
            continue
        try:
            t, code = int(row[0]), int(row[2])
        except ValueError:
            continue
        kid = L.KEYCODE_NAMES.get(code)
        down = row[1] == "down"
        if kid in _MOD_KEYS:
            if down:
                mods |= _MOD_KEYS[kid]
            else:
                mods &= ~_MOD_KEYS[kid]
        elif kid == L.CAPS_KEY:
            if down:  # caps lock latches: one press flips the state, the release does not
                mods ^= M_CAPS
        out.append((t, down, code, class_index(code, layout), mods))
    return np.array(out, dtype=EVENT_DTYPE)


def parse_lines(lines, layout: str | None = None) -> np.ndarray:
    return parse_rows(csv.reader(lines), layout)


def read_rows(path: Path) -> list[list[str]]:
    with open(path, newline="") as f:
        return list(csv.reader(f))


def load_csv(path: Path, layout: str | None = None) -> np.ndarray:
    return parse_rows(read_rows(path), layout)


def keydowns(events: np.ndarray) -> np.ndarray:
    """Only key-down events that map to one of the classes."""
    if not len(events):
        return events
    return events[events["down"] & (events["label"] >= 0)]


def hand(lab: str) -> str:
    """'L', 'R', 'T' or '?' for a class label.

    Accepts a key id (`ansi_a`) or a display glyph (`a`), because both are in circulation upstream.
    Never raises: upstream raised on an unknown label, which would crash feature extraction the moment
    the class space grew past the 31 letters it was written for.
    """
    if lab in L.LEFT_KEYS or lab in L.RIGHT_KEYS or lab in L.THUMB_KEYS:
        return L.hand(lab)
    # Sentinels (`⏎`, `⌫`, `⇧`, ...) are display names, not glyphs, so the layout tables cannot map
    # them back. CLASSES is the authoritative class->display list, so invert it first.
    kid = _DISPLAY_TO_KEY.get(lab) or L.key_for_glyph(lab) or L.key_for_glyph(lab, "fr-azerty")
    if kid is None:
        # Upstream raised here. Returning "?" would be worse than crashing: the hand side-feature
        # would silently become a constant for whatever key was mistyped.
        raise ValueError(f"unknown key class {lab!r}")
    return L.hand(kid)


def text_of(events: np.ndarray, layout: str = L.DEFAULT_LAYOUT) -> str:
    """Ground-truth string a parsed event stream typed, using the typed characters it carries.

    Backspace is applied, so this is what appeared on screen rather than the raw key sequence.
    """
    out: list[str] = []
    for e in keydowns(events):
        c = char_of(e, layout)
        if not c:
            continue
        if KEY_IDS[int(e["label"])] in ("delete", "forward_delete"):
            if out:
                out.pop()
        else:
            out.append(c)
    return "".join(out)
