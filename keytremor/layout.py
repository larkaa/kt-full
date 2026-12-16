"""Physical key ids, per-layout glyph layers, and modifier resolution.

WHY A PHYSICAL KEY IS THE CLASS, NOT A CHARACTER
------------------------------------------------
The upstream model classified CHARACTERS (a-z, space, `.`, `,`, enter, backspace: 31 classes). That
was fine while the alphabet was lowercase-only, because there the character and the key are the same
thing. It stops being fine the moment shift, digits and accents come in, for a physical reason:

    `a` and `A` are the SAME keystroke. The cap does not move differently, the flexure of the chassis
    is the same, so the vibration signature is the same.

Making them two classes would split the training data of one physical event across two labels that
are acoustically indistinguishable, halving the effective samples per class and making the model guess
between them at random. Same for `&` and `1` on AZERTY, which is one key.

So a class here is a PHYSICAL KEY (`KEY_IDS`), stable across layouts, and the character is resolved
afterwards from the key plus the modifier state that was in effect:

    character = resolve(key_id, shift=..., caps=..., option=...)

Modifier state is not a guess either: shift and caps-lock are keystrokes of their own, at distinct
chassis positions, so they are observable in the same stream (`keys.py` tracks down/up and the
caps-lock toggle). See `SHIFT_MODES` for what is and is not observable in each attack mode.

This is also what lets one trained model serve `us` and `fr-azerty`: the classes do not change, only
the glyph layers do.

UNCERTAINTY IS DATA, NOT A SILENT GUESS
---------------------------------------
"MacBook AZERTY" is not one fixed thing: the ISO extra keys, the `²`/`@`/`#` key and the Option layer
differ between models and macOS versions. Entries whose glyphs are not confirmed on THIS machine are
listed in `UNVERIFIED` and reported by `keytremor coverage`, and `keytremor learn-layout` rebuilds the
table from a recorded session, where the typed-character column is ground truth. Trust the recorded
table over this file.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. Stable physical key ids, keyed by macOS virtual keycode (kVK_ANSI_*)
# ---------------------------------------------------------------------------
# The id names the US-ANSI legend of the physical position, because that is the convention Apple's
# own kVK_* constants follow. It is only a NAME: on fr-azerty keycode 12 is named `ansi_q` and types
# `a`. Never treat the name as a glyph.
KEYCODE_NAMES: dict[int, str] = {
    # letters
    0: "ansi_a", 11: "ansi_b", 8: "ansi_c", 2: "ansi_d", 14: "ansi_e", 3: "ansi_f",
    5: "ansi_g", 4: "ansi_h", 34: "ansi_i", 38: "ansi_j", 40: "ansi_k", 37: "ansi_l",
    46: "ansi_m", 45: "ansi_n", 31: "ansi_o", 35: "ansi_p", 12: "ansi_q", 15: "ansi_r",
    1: "ansi_s", 17: "ansi_t", 32: "ansi_u", 9: "ansi_v", 13: "ansi_w", 7: "ansi_x",
    16: "ansi_y", 6: "ansi_z",
    # number row (US legend; AZERTY puts symbols here and digits on shift)
    18: "ansi_1", 19: "ansi_2", 20: "ansi_3", 21: "ansi_4", 23: "ansi_5", 22: "ansi_6",
    26: "ansi_7", 28: "ansi_8", 25: "ansi_9", 29: "ansi_0", 27: "ansi_minus", 24: "ansi_equal",
    # ISO/ANSI extras and the top-left key
    50: "ansi_grave", 33: "ansi_leftbracket", 30: "ansi_rightbracket", 39: "ansi_quote",
    41: "ansi_semicolon", 42: "ansi_backslash", 43: "ansi_comma", 44: "ansi_slash",
    47: "ansi_period",
    # space and line editing
    # 76 = keypad enter and 117 = forward delete share a class with their main-board twins, as
    # upstream did (label(36)==label(76) and label(51)==label(117) are asserted in tests/test_keys.py).
    # A MacBook has no forward-delete key at all, so it would be a class that never trains.
    49: "space", 36: "return", 76: "return", 51: "delete", 117: "delete",
    48: "tab", 53: "escape", 57: "caps_lock",
    # modifiers: keystrokes in their own right, and the only way shift state becomes observable
    56: "shift_left", 60: "shift_right", 58: "option_left", 61: "option_right",
    55: "command_left", 54: "command_right", 59: "control_left", 62: "control_right",
}

# Keys that are classes. Modifiers are in: without them the model cannot tell `a` from `A`, and a
# shift press is one of the most distinctive signals on the board (big key, far edge of the chassis).
# Command/control/option are excluded from the class space: they are almost always pressed with
# another key, so their onsets overlap and they carry little standalone information. They are still
# TRACKED for modifier state, just not classified.
# Class order. The FIRST 31 entries are exactly upstream's classes, in upstream's order (a-z, space,
# `.`, `,`, enter, backspace), so a checkpoint trained before this change keeps its column meanings and
# `lm.CHARS = CLASSES[:29]` still names the right characters. Everything new is appended.
CLASS_KEY_IDS: list[str] = [
    "ansi_a", "ansi_b", "ansi_c", "ansi_d", "ansi_e", "ansi_f", "ansi_g", "ansi_h", "ansi_i",
    "ansi_j", "ansi_k", "ansi_l", "ansi_m", "ansi_n", "ansi_o", "ansi_p", "ansi_q", "ansi_r",
    "ansi_s", "ansi_t", "ansi_u", "ansi_v", "ansi_w", "ansi_x", "ansi_y", "ansi_z",
    "space", "ansi_period", "ansi_comma", "return", "delete",
    # --- new: the rest of the MacBook board -------------------------------------------------
    # Number row. On AZERTY these are the symbol keys and the digits are their shift layer, so they
    # are ONE class each, not two.
    "ansi_1", "ansi_2", "ansi_3", "ansi_4", "ansi_5", "ansi_6", "ansi_7", "ansi_8", "ansi_9",
    "ansi_0", "ansi_minus", "ansi_equal",
    # Remaining punctuation and the ISO extras.
    "ansi_grave", "ansi_leftbracket", "ansi_rightbracket", "ansi_quote", "ansi_semicolon",
    "ansi_backslash", "ansi_slash",
    # Line/control keys.
    "tab", "escape",
    # Modifiers as classes: the only way modifier state becomes observable in a sensor-only attack.
    #
    # Option is here for a different reason than shift. Shift is needed to *resolve* characters (a/A,
    # &/1). Option is NOT resolved at all: the fr-azerty option layer is deliberately almost empty,
    # because the owner's requirement is only to know that option was held and which key followed it.
    # `(option, 5)` is the observation; `{` is an estimate the caller can make later, offline, from
    # that pair. Detecting the modifier costs one class; mapping every combination would have cost
    # ~7 classes whose positions nobody had measured.
    #
    # Control and Command stay OUT: they change no glyph and are not typed inside a password field,
    # so they would be classes that only ever fire on shortcuts the attack does not model.
    "shift_left", "shift_right", "caps_lock", "option_left", "option_right",
]
KEY_IDS: list[str] = CLASS_KEY_IDS
KEY_INDEX: dict[str, int] = {k: i for i, k in enumerate(KEY_IDS)}

# ---------------------------------------------------------------------------
# 2. Glyph layers per layout: key id -> (plain, shift, option)
# ---------------------------------------------------------------------------
# Empty string = that layer types nothing. `None` (a missing key) = unknown, treated as unverified.
US: dict[str, tuple[str, str, str]] = {
    "ansi_a": ("a", "A", ""), "ansi_b": ("b", "B", ""), "ansi_c": ("c", "C", ""),
    "ansi_d": ("d", "D", ""), "ansi_e": ("e", "E", ""), "ansi_f": ("f", "F", ""),
    "ansi_g": ("g", "G", ""), "ansi_h": ("h", "H", ""), "ansi_i": ("i", "I", ""),
    "ansi_j": ("j", "J", ""), "ansi_k": ("k", "K", ""), "ansi_l": ("l", "L", ""),
    "ansi_m": ("m", "M", ""), "ansi_n": ("n", "N", ""), "ansi_o": ("o", "O", ""),
    "ansi_p": ("p", "P", ""), "ansi_q": ("q", "Q", ""), "ansi_r": ("r", "R", ""),
    "ansi_s": ("s", "S", ""), "ansi_t": ("t", "T", ""), "ansi_u": ("u", "U", ""),
    "ansi_v": ("v", "V", ""), "ansi_w": ("w", "W", ""), "ansi_x": ("x", "X", ""),
    "ansi_y": ("y", "Y", ""), "ansi_z": ("z", "Z", ""),
    "ansi_1": ("1", "!", ""), "ansi_2": ("2", "@", ""), "ansi_3": ("3", "#", ""),
    "ansi_4": ("4", "$", ""), "ansi_5": ("5", "%", ""), "ansi_6": ("6", "^", ""),
    "ansi_7": ("7", "&", ""), "ansi_8": ("8", "*", ""), "ansi_9": ("9", "(", ""),
    "ansi_0": ("0", ")", ""), "ansi_minus": ("-", "_", ""), "ansi_equal": ("=", "+", ""),
    "ansi_grave": ("`", "~", ""), "ansi_leftbracket": ("[", "{", ""),
    "ansi_rightbracket": ("]", "}", ""), "ansi_quote": ("'", '"', ""),
    "ansi_semicolon": (";", ":", ""), "ansi_backslash": ("\\", "|", ""),
    "ansi_comma": (",", "<", ""), "ansi_slash": ("/", "?", ""), "ansi_period": (".", ">", ""),
    # Control keys have EMPTY layers on purpose: a layer holds a printable character, and these keys
    # type none (upstream's LM decodes `⏎` as typing nothing). keys.py names them with the sentinels
    # `⏎`/`⌫`/`⇥`/`⎋`/`⇧`/`⇪` for display. Giving them glyphs like "\n" here makes the sentinel
    # unreachable and silently drops enter from any inverted keycode map.
    "space": (" ", " ", ""), "return": ("", "", ""), "delete": ("", "", ""),
    "tab": ("", "", ""), "escape": ("", "", ""),
    "shift_left": ("", "", ""), "shift_right": ("", "", ""), "caps_lock": ("", "", ""),
}

# Mac French AZERTY. Letters: a/q, w/z, z/w swap and `m` moves to the home row's right end.
FR_AZERTY: dict[str, tuple[str, str, str]] = dict(US) | {
    "ansi_a": ("q", "Q", ""), "ansi_q": ("a", "A", ""), "ansi_w": ("z", "Z", ""),
    "ansi_z": ("w", "W", ""), "ansi_m": (",", "?", ""), "ansi_semicolon": ("m", "M", ""),
    # Bottom row and right hand, corrected against upstream's own evidence. `keys.py` on main carried
    # `_SHIFTED = {";": "."}` with the comment "AZERTY shift-';' = '.'": the key whose UNSHIFTED legend
    # is `;` types `.` with shift. That is keycode 43, and it pins the whole row:
    #     46 `,`/`?`   43 `;`/`.`   47 `:`/`!`   44 `/`/`§`
    # `!` is therefore Shift+`:` -- the single most common password symbol, which an earlier cut of
    # this file could not type at all. (`m` sits on keycode 41, the US `;` position, because AZERTY
    # moved `m` up to the home row; that is upstream's mapping and it is confirmed by the home row
    # `... L M ù £`.)
    "ansi_comma": (";", ".", ""), "ansi_period": (":", "!", ""), "ansi_slash": ("/", "§", ""),
    "ansi_quote": ("ù", "%", ""), "ansi_leftbracket": ("^", "¨", ""),
    # `$`/`*` with `\` as the third (Option) level, and `£`/`` ` `` on the last home-row key.
    "ansi_rightbracket": ("$", "*", "\\"), "ansi_backslash": ("£", "`", ""),
    # The number row carries symbols unshifted and digits on shift. This single fact is why a
    # QWERTY-trained character model cannot be pasted onto AZERTY.
    "ansi_grave": ("²", "@", "#"),
    "ansi_1": ("&", "1", ""), "ansi_2": ("é", "2", ""), "ansi_3": ('"', "3", ""),
    "ansi_4": ("'", "4", ""), "ansi_5": ("(", "5", ""), "ansi_6": ("-", "6", ""),
    "ansi_7": ("è", "7", ""), "ansi_8": ("_", "8", ""), "ansi_9": ("ç", "9", ""),
    # The owner's MacBook photo reads `... à 0`, `) °`, `+ =` left to right, and on every other key of
    # that row the FIRST legend is the unshifted one (`&`/1, `é`/2 ...). Keycode 27 is the 12th key of
    # the row (the US `-` position) and 24 the 13th, so 27 = `)`/`°` and 24 = `+`/`=`. An earlier cut
    # had these the other way round, which silently swaps two password characters.
    "ansi_0": ("à", "0", ""), "ansi_minus": (")", "°", ""), "ansi_equal": ("+", "=", ""),
}

LAYOUTS: dict[str, dict[str, tuple[str, str, str]]] = {"us": US, "fr-azerty": FR_AZERTY}
DEFAULT_LAYOUT = "us"

# Entries this file asserts but cannot know. `keytremor coverage` prints them and
# `keytremor learn-layout` replaces them with what the keyboard actually typed.
UNVERIFIED: dict[str, list[str]] = {
    "fr-azerty": [
        "ansi_grave",       # photographed as `@`/`#` on one machine, `²` on others
        "ansi_backslash",   # the ISO extra key: `*`/`µ` here, position varies by model
        "ansi_leftbracket", # `^`/`¨` vs `%` depends on where the ISO extra key lands
        "ansi_quote",       # `ù`/`%`
        "ansi_rightbracket",
        "ansi_minus",       # `)`/`°` read off the owner's photo; confirm against a recorded session
        "ansi_equal",       # `+`/`=` per the photo; Windows AZERTY prints `=`/`+` on this key
        # `:`/`!` on keycode 47: pinned by upstream's `_SHIFTED = {";": "."}` chain, but still worth
        # confirming on the owner's board with `keytremor learn-layout`.
        "ansi_period",
        "ansi_comma",
        "ansi_slash",
        # The ISO extra key (`<`/`>`, left of `w`) is a real key on this MacBook and is NOT in the
        # table: Apple reports it as 10 or 94 depending on model, and guessing would invent a class
        # that never trains. `keytremor learn-layout` will name it.
        "iso_section (keycode 10 or 94: < and >) -- absent from KEYCODE_NAMES",
    ],
    "us": [],
}

# ---------------------------------------------------------------------------
# 3. Modifier state and character resolution
# ---------------------------------------------------------------------------
SHIFT_KEYS = {"shift_left", "shift_right"}
CAPS_KEY = "caps_lock"
OPTION_KEYS = {"option_left", "option_right"}
CONTROL_KEYS = {"control_left", "control_right"}
COMMAND_KEYS = {"command_left", "command_right"}

# How shift state is obtained. Ordered from most to least trustworthy.
SHIFT_MODES = ("keys", "chars", "off")


def resolve(key_id: str, layout: str = DEFAULT_LAYOUT, *, shift: bool = False,
            caps: bool = False, option: bool = False) -> str:
    """Character a physical key produces under a modifier state. "" for modifiers and dead keys."""
    layer = LAYOUTS.get(layout, {}).get(key_id)
    if layer is None:
        return ""
    plain, shifted, alt = layer
    # A held modifier with no glyph in its layer returns "", NOT the plain glyph. Returning `plain`
    # here was a silent lie: with option held, the `(` key does not type `(`, and a caller building
    # ground-truth text would record `(` for a keystroke whose character is simply unmapped. "" means
    # "unknown", which is the honest answer and the one the caller can act on -- they know option and
    # the `(` key were pressed, and can estimate the glyph later from that pair.
    if option:
        return alt
    if shift:
        return shifted
    # Caps lock affects letters only -- it does not shift digits into symbols on any real layout.
    if caps and plain.isalpha():
        return shifted or plain
    return plain


def layers(key_id: str, layout: str = DEFAULT_LAYOUT) -> tuple[str, str, str]:
    return LAYOUTS.get(layout, {}).get(key_id, ("", "", ""))


def all_glyphs(key_id: str, layout: str = DEFAULT_LAYOUT) -> list[str]:
    """Every character this key can produce, deduplicated, in plain/shift/option order."""
    out: list[str] = []
    for g in layers(key_id, layout):
        if g and g not in out:
            out.append(g)
    return out


def key_for_glyph(glyph: str, layout: str = DEFAULT_LAYOUT) -> str | None:
    """Physical key that types `glyph`, preferring the plain layer. None if nothing types it."""
    tab = LAYOUTS.get(layout, {})
    for layer in (0, 1, 2):
        for kid, glyphs in tab.items():
            if glyphs[layer] == glyph:
                return kid
    return None


def layer_of(glyph: str, layout: str = DEFAULT_LAYOUT) -> tuple[str, int] | None:
    """(key_id, layer) that types `glyph` in ONE key press, preferring the plain layer.

    layer 0 = plain, 1 = shift, 2 = option. None means the glyph needs a dead key or two modifiers
    (Mac AZERTY `œ` is Option+Shift+o... in practice a compose sequence), which this class space
    cannot express: a dead key is two keystrokes producing one character, so the recorded ground
    truth and the counted keystrokes would disagree. Corpora are filtered against this function for
    exactly that reason -- see `keytremor.corpus.normalize_full`.
    """
    tab = LAYOUTS.get(layout, {})
    for layer in (0, 1, 2):
        for kid, glyphs in tab.items():
            if glyphs[layer] == glyph:
                return kid, layer
    return None


def typeable(layout: str = DEFAULT_LAYOUT) -> frozenset[str]:
    """Every character one key press can produce on `layout`."""
    return frozenset(g for glyphs in LAYOUTS.get(layout, {}).values() for g in glyphs if g)


# ---------------------------------------------------------------------------
# 4. Hand map. Total: an unknown key must not crash a feature extraction.
# ---------------------------------------------------------------------------
LEFT_KEYS = {
    # `d` and `e` were missing from this set in the first cut of this file, which silently made two
    # of the most-used keys hand-unknown; `test_hands_cover_every_class` is what catches that.
    "ansi_q", "ansi_a", "ansi_w", "ansi_s", "ansi_z", "ansi_x", "ansi_c", "ansi_v",
    "ansi_r", "ansi_t", "ansi_f", "ansi_g", "ansi_d", "ansi_e", "ansi_b",
    "ansi_escape", "escape",
    "ansi_1", "ansi_2", "ansi_3", "ansi_4", "ansi_5", "ansi_grave",
    "ansi_backslash", "shift_left", "control_left", "option_left", "command_left", "caps_lock",
}
RIGHT_KEYS = {
    "ansi_y", "ansi_u", "ansi_i", "ansi_o", "ansi_p", "ansi_h", "ansi_j", "ansi_k", "ansi_l",
    "ansi_n", "ansi_m", "ansi_6", "ansi_7", "ansi_8", "ansi_9", "ansi_0", "ansi_minus",
    "ansi_equal", "ansi_rightbracket", "ansi_leftbracket", "ansi_quote", "ansi_semicolon",
    "ansi_comma", "ansi_slash", "ansi_period", "return", "delete", "shift_right", "control_right",
    "option_right", "command_right",
}
THUMB_KEYS = {"space", "tab"}


def hand(key_id: str) -> str:
    """'L', 'R' or 'T' for a physical key. Never raises: a new key must degrade to '?', not crash."""
    if key_id in LEFT_KEYS:
        return "L"
    if key_id in RIGHT_KEYS:
        return "R"
    if key_id in THUMB_KEYS:
        return "T"
    return "?"
