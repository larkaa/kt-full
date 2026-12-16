"""`keytremor coverage`: what a typing corpus actually trains, per physical key class.

The reason this exists: a corpus can look varied to a reader and still leave whole classes untrained.
`v1.txt` reads fine and never types a digit, a capital or a symbol, so a model trained on it has no
sample for 24 of the 55 classes. Counting characters is not enough either -- `A` and `a` are the same
class, and `&` and `1` are the same class -- so coverage is measured in KEYSTROKES after resolving the
text against a layout (`keytremor.corpus.keypresses`).

Exit status is 1 when a corpus leaves a class untrained, so `scripts/` can gate a recording session on
it rather than discovering it after an hour of typing.
"""

from __future__ import annotations

import sys

from keytremor import corpus, keys

# Classes a typing corpus cannot reach: Tab, Caps Lock and Escape are not characters, and the right
# shift / right option are never emitted because a modified character always resolves to the left key. They still
# need training -- via a "press these keys" prompt in the recording script -- but a corpus is not the
# place that happens, so they do not fail the coverage gate.
CONTROL = {"⇥", "⇪", "⎋", "⇧R", "⌥R"}


def add_args(parser) -> None:
    parser.add_argument("corpus_id", nargs="?", default="all",
                        help=f"corpus id, or 'all' (default). Shipped: {', '.join(corpus_ids())}")
    parser.add_argument("--layout", default=corpus.FULL_LAYOUT,
                        help=f"layout to resolve characters against (default {corpus.FULL_LAYOUT})")
    parser.add_argument("--width", type=int, default=60, help="prompt line width (default 60)")
    parser.add_argument("--max-line", type=int, default=76,
                        help="max authored line length for the pre-wrapped full-space corpora "
                             "(default 76; ignored for corpora stored unwrapped)")
    parser.add_argument("--min", type=int, default=30,
                        help="a class typed fewer than this times is 'thin' (default 30)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")


def corpus_ids() -> list[str]:
    from keytremor.paths import REPO

    return sorted(p.stem for p in (REPO / "corpus").glob("*.txt") if p.stem != "words")


def hygiene(raw: str, max_line: int, wrapped: bool) -> list[str]:
    """Byte and line problems that make a corpus annoying to type but never raise an error.

    Folded in from the throwaway authoring checker that produced v3/v4, with one change: the character
    inventory there was a hardcoded list that was NOT this keyboard, so it declared full coverage while
    ~28 characters had no key. Here the inventory is `keys.L.typeable(layout)` (see `untypeable`) and
    only the checks that no layout can settle stay here.
    """
    problems = []
    if "\r" in raw:
        problems.append("CR byte present (not LF-only)")
    if "\t" in raw:
        problems.append("tab present")
    for i, ln in enumerate(raw.split("\n"), 1):
        if ln != ln.rstrip():
            problems.append(f"trailing whitespace on line {i}")
        # Only for corpora that are STORED wrapped. v1/v2 are stored as one line and wrapped at
        # prompt time by corpus.prompts(), so their "line length" is not a defect -- flagging it
        # would make every run red and teach everyone to ignore the check.
        if wrapped and len(ln) > max_line:
            problems.append(f"line {i} is {len(ln)} cols (> {max_line})")
    return problems


def report(corpus_id: str, layout: str, width: int, min_count: int,
           max_line: int = 76) -> dict:
    """Coverage of one corpus. Measured on the RAW file so dropped glyphs are reported, not hidden."""
    raw = corpus.path(corpus_id).read_text()
    text = corpus.normalize_full(raw, layout) if corpus.is_full(corpus_id) else corpus.normalize(raw)
    cov = corpus.coverage(text, width, layout, min_count)
    cov["corpus"] = corpus_id
    # `dropped()` on the raw text: `load()` already filtered, so asking the loaded text is circular.
    cov["untypeable"] = corpus.dropped(raw, layout) if corpus.is_full(corpus_id) else {}
    cov["problems"] = hygiene(raw, max_line, corpus.is_full(corpus_id))
    return cov


def print_report(cov: dict, min_count: int) -> None:
    print(f"\ncorpus {cov['corpus']} on {cov['layout']}: {cov['keystrokes']} keystrokes, "
          f"{cov['classes']} classes")
    counts = cov["counts"]
    for c in sorted(counts, key=lambda k: (-counts[k], k)):
        n = counts[c]
        flag = "" if n >= min_count else ("  -- none" if n == 0 else "  -- thin")
        print(f"  {c!r:>8}  {n:6d}{flag}")
    if cov["zero"]:
        typing = [z for z in cov["zero"] if z not in CONTROL]
        if typing:
            print(f"  UNTRAINED ({len(typing)}): {' '.join(repr(c) for c in typing)}")
        gap = [z for z in cov["zero"] if z in CONTROL]
        if gap:
            print(f"  not reachable by typing ({len(gap)}): "
                  + " ".join(repr(c) for c in gap) + "  -- needs a key-press prompt, not a corpus")
    if cov["thin"]:
        print(f"  thin (<{min_count}): {' '.join(f'{c!r}:{n}' for c, n in cov['thin'].items())}")
    if cov["problems"]:
        print("  FORMAT: " + "; ".join(cov["problems"][:8])
              + (f" (+{len(cov['problems']) - 8} more)" if len(cov["problems"]) > 8 else ""))
    if cov["untypeable"]:
        # Characters the corpus wanted that this board cannot type in one press. They are dropped, so
        # the typist and the recording stay in step; the fix is to reword the corpus, not to press on.
        print(f"  dropped (no one-press key on {cov['layout']}): "
              + " ".join(f"{c!r}×{n}" for c, n in sorted(cov["untypeable"].items(),
                                                         key=lambda kv: -kv[1])))


def main(args) -> int:
    ids = corpus_ids() if args.corpus_id == "all" else [args.corpus_id]
    unknown = [c for c in ids if not corpus.path(c).exists()]
    if unknown:
        print(f"no such corpus: {', '.join(unknown)} (have: {', '.join(corpus_ids())})", file=sys.stderr)
        return 2
    covs = [report(c, args.layout, args.width, args.min, args.max_line) for c in ids]
    if args.json:
        import json

        print(json.dumps(covs if len(covs) > 1 else covs[0], indent=1, ensure_ascii=False))
    else:
        for cov in covs:
            print_report(cov, args.min)
    # Right shift is legitimately zero for a generated corpus (a shifted character always resolves to
    # the left shift); it is not a gap in the corpus, so it is not a failure.
    # The gate applies to the full-space corpora only. v1/v2 are lowercase prose BY DESIGN -- that is
    # why they exist and why word accuracy is scored on them -- so failing them would make
    # `coverage all` exit 1 forever and the exit code useless as a pre-recording check.
    bad_classes = [c["corpus"] for c in covs
                   if corpus.is_full(c["corpus"]) and [z for z in c["zero"] if z not in CONTROL]]
    # A malformed line is a defect whatever the corpus is, so it gates v1/v2 too -- but it is a
    # DIFFERENT complaint, and printing "untrained classes" for a file that merely has a trailing
    # space sends the reader to fix the wrong thing.
    bad_format = [c["corpus"] for c in covs if c["problems"]]
    skipped = [c["corpus"] for c in covs if not corpus.is_full(c["corpus"]) and c["zero"]]
    if skipped:
        print(f"\nnot gated for class coverage (lowercase corpora by design): {', '.join(skipped)}")
    if bad_classes:
        print(f"untrained character classes in: {', '.join(bad_classes)}")
    if bad_format:
        print(f"format problems in: {', '.join(bad_format)}")
    return 1 if (bad_classes or bad_format) else 0
